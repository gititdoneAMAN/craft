package runner

import (
	"archive/tar"
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"strings"
	"time"

	"craft/internal/progress"
)

const (
	readySentinel = "__CRAFT_CONTAINER_READY__"
	maxExecOutput = 16 << 20 // 16 MiB safety cap per exec stream
)

// ExecResult holds the outcome of a single program invocation inside the test container.
type ExecResult struct {
	Stdout   []byte
	Stderr   []byte
	ExitCode int
	Duration time.Duration
}

// Process is a running program inside the container with live stdin/stdout/stderr pipes.
type Process interface {
	Stdin() io.WriteCloser
	Stdout() io.ReadCloser
	Stderr() io.ReadCloser
	Wait() (int, error)
	Kill() error
}

// ExecEnv runs the learner's compiled program inside an active, sandboxed test container.
type ExecEnv interface {
	PutFiles(ctx context.Context, workDir string, files map[string][]byte) error
	Symlink(ctx context.Context, target, linkPath string) error
	Run(ctx context.Context, workDir string, stdin []byte, args ...string) (ExecResult, error)
	Start(ctx context.Context, workDir string, args ...string) (Process, error)
	RemoveDir(ctx context.Context, workDir string) error
}

// LocalTester runs craft-provided extension stages against an active container.
type LocalTester interface {
	Handles(slug string) bool
	RunCase(ctx context.Context, env ExecEnv, tc progress.TestCase, out io.Writer) (passed bool, err error)
}

func hasLocalCases(s RunSpec) bool {
	if s.LocalTester == nil {
		return false
	}
	for _, c := range s.Cases {
		if s.LocalTester.Handles(c.Slug) {
			return true
		}
	}
	return false
}

type caseGroup struct {
	isLocal  bool
	local    progress.TestCase
	upstream []progress.TestCase
}

// groupCases preserves exact s.Cases order while batching consecutive upstream cases
// so each upstream run invokes /craft/tester/test.sh once.
func groupCases(cases []progress.TestCase, lt LocalTester) []caseGroup {
	var groups []caseGroup
	for _, c := range cases {
		if lt != nil && lt.Handles(c.Slug) {
			groups = append(groups, caseGroup{isLocal: true, local: c})
			continue
		}
		if len(groups) > 0 && !groups[len(groups)-1].isLocal {
			groups[len(groups)-1].upstream = append(groups[len(groups)-1].upstream, c)
		} else {
			groups = append(groups, caseGroup{upstream: []progress.TestCase{c}})
		}
	}
	return groups
}

// runHybrid prepares and compiles the submission once in a sandboxed container,
// then runs local extension cases via docker exec and upstream regression cases
// via /craft/tester/test.sh in exact s.Cases order.
func (d Docker) runHybrid(ctx context.Context, s RunSpec, mounts []string, out io.Writer) (Result, error) {
	payload, err := runPayload(s)
	if err != nil {
		return Result{}, err
	}
	network := s.Network
	if network == "" {
		network = "none"
	}
	if s.Timeout <= 0 {
		s.Timeout = 10 * time.Minute
	}

	name, err := containerName()
	if err != nil {
		return Result{}, err
	}
	args := []string{"create", "-i", "--name", name, "--label", Label + "=1", "--init", "--user", "0",
		"--network", network, "--memory=2g", "--memory-swap=2g", "--cpus=2", "--pids-limit=512",
		"--security-opt", "no-new-privileges", "--entrypoint", "/bin/sh",
		"-e", "CODECRAFTERS_REPOSITORY_DIR=/app",
		"-e", "TESTER_DIR=/craft/tester",
		"-e", "CRAFT_PREPARE_ONLY=1"}
	args = append(args, mounts...)
	for _, c := range s.CapAdd {
		args = append(args, "--cap-add", c)
	}
	for _, envName := range s.PassEnv {
		args = append(args, "-e", envName)
	}
	if s.SkipAntiCheat {
		args = append(args, "-e", "CODECRAFTERS_SKIP_ANTI_CHEAT=true")
	}
	for _, e := range s.Env {
		args = append(args, "-e", e)
	}
	args = append(args, s.Image, "/craft/init.sh")

	defer remove(name)
	if _, err := output(ctx, nil, args...); err != nil {
		return Result{}, fmt.Errorf("creating the container: %w", err)
	}
	if _, err := output(ctx, payload, "cp", "-", name+":/"); err != nil {
		return Result{}, fmt.Errorf("copying code into the container: %w", err)
	}

	runCtx, cancel := context.WithTimeout(ctx, s.Timeout)
	defer cancel()
	start := time.Now()

	keepaliveR, keepaliveW := io.Pipe()
	defer keepaliveW.Close()

	startCmd := exec.CommandContext(runCtx, "docker", "start", "-a", "-i", name)
	startCmd.Stdin = keepaliveR
	startCmd.WaitDelay = 5 * time.Second

	outR, outW := io.Pipe()
	startCmd.Stdout = outW
	startCmd.Stderr = outW

	if err := startCmd.Start(); err != nil {
		return Result{Duration: time.Since(start)}, fmt.Errorf("starting the container: %w", err)
	}

	startDone := make(chan error, 1)
	go func() {
		err := startCmd.Wait()
		outW.Close()
		startDone <- err
	}()

	readyCh := make(chan bool, 1)
	go func() {
		sc := bufio.NewScanner(outR)
		sc.Buffer(make([]byte, 64*1024), 1024*1024)
		ready := false
		for sc.Scan() {
			line := sc.Text()
			if !ready && strings.TrimSpace(line) == readySentinel {
				ready = true
				readyCh <- true
				continue
			}
			if out != nil {
				fmt.Fprintln(out, line)
			}
		}
		if !ready {
			readyCh <- false
		}
	}()

	ready := <-readyCh
	if !ready {
		runErr := <-startDone
		res := Result{Duration: time.Since(start)}
		if ctx.Err() != nil {
			return res, ctx.Err()
		}
		if runCtx.Err() != nil {
			res.Outcome, res.ExitCode = TimedOut, -1
			return res, nil
		}
		return d.inspectResult(ctx, name, res, runErr)
	}

	env := &dockerExecEnv{container: name}
	groups := groupCases(s.Cases, s.LocalTester)
	var finalRes Result
	finalRes.Outcome = Passed

	for _, grp := range groups {
		if grp.isLocal {
			passed, runErr := s.LocalTester.RunCase(runCtx, env, grp.local, out)
			if ctx.Err() != nil {
				return Result{Duration: time.Since(start)}, ctx.Err()
			}
			if runCtx.Err() != nil {
				return Result{Outcome: TimedOut, ExitCode: -1, Duration: time.Since(start)}, nil
			}
			if runErr != nil {
				if isOOM(ctx, name, runErr) {
					return Result{Outcome: OutOfMemory, ExitCode: 137, Duration: time.Since(start)}, nil
				}
				return Result{Duration: time.Since(start)}, runErr
			}
			if !passed {
				if isOOM(ctx, name, nil) {
					return Result{Outcome: OutOfMemory, ExitCode: 137, Duration: time.Since(start)}, nil
				}
				finalRes.Outcome, finalRes.ExitCode = Failed, 1
				break
			}
			continue
		}

		// Upstream regression batch inside the same container.
		casesJSON, err := json.Marshal(grp.upstream)
		if err != nil {
			return Result{Duration: time.Since(start)}, err
		}
		cmd := exec.CommandContext(runCtx, "docker", "exec",
			"-e", "CODECRAFTERS_TEST_CASES_JSON="+string(casesJSON),
			name, "/craft/tester/test.sh")
		cmd.Stdout, cmd.Stderr = out, out
		cmd.WaitDelay = 5 * time.Second
		execErr := cmd.Run()
		if ctx.Err() != nil {
			return Result{Duration: time.Since(start)}, ctx.Err()
		}
		if runCtx.Err() != nil {
			return Result{Outcome: TimedOut, ExitCode: -1, Duration: time.Since(start)}, nil
		}
		if execErr != nil {
			code := exitCodeOf(execErr)
			if isOOM(ctx, name, execErr) || code == 137 {
				return Result{Outcome: OutOfMemory, ExitCode: 137, Duration: time.Since(start)}, nil
			}
			if code == 1 {
				finalRes.Outcome, finalRes.ExitCode = Failed, 1
				break
			}
			return Result{ExitCode: code, Duration: time.Since(start)}, fmt.Errorf("running upstream tests: %w", execErr)
		}
	}

	_ = keepaliveW.Close()
	select {
	case <-startDone:
	case <-time.After(3 * time.Second):
	}
	finalRes.Duration = time.Since(start)
	return finalRes, nil
}

func (Docker) inspectResult(ctx context.Context, name string, res Result, runErr error) (Result, error) {
	state, err := output(ctx, nil, "inspect", "--format", "{{.State.Status}} {{.State.ExitCode}} {{.State.OOMKilled}}", name)
	if err != nil {
		return res, fmt.Errorf("reading the container result: %w", err)
	}
	var status string
	var oom bool
	if _, err := fmt.Sscan(state, &status, &res.ExitCode, &oom); err != nil {
		return res, fmt.Errorf("unexpected container state %q: %w", state, err)
	}
	if status != "exited" {
		return res, fmt.Errorf("the container did not finish (state %s): %v", status, runErr)
	}
	switch {
	case res.ExitCode == 0:
		res.Outcome = Passed
	case oom:
		res.Outcome = OutOfMemory
	case res.ExitCode == 1:
		res.Outcome = Failed
	case res.ExitCode == exitCompileFailed:
		res.Outcome = CompileFailed
	}
	return res, nil
}

func isOOM(ctx context.Context, name string, err error) bool {
	if err != nil && exitCodeOf(err) == 137 {
		return true
	}
	checkCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer cancel()
	out, inspectErr := output(checkCtx, nil, "inspect", "--format", "{{.State.OOMKilled}}", name)
	return inspectErr == nil && strings.TrimSpace(out) == "true"
}

func exitCodeOf(err error) int {
	if err == nil {
		return 0
	}
	var ee *exec.ExitError
	if errors.As(err, &ee) {
		return ee.ExitCode()
	}
	return -1
}

type dockerExecEnv struct {
	container string
}

func putFilesTar(workDir string, files map[string][]byte) (*bytes.Buffer, error) {
	prefix := strings.Trim(workDir, "/")
	if prefix == "" {
		return nil, fmt.Errorf("invalid workDir %q", workDir)
	}
	var buf bytes.Buffer
	tw := tar.NewWriter(&buf)
	now := time.Now()
	if err := tw.WriteHeader(&tar.Header{
		Typeflag: tar.TypeDir,
		Name:     prefix + "/",
		Mode:     0o755,
		ModTime:  now,
	}); err != nil {
		return nil, err
	}
	if err := addFiles(tw, prefix+"/", files); err != nil {
		return nil, err
	}
	if err := tw.Close(); err != nil {
		return nil, err
	}
	return &buf, nil
}

func (e *dockerExecEnv) PutFiles(ctx context.Context, workDir string, files map[string][]byte) error {
	buf, err := putFilesTar(workDir, files)
	if err != nil {
		return err
	}
	_, err = output(ctx, buf, "cp", "-", e.container+":/")
	return err
}

func (e *dockerExecEnv) Symlink(ctx context.Context, target, linkPath string) error {
	_, err := output(ctx, nil, "exec", e.container, "/bin/sh", "-c",
		`mkdir -p "$(dirname "$2")" && ln -sfn "$1" "$2"`, "_", target, linkPath)
	return err
}

func (e *dockerExecEnv) RemoveDir(ctx context.Context, workDir string) error {
	_, err := output(ctx, nil, "exec", e.container, "rm", "-rf", workDir)
	return err
}

func (e *dockerExecEnv) Run(ctx context.Context, workDir string, stdin []byte, args ...string) (ExecResult, error) {
	cmdArgs := append([]string{"exec", "-i", "-w", workDir, e.container, "/app/your_program.sh"}, args...)
	cmd := exec.CommandContext(ctx, "docker", cmdArgs...)
	if stdin != nil {
		cmd.Stdin = bytes.NewReader(stdin)
	}
	stdout := &limitedBuffer{max: maxExecOutput}
	stderr := &limitedBuffer{max: maxExecOutput}
	cmd.Stdout = stdout
	cmd.Stderr = stderr
	cmd.WaitDelay = 5 * time.Second

	start := time.Now()
	err := cmd.Run()
	res := ExecResult{
		Stdout:   stdout.buf.Bytes(),
		Stderr:   stderr.buf.Bytes(),
		Duration: time.Since(start),
	}
	if err == nil {
		return res, nil
	}
	if ctx.Err() != nil {
		res.ExitCode = -1
		return res, ctx.Err()
	}
	var ee *exec.ExitError
	if errors.As(err, &ee) {
		res.ExitCode = ee.ExitCode()
		return res, nil
	}
	return res, err
}

func (e *dockerExecEnv) Start(ctx context.Context, workDir string, args ...string) (Process, error) {
	cmdArgs := append([]string{"exec", "-i", "-w", workDir, e.container, "/app/your_program.sh"}, args...)
	cmd := exec.CommandContext(ctx, "docker", cmdArgs...)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	stderr, err := cmd.StderrPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	return &dockerProcess{cmd: cmd, stdin: stdin, stdout: stdout, stderr: stderr}, nil
}

type dockerProcess struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	stdout io.ReadCloser
	stderr io.ReadCloser
}

func (p *dockerProcess) Stdin() io.WriteCloser { return p.stdin }
func (p *dockerProcess) Stdout() io.ReadCloser { return p.stdout }
func (p *dockerProcess) Stderr() io.ReadCloser { return p.stderr }
func (p *dockerProcess) Kill() error {
	if p.cmd.Process != nil {
		return p.cmd.Process.Kill()
	}
	return nil
}
func (p *dockerProcess) Wait() (int, error) {
	err := p.cmd.Wait()
	if err == nil {
		return 0, nil
	}
	var ee *exec.ExitError
	if errors.As(err, &ee) {
		return ee.ExitCode(), nil
	}
	return -1, err
}

type limitedBuffer struct {
	buf bytes.Buffer
	max int
}

func (b *limitedBuffer) Write(p []byte) (int, error) {
	rem := b.max - b.buf.Len()
	if rem > 0 {
		if len(p) > rem {
			b.buf.Write(p[:rem])
		} else {
			b.buf.Write(p)
		}
	}
	return len(p), nil
}
