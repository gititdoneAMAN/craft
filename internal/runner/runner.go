// Package runner builds language images and runs a submission against a tester in Docker.
package runner

import (
	"archive/tar"
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"craft/internal/progress"
)

//go:embed init.sh
var initScript []byte

// Label marks every container craft creates, so leftovers can be found and removed.
const Label = "craft.run"

const (
	exitCompileFailed    = 90
	exitTesterIncomplete = 92
	dockerfileName       = ".craft.Dockerfile"
	testerMarker         = ".craft-complete"
)

// Outcome is what happened to the user's code. Docker or craft problems are errors instead.
type Outcome string

const (
	Passed        Outcome = "passed"
	Failed        Outcome = "failed"
	CompileFailed Outcome = "compile_failed"
	TimedOut      Outcome = "timed_out"
	OutOfMemory   Outcome = "out_of_memory"
)

type Result struct {
	Outcome  Outcome
	ExitCode int
	Duration time.Duration
}

type ImageSpec struct {
	Name       string // e.g. "redis-go"
	Dockerfile string
	StarterDir string
	// Source is the submission. Only its dependency files reach the image.
	Source map[string][]byte
}

type RunSpec struct {
	Image         string
	Source        map[string][]byte
	TesterDir     string
	Cases         []progress.TestCase
	Network       string // "none" (default) or "bridge"
	Timeout       time.Duration
	SkipAntiCheat bool
	// PassEnv names variables to copy from craft's environment. Values stay off the command line.
	PassEnv []string
	Env     []string // extra KEY=VALUE pairs
	CapAdd  []string // extra Linux capabilities inside the container
	// DataDir, if set, is mounted read-only at /craft/data.
	DataDir string
	// ExtraMounts maps container mount points (e.g. "/craft/assets/gpt2-vocab") to host directories.
	ExtraMounts map[string]string
	// LocalTester, if set, handles craft-provided extension stages inside the same container.
	LocalTester LocalTester
}

type Docker struct{}

// Check reports whether the Docker engine is reachable and runs Linux containers.
func (Docker) Check(ctx context.Context) error {
	ctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	out, err := output(ctx, nil, "info", "--format", "{{.OSType}}")
	if err != nil {
		return fmt.Errorf("Docker is not available. Start Docker Desktop and try again: %w", err)
	}
	if got := strings.TrimSpace(out); got != "linux" {
		return fmt.Errorf("Docker must run Linux containers, but it is using %q", got)
	}
	return nil
}

var dependencyPaths = regexp.MustCompile(`(?m)^\s*ENV\s+CODECRAFTERS_DEPENDENCY_FILE_PATHS="?([^"\r\n]*)"?`)

// EnsureImage builds the language image unless an identical one exists.
//
// Several upstream Dockerfiles compile /app while building. Using the starter code plus the
// user's dependency files keeps a typo in the user's code from breaking the image build.
func (Docker) EnsureImage(ctx context.Context, s ImageSpec, out io.Writer) (string, error) {
	dockerfile, err := os.ReadFile(s.Dockerfile)
	if err != nil {
		return "", err
	}
	files, err := readDir(s.StarterDir)
	if err != nil {
		return "", err
	}
	if m := dependencyPaths.FindSubmatch(dockerfile); m != nil {
		for _, p := range strings.Split(string(m[1]), ",") {
			p = strings.TrimSpace(p)
			if p == "" {
				continue
			}
			delete(files, p)
			if b, ok := s.Source[p]; ok {
				files[p] = b
			}
		}
	}
	files[dockerfileName] = dockerfile

	image := "craft-" + s.Name + ":" + hashFiles(files)
	if _, err := output(ctx, nil, "image", "inspect", "--format", "{{.Id}}", image); err == nil {
		return image, nil
	} else if ctx.Err() != nil {
		return "", ctx.Err()
	}

	var buildContext bytes.Buffer
	tw := tar.NewWriter(&buildContext)
	if err := addFiles(tw, "", files); err != nil {
		return "", err
	}
	if err := tw.Close(); err != nil {
		return "", err
	}
	fmt.Fprintln(out, "Preparing the language environment. This happens once, and again when dependencies change.")
	cmd := exec.CommandContext(ctx, "docker", "build", "--progress=plain", "-t", image, "-f", dockerfileName, "-")
	cmd.Stdin = &buildContext
	var log bytes.Buffer
	cmd.Stdout, cmd.Stderr = &log, &log
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		return "", fmt.Errorf("building the environment image failed (check your dependency files and internet connection): %w\n%s", err, tail(log.String(), 40))
	}
	return image, nil
}

// Run executes the tester. A non-nil error means craft or Docker failed, not the user's code.
func (d Docker) Run(ctx context.Context, s RunSpec, out io.Writer) (Result, error) {
	volumes := map[string]string{"/craft/tester": s.TesterDir}
	if s.DataDir != "" {
		volumes["/craft/data"] = s.DataDir
	}
	for dst, dir := range s.ExtraMounts {
		volumes[dst] = dir
	}
	mounts, err := ensureVolumes(ctx, volumes, s.Image, false)
	if err != nil {
		return Result{}, err
	}
	res, err := d.runOnce(ctx, s, mounts, out)
	if err == nil && res.ExitCode == exitTesterIncomplete {
		if mounts, err = ensureVolumes(ctx, volumes, s.Image, true); err != nil {
			return Result{}, err
		}
		res, err = d.runOnce(ctx, s, mounts, out)
	}
	if err == nil && res.Outcome == "" {
		err = fmt.Errorf("the test container exited with unexpected code %d", res.ExitCode)
	}
	return res, err
}

// runOnce leaves Outcome empty when the exit code has no meaning for the user's code.
func (d Docker) runOnce(ctx context.Context, s RunSpec, mounts []string, out io.Writer) (Result, error) {
	if len(s.Cases) == 0 {
		return Result{}, errors.New("no test cases to run")
	}
	if hasLocalCases(s) {
		return d.runHybrid(ctx, s, mounts, out)
	}
	cases, err := json.Marshal(s.Cases)
	if err != nil {
		return Result{}, err
	}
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

	// Choosing the name ourselves means cleanup works even if `docker create` is interrupted.
	name, err := containerName()
	if err != nil {
		return Result{}, err
	}
	args := []string{"create", "--name", name, "--label", Label + "=1", "--init", "--user", "0",
		"--network", network, "--memory=2g", "--memory-swap=2g", "--cpus=2", "--pids-limit=512",
		"--security-opt", "no-new-privileges", "--entrypoint", "/bin/sh",
		"-e", "CODECRAFTERS_REPOSITORY_DIR=/app",
		"-e", "CODECRAFTERS_TEST_CASES_JSON=" + string(cases),
		"-e", "TESTER_DIR=/craft/tester"}
	args = append(args, mounts...)
	for _, c := range s.CapAdd {
		args = append(args, "--cap-add", c)
	}
	for _, name := range s.PassEnv {
		args = append(args, "-e", name)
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
	cmd := exec.CommandContext(runCtx, "docker", "start", "-a", name)
	cmd.Stdout, cmd.Stderr = out, out
	cmd.WaitDelay = 5 * time.Second
	runErr := cmd.Run()
	res := Result{Duration: time.Since(start)}

	if ctx.Err() != nil {
		return res, ctx.Err()
	}
	if runCtx.Err() != nil {
		res.Outcome, res.ExitCode = TimedOut, -1
		return res, nil
	}

	// Ask Docker for the result. The CLI's own exit code mixes in client errors.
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

// CleanUp removes containers left by crashed runs. Call it only while holding the run lock.
func (Docker) CleanUp(ctx context.Context) error {
	ids, err := output(ctx, nil, "ps", "-aq", "--filter", "label="+Label)
	if err != nil {
		return err
	}
	if f := strings.Fields(ids); len(f) > 0 {
		_, err = output(ctx, nil, append([]string{"rm", "-f", "-v"}, f...)...)
	}
	return err
}

func containerName() (string, error) {
	var id [8]byte
	_, err := rand.Read(id[:])
	return "craft-run-" + hex.EncodeToString(id[:]), err
}

// remove deletes a container even when the caller's context is already cancelled.
func remove(name string) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	_, _ = output(ctx, nil, "rm", "-f", "-v", name)
}

func runPayload(s RunSpec) (io.Reader, error) {
	var buf bytes.Buffer
	tw := tar.NewWriter(&buf)
	if err := addFiles(tw, "craft/", map[string][]byte{"init.sh": initScript}); err != nil {
		return nil, err
	}
	if err := addFiles(tw, "craft/src/", s.Source); err != nil {
		return nil, err
	}
	return &buf, tw.Close()
}

// addFiles writes files in a stable order. Windows has no executable bit, so scripts are
// recognised by their name or shebang.
func addFiles(tw *tar.Writer, prefix string, files map[string][]byte) error {
	names := sortedNames(files)
	dirs := map[string]bool{}
	now := time.Now()
	for _, name := range names {
		var parents []string
		for d := path.Dir(prefix + name); d != "." && d != "/" && !dirs[d]; d = path.Dir(d) {
			dirs[d] = true
			parents = append(parents, d)
		}
		for i := len(parents) - 1; i >= 0; i-- {
			if err := tw.WriteHeader(&tar.Header{Typeflag: tar.TypeDir, Name: parents[i] + "/", Mode: 0o755, ModTime: now}); err != nil {
				return err
			}
		}
		b := files[name]
		mode := int64(0o644)
		if strings.HasSuffix(name, ".sh") || bytes.HasPrefix(b, []byte("#!")) || bytes.HasPrefix(b, []byte("\x7fELF")) {
			mode = 0o755
		}
		if err := tw.WriteHeader(&tar.Header{Typeflag: tar.TypeReg, Name: prefix + name, Mode: mode, Size: int64(len(b)), ModTime: now}); err != nil {
			return err
		}
		if _, err := tw.Write(b); err != nil {
			return err
		}
	}
	return nil
}

func readDir(dir string) (map[string][]byte, error) {
	files := map[string][]byte{}
	err := filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if !d.Type().IsRegular() {
			return nil
		}
		rel, err := filepath.Rel(dir, p)
		if err != nil {
			return err
		}
		b, err := os.ReadFile(p)
		files[filepath.ToSlash(rel)] = b
		return err
	})
	return files, err
}

func hashFiles(files map[string][]byte) string {
	h := sha256.New()
	for _, n := range sortedNames(files) {
		fmt.Fprintf(h, "%q %d\n", n, len(files[n]))
		h.Write(files[n])
	}
	return hex.EncodeToString(h.Sum(nil))[:16]
}

func sortedNames(files map[string][]byte) []string {
	names := make([]string, 0, len(files))
	for n := range files {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

func output(ctx context.Context, stdin io.Reader, args ...string) (string, error) {
	cmd := exec.CommandContext(ctx, "docker", args...)
	cmd.Stdin = stdin
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		return "", fmt.Errorf("docker %s: %w: %s", args[0], err, strings.TrimSpace(stderr.String()))
	}
	return stdout.String(), nil
}

func tail(s string, n int) string {
	lines := strings.Split(strings.TrimSpace(s), "\n")
	if len(lines) > n {
		lines = lines[len(lines)-n:]
	}
	return strings.Join(lines, "\n")
}
