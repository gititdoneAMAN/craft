// Package common provides shared test-runner helpers, ANSI logging, and asset
// locations for craft's built-in challenge extension testers.
package common

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"time"

	"craft/internal/progress"
	"craft/internal/runner"
)

// Assets locates cached external assets on the host and their read-only mount
// points inside the test container.
type Assets struct {
	GPT2WeightsHost      string
	GPT2WeightsContainer string
	GPT2VocabHost        string
	GPT2VocabContainer   string
	CL100KHost           string
	CL100KContainer      string
}

// Logger formats test output in the same style as CodeCrafters testers.
type Logger struct {
	prefix string
	out    io.Writer
}

func NewLogger(tc progress.TestCase, out io.Writer) *Logger {
	if out == nil {
		out = io.Discard
	}
	prefix := tc.TesterLogPrefix
	if prefix == "" {
		prefix = "tester::#" + strings.ToUpper(tc.Slug)
	}
	return &Logger{prefix: prefix, out: out}
}

func (l *Logger) Info(format string, args ...any) {
	fmt.Fprintf(l.out, "\x1b[33m[%s]\x1b[0m %s\n", l.prefix, fmt.Sprintf(format, args...))
}

func (l *Logger) Pass() {
	fmt.Fprintf(l.out, "\x1b[32m[%s] Test passed.\x1b[0m\n", l.prefix)
}

func (l *Logger) Fail(format string, args ...any) {
	fmt.Fprintf(l.out, "\x1b[31m[%s] %s\x1b[0m\n", l.prefix, fmt.Sprintf(format, args...))
}

func (l *Logger) ProgramLogs(stderr []byte) {
	if len(stderr) == 0 {
		return
	}
	sc := bufio.NewScanner(bytes.NewReader(stderr))
	sc.Buffer(make([]byte, 64*1024), 1024*1024)
	for sc.Scan() {
		fmt.Fprintf(l.out, "\x1b[36m[your_program]\x1b[0m %s\n", sc.Text())
	}
}

// TempWorkDir returns a unique directory path inside the container's /tmp.
func TempWorkDir(slug string) string {
	var b [4]byte
	_, _ = rand.Read(b[:])
	return "/tmp/craft-test-" + slug + "-" + hex.EncodeToString(b[:])
}

// FormatCmd formats ./your_program.sh and its arguments for log output.
func FormatCmd(args ...string) string {
	parts := make([]string, 0, len(args)+1)
	parts = append(parts, "./your_program.sh")
	for _, a := range args {
		if strings.ContainsAny(a, " \t\n\"'") {
			parts = append(parts, fmt.Sprintf("%q", a))
		} else {
			parts = append(parts, a)
		}
	}
	return strings.Join(parts, " ")
}

// RunJSON runs the learner's program with a timeout, logs stderr, verifies exit
// code 0, and decodes stdout as JSON into T. It returns (val, duration, ok, infraErr).
func RunJSON[T any](ctx context.Context, env runner.ExecEnv, log *Logger, workDir string, stdin []byte, timeout time.Duration, args ...string) (T, time.Duration, bool, error) {
	var zero T
	log.Info("$ %s", FormatCmd(args...))
	runCtx := ctx
	var cancel context.CancelFunc
	if timeout > 0 {
		runCtx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}
	res, err := env.Run(runCtx, workDir, stdin, args...)
	log.ProgramLogs(res.Stderr)
	if err != nil {
		if ctx.Err() != nil {
			return zero, res.Duration, false, ctx.Err()
		}
		if runCtx.Err() != nil {
			log.Fail("Timed out after %s", timeout)
			return zero, res.Duration, false, nil
		}
		return zero, res.Duration, false, err
	}
	if res.ExitCode != 0 {
		log.Fail("Expected exit code 0, got %d", res.ExitCode)
		if s := strings.TrimSpace(string(res.Stdout)); s != "" {
			log.Fail("stdout: %s", Truncate(s, 300))
		}
		return zero, res.Duration, false, nil
	}
	raw := bytes.TrimSpace(res.Stdout)
	if len(raw) == 0 {
		log.Fail("Expected JSON on stdout, but stdout was empty")
		return zero, res.Duration, false, nil
	}
	var out T
	if err := json.Unmarshal(raw, &out); err != nil {
		log.Fail("Expected valid JSON on stdout, got parse error: %v", err)
		log.Fail("stdout was: %s", Truncate(string(raw), 300))
		return zero, res.Duration, false, nil
	}
	return out, res.Duration, true, nil
}

// Truncate shortens s to at most n bytes for readable failure messages.
func Truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
