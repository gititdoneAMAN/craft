// Package gitx wraps the git command line.
package gitx

import (
	"archive/tar"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// Variables git sets for hooks that would redirect our commands to the wrong repository.
// Same list as `git rev-parse --local-env-vars`, plus the quarantine variable.
var repoVars = map[string]bool{
	"GIT_ALTERNATE_OBJECT_DIRECTORIES": true, "GIT_CONFIG": true, "GIT_CONFIG_PARAMETERS": true,
	"GIT_CONFIG_COUNT": true, "GIT_OBJECT_DIRECTORY": true, "GIT_DIR": true, "GIT_WORK_TREE": true,
	"GIT_IMPLICIT_WORK_TREE": true, "GIT_GRAFT_FILE": true, "GIT_INDEX_FILE": true,
	"GIT_NO_REPLACE_OBJECTS": true, "GIT_REPLACE_REF_BASE": true, "GIT_PREFIX": true,
	"GIT_SHALLOW_FILE": true, "GIT_COMMON_DIR": true, "GIT_INTERNAL_SUPER_PREFIX": true,
	"GIT_QUARANTINE_PATH": true,
}

func cleanEnv(extra ...string) []string {
	var env []string
	for _, kv := range os.Environ() {
		k, _, _ := strings.Cut(kv, "=")
		if !repoVars[strings.ToUpper(k)] {
			env = append(env, kv)
		}
	}
	return append(env, extra...)
}

func run(ctx context.Context, dir string, env []string, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, "git", args...)
	cmd.Dir = dir
	cmd.Env = cleanEnv(env...)
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("git %s: %w: %s", args[0], err, strings.TrimSpace(stderr.String()))
	}
	return stdout.Bytes(), nil
}

// Run executes git in dir and returns trimmed stdout.
func Run(ctx context.Context, dir string, args ...string) (string, error) {
	out, err := run(ctx, dir, nil, args...)
	return strings.TrimSpace(string(out)), err
}

// Root returns the top-level directory of the working copy containing dir.
func Root(ctx context.Context, dir string) (string, error) {
	out, err := Run(ctx, dir, "rev-parse", "--show-toplevel")
	return filepath.FromSlash(out), err
}

// Snapshot writes the working copy, including uncommitted and untracked files, as a tree.
// It uses a temporary index, so what the user has staged does not change.
func Snapshot(ctx context.Context, repo string) (string, error) {
	index, err := Run(ctx, repo, "rev-parse", "--git-path", "index")
	if err != nil {
		return "", err
	}
	if !filepath.IsAbs(index) {
		index = filepath.Join(repo, index)
	}
	tmp, err := os.MkdirTemp("", "craft-index-")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(tmp)
	tmpIndex := filepath.Join(tmp, "index")
	b, err := os.ReadFile(index)
	if err == nil {
		err = os.WriteFile(tmpIndex, b, 0o600)
	} else if errors.Is(err, os.ErrNotExist) {
		err = nil // nothing has been staged yet
	}
	if err != nil {
		return "", err
	}
	env := []string{"GIT_INDEX_FILE=" + tmpIndex}
	if _, err := run(ctx, repo, env, "add", "-A"); err != nil {
		return "", err
	}
	out, err := run(ctx, repo, env, "write-tree")
	return strings.TrimSpace(string(out)), err
}

// maxSource guards against accidentally submitting huge build output.
const maxSource = 512 << 20

// Files returns the contents of a commit or tree. Line endings come out as stored in git
// (LF), whatever the user's autocrlf setting, because CRLF breaks shell scripts in Linux.
func Files(ctx context.Context, repo, treeish string) (map[string][]byte, error) {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	cmd := exec.CommandContext(ctx, "git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "archive", "--format=tar", treeish)
	cmd.Dir = repo
	cmd.Env = cleanEnv()
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	files, readErr := readTar(stdout)
	if readErr != nil {
		cancel()
	} else {
		_, _ = io.Copy(io.Discard, stdout)
	}
	waitErr := cmd.Wait()
	if stderr.Len() > 0 && waitErr != nil {
		return nil, fmt.Errorf("git archive: %w: %s", waitErr, strings.TrimSpace(stderr.String()))
	}
	return files, errors.Join(readErr, waitErr)
}

func readTar(r io.Reader) (map[string][]byte, error) {
	files := map[string][]byte{}
	tr := tar.NewReader(r)
	var total int64
	for {
		h, err := tr.Next()
		if err == io.EOF {
			return files, nil
		}
		if err != nil {
			return nil, err
		}
		switch h.Typeflag {
		case tar.TypeReg:
		case tar.TypeSymlink:
			return nil, fmt.Errorf("%s is a symbolic link, which craft does not support", h.Name)
		default:
			continue
		}
		if total += h.Size; total > maxSource {
			return nil, fmt.Errorf("the repository is larger than %d MB; add build output to .gitignore", maxSource>>20)
		}
		b, err := io.ReadAll(tr)
		if err != nil {
			return nil, err
		}
		files[h.Name] = b
	}
}
