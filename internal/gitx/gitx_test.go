package gitx

import (
	"context"
	"os"
	"path/filepath"
	"testing"
)

func newRepo(t *testing.T) string {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "repo with spaces")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	git(t, dir, "init", "-q")
	git(t, dir, "config", "user.name", "t")
	git(t, dir, "config", "user.email", "t@example.invalid")
	git(t, dir, "config", "core.autocrlf", "true")
	return dir
}

func git(t *testing.T, dir string, args ...string) string {
	t.Helper()
	out, err := Run(context.Background(), dir, args...)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func write(t *testing.T, dir, name, body string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestSnapshotIncludesUncommittedWorkAndKeepsIndex(t *testing.T) {
	ctx, dir := context.Background(), newRepo(t)
	write(t, dir, ".gitignore", "ignored.txt\n")
	write(t, dir, "deleted.txt", "x\n")
	write(t, dir, "run.sh", "old\n")
	git(t, dir, "add", "-A")
	git(t, dir, "commit", "-qm", "init")

	write(t, dir, "run.sh", "#!/bin/sh\r\necho hi\r\n")
	write(t, dir, "untracked.txt", "new\n")
	write(t, dir, "ignored.txt", "secret\n")
	if err := os.Remove(filepath.Join(dir, "deleted.txt")); err != nil {
		t.Fatal(err)
	}
	before := git(t, dir, "status", "--porcelain")

	tree, err := Snapshot(ctx, dir)
	if err != nil {
		t.Fatal(err)
	}
	files, err := Files(ctx, dir, tree)
	if err != nil {
		t.Fatal(err)
	}
	if got := string(files["run.sh"]); got != "#!/bin/sh\necho hi\n" {
		t.Errorf("run.sh = %q, want LF line endings", got)
	}
	if _, ok := files["untracked.txt"]; !ok {
		t.Error("untracked file is missing")
	}
	for _, n := range []string{"deleted.txt", "ignored.txt"} {
		if _, ok := files[n]; ok {
			t.Errorf("%s should not be in the snapshot", n)
		}
	}
	if after := git(t, dir, "status", "--porcelain"); after != before {
		t.Errorf("index changed:\nbefore %q\nafter  %q", before, after)
	}
}

func TestSnapshotWithoutCommits(t *testing.T) {
	dir := newRepo(t)
	write(t, dir, "a.txt", "a\n")
	tree, err := Snapshot(context.Background(), dir)
	if err != nil {
		t.Fatal(err)
	}
	files, err := Files(context.Background(), dir, tree)
	if err != nil || string(files["a.txt"]) != "a\n" {
		t.Fatalf("files = %v, err = %v", files, err)
	}
}

func TestHookEnvironmentIsIgnored(t *testing.T) {
	dir := newRepo(t)
	t.Setenv("GIT_DIR", filepath.Join(t.TempDir(), "elsewhere"))
	root, err := Root(context.Background(), dir)
	if err != nil {
		t.Fatal(err)
	}
	if filepath.Base(root) != "repo with spaces" {
		t.Errorf("root = %q", root)
	}
}

func TestFilesUnknownCommit(t *testing.T) {
	if _, err := Files(context.Background(), newRepo(t), "nope"); err == nil {
		t.Fatal("want an error")
	}
}
