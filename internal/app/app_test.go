package app

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"craft/internal/catalog"
	"craft/internal/gitx"
	"craft/internal/runner"
	"craft/internal/store"
)

const sha = "0123456789abcdef0123456789abcdef01234567"

type fakeRunner struct {
	outcome  runner.Outcome
	checkErr error
	onRun    func()
	specs    []runner.RunSpec
}

func (f *fakeRunner) Check(context.Context) error   { return f.checkErr }
func (f *fakeRunner) CleanUp(context.Context) error { return nil }
func (f *fakeRunner) EnsureImage(context.Context, runner.ImageSpec, io.Writer) (string, error) {
	return "image", nil
}
func (f *fakeRunner) Run(ctx context.Context, s runner.RunSpec, _ io.Writer) (runner.Result, error) {
	f.specs = append(f.specs, s)
	if f.onRun != nil {
		f.onRun()
	}
	return runner.Result{Outcome: f.outcome}, ctx.Err()
}

func put(t *testing.T, path, body string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

func newApp(t *testing.T) (*App, *fakeRunner, *bytes.Buffer, Session) {
	t.Helper()
	home := filepath.Join(t.TempDir(), "craft home")
	course := filepath.Join(home, "catalog", "toy", sha)
	put(t, filepath.Join(course, "course-definition.yml"), `slug: toy
name: Toy
release_status: live
languages: [{slug: go}]
extensions: [{slug: extra, name: Extra, description_markdown: More}]
stages:
  - {slug: aa1, name: One, difficulty: easy, marketing_md: first}
  - {slug: bb2, name: Two, difficulty: easy, marketing_md: second}
  - {slug: cc3, name: Three, difficulty: hard, marketing_md: third, primary_extension_slug: extra}
`)
	put(t, filepath.Join(course, "compiled_starters", "go", "codecrafters.yml"), "buildpack: go-1\n")
	put(t, filepath.Join(course, "compiled_starters", "go", "your_program.sh"), "#!/bin/sh\n")
	put(t, filepath.Join(course, "dockerfiles", "go-1.Dockerfile"), "FROM scratch\n")

	var out bytes.Buffer
	a, err := Open(home, &out)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { a.Close() })
	f := &fakeRunner{outcome: runner.Passed}
	a.Runner = f
	pinToy(t, a)
	s, err := a.Start(context.Background(), "toy", "go", filepath.Join(t.TempDir(), "my work", "toy"))
	if err != nil {
		t.Fatal(err)
	}
	return a, f, &out, s
}

// pinToy marks the fixture as downloaded.
func pinToy(t *testing.T, a *App) {
	t.Helper()
	put(t, filepath.Join(a.Home, "catalog", "toy", "current.json"), `{"Slug":"toy","SHA":"`+sha+`","TesterVersion":"v1"}`)
	put(t, filepath.Join(a.Catalog.TesterDir(catalog.Pin{Slug: "toy", SHA: sha, TesterVersion: "v1"}), "test.sh"), "#!/bin/sh\n")
}

// push simulates git calling the hook for the working copy's HEAD.
func push(t *testing.T, a *App, s Session, ref string) error {
	t.Helper()
	head, err := gitx.Run(context.Background(), s.RepoPath, "rev-parse", "HEAD")
	if err != nil {
		t.Fatal(err)
	}
	return a.PostReceive(context.Background(), s.BarePath, strings.NewReader("0000 "+head+" "+ref+"\n"))
}

func current(t *testing.T, a *App, s Session) string {
	t.Helper()
	s, err := a.Session(context.Background(), s.Enrollment)
	if err != nil {
		t.Fatal(err)
	}
	if c := s.Current(); c != nil {
		return c.Slug
	}
	return ""
}

func TestProgressThroughPushes(t *testing.T) {
	a, f, out, s := newApp(t)
	ctx := context.Background()

	if st, err := a.Test(ctx, s); err != nil || st != store.Passed {
		t.Fatalf("test: %v %v", st, err)
	}
	if got := current(t, a, s); got != "aa1" {
		t.Fatalf("craft test advanced progress to %q", got)
	}
	if err := push(t, a, s, "refs/heads/other"); err != nil || current(t, a, s) != "aa1" {
		t.Fatalf("pushing another branch must not run tests: %v", err)
	}
	f.outcome = runner.Failed
	if err := push(t, a, s, "refs/heads/master"); err != nil || current(t, a, s) != "aa1" {
		t.Fatalf("a failed push must not advance: %v", err)
	}
	f.outcome = runner.Passed
	for _, want := range []string{"bb2", ""} {
		if err := push(t, a, s, "refs/heads/master"); err != nil {
			t.Fatal(err)
		}
		if got := current(t, a, s); got != want {
			t.Fatalf("current = %q, want %q", got, want)
		}
	}
	if !strings.Contains(out.String(), "craft extension list") {
		t.Error("finishing the base stages should point to extensions")
	}
	if err := a.AddExtension(ctx, s, "nope"); err == nil {
		t.Error("unknown extension accepted")
	}
	if err := a.AddExtension(ctx, s, "extra"); err != nil || current(t, a, s) != "cc3" {
		t.Fatalf("extension: %v, current %q", err, current(t, a, s))
	}
	if err := push(t, a, s, "refs/heads/master"); err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, c := range f.specs[len(f.specs)-1].Cases {
		got = append(got, c.Slug)
	}
	if strings.Join(got, " ") != "cc3 bb2 aa1" {
		t.Errorf("cases = %v, want the current stage and then regressions", got)
	}
}

func TestDockerProblemIsNotTheUsersFault(t *testing.T) {
	a, f, _, s := newApp(t)
	f.checkErr = errors.New("Docker is not available")
	if _, err := a.Test(context.Background(), s); err == nil {
		t.Fatal("want an error")
	}
	runs, err := a.Store.RecentRuns(context.Background(), s.ID, 1)
	if err != nil || runs[0].Status != store.InfraError {
		t.Fatalf("runs = %+v, %v", runs, err)
	}
}

func TestCancelledRunIsRecorded(t *testing.T) {
	a, f, _, s := newApp(t)
	ctx, cancel := context.WithCancel(context.Background())
	f.onRun = cancel
	if _, err := a.Test(ctx, s); err == nil || !strings.Contains(err.Error(), "cancelled") {
		t.Fatalf("err = %v", err)
	}
	runs, _ := a.Store.RecentRuns(context.Background(), s.ID, 1)
	if runs[0].Status != store.InfraError || current(t, a, s) != "aa1" {
		t.Fatalf("run = %+v", runs[0])
	}
}

func TestStartRefusesExistingFolder(t *testing.T) {
	a, _, _, s := newApp(t)
	keep := filepath.Join(s.RepoPath, "mine.txt")
	put(t, keep, "precious")
	if _, err := a.Start(context.Background(), "toy", "go", s.RepoPath); err == nil {
		t.Fatal("want an error")
	}
	if b, err := os.ReadFile(keep); err != nil || string(b) != "precious" {
		t.Fatalf("existing work was touched: %v", err)
	}
	if _, err := a.Start(context.Background(), "toy", "cobol", ""); err == nil {
		t.Fatal("unknown language accepted")
	}
}

func TestLineWriter(t *testing.T) {
	var writes []string
	l := &lineWriter{w: writerFunc(func(p []byte) { writes = append(writes, string(p)) })}
	for _, p := range []string{"\x1b[3", "3mred\x1b[0m\npar", "tial"} {
		io.WriteString(l, p)
	}
	l.Flush()
	if strings.Join(writes, "|") != "\x1b[33mred\x1b[0m\n|partial\n" {
		t.Errorf("writes = %q", writes)
	}
}

type writerFunc func([]byte)

func (f writerFunc) Write(p []byte) (int, error) { f(p); return len(p), nil }
