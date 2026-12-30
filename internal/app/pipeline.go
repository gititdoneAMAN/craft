package app

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/gofrs/flock"
	"gopkg.in/yaml.v3"

	"craft/internal/catalog"
	"craft/internal/gitx"
	"craft/internal/progress"
	"craft/internal/runner"
	"craft/internal/store"
)

// Test runs the tests on the working copy as it is now. It never changes progress.
func (a *App) Test(ctx context.Context, s Session) (store.Status, error) {
	tree, err := gitx.Snapshot(ctx, s.RepoPath)
	if err != nil {
		return "", err
	}
	return a.run(ctx, s.Enrollment, store.KindTest, s.RepoPath, tree)
}

// Submit commits everything, pushes it, and reports how the tests went.
func (a *App) Submit(ctx context.Context, s Session) (store.Status, error) {
	branch, err := gitx.Run(ctx, s.RepoPath, "symbolic-ref", "--short", "-q", "HEAD")
	if err != nil || branch != Branch {
		return "", fmt.Errorf("switch to the %s branch before submitting", Branch)
	}
	dirty, err := gitx.Run(ctx, s.RepoPath, "status", "--porcelain")
	if err != nil {
		return "", err
	}
	if dirty != "" {
		msg := "craft submit"
		if c := s.Current(); c != nil {
			msg = "Solve stage: " + c.Name
		}
		if _, err := gitx.Run(ctx, s.RepoPath, "add", "-A"); err != nil {
			return "", err
		}
		if _, err := gitx.Run(ctx, s.RepoPath, "commit", "-q", "-m", msg); err != nil {
			return "", err
		}
	}
	sha, err := gitx.Run(ctx, s.RepoPath, "rev-parse", "HEAD")
	if err != nil {
		return "", err
	}
	pushed, _ := gitx.Run(ctx, s.BarePath, "rev-parse", "-q", "--verify", "refs/heads/"+Branch)
	if pushed == sha {
		// Git would say "up to date" and skip the hook, so run the tests directly.
		return a.run(ctx, s.Enrollment, store.KindSubmit, s.BarePath, sha)
	}
	cmd := exec.CommandContext(ctx, "git", "push", "origin", Branch)
	cmd.Dir, cmd.Stdout, cmd.Stderr = s.RepoPath, a.Out, a.Out
	if err := cmd.Run(); err != nil {
		return "", fmt.Errorf("git push: %w", err)
	}
	r, err := a.Store.RunByCommit(ctx, s.ID, store.KindSubmit, sha)
	if errors.Is(err, store.ErrNotFound) {
		return "", errors.New("the push did not run the tests. Run `craft doctor` to repair the git hook")
	}
	return r.Status, err
}

// PostReceive handles git's post-receive hook. Input lines are "<old> <new> <ref>".
func (a *App) PostReceive(ctx context.Context, bare string, in io.Reader) error {
	e, err := a.Store.EnrollmentByBare(ctx, bare)
	if err != nil {
		return fmt.Errorf("finding the challenge for %s: %w", bare, err)
	}
	sc := bufio.NewScanner(in)
	for sc.Scan() {
		f := strings.Fields(sc.Text())
		if len(f) != 3 || strings.Trim(f[1], "0") == "" {
			continue // a deleted branch
		}
		if f[2] != "refs/heads/"+Branch {
			fmt.Fprintf(a.Out, "craft: only pushes to %s run the tests.\n", Branch)
			continue
		}
		if _, err := a.run(ctx, e, store.KindSubmit, bare, f[1]); err != nil {
			return err
		}
	}
	return sc.Err()
}

func (a *App) run(ctx context.Context, e store.Enrollment, kind store.Kind, repo, treeish string) (_ store.Status, err error) {
	unlock, err := a.lock(ctx)
	if err != nil {
		return "", err
	}
	defer unlock()
	// We hold the lock, so any unfinished run was left behind by a crash.
	if _, err := a.Store.FailInterrupted(ctx); err != nil {
		return "", err
	}
	// Read progress only now: a run we waited for may have advanced it.
	s, err := a.Session(ctx, e)
	if err != nil {
		return "", err
	}
	path := s.Path()
	if len(path) == 0 {
		return "", fmt.Errorf("%s has no stages", s.Challenge.Name)
	}
	target, finished := s.Current(), false
	if target == nil {
		target, finished = &path[len(path)-1], true
	}
	r, err := a.Store.CreateRun(ctx, store.Run{EnrollmentID: e.ID, Kind: kind, CommitSHA: treeish, StageSlug: target.Slug})
	if err != nil {
		return "", err
	}

	// The outcome must be recorded even if the user pressed Ctrl+C.
	final, exitCode := store.InfraError, (*int)(nil)
	defer func() {
		if ferr := a.Store.FinishRun(context.WithoutCancel(ctx), r.ID, final, exitCode); ferr != nil {
			err = errors.Join(err, ferr)
			return
		}
		if err == nil {
			err = a.report(context.WithoutCancel(ctx), e, kind, *target, final, finished)
		}
	}()

	logs := filepath.Join(a.Home, "logs")
	if err := os.MkdirAll(logs, 0o755); err != nil {
		return final, err
	}
	logPath := filepath.Join(logs, fmt.Sprintf("%d.log", r.ID))
	logFile, err := os.Create(logPath)
	if err != nil {
		return final, err
	}
	defer logFile.Close()
	if err := a.Store.SetRunLog(ctx, r.ID, logPath); err != nil {
		return final, err
	}
	out := &lineWriter{w: io.MultiWriter(a.Out, logFile)}

	res, err := a.execute(ctx, s, *target, r.ID, repo, treeish, out)
	err = errors.Join(err, out.Flush())
	if err != nil {
		if ctx.Err() != nil {
			err = errors.New("cancelled")
		}
		fmt.Fprintf(logFile, "craft: %v\n", err)
		return final, err
	}
	final, exitCode = store.Status(res.Outcome), &res.ExitCode
	return final, nil
}

func (a *App) execute(ctx context.Context, s Session, target catalog.Stage, runID int64, repo, treeish string, out io.Writer) (runner.Result, error) {
	none := runner.Result{}
	if err := a.Runner.Check(ctx); err != nil {
		return none, err
	}
	if err := a.Runner.CleanUp(ctx); err != nil {
		return none, err
	}
	src, err := gitx.Files(ctx, repo, treeish)
	if err != nil {
		return none, err
	}
	dockerfile, err := dockerfileFor(s.Challenge, src)
	if err != nil {
		return none, err
	}
	if err := a.Store.SetRunStatus(ctx, runID, store.Building); err != nil {
		return none, err
	}
	spec := runner.RunSpec{Source: src, TesterDir: a.Catalog.TesterDir(pin(s.Enrollment)),
		Cases: progress.CasesFor(s.stages(), s.Extensions, progress.Stage{Slug: target.Slug, Name: target.Name, ExtensionSlug: target.ExtensionSlug}, s.Done)}
	if err := a.addNeeds(ctx, s.ChallengeSlug, &spec, out); err != nil {
		return none, err
	}
	if spec.Image, err = a.Runner.EnsureImage(ctx, runner.ImageSpec{Name: s.ChallengeSlug + "-" + s.Language,
		Dockerfile: dockerfile, StarterDir: s.Challenge.StarterDir(s.Language), Source: src}, out); err != nil {
		return none, err
	}
	if err := a.Store.SetRunStatus(ctx, runID, store.Running); err != nil {
		return none, err
	}
	return a.Runner.Run(ctx, spec, out)
}

func dockerfileFor(ch catalog.Challenge, src map[string][]byte) (string, error) {
	b, ok := src["codecrafters.yml"]
	if !ok {
		return "", errors.New("codecrafters.yml is missing from your repository. Restore it with `git checkout HEAD~1 -- codecrafters.yml` or from the starter commit")
	}
	var c struct {
		Buildpack    string `yaml:"buildpack"`
		LanguagePack string `yaml:"language_pack"`
	}
	if err := yaml.Unmarshal(b, &c); err != nil {
		return "", fmt.Errorf("codecrafters.yml: %w", err)
	}
	if c.Buildpack == "" {
		c.Buildpack = c.LanguagePack
	}
	if c.Buildpack == "" {
		return "", errors.New("codecrafters.yml has no buildpack, for example `buildpack: go-1.27`")
	}
	return ch.Dockerfile(c.Buildpack)
}

func (a *App) lock(ctx context.Context) (func(), error) {
	l := flock.New(filepath.Join(a.Home, "run.lock"))
	ok, err := l.TryLock()
	if err == nil && !ok {
		fmt.Fprintln(a.Out, "craft: another run is in progress, waiting for it to finish...")
		_, err = l.TryLockContext(ctx, 300*time.Millisecond)
	}
	if err != nil {
		if ctx.Err() != nil {
			return nil, errors.New("cancelled")
		}
		return nil, fmt.Errorf("taking the run lock: %w", err)
	}
	return func() { _ = l.Unlock() }, nil
}

func (a *App) report(ctx context.Context, e store.Enrollment, kind store.Kind, target catalog.Stage, st store.Status, finished bool) error {
	w := a.Out
	fmt.Fprintln(w)
	switch st {
	case store.Passed:
	case store.CompileFailed:
		fmt.Fprintln(w, "Your code did not compile. See the [compile] lines above.")
		return nil
	case store.TimedOut:
		fmt.Fprintln(w, "The run took too long and was stopped. Look for a loop or a read that never ends.")
		return nil
	case store.OutOfMemory:
		fmt.Fprintln(w, "Your program used more than the 2 GB memory limit.")
		return nil
	default:
		fmt.Fprintf(w, "Stage not passed yet: %s. Run `craft stage` to reread the instructions.\n", target.Name)
		return nil
	}
	if finished {
		fmt.Fprintln(w, "All your completed stages still pass.")
		return nil
	}
	if kind == store.KindTest {
		fmt.Fprintf(w, "Tests passed for: %s. Run `craft submit` to complete the stage.\n", target.Name)
		return nil
	}
	fmt.Fprintf(w, "Stage complete: %s\n", target.Name)
	s, err := a.Session(ctx, e)
	if err != nil {
		return err
	}
	if next := s.Current(); next != nil {
		fmt.Fprintf(w, "Next: %s (%s). Run `craft stage` to read it.\n", next.Name, strings.ReplaceAll(next.Difficulty, "_", " "))
		return nil
	}
	fmt.Fprintln(w, "You have finished every stage on your path!")
	if len(s.Extensions) < len(s.Challenge.Extensions) {
		fmt.Fprintln(w, "To keep going, pick an extension with `craft extension list`.")
	}
	return nil
}
