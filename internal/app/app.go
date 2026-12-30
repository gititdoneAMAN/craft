// Package app ties the catalog, store, git and runner together into craft's operations.
package app

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"craft/internal/catalog"
	"craft/internal/gitx"
	"craft/internal/progress"
	"craft/internal/runner"
	"craft/internal/store"
)

// Branch is the branch whose pushes run the tests. Upstream instructions say master.
const Branch = "master"

// Runner is the part of runner.Docker the pipeline needs.
type Runner interface {
	Check(context.Context) error
	CleanUp(context.Context) error
	EnsureImage(context.Context, runner.ImageSpec, io.Writer) (string, error)
	Run(context.Context, runner.RunSpec, io.Writer) (runner.Result, error)
}

type App struct {
	Home    string
	Store   *store.Store
	Catalog *catalog.Catalog
	Runner  Runner
	Out     io.Writer
}

// DefaultHome is where craft keeps its data. It avoids folders that sync tools watch.
func DefaultHome() (string, error) {
	if h := os.Getenv("CRAFT_HOME"); h != "" {
		return filepath.Abs(h)
	}
	if runtime.GOOS == "windows" {
		if d := os.Getenv("LOCALAPPDATA"); d != "" {
			return filepath.Join(d, "craft"), nil
		}
	}
	h, err := os.UserHomeDir()
	return filepath.Join(h, ".local", "share", "craft"), err
}

func Open(home string, out io.Writer) (*App, error) {
	s, err := store.Open(filepath.Join(home, "craft.db"))
	if err != nil {
		return nil, fmt.Errorf("opening the craft database: %w", err)
	}
	return &App{Home: home, Store: s, Catalog: catalog.New(home), Runner: runner.Docker{}, Out: out}, nil
}

func (a *App) Close() error { return a.Store.Close() }

// Session is an enrollment together with everything needed to work out progress.
type Session struct {
	store.Enrollment
	Challenge  catalog.Challenge
	Extensions []string
	Done       map[string]bool
}

func (a *App) Session(ctx context.Context, e store.Enrollment) (Session, error) {
	s := Session{Enrollment: e}
	var err error
	if s.Challenge, err = a.Catalog.Open(pin(e)); err != nil {
		return s, err
	}
	if s.Extensions, err = a.Store.Extensions(ctx, e.ID); err != nil {
		return s, err
	}
	s.Done, err = a.Store.Completed(ctx, e.ID)
	return s, err
}

// SessionAt finds the challenge whose working copy contains dir.
func (a *App) SessionAt(ctx context.Context, dir string) (Session, error) {
	notHere := errors.New("this folder is not a craft challenge. Run `craft status` to see yours, or `craft start <challenge> --lang <language>` to begin one")
	root, err := gitx.Root(ctx, dir)
	if err != nil {
		return Session{}, notHere
	}
	e, err := a.Store.EnrollmentByRepo(ctx, root)
	if errors.Is(err, store.ErrNotFound) {
		return Session{}, notHere
	} else if err != nil {
		return Session{}, err
	}
	return a.Session(ctx, e)
}

func pin(e store.Enrollment) catalog.Pin {
	return catalog.Pin{Slug: e.ChallengeSlug, SHA: e.CatalogSHA, TesterVersion: e.TesterVersion}
}

func (s Session) stages() []progress.Stage {
	out := make([]progress.Stage, len(s.Challenge.Stages))
	for i, st := range s.Challenge.Stages {
		out[i] = progress.Stage{Slug: st.Slug, Name: st.Name, ExtensionSlug: st.ExtensionSlug}
	}
	return out
}

// Path is the list of stages the learner has chosen to do, in order.
func (s Session) Path() []catalog.Stage {
	var out []catalog.Stage
	for _, p := range progress.Path(s.stages(), s.Extensions) {
		out = append(out, *s.Challenge.Stage(p.Slug))
	}
	return out
}

// Current is the next stage to solve, or nil when the whole path is complete.
func (s Session) Current() *catalog.Stage {
	if c := progress.Current(s.stages(), s.Extensions, s.Done); c != nil {
		return s.Challenge.Stage(c.Slug)
	}
	return nil
}

// AddExtension puts an extension at the end of the learner's path.
func (a *App) AddExtension(ctx context.Context, s Session, slug string) error {
	var known []string
	for _, e := range s.Challenge.Extensions {
		if e.Slug == slug {
			return a.Store.AddExtension(ctx, s.ID, slug)
		}
		known = append(known, e.Slug)
	}
	if len(known) == 0 {
		return fmt.Errorf("%s has no extensions", s.Challenge.Name)
	}
	return fmt.Errorf("unknown extension %q. Available: %s", slug, strings.Join(known, ", "))
}
