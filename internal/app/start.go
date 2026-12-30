package app

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"craft/internal/gitx"
	"craft/internal/store"
)

// Start creates a working copy with starter code, plus a local remote that tests every push.
func (a *App) Start(ctx context.Context, slug, lang, dir string) (_ Session, err error) {
	p, err := a.Catalog.Latest(slug)
	if errors.Is(err, fs.ErrNotExist) {
		p, err = a.Catalog.Add(ctx, slug, a.Out)
	}
	if err != nil {
		return Session{}, err
	}
	ch, err := a.Catalog.Open(p)
	if err != nil {
		return Session{}, err
	}
	if !slices.Contains(ch.Languages, lang) {
		return Session{}, fmt.Errorf("%s is not available in %q. Choose one with --lang: %s", ch.Name, lang, strings.Join(ch.Languages, ", "))
	}
	if dir == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return Session{}, err
		}
		dir = filepath.Join(home, "craft", slug+"-"+lang)
	}
	if dir, err = filepath.Abs(dir); err != nil {
		return Session{}, err
	}

	// Mkdir fails when the folder exists, so an existing project is never overwritten.
	if err := os.MkdirAll(filepath.Dir(dir), 0o755); err != nil {
		return Session{}, err
	}
	if err := os.Mkdir(dir, 0o755); errors.Is(err, fs.ErrExist) {
		return Session{}, fmt.Errorf("%s already exists. Choose another folder with --dir", dir)
	} else if err != nil {
		return Session{}, err
	}
	created := []string{dir}
	defer func() {
		if err != nil {
			for _, d := range created {
				os.RemoveAll(d)
			}
		}
	}()

	bare, err := a.newBareDir(slug + "-" + lang)
	if err != nil {
		return Session{}, err
	}
	created = append(created, bare)

	if err := os.CopyFS(dir, os.DirFS(ch.StarterDir(lang))); err != nil {
		return Session{}, fmt.Errorf("copying the starter code: %w", err)
	}
	git := func(in string, args ...string) error {
		if err != nil {
			return err
		}
		_, err = gitx.Run(ctx, in, args...)
		return err
	}
	git(bare, "init", "-q", "--bare", "-b", Branch)
	// A global core.hooksPath would otherwise silently disable the test hook.
	git(bare, "config", "core.hooksPath", filepath.ToSlash(filepath.Join(bare, "hooks")))
	git(dir, "init", "-q", "-b", Branch)
	git(dir, "config", "core.autocrlf", "input") // keep scripts in LF so they run in Linux
	// Git for Windows garbles colour codes from remotes when they span packets. This remote is
	// local and prints the learner's own output, so let them through for this repository only.
	git(dir, "config", "sideband.allowControlCharacters", "true")
	git(dir, "remote", "add", "origin", filepath.ToSlash(bare))
	git(dir, "add", "-A")
	if err != nil {
		return Session{}, err
	}
	if err = markExecutable(ctx, dir); err != nil {
		return Session{}, err
	}
	git(dir, "-c", "user.name=craft", "-c", "user.email=craft@localhost", "-c", "commit.gpgsign=false",
		"-c", "core.hooksPath=/dev/null", "commit", "-q", "-m", "Starter code")
	git(dir, "-c", "core.hooksPath=/dev/null", "push", "-q", "-u", "origin", Branch)
	if err != nil {
		return Session{}, err
	}
	// Installed after the first push, so the untouched starter is not tested.
	if err = a.InstallHook(bare); err != nil {
		return Session{}, err
	}
	// Git's own spelling of the path is what later lookups will use.
	root, err := gitx.Root(ctx, dir)
	if err != nil {
		return Session{}, err
	}
	e, err := a.Store.CreateEnrollment(ctx, store.Enrollment{ChallengeSlug: slug, Language: lang,
		CatalogSHA: p.SHA, TesterVersion: p.TesterVersion, RepoPath: root, BarePath: bare})
	if err != nil {
		return Session{}, err
	}
	return a.Session(ctx, e)
}

func (a *App) newBareDir(name string) (string, error) {
	repos := filepath.Join(a.Home, "repos")
	if err := os.MkdirAll(repos, 0o755); err != nil {
		return "", err
	}
	for i := 1; ; i++ {
		d := filepath.Join(repos, name+".git")
		if i > 1 {
			d = filepath.Join(repos, fmt.Sprintf("%s-%d.git", name, i))
		}
		if err := os.Mkdir(d, 0o755); !errors.Is(err, fs.ErrExist) {
			return d, err
		}
	}
}

// markExecutable records the executable bit in git, which Windows file systems do not have.
func markExecutable(ctx context.Context, dir string) error {
	out, err := gitx.Run(ctx, dir, "ls-files", "-z", "--", "*.sh")
	if err != nil {
		return err
	}
	files := strings.FieldsFunc(out, func(r rune) bool { return r == 0 })
	if len(files) == 0 {
		return nil
	}
	_, err = gitx.Run(ctx, dir, append([]string{"update-index", "--chmod=+x", "--"}, files...)...)
	return err
}

// InstallHook makes pushes to the bare repository run this copy of craft.
func (a *App) InstallHook(bare string) error {
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	script := fmt.Sprintf("#!/bin/sh\n# Written by craft. `craft doctor` repairs it if craft moves.\nCRAFT_HOME=%s\nexport CRAFT_HOME\nexec %s hook post-receive\n",
		shellQuote(filepath.ToSlash(a.Home)), shellQuote(filepath.ToSlash(exe)))
	hooks := filepath.Join(bare, "hooks")
	if err := os.MkdirAll(hooks, 0o755); err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(hooks, "post-receive"), []byte(script), 0o755)
}

func shellQuote(s string) string { return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'" }
