// Command craft runs CodeCrafters-style challenges locally.
package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"strings"
	"syscall"
	"text/tabwriter"

	"github.com/charmbracelet/glamour"
	"github.com/spf13/cobra"
	"golang.org/x/term"

	"craft/internal/app"
	"craft/internal/store"
)

// errNotPassed sets the exit code when the explanation has already been printed.
var errNotPassed = errors.New("tests did not pass")

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if err := root().ExecuteContext(ctx); err != nil {
		if !errors.Is(err, errNotPassed) {
			fmt.Fprintln(os.Stderr, "craft:", err)
		}
		os.Exit(1)
	}
}

type action func(cmd *cobra.Command, a *app.App, args []string) error

func with(f action) func(*cobra.Command, []string) error {
	return func(cmd *cobra.Command, args []string) error {
		home, err := app.DefaultHome()
		if err != nil {
			return err
		}
		a, err := app.Open(home, os.Stdout)
		if err != nil {
			return err
		}
		defer a.Close()
		return f(cmd, a, args)
	}
}

func inChallenge(f func(cmd *cobra.Command, a *app.App, s app.Session, args []string) error) func(*cobra.Command, []string) error {
	return with(func(cmd *cobra.Command, a *app.App, args []string) error {
		s, err := a.SessionAt(cmd.Context(), ".")
		if err != nil {
			return err
		}
		return f(cmd, a, s, args)
	})
}

func result(st store.Status, err error) error {
	if err == nil && st != store.Passed {
		return errNotPassed
	}
	return err
}

func root() *cobra.Command {
	r := &cobra.Command{Use: "craft", Short: "Build your own Redis, Git, shell and more, tested locally", SilenceUsage: true, SilenceErrors: true}

	var lang, dir string
	start := &cobra.Command{Use: "start <challenge>", Short: "Start a challenge", Args: cobra.ExactArgs(1),
		Example: "  craft start redis --lang go",
		RunE: with(func(cmd *cobra.Command, a *app.App, args []string) error {
			s, err := a.Start(cmd.Context(), args[0], lang, dir)
			if err != nil {
				return err
			}
			fmt.Printf("\n%s is ready in %s\n\n  cd \"%s\"\n  craft stage     read the first stage\n  craft test      try your code\n  git push        submit it (after git commit)\n", s.Challenge.Name, s.RepoPath, s.RepoPath)
			return nil
		})}
	start.Flags().StringVarP(&lang, "lang", "l", "", "programming language, e.g. go or python")
	start.Flags().StringVar(&dir, "dir", "", "folder to create (default ~/craft/<challenge>-<language>)")

	r.AddCommand(start,
		&cobra.Command{Use: "stage [slug]", Short: "Read a stage's instructions (default: the current one)", Args: cobra.MaximumNArgs(1), RunE: inChallenge(showStage)},
		&cobra.Command{Use: "test", Short: "Test your code without submitting it", Args: cobra.NoArgs,
			RunE: inChallenge(func(cmd *cobra.Command, a *app.App, s app.Session, _ []string) error {
				return result(a.Test(cmd.Context(), s))
			})},
		&cobra.Command{Use: "submit", Short: "Commit all changes, push them and advance if the tests pass", Args: cobra.NoArgs,
			RunE: inChallenge(func(cmd *cobra.Command, a *app.App, s app.Session, _ []string) error {
				return result(a.Submit(cmd.Context(), s))
			})},
		&cobra.Command{Use: "status", Short: "Show your progress", Args: cobra.NoArgs, RunE: with(status)},
		&cobra.Command{Use: "doctor", Short: "Check that everything craft needs works, and repair git hooks", Args: cobra.NoArgs, RunE: with(doctor)},
		extensionCmd(), catalogCmd(),
		&cobra.Command{Use: "hook post-receive", Hidden: true, Args: cobra.ExactArgs(1),
			RunE: with(func(cmd *cobra.Command, a *app.App, _ []string) error {
				wd, err := os.Getwd()
				if err != nil {
					return err
				}
				return a.PostReceive(cmd.Context(), wd, os.Stdin)
			})},
	)
	return r
}

func showStage(_ *cobra.Command, _ *app.App, s app.Session, args []string) error {
	st := s.Current()
	if len(args) == 1 {
		if st = s.Challenge.Stage(strings.ToLower(args[0])); st == nil {
			return fmt.Errorf("%s has no stage %q", s.Challenge.Name, args[0])
		}
	}
	if st == nil {
		fmt.Println("You have finished every stage on your path. See `craft extension list` for more.")
		return nil
	}
	md, err := s.Challenge.Instructions(st.Slug, s.Language)
	if err != nil {
		return err
	}
	md = fmt.Sprintf("# %s\n\n%s · %s · `%s`\n\n%s\n", st.Name, s.Challenge.Name, strings.ReplaceAll(st.Difficulty, "_", " "), st.Slug, md)
	fd := int(os.Stdout.Fd())
	if term.IsTerminal(fd) {
		width := 100
		if w, _, err := term.GetSize(fd); err == nil && w < width {
			width = w
		}
		if g, err := glamour.NewTermRenderer(glamour.WithAutoStyle(), glamour.WithWordWrap(width)); err == nil {
			if out, err := g.Render(md); err == nil {
				md = out
			}
		}
	}
	fmt.Print(md)
	return nil
}

func status(cmd *cobra.Command, a *app.App, _ []string) error {
	ctx := cmd.Context()
	if s, err := a.SessionAt(ctx, "."); err == nil {
		return challengeStatus(ctx, a, s)
	}
	list, err := a.Store.Enrollments(ctx)
	if err != nil {
		return err
	}
	if len(list) == 0 {
		fmt.Println("No challenges yet. Try: craft start redis --lang go")
		return nil
	}
	w := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
	fmt.Fprintln(w, "CHALLENGE\tLANGUAGE\tDONE\tFOLDER")
	for _, e := range list {
		s, err := a.Session(ctx, e)
		if err != nil {
			fmt.Fprintf(w, "%s\t%s\t?\t%s (%v)\n", e.ChallengeSlug, e.Language, e.RepoPath, err)
			continue
		}
		done, total := count(s)
		fmt.Fprintf(w, "%s\t%s\t%d/%d\t%s\n", s.Challenge.Name, e.Language, done, total, e.RepoPath)
	}
	return w.Flush()
}

func count(s app.Session) (done, total int) {
	for _, st := range s.Path() {
		total++
		if s.Done[st.Slug] {
			done++
		}
	}
	return
}

func challengeStatus(ctx context.Context, a *app.App, s app.Session) error {
	done, total := count(s)
	fmt.Printf("%s in %s: %d of %d stages done\n", s.Challenge.Name, s.Language, done, total)
	cur, group := s.Current(), "-"
	for _, st := range s.Path() {
		if st.ExtensionSlug != group {
			if group = st.ExtensionSlug; group == "" {
				fmt.Println("\nBase stages")
			} else {
				fmt.Printf("\nExtension: %s\n", group)
			}
		}
		mark := "[ ]"
		if s.Done[st.Slug] {
			mark = "[x]"
		} else if cur != nil && cur.Slug == st.Slug {
			mark = "[>]"
		}
		fmt.Printf("  %s %s  %s\n", mark, st.Slug, st.Name)
	}
	runs, err := a.Store.RecentRuns(ctx, s.ID, 5)
	if err != nil || len(runs) == 0 {
		return err
	}
	fmt.Println("\nRecent runs")
	w := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
	for _, r := range runs {
		fmt.Fprintf(w, "  %s\t%s\t%s\t%s\t%s\n", r.StartedAt.Local().Format("2 Jan 15:04"), r.Kind, r.StageSlug, strings.ReplaceAll(string(r.Status), "_", " "), r.LogPath)
	}
	return w.Flush()
}

func extensionCmd() *cobra.Command {
	c := &cobra.Command{Use: "extension", Aliases: []string{"ext"}, Short: "Choose what comes after the base stages"}
	c.AddCommand(
		&cobra.Command{Use: "list", Short: "List this challenge's extensions", Args: cobra.NoArgs,
			RunE: inChallenge(func(_ *cobra.Command, _ *app.App, s app.Session, _ []string) error {
				on := map[string]bool{}
				for _, e := range s.Extensions {
					on[e] = true
				}
				n := map[string]int{}
				for _, st := range s.Challenge.Stages {
					n[st.ExtensionSlug]++
				}
				w := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
				for _, e := range s.Challenge.Extensions {
					mark := "[ ]"
					if on[e.Slug] {
						mark = "[x]"
					}
					fmt.Fprintf(w, "%s %s\t%s\t%d stages\n", mark, e.Slug, e.Name, n[e.Slug])
				}
				return w.Flush()
			})},
		&cobra.Command{Use: "add <slug>", Short: "Add an extension to the end of your path", Args: cobra.ExactArgs(1),
			RunE: inChallenge(func(cmd *cobra.Command, a *app.App, s app.Session, args []string) error {
				if err := a.AddExtension(cmd.Context(), s, args[0]); err != nil {
					return err
				}
				fmt.Printf("Added %s to your path.\n", args[0])
				return nil
			})},
		&cobra.Command{Use: "remove <slug>", Short: "Remove an extension from your path (completed stages are kept)", Args: cobra.ExactArgs(1),
			RunE: inChallenge(func(cmd *cobra.Command, a *app.App, s app.Session, args []string) error {
				return a.Store.RemoveExtension(cmd.Context(), s.ID, args[0])
			})})
	return c
}

func catalogCmd() *cobra.Command {
	c := &cobra.Command{Use: "catalog", Short: "Manage downloaded challenges"}
	var all bool
	add := &cobra.Command{Use: "add [challenge...]", Short: "Download or update challenges (ones in progress keep their version)",
		Args: func(_ *cobra.Command, args []string) error {
			if all == (len(args) > 0) {
				return errors.New("name at least one challenge, or use --all")
			}
			return nil
		},
		RunE: with(func(cmd *cobra.Command, a *app.App, args []string) error {
			if all {
				args = app.Challenges
			}
			var failed []string
			for _, slug := range args {
				if _, err := a.Catalog.Add(cmd.Context(), slug, os.Stdout); err != nil {
					if cmd.Context().Err() != nil {
						return errors.New("cancelled")
					}
					fmt.Fprintf(os.Stderr, "craft: %v\n", err)
					failed = append(failed, slug)
				}
			}
			if len(failed) > 0 {
				return fmt.Errorf("could not download: %s. Run the command again to retry", strings.Join(failed, ", "))
			}
			return nil
		})}
	add.Flags().BoolVar(&all, "all", false, "download every challenge")
	c.AddCommand(
		add,
		&cobra.Command{Use: "list", Short: "List every challenge and whether it is downloaded", Args: cobra.NoArgs,
			RunE: with(func(_ *cobra.Command, a *app.App, _ []string) error {
				pins, err := a.Catalog.List()
				if err != nil {
					return err
				}
				w := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
				have := map[string]bool{}
				for _, p := range pins {
					have[p.Slug] = true
					ch, err := a.Catalog.Open(p)
					if err != nil {
						fmt.Fprintf(w, "[!] %s\t%v\n", p.Slug, err)
						continue
					}
					fmt.Fprintf(w, "[x] %s\t%s\t%d stages\t%s\n", p.Slug, ch.Name, len(ch.Stages), strings.ReplaceAll(ch.Status, "_", " "))
				}
				for _, slug := range app.Challenges {
					if !have[slug] {
						fmt.Fprintf(w, "[ ] %s\tnot downloaded\n", slug)
					}
				}
				return w.Flush()
			})})
	return c
}

func doctor(cmd *cobra.Command, a *app.App, _ []string) error {
	ctx, bad := cmd.Context(), false
	report := func(name string, err error) {
		if err != nil {
			bad = true
			fmt.Printf("[!!] %s: %v\n", name, err)
			return
		}
		fmt.Printf("[ok] %s\n", name)
	}
	_, err := exec.LookPath("git")
	report("git", err)
	report("docker", a.Runner.Check(ctx))
	list, err := a.Store.Enrollments(ctx)
	report("data in "+a.Home, err)
	for _, e := range list {
		err := a.InstallHook(e.BarePath)
		if err == nil {
			_, err = os.Stat(e.RepoPath)
		}
		report(e.ChallengeSlug+" in "+e.Language, err)
	}
	if bad {
		return errors.New("some checks failed")
	}
	return nil
}
