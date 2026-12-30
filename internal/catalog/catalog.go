package catalog

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"time"
)

var (
	shaPattern     = regexp.MustCompile(`^[0-9a-f]{40}$`)
	versionPattern = regexp.MustCompile(`^[A-Za-z0-9]+([._-][A-Za-z0-9]+)*$`)
)

// Pin fixes the exact course commit and tester release used for a challenge.
type Pin struct {
	Slug, SHA     string
	TesterVersion string // release tag, e.g. "v213"
}

func (p Pin) validate() error {
	if !slugPattern.MatchString(p.Slug) {
		return fmt.Errorf("invalid challenge slug %q: use lowercase letters, digits and dashes", p.Slug)
	}
	if !shaPattern.MatchString(p.SHA) {
		return fmt.Errorf("invalid commit %q for challenge %s", p.SHA, p.Slug)
	}
	if !versionPattern.MatchString(p.TesterVersion) {
		return fmt.Errorf("invalid tester version %q for challenge %s", p.TesterVersion, p.Slug)
	}
	return nil
}

func (c *Catalog) courseDir(p Pin) string {
	return filepath.Join(c.Root, "catalog", p.Slug, p.SHA)
}

func (c *Catalog) currentFile(slug string) string {
	return filepath.Join(c.Root, "catalog", slug, "current.json")
}

// TesterDir returns the directory holding the pinned tester and its test.sh.
func (c *Catalog) TesterDir(p Pin) string {
	return filepath.Join(c.Root, "testers", p.Slug, p.TesterVersion)
}

// Add downloads the newest version of a challenge and its tester, and makes it
// the current pin. Versions already on disk are reused. Progress goes to out,
// which may be nil.
func (c *Catalog) Add(ctx context.Context, slug string, out io.Writer) (Pin, error) {
	if out == nil {
		out = io.Discard
	}
	if !slugPattern.MatchString(slug) {
		return Pin{}, fmt.Errorf("invalid challenge slug %q: use lowercase letters, digits and dashes", slug)
	}
	fmt.Fprintf(out, "Looking up the latest version of %s...\n", slug)
	sha, err := c.latestCommit(ctx, slug)
	if err != nil {
		return Pin{}, err
	}
	rel, err := c.latestRelease(ctx, slug)
	if err != nil {
		return Pin{}, err
	}
	pin := Pin{Slug: slug, SHA: sha, TesterVersion: rel.Tag}
	if err := pin.validate(); err != nil {
		return Pin{}, fmt.Errorf("unexpected answer from GitHub: %w", err)
	}

	reused, err := install(c.courseDir(pin), checkCourse, func(tmp string) error {
		fmt.Fprintf(out, "Downloading course %s at %s...\n", slug, sha[:12])
		return c.fetchCourse(ctx, pin, tmp, out)
	})
	if err != nil {
		return Pin{}, fmt.Errorf("add course %s: %w", slug, err)
	}
	if reused {
		fmt.Fprintf(out, "Course %s at %s is already downloaded.\n", slug, sha[:12])
	}

	reused, err = install(c.TesterDir(pin), checkTester, func(tmp string) error {
		return c.fetchTester(ctx, slug, rel, tmp, out)
	})
	if err != nil {
		return Pin{}, fmt.Errorf("add tester %s for %s: %w", rel.Tag, slug, err)
	}
	if reused {
		fmt.Fprintf(out, "Tester %s is already downloaded.\n", rel.Tag)
	}

	if err := c.setCurrent(pin); err != nil {
		return Pin{}, fmt.Errorf("record current version of %s: %w", slug, err)
	}
	fmt.Fprintf(out, "Added %s (course %s, tester %s).\n", slug, sha[:12], rel.Tag)
	return pin, nil
}

func checkCourse(dir string) error {
	_, err := Load(dir)
	return err
}

func checkTester(dir string) error {
	for _, name := range []string{"tester", "test.sh"} {
		info, err := os.Lstat(filepath.Join(dir, name))
		if err != nil {
			return fmt.Errorf("incomplete tester: %w", err)
		}
		if !info.Mode().IsRegular() || info.Size() == 0 {
			return fmt.Errorf("incomplete tester: %s is empty or not a regular file", name)
		}
	}
	return nil
}

// install fills a temporary sibling of final and renames it into place, so
// final either does not exist or is complete. It reports whether a valid final
// was already there.
func install(final string, check, fill func(dir string) error) (reused bool, err error) {
	if check(final) == nil {
		return true, nil
	}
	parent := filepath.Dir(final)
	if err := os.MkdirAll(parent, 0o755); err != nil {
		return false, err
	}
	tmp, err := os.MkdirTemp(parent, ".tmp-*")
	if err != nil {
		return false, err
	}
	defer os.RemoveAll(tmp)
	if err := fill(tmp); err != nil {
		return false, err
	}
	if err := check(tmp); err != nil {
		return false, err
	}
	if check(final) == nil { // another process finished first
		return true, nil
	}
	if err := os.RemoveAll(final); err != nil { // damaged copy
		return false, err
	}
	if err := rename(tmp, final); err != nil {
		if check(final) == nil {
			return true, nil
		}
		return false, err
	}
	return false, nil
}

// rename retries for a moment: on Windows a virus scanner or indexer that has a
// new file open makes a rename fail.
func rename(from, to string) error {
	var err error
	for delay := 20 * time.Millisecond; delay < 2*time.Second; delay *= 2 {
		if err = os.Rename(from, to); err == nil {
			return nil
		}
		time.Sleep(delay)
	}
	return err
}

func (c *Catalog) setCurrent(p Pin) error {
	data, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return err
	}
	path := c.currentFile(p.Slug)
	tmp, err := os.CreateTemp(filepath.Dir(path), ".tmp-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	_, err = tmp.Write(append(data, '\n'))
	if err := errors.Join(err, tmp.Close()); err != nil {
		return err
	}
	return rename(tmp.Name(), path)
}

// Latest returns the most recently added pin of a challenge.
func (c *Catalog) Latest(slug string) (Pin, error) {
	if !slugPattern.MatchString(slug) {
		return Pin{}, fmt.Errorf("invalid challenge slug %q: use lowercase letters, digits and dashes", slug)
	}
	path := c.currentFile(slug)
	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return Pin{}, fmt.Errorf("challenge %q is not downloaded: run `craft catalog add %s`: %w", slug, slug, err)
	}
	if err != nil {
		return Pin{}, err
	}
	var p Pin
	err = json.Unmarshal(data, &p)
	if err == nil {
		err = p.validate()
	}
	if err == nil && p.Slug != slug {
		err = fmt.Errorf("it is for challenge %q", p.Slug)
	}
	if err != nil {
		return Pin{}, fmt.Errorf("damaged %s (run `craft catalog add %s` to repair it): %w", path, slug, err)
	}
	return p, nil
}

// Open loads the pinned course, which need not be the current one.
func (c *Catalog) Open(p Pin) (Challenge, error) {
	if err := p.validate(); err != nil {
		return Challenge{}, err
	}
	ch, err := Load(c.courseDir(p))
	if errors.Is(err, fs.ErrNotExist) {
		return Challenge{}, fmt.Errorf("course %s at %s is not downloaded: run `craft catalog add %s`: %w", p.Slug, p.SHA[:12], p.Slug, err)
	}
	return ch, err
}

// List returns the current pin of every downloaded challenge, sorted by slug.
func (c *Catalog) List() ([]Pin, error) {
	entries, err := os.ReadDir(filepath.Join(c.Root, "catalog"))
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var pins []Pin
	for _, e := range entries {
		if !e.IsDir() || !slugPattern.MatchString(e.Name()) {
			continue
		}
		p, err := c.Latest(e.Name())
		if errors.Is(err, fs.ErrNotExist) {
			continue // its first download did not finish
		}
		if err != nil {
			return nil, err
		}
		pins = append(pins, p)
	}
	return pins, nil
}
