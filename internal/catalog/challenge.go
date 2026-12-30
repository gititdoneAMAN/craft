// Package catalog downloads, pins and reads CodeCrafters challenges.
package catalog

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/cbroglie/mustache"
	"gopkg.in/yaml.v3"

	"craft/internal/catalog/overlays"
)

const definitionFile = "course-definition.yml"

var (
	slugPattern      = regexp.MustCompile(`^[a-z0-9-]+$`)
	buildpackPattern = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._+-]*$`)
)

// Stage is one step of a challenge.
type Stage struct {
	Slug, Name, Difficulty string
	ExtensionSlug          string // empty for base stages
	Number                 int    // 1-based within its group (base or its extension)
	Local                  bool   // true for craft-provided overlay stages
}

// Extension is an optional group of stages.
type Extension struct{ Slug, Name, Description string }

// Challenge is a course read from a local directory.
type Challenge struct {
	Slug, Name, Description string
	Status                  string      // upstream release_status
	Stages                  []Stage     // base stages first, then grouped by extension in Extensions order
	Extensions              []Extension // in upstream order
	Languages               []string    // languages with a compiled_starters/<lang> directory, sorted
	Dir                     string      // absolute path
}

type definition struct {
	Slug        string `yaml:"slug"`
	Name        string `yaml:"name"`
	Status      string `yaml:"release_status"`
	Description string `yaml:"description_md"`
	Languages   []struct {
		Slug string `yaml:"slug"`
	} `yaml:"languages"`
	Extensions []struct {
		Slug        string `yaml:"slug"`
		Name        string `yaml:"name"`
		Description string `yaml:"description_markdown"`
	} `yaml:"extensions"`
	Stages []struct {
		Slug       string `yaml:"slug"`
		Name       string `yaml:"name"`
		Difficulty string `yaml:"difficulty"`
		Extension  string `yaml:"primary_extension_slug"`
		Marketing  string `yaml:"marketing_md"`
	} `yaml:"stages"`
}

func readDefinition(dir string) (definition, error) {
	var def definition
	path := filepath.Join(dir, definitionFile)
	data, err := os.ReadFile(path)
	if err != nil {
		return def, fmt.Errorf("read course definition: %w", err)
	}
	if err := yaml.Unmarshal(data, &def); err != nil {
		return def, fmt.Errorf("parse %s: %w", path, err)
	}
	return def, nil
}

// Load reads the course stored in dir.
func Load(dir string) (Challenge, error) {
	dir, err := filepath.Abs(dir)
	if err != nil {
		return Challenge{}, err
	}
	def, err := readDefinition(dir)
	if err != nil {
		return Challenge{}, err
	}
	invalid := func(format string, args ...any) (Challenge, error) {
		return Challenge{}, fmt.Errorf("invalid course in %s: %s", dir, fmt.Sprintf(format, args...))
	}
	if !slugPattern.MatchString(def.Slug) {
		return invalid("bad challenge slug %q", def.Slug)
	}
	if len(def.Stages) == 0 {
		return invalid("it has no stages")
	}

	c := Challenge{
		Slug: def.Slug, Name: def.Name, Description: def.Description, Status: def.Status, Dir: dir,
	}
	groups := []string{""}
	for _, e := range def.Extensions {
		if !slugPattern.MatchString(e.Slug) || slices.Contains(groups, e.Slug) {
			return invalid("bad or duplicate extension slug %q", e.Slug)
		}
		groups = append(groups, e.Slug)
		c.Extensions = append(c.Extensions, Extension{Slug: e.Slug, Name: e.Name, Description: e.Description})
	}

	byGroup := map[string][]Stage{}
	seen := map[string]bool{}
	for _, s := range def.Stages {
		if !slugPattern.MatchString(s.Slug) || seen[s.Slug] {
			return invalid("bad or duplicate stage slug %q", s.Slug)
		}
		seen[s.Slug] = true
		if !slices.Contains(groups, s.Extension) {
			return invalid("stage %q belongs to unknown extension %q", s.Slug, s.Extension)
		}
		byGroup[s.Extension] = append(byGroup[s.Extension], Stage{
			Slug: s.Slug, Name: s.Name, Difficulty: s.Difficulty,
			ExtensionSlug: s.Extension, Number: len(byGroup[s.Extension]) + 1,
		})
	}
	ov, hasOverlay, err := overlays.ForChallenge(def.Slug)
	if err != nil {
		return invalid("%v", err)
	}
	if hasOverlay {
		for _, e := range ov.Extensions {
			if !slugPattern.MatchString(e.Slug) {
				return invalid("bad overlay extension slug %q", e.Slug)
			}
			if slices.Contains(groups, e.Slug) {
				continue
			}
			groups = append(groups, e.Slug)
			c.Extensions = append(c.Extensions, Extension{Slug: e.Slug, Name: e.Name, Description: e.Description})
		}
		for _, s := range ov.Stages {
			if !slugPattern.MatchString(s.Slug) {
				return invalid("bad overlay stage slug %q", s.Slug)
			}
			if seen[s.Slug] {
				continue
			}
			seen[s.Slug] = true
			if !slices.Contains(groups, s.Extension) {
				return invalid("overlay stage %q belongs to unknown extension %q", s.Slug, s.Extension)
			}
			byGroup[s.Extension] = append(byGroup[s.Extension], Stage{
				Slug: s.Slug, Name: s.Name, Difficulty: s.Difficulty,
				ExtensionSlug: s.Extension, Number: len(byGroup[s.Extension]) + 1,
				Local: true,
			})
		}
	}
	for _, g := range groups {
		c.Stages = append(c.Stages, byGroup[g]...)
	}

	for _, l := range def.Languages {
		if !slugPattern.MatchString(l.Slug) {
			return invalid("bad language slug %q", l.Slug)
		}
		if info, err := os.Stat(c.StarterDir(l.Slug)); err == nil && info.IsDir() {
			c.Languages = append(c.Languages, l.Slug)
		}
	}
	slices.Sort(c.Languages)
	c.Languages = slices.Compact(c.Languages)
	return c, nil
}

// Stage returns the stage with the given slug, or nil when there is none.
func (c Challenge) Stage(slug string) *Stage {
	for i := range c.Stages {
		if c.Stages[i].Slug == slug {
			return &c.Stages[i]
		}
	}
	return nil
}

// StarterDir returns the starter code directory for lang. The caller should
// take lang from Languages: it is not validated here.
func (c Challenge) StarterDir(lang string) string {
	return filepath.Join(c.Dir, "compiled_starters", lang)
}

// Dockerfile returns the path of the Dockerfile for a buildpack such as "go-1.27".
func (c Challenge) Dockerfile(buildpack string) (string, error) {
	if !buildpackPattern.MatchString(buildpack) {
		return "", fmt.Errorf("invalid buildpack name %q", buildpack)
	}
	path := filepath.Join(c.Dir, "dockerfiles", buildpack+".Dockerfile")
	info, err := os.Lstat(path)
	if errors.Is(err, fs.ErrNotExist) {
		return "", fmt.Errorf("challenge %s has no buildpack %q", c.Slug, buildpack)
	}
	if err != nil {
		return "", err
	}
	if !info.Mode().IsRegular() {
		return "", fmt.Errorf("%s is not a regular file", path)
	}
	return path, nil
}

// Instructions returns the stage's instructions as Markdown for lang.
func (c Challenge) Instructions(stageSlug, lang string) (string, error) {
	if c.Stage(stageSlug) == nil {
		return "", fmt.Errorf("challenge %s has no stage %q", c.Slug, stageSlug)
	}
	source, err := c.instructionsSource(stageSlug)
	if err != nil {
		return "", fmt.Errorf("instructions for stage %s: %w", stageSlug, err)
	}
	vars := map[string]bool{"reader_is_bot": false}
	if lang != "" {
		vars["lang_is_"+strings.ReplaceAll(lang, "-", "_")] = true
	}
	// The empty provider stops a {{> partial}} from reading files off the disk.
	text, err := mustache.RenderPartialsRaw(source, &mustache.StaticProvider{}, true, vars)
	if err != nil {
		return "", fmt.Errorf("render instructions for stage %s: %w", stageSlug, err)
	}
	return text, nil
}

func (c Challenge) instructionsSource(stageSlug string) (string, error) {
	dir := filepath.Join(c.Dir, "stage_descriptions")
	entries, err := os.ReadDir(dir)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return "", err
	}
	for _, e := range entries {
		// What precedes the slug must end in the stage number, so that slug "b"
		// does not match the file of a stage called "a-b".
		prefix, ok := strings.CutSuffix(e.Name(), "-"+stageSlug+".md")
		if !ok || prefix == "" || !e.Type().IsRegular() {
			continue
		}
		if last := prefix[len(prefix)-1]; last < '0' || last > '9' {
			continue
		}
		data, err := os.ReadFile(filepath.Join(dir, e.Name()))
		return string(data), err
	}

	if text, ok, err := overlays.StageDescription(c.Slug, stageSlug); err != nil {
		return "", err
	} else if ok {
		return text, nil
	}

	def, err := readDefinition(c.Dir)
	if err != nil {
		return "", err
	}
	for _, s := range def.Stages {
		if s.Slug == stageSlug && s.Marketing != "" {
			return s.Marketing, nil
		}
	}
	if ov, ok, err := overlays.ForChallenge(c.Slug); err == nil && ok {
		for _, s := range ov.Stages {
			if s.Slug == stageSlug && s.Marketing != "" {
				return s.Marketing, nil
			}
		}
	}
	return "", errors.New("no description file and no marketing text")
}
