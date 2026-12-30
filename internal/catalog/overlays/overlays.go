// Package overlays embeds craft-provided extensions and stage descriptions that
// augment upstream early-access CodeCrafters challenges.
package overlays

import (
	"embed"
	"fmt"
	"io/fs"
	"path"
	"strings"

	"gopkg.in/yaml.v3"
)

//go:embed tokenizer/* tokenizer/stage_descriptions/* inference-engine/* inference-engine/stage_descriptions/*
var files embed.FS

// Extension mirrors an upstream course-definition.yml extension entry.
type Extension struct {
	Slug        string `yaml:"slug"`
	Name        string `yaml:"name"`
	Description string `yaml:"description_markdown"`
}

// Stage mirrors an upstream course-definition.yml stage entry.
type Stage struct {
	Slug       string `yaml:"slug"`
	Name       string `yaml:"name"`
	Difficulty string `yaml:"difficulty"`
	Extension  string `yaml:"primary_extension_slug"`
	Marketing  string `yaml:"marketing_md"`
}

// Overlay holds extra extensions and stages layered onto an upstream challenge.
type Overlay struct {
	Extensions []Extension `yaml:"extensions"`
	Stages     []Stage     `yaml:"stages"`
}

// ForChallenge returns the embedded overlay for slug, if craft defines one.
func ForChallenge(slug string) (Overlay, bool, error) {
	data, err := files.ReadFile(path.Join(slug, "overlay.yml"))
	if err != nil {
		if err == fs.ErrNotExist || strings.Contains(err.Error(), "file does not exist") {
			return Overlay{}, false, nil
		}
		return Overlay{}, false, fmt.Errorf("read overlay for %s: %w", slug, err)
	}
	var ov Overlay
	if err := yaml.Unmarshal(data, &ov); err != nil {
		return Overlay{}, false, fmt.Errorf("parse overlay for %s: %w", slug, err)
	}
	return ov, true, nil
}

// StageDescription returns the Markdown source for an overlay stage, if present.
func StageDescription(challengeSlug, stageSlug string) (string, bool, error) {
	dir := path.Join(challengeSlug, "stage_descriptions")
	entries, err := files.ReadDir(dir)
	if err != nil {
		if err == fs.ErrNotExist || strings.Contains(err.Error(), "file does not exist") {
			return "", false, nil
		}
		return "", false, err
	}
	for _, e := range entries {
		prefix, ok := strings.CutSuffix(e.Name(), "-"+stageSlug+".md")
		if !ok || prefix == "" || e.IsDir() {
			continue
		}
		if last := prefix[len(prefix)-1]; last < '0' || last > '9' {
			continue
		}
		data, err := files.ReadFile(path.Join(dir, e.Name()))
		if err != nil {
			return "", false, err
		}
		return string(data), true, nil
	}
	return "", false, nil
}
