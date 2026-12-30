package catalog

import (
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

const testDefinition = `
slug: "toy"
name: "Build your own Toy"
release_status: "beta"
description_md: "A toy."
languages:
  - slug: "python"
  - slug: "go"
  - slug: "no-starter"
extensions:
  - {slug: "zeta", name: "Zeta", description_markdown: "Z."}
  - {slug: "alpha", name: "Alpha", description_markdown: "A."}
stages:
  - {slug: "aa1", name: "First", difficulty: very_easy, marketing_md: "m1"}
  - {slug: "xx1", name: "Alpha one", difficulty: hard, primary_extension_slug: "alpha", marketing_md: "alpha <fallback>"}
  - {slug: "zz1", name: "Zeta one", difficulty: easy, primary_extension_slug: "zeta"}
  - {slug: "bb2", name: "Second", difficulty: medium}
  - {slug: "zz2", name: "Zeta two", difficulty: easy, primary_extension_slug: "zeta"}
`

// toyFiles is a small hand-written course.
func toyFiles() map[string]string {
	return map[string]string{
		"course-definition.yml":               testDefinition,
		"compiled_starters/go/main.go":        "package main\n",
		"compiled_starters/python/main.py":    "pass\n",
		"compiled_starters/unlisted/main.x":   "x\n",
		"dockerfiles/go-1.27.Dockerfile":      "FROM scratch\n",
		"stage_descriptions/base-01-aa1.md":   "a < b && \"c\" {{missing}}|{{{missing}}}\n{{#lang_is_go}}\nGO\n{{/lang_is_go}}\n{{^lang_is_go}}\nNOT GO\n{{/lang_is_go}}\n{{#lang_is_c_sharp}}\nSHARP\n{{/lang_is_c_sharp}}\n{{#reader_is_bot}}\nBOT\n{{/reader_is_bot}}\n{{> ../course-definition.yml}}\n",
		"stage_descriptions/base-02-bb2.md":   "second\n",
		"stage_descriptions/base-03-x-aa1.md": "wrong file\n",
	}
}

func writeCourse(t *testing.T, files map[string]string) string {
	t.Helper()
	dir := t.TempDir()
	for name, text := range files {
		path := filepath.Join(dir, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

func loadToy(t *testing.T) Challenge {
	t.Helper()
	c, err := Load(writeCourse(t, toyFiles()))
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func TestLoad(t *testing.T) {
	c := loadToy(t)
	if c.Slug != "toy" || c.Name != "Build your own Toy" || c.Status != "beta" || c.Description != "A toy." {
		t.Errorf("unexpected challenge: %+v", c)
	}
	want := []Stage{
		{Slug: "aa1", Name: "First", Difficulty: "very_easy", Number: 1},
		{Slug: "bb2", Name: "Second", Difficulty: "medium", Number: 2},
		{Slug: "zz1", Name: "Zeta one", Difficulty: "easy", ExtensionSlug: "zeta", Number: 1},
		{Slug: "zz2", Name: "Zeta two", Difficulty: "easy", ExtensionSlug: "zeta", Number: 2},
		{Slug: "xx1", Name: "Alpha one", Difficulty: "hard", ExtensionSlug: "alpha", Number: 1},
	}
	if !reflect.DeepEqual(c.Stages, want) {
		t.Errorf("stages:\n got %+v\nwant %+v", c.Stages, want)
	}
	if want := []Extension{{"zeta", "Zeta", "Z."}, {"alpha", "Alpha", "A."}}; !reflect.DeepEqual(c.Extensions, want) {
		t.Errorf("extensions: %+v", c.Extensions)
	}
	if want := []string{"go", "python"}; !reflect.DeepEqual(c.Languages, want) {
		t.Errorf("languages: %v", c.Languages)
	}
	if s := c.Stage("zz2"); s == nil || s.Name != "Zeta two" {
		t.Errorf("Stage(zz2) = %v", s)
	}
	if s := c.Stage("nope"); s != nil {
		t.Errorf("Stage(nope) = %v", s)
	}
}

func TestLoadRejectsBadDefinitions(t *testing.T) {
	for name, def := range map[string]string{
		"not yaml":          "slug: [",
		"no stages":         "slug: toy",
		"unsafe slug":       "slug: ../toy\nstages: [{slug: a}]",
		"unsafe stage":      "slug: toy\nstages: [{slug: ../a}]",
		"duplicate stage":   "slug: toy\nstages: [{slug: a}, {slug: a}]",
		"unknown extension": "slug: toy\nstages: [{slug: a, primary_extension_slug: b}]",
		"unsafe language":   "slug: toy\nlanguages: [{slug: ../..}]\nstages: [{slug: a}]",
	} {
		if _, err := Load(writeCourse(t, map[string]string{definitionFile: def})); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if _, err := Load(t.TempDir()); err == nil {
		t.Error("empty directory: no error")
	}
}

func TestInstructions(t *testing.T) {
	c := loadToy(t)
	const head = "a < b && \"c\" |\n"
	for _, tc := range []struct{ stage, lang, want string }{
		{"aa1", "go", head + "GO\n"},
		{"aa1", "c-sharp", head + "NOT GO\nSHARP\n"},
		{"aa1", "", head + "NOT GO\n"},
		{"bb2", "go", "second\n"},
		{"xx1", "go", "alpha <fallback>"},
	} {
		got, err := c.Instructions(tc.stage, tc.lang)
		if err != nil || got != tc.want {
			t.Errorf("Instructions(%s, %s) = %q, %v; want %q", tc.stage, tc.lang, got, err, tc.want)
		}
	}
	for _, stage := range []string{"nope", "zz1"} { // zz1 has neither a file nor marketing text
		if got, err := c.Instructions(stage, "go"); err == nil {
			t.Errorf("Instructions(%s) = %q, want an error", stage, got)
		}
	}
}

func TestDockerfile(t *testing.T) {
	c := loadToy(t)
	got, err := c.Dockerfile("go-1.27")
	if want := filepath.Join(c.Dir, "dockerfiles", "go-1.27.Dockerfile"); err != nil || got != want {
		t.Errorf("Dockerfile = %q, %v; want %q", got, err, want)
	}
	for _, bad := range []string{"", ".", "..", "go-9", "../go-1.27", `..\go-1.27`, "a/../go-1.27", "/go-1.27", `C:\go-1.27`, "go-1.27:x", "go-1.27\n"} {
		if got, err := c.Dockerfile(bad); err == nil {
			t.Errorf("Dockerfile(%q) = %q, want an error", bad, got)
		}
	}
}

// TestRealCourses checks downloaded courses: CRAFT_REAL_COURSE is a course, or
// a directory with courses somewhere below it.
func TestRealCourses(t *testing.T) {
	root := os.Getenv("CRAFT_REAL_COURSE")
	if root == "" {
		t.Skip("CRAFT_REAL_COURSE is not set")
	}
	found := 0
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.Name() != definitionFile {
			return err
		}
		found++
		dir := filepath.Dir(path)
		t.Run(filepath.Base(dir), func(t *testing.T) { checkRealCourse(t, dir) })
		return fs.SkipDir // skips the rest of the course
	})
	if err != nil {
		t.Fatal(err)
	}
	if found == 0 {
		t.Fatalf("no %s under %s", definitionFile, root)
	}
}

func checkRealCourse(t *testing.T, dir string) {
	c, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s (%s): %d stages, %d extensions, %d languages", c.Slug, c.Status, len(c.Stages), len(c.Extensions), len(c.Languages))
	if len(c.Languages) == 0 {
		t.Error("no languages")
	}
	descriptions, err := os.ReadDir(filepath.Join(dir, "stage_descriptions"))
	if err != nil {
		t.Error(err)
	}
	if len(descriptions) != len(c.Stages) {
		t.Logf("note: %d description files for %d stages", len(descriptions), len(c.Stages))
	}
	for _, s := range c.Stages {
		if m, _ := filepath.Glob(filepath.Join(dir, "stage_descriptions", "*-"+s.Slug+".md")); len(m) != 1 {
			t.Logf("note: stage %s has %d description files", s.Slug, len(m))
		}
		for _, lang := range append([]string{""}, c.Languages...) {
			text, err := c.Instructions(s.Slug, lang)
			if err != nil {
				t.Errorf("stage %s, language %q: %v", s.Slug, lang, err)
			} else if strings.TrimSpace(text) == "" || strings.Contains(text, "lang_is_") || strings.Contains(text, "reader_is_bot") {
				t.Errorf("stage %s, language %q: not rendered properly", s.Slug, lang)
			}
		}
	}
	for _, lang := range c.Languages {
		data, err := os.ReadFile(filepath.Join(c.StarterDir(lang), "codecrafters.yml"))
		if err != nil {
			t.Error(err)
			continue
		}
		buildpack := ""
		for line := range strings.Lines(string(data)) {
			for _, key := range []string{"buildpack:", "language_pack:"} {
				if v, ok := strings.CutPrefix(line, key); ok {
					buildpack = strings.Trim(strings.TrimSpace(v), `"'`)
				}
			}
		}
		if _, err := c.Dockerfile(buildpack); err != nil {
			t.Errorf("language %s: %v", lang, err)
		}
	}
}
