package catalog

import (
	"strings"
	"testing"
)

func TestOverlaysMergeAndRender(t *testing.T) {
	tests := []struct {
		slug        string
		baseStage   string
		langs       []string
		wantExts    int
		wantLocal   int
		sampleStage string
	}{
		{
			slug:        "tokenizer",
			baseStage:   "kx8",
			langs:       []string{"cpp", "go", "java", "python", "rust", "typescript"},
			wantExts:    3,
			wantLocal:   11,
			sampleStage: "js8",
		},
		{
			slug:        "inference-engine",
			baseStage:   "zf8",
			langs:       []string{"go", "python", "rust"},
			wantExts:    4,
			wantLocal:   9,
			sampleStage: "gw0",
		},
	}

	for _, tc := range tests {
		t.Run(tc.slug, func(t *testing.T) {
			var langYAML strings.Builder
			files := map[string]string{
				"stage_descriptions/base-01-" + tc.baseStage + ".md": "base instructions\n",
			}
			for _, l := range tc.langs {
				langYAML.WriteString("  - slug: \"" + l + "\"\n")
				files["compiled_starters/"+l+"/main.txt"] = "ok\n"
			}
			files[definitionFile] = "slug: " + tc.slug + "\nname: Test\nrelease_status: early_access\nlanguages:\n" +
				langYAML.String() + "stages:\n  - {slug: " + tc.baseStage + ", name: Base, difficulty: easy}\n"

			ch, err := Load(writeCourse(t, files))
			if err != nil {
				t.Fatal(err)
			}
			if len(ch.Extensions) != tc.wantExts {
				t.Fatalf("extensions = %d, want %d", len(ch.Extensions), tc.wantExts)
			}
			localCount := 0
			for _, st := range ch.Stages {
				if st.Slug == tc.baseStage {
					if st.Local {
						t.Errorf("base stage %s marked Local", st.Slug)
					}
					continue
				}
				if !st.Local {
					t.Errorf("overlay stage %s not marked Local", st.Slug)
				}
				if st.ExtensionSlug == "" {
					t.Errorf("overlay stage %s has empty ExtensionSlug", st.Slug)
				}
				localCount++
				for _, lang := range append([]string{""}, tc.langs...) {
					text, err := ch.Instructions(st.Slug, lang)
					if err != nil {
						t.Errorf("Instructions(%s, %q): %v", st.Slug, lang, err)
						continue
					}
					if strings.TrimSpace(text) == "" {
						t.Errorf("Instructions(%s, %q) is empty", st.Slug, lang)
					}
					if strings.Contains(text, "lang_is_") || strings.Contains(text, "reader_is_bot") {
						t.Errorf("Instructions(%s, %q) has unrendered mustache tags", st.Slug, lang)
					}
				}
			}
			if localCount != tc.wantLocal {
				t.Errorf("local stages = %d, want %d", localCount, tc.wantLocal)
			}
			if s := ch.Stage(tc.sampleStage); s == nil || !s.Local {
				t.Errorf("Stage(%s) = %+v, want local stage", tc.sampleStage, s)
			}
		})
	}
}

func TestOverlayDefersToUpstreamDuplicates(t *testing.T) {
	files := map[string]string{
		definitionFile: `slug: tokenizer
name: Tokenizer
release_status: early_access
languages: [{slug: go}]
extensions:
  - {slug: special-tokens, name: Upstream Special Tokens, description_markdown: Upstream desc}
stages:
  - {slug: kx8, name: Base, difficulty: very_easy, marketing_md: base}
  - {slug: js8, name: Upstream Decode, difficulty: easy, primary_extension_slug: special-tokens, marketing_md: upstream js8}
`,
		"compiled_starters/go/main.go": "package main\n",
	}
	ch, err := Load(writeCourse(t, files))
	if err != nil {
		t.Fatal(err)
	}
	if ch.Extensions[0].Name != "Upstream Special Tokens" {
		t.Errorf("extension name = %q, want upstream", ch.Extensions[0].Name)
	}
	st := ch.Stage("js8")
	if st == nil || st.Local || st.Name != "Upstream Decode" {
		t.Errorf("stage js8 = %+v, want upstream non-local stage", st)
	}
	// Remaining overlay stages under special-tokens still attach cleanly.
	if st2 := ch.Stage("aj3"); st2 == nil || !st2.Local || st2.ExtensionSlug != "special-tokens" {
		t.Errorf("stage aj3 = %+v, want local stage in special-tokens", st2)
	}
}
