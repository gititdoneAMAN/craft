package progress

import (
	"encoding/json"
	"slices"
	"strings"
	"testing"
)

// Extension stages are interleaved with base stages on purpose.
var stages = []Stage{
	{"b1", "Base one", ""},
	{"x1", "X one", "x"},
	{"b2", "Base two", ""},
	{"y1", "Y one", "y"},
	{"x2", "X two", "x"},
	{"b3", "Base three", ""},
	{"y2", "Y two", "y"},
}

func set(s string) map[string]bool {
	m := map[string]bool{}
	for _, f := range strings.Fields(s) {
		m[f] = true
	}
	return m
}

func stage(t *testing.T, slug string) Stage {
	t.Helper()
	for _, s := range stages {
		if s.Slug == slug {
			return s
		}
	}
	t.Fatalf("no stage %q", slug)
	return Stage{}
}

func TestPath(t *testing.T) {
	for _, tc := range []struct{ name, ext, want string }{
		{"base only", "", "b1 b2 b3"},
		{"one extension", "x", "b1 b2 b3 x1 x2"},
		{"enabled order x y", "x y", "b1 b2 b3 x1 x2 y1 y2"},
		{"enabled order y x", "y x", "b1 b2 b3 y1 y2 x1 x2"},
		{"unknown extension", "nope y", "b1 b2 b3 y1 y2"},
		{"repeated extension", "x y x", "b1 b2 b3 x1 x2 y1 y2"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got []string
			for _, s := range Path(stages, strings.Fields(tc.ext)) {
				got = append(got, s.Slug)
			}
			if g := strings.Join(got, " "); g != tc.want {
				t.Errorf("got %q, want %q", g, tc.want)
			}
		})
	}
	if got := Path(stages, []string{""}); len(got) != 3 {
		t.Errorf("empty extension slug repeated base stages: %v", got)
	}
	if got := Path(nil, []string{"x"}); len(got) != 0 {
		t.Errorf("no stages: got %v", got)
	}
}

func TestCurrent(t *testing.T) {
	for _, tc := range []struct{ name, ext, done, want string }{
		{"fresh", "", "", "b1"},
		{"middle", "", "b1", "b2"},
		{"gap goes back to first missing", "", "b1 b3", "b2"},
		{"base complete", "", "b1 b2 b3", ""},
		{"base complete, extension enabled", "x", "b1 b2 b3", "x1"},
		{"base comes before extensions", "x", "b1 b2 x1", "b3"},
		{"second extension", "y x", "b1 b2 b3 y1 y2", "x1"},
		{"all complete", "x y", "b1 b2 b3 x1 x2 y1 y2", ""},
		{"disabled extension ignored", "", "b1 b2 b3 x1", ""},
		{"unknown done slug ignored", "", "zz", "b1"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := Current(stages, strings.Fields(tc.ext), set(tc.done))
			slug := ""
			if got != nil {
				slug = got.Slug
			}
			if slug != tc.want {
				t.Errorf("got %q, want %q", slug, tc.want)
			}
		})
	}
	if got := Current(stages, nil, nil); got == nil || got.Slug != "b1" {
		t.Errorf("nil done map: got %v", got)
	}
	if got := Current(stages, nil, map[string]bool{"b1": false}); got == nil || got.Slug != "b1" {
		t.Errorf("false entry counted as done: got %v", got)
	}
	if got := Current(nil, nil, nil); got != nil {
		t.Errorf("no stages: got %v", got)
	}
	Current(stages, nil, nil).Name = "changed"
	if stages[0].Name != "Base one" {
		t.Error("Current exposes the caller's slice")
	}
}

func TestCasesFor(t *testing.T) {
	for _, tc := range []struct{ name, ext, target, done, want string }{
		{"first stage", "", "b1", "", "b1"},
		{"reverse order", "", "b3", "b1 b2", "b3 b2 b1"},
		{"done target not repeated", "", "b2", "b1 b2 b3", "b2 b3 b1"},
		{"undone stages left out", "", "b3", "b1", "b3 b1"},
		{"reverse of enabled order", "y x", "x2", "b1 b2 b3 y1 y2 x1", "x2 x1 y2 y1 b3 b2 b1"},
		{"disabled extension last", "x", "x2", "b1 b2 b3 x1 y1 y2", "x2 x1 b3 b2 b1 y2 y1"},
		{"all extensions disabled", "", "b3", "b1 b2 x1 y1", "b3 b2 b1 y1 x1"},
		{"target in disabled extension", "", "x1", "b1 x1 x2", "x1 b1 x2"},
		{"unknown done slug ignored", "", "b2", "b1 zz", "b2 b1"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got []string
			for _, c := range CasesFor(stages, strings.Fields(tc.ext), stage(t, tc.target), set(tc.done)) {
				got = append(got, c.Slug)
			}
			if g := strings.Join(got, " "); g != tc.want {
				t.Errorf("got %q, want %q", g, tc.want)
			}
		})
	}
	if got := CasesFor(stages, nil, stages[2], map[string]bool{"b1": false}); len(got) != 1 {
		t.Errorf("false entry counted as done: %v", got)
	}
}

func TestCaseFormat(t *testing.T) {
	got := CasesFor(stages, nil, Stage{"jm1", "Bind to a port", ""}, nil)
	want := []TestCase{{"jm1", "tester::#JM1", "Stage #JM1 (Bind to a port)"}}
	if !slices.Equal(got, want) {
		t.Fatalf("got %+v, want %+v", got, want)
	}
	b, err := json.Marshal(got)
	if err != nil {
		t.Fatal(err)
	}
	const wantJSON = `[{"slug":"jm1","tester_log_prefix":"tester::#JM1","title":"Stage #JM1 (Bind to a port)"}]`
	if string(b) != wantJSON {
		t.Errorf("got %s, want %s", b, wantJSON)
	}
}
