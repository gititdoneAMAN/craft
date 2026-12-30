// Package progress works out which stage a learner is on and which stages a
// run has to test. Everything here is a pure function.
package progress

import (
	"slices"
	"strings"
)

// Stage is the part of a catalog stage that ordering depends on.
// ExtensionSlug is empty for base stages.
type Stage struct{ Slug, Name, ExtensionSlug string }

// TestCase is one entry of the tester's test case list.
type TestCase struct {
	Slug            string `json:"slug"`
	TesterLogPrefix string `json:"tester_log_prefix"`
	Title           string `json:"title"`
}

// Path returns the base stages in order, followed by the stages of each enabled
// extension in enabledExt order. Unknown and repeated extensions add nothing.
func Path(stages []Stage, enabledExt []string) []Stage {
	path := make([]Stage, 0, len(stages))
	added := map[string]bool{}
	// The empty extension slug stands for the base stages.
	for _, ext := range append([]string{""}, enabledExt...) {
		if added[ext] {
			continue
		}
		added[ext] = true
		for _, s := range stages {
			if s.ExtensionSlug == ext {
				path = append(path, s)
			}
		}
	}
	return path
}

// Current returns the first stage on the path that is not done, or nil when
// everything is complete. The result is a copy.
func Current(stages []Stage, enabledExt []string, done map[string]bool) *Stage {
	for _, s := range Path(stages, enabledExt) {
		if !done[s.Slug] {
			return &s
		}
	}
	return nil
}

// CasesFor returns the test cases for a run: target first, then the done stages
// in reverse path order, then any done stages of extensions that are no longer
// enabled (in reverse catalog order). No stage appears twice.
func CasesFor(stages []Stage, enabledExt []string, target Stage, done map[string]bool) []TestCase {
	cases := []TestCase{caseFor(target)}
	seen := map[string]bool{target.Slug: true}
	addDone := func(list []Stage) {
		for _, s := range slices.Backward(list) {
			if done[s.Slug] && !seen[s.Slug] {
				seen[s.Slug] = true
				cases = append(cases, caseFor(s))
			}
		}
	}
	addDone(Path(stages, enabledExt))
	addDone(stages) // only disabled extensions are left unseen by now
	return cases
}

func caseFor(s Stage) TestCase {
	id := "#" + strings.ToUpper(s.Slug)
	return TestCase{
		Slug:            s.Slug,
		TesterLogPrefix: "tester::" + id,
		Title:           "Stage " + id + " (" + s.Name + ")",
	}
}
