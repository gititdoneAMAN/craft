package runner

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"craft/internal/progress"
)

// These tests use real Docker and downloaded upstream content, which is not kept in this
// repository. Point CRAFT_REDIS_COURSE and CRAFT_REDIS_TESTER at it to run them.
func upstream(t *testing.T) (course, tester string) {
	t.Helper()
	course, tester = os.Getenv("CRAFT_REDIS_COURSE"), os.Getenv("CRAFT_REDIS_TESTER")
	if course == "" || tester == "" {
		t.Skip("CRAFT_REDIS_COURSE and CRAFT_REDIS_TESTER are not set")
	}
	return course, tester
}

func mustRead(t *testing.T, dir string) map[string][]byte {
	t.Helper()
	files, err := readDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	return files
}

func testCase(slug string) progress.TestCase {
	up := strings.ToUpper(slug)
	return progress.TestCase{Slug: slug, TesterLogPrefix: "tester::#" + up, Title: "Stage #" + up}
}

var buildpackLine = regexp.MustCompile(`(?m)^buildpack:\s*(\S+)`)

type course struct{ slug, dir, tester string }

func execute(t *testing.T, lang string, src map[string][]byte, timeout time.Duration, slugs ...string) (Result, string) {
	t.Helper()
	dir, tester := upstream(t)
	return executeIn(t, course{"redis", dir, tester}, lang, src, timeout, slugs...)
}

func executeIn(t *testing.T, c course, lang string, src map[string][]byte, timeout time.Duration, slugs ...string) (Result, string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Minute)
	defer cancel()
	starter := filepath.Join(c.dir, "compiled_starters", lang)
	yml, err := os.ReadFile(filepath.Join(starter, "codecrafters.yml"))
	if err != nil {
		t.Fatal(err)
	}
	pack := string(buildpackLine.FindSubmatch(yml)[1])
	var log bytes.Buffer
	image, err := Docker{}.EnsureImage(ctx, ImageSpec{Name: c.slug + "-" + lang, StarterDir: starter, Source: src,
		Dockerfile: filepath.Join(c.dir, "dockerfiles", pack+".Dockerfile")}, &log)
	if err != nil {
		t.Fatal(err)
	}
	var cases []progress.TestCase
	for _, s := range slugs {
		cases = append(cases, testCase(s))
	}
	// The app decides this per challenge (see app/needs.go). These tests give everyone a network
	// unless CRAFT_NETWORK says otherwise.
	network := os.Getenv("CRAFT_NETWORK")
	if network == "" {
		network = "bridge"
	}
	res, err := Docker{}.Run(ctx, RunSpec{Image: image, Source: src, TesterDir: c.tester, Cases: cases,
		Timeout: timeout, Network: network, CapAdd: strings.Fields(os.Getenv("CRAFT_CAPS"))}, &log)
	if err != nil {
		t.Fatalf("%v\n%s", err, log.String())
	}
	t.Logf("%s in %s", res.Outcome, res.Duration.Round(100*time.Millisecond))
	return res, log.String()
}

func want(t *testing.T, res Result, log string, o Outcome) {
	t.Helper()
	if res.Outcome != o {
		t.Fatalf("outcome = %s (exit %d), want %s\n%s", res.Outcome, res.ExitCode, o, log)
	}
}

func TestRedis(t *testing.T) {
	dir, tester := upstream(t)
	conform(t, course{"redis", dir, tester})
}

// TestCourses checks every challenge under CRAFT_COURSES, laid out as <slug>/{course,tester}.
func TestCourses(t *testing.T) {
	root := os.Getenv("CRAFT_COURSES")
	if root == "" {
		t.Skip("CRAFT_COURSES is not set")
	}
	entries, err := os.ReadDir(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		t.Run(e.Name(), func(t *testing.T) {
			conform(t, course{e.Name(), filepath.Join(root, e.Name(), "course"), filepath.Join(root, e.Name(), "tester")})
		})
	}
}

// conform checks that the untouched starter fails and every upstream solution passes.
func conform(t *testing.T, c course) {
	for _, lang := range []string{"go", "python"} {
		starter := filepath.Join(c.dir, "compiled_starters", lang)
		solutions := filepath.Join(c.dir, "solutions", lang)
		entries, err := os.ReadDir(solutions)
		if err != nil {
			t.Logf("no %s solutions for %s", lang, c.slug)
			continue
		}
		var done []string
		for i, e := range entries {
			_, slug, _ := strings.Cut(e.Name(), "-")
			if i == 0 {
				t.Run(lang+"/starter fails", func(t *testing.T) {
					t.Parallel()
					res, log := executeIn(t, c, lang, mustRead(t, starter), 0, slug)
					want(t, res, log, Failed)
				})
			}
			slugs := append([]string{slug}, done...)
			done = append(done, slug)
			dir := filepath.Join(solutions, e.Name(), "code")
			t.Run(lang+"/solution "+e.Name(), func(t *testing.T) {
				t.Parallel()
				res, log := executeIn(t, c, lang, mustRead(t, dir), 0, slugs...)
				want(t, res, log, Passed)
			})
		}
	}
}

func TestInterruptedTesterCopyIsRepaired(t *testing.T) {
	dir, tester := upstream(t)
	// A private copy gives this test its own volume.
	own := t.TempDir()
	if err := os.CopyFS(own, os.DirFS(tester)); err != nil {
		t.Fatal(err)
	}
	volume, err := volumeName(own)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	if _, err := output(ctx, nil, "volume", "create", volume); err != nil { // empty: no marker
		t.Fatal(err)
	}
	t.Cleanup(func() { output(ctx, nil, "volume", "rm", "-f", volume) })
	src := mustRead(t, filepath.Join(dir, "solutions", "go", "01-jm1", "code"))
	res, log := executeIn(t, course{"redis", dir, own}, "go", src, 0, "jm1")
	want(t, res, log, Passed)
}

func TestUserMistakes(t *testing.T) {
	course, _ := upstream(t)
	source := func(t *testing.T) map[string][]byte {
		return mustRead(t, filepath.Join(course, "solutions", "go", "01-jm1", "code"))
	}
	t.Run("compile error", func(t *testing.T) {
		t.Parallel()
		src := source(t)
		src["app/main.go"] = []byte("package main\nfunc main() { oops }\n")
		res, log := execute(t, "go", src, 0, "jm1")
		want(t, res, log, CompileFailed)
		if !strings.Contains(log, "undefined: oops") {
			t.Errorf("compiler message is missing:\n%s", log)
		}
	})
	t.Run("hang", func(t *testing.T) {
		t.Parallel()
		src := source(t)
		src[".codecrafters/compile.sh"] = []byte("sleep 300\n")
		res, log := execute(t, "go", src, 4*time.Second, "jm1")
		want(t, res, log, TimedOut)
	})
	t.Run("out of memory", func(t *testing.T) {
		t.Parallel()
		src := source(t)
		src["app/main.go"] = []byte(`package main
var keep [][]byte
func main() {
	for {
		b := make([]byte, 64<<20)
		for i := 0; i < len(b); i += 4096 { b[i] = 1 }
		keep = append(keep, b)
	}
}`)
		res, log := execute(t, "go", src, 0, "jm1")
		want(t, res, log, OutOfMemory)
	})
	t.Run("deleted starter file stays deleted", func(t *testing.T) {
		t.Parallel()
		src := source(t)
		delete(src, "app/main.go")
		res, log := execute(t, "go", src, 0, "jm1")
		want(t, res, log, CompileFailed)
	})
}

// The real Redis server should pass the tester. This exercises stages that have no upstream
// solution. CRAFT_REDIS_SLUGS is a space-separated list of stages.
func TestGenuineRedis(t *testing.T) {
	_, tester := upstream(t)
	slugs := strings.Fields(os.Getenv("CRAFT_REDIS_SLUGS"))
	if len(slugs) == 0 {
		t.Skip("CRAFT_REDIS_SLUGS is not set")
	}
	dir := t.TempDir()
	df := filepath.Join(dir, "Dockerfile")
	if err := os.WriteFile(df, []byte("FROM "+redisImage()+"\nWORKDIR /app\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	image, err := Docker{}.EnsureImage(context.Background(), ImageSpec{Name: "genuine-redis", Dockerfile: df, StarterDir: dir}, os.Stderr)
	if err != nil {
		t.Fatal(err)
	}
	src := map[string][]byte{
		"codecrafters.yml":     []byte("debug: false\n"),
		".codecrafters/run.sh": []byte("#!/bin/sh\nexec redis-server --save '' \"$@\"\n"),
	}
	// One container per group, so one failure does not hide the stages after it.
	const groups = 3
	for g := 0; g < groups; g++ {
		t.Run("group", func(t *testing.T) {
			t.Parallel()
			for i := g; i < len(slugs); i += groups {
				var log bytes.Buffer
				res, err := Docker{}.Run(context.Background(), RunSpec{Image: image, Source: src, TesterDir: tester,
					Cases: []progress.TestCase{testCase(slugs[i])}, SkipAntiCheat: true, Timeout: time.Minute}, &log)
				if err != nil || res.Outcome != Passed {
					t.Errorf("%s: %s %v\n%s", slugs[i], res.Outcome, err, tail(log.String(), 12))
				}
			}
		})
	}
}

// redisImage defaults to 7.2: the tester cannot read the RDB format written by Redis 8.
func redisImage() string {
	if v := os.Getenv("CRAFT_REDIS_IMAGE"); v != "" {
		return v
	}
	return "redis:7.2-alpine"
}
