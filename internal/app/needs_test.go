package app

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"craft/internal/progress"
	"craft/internal/runner"
)

func TestAssetResumesAndVerifies(t *testing.T) {
	body := bytes.Repeat([]byte("weights!"), 1000)
	var ranges []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ranges = append(ranges, r.Header.Get("Range"))
		http.ServeContent(w, r, "f", time.Time{}, bytes.NewReader(body))
	}))
	defer srv.Close()
	sum := sha256.Sum256(body)
	as := asset{srv.URL, hex.EncodeToString(sum[:]), int64(len(body))}
	path := filepath.Join(t.TempDir(), "gpt2", "model")
	put(t, partialPath(path), string(body[:100]))
	for range 2 { // the second call must not download again
		if err := as.fetch(context.Background(), path, io.Discard); err != nil {
			t.Fatal(err)
		}
	}
	// Two assets sharing one directory use distinct partial files outside that directory.
	p1 := partialPath(filepath.Join(t.TempDir(), "gpt2-vocab", "vocab.json"))
	p2 := partialPath(filepath.Join(filepath.Dir(filepath.Dir(p1)), "gpt2-vocab", "merges.txt"))
	if p1 == p2 {
		t.Errorf("partial paths collided: %q", p1)
	}
	if got, _ := os.ReadFile(path); !bytes.Equal(got, body) {
		t.Error("content differs")
	}
	if len(ranges) != 1 || ranges[0] != "bytes=100-" {
		t.Errorf("requests = %q", ranges)
	}

	as.sha256 = strings.Repeat("0", 64)
	other := filepath.Join(t.TempDir(), "gpt2", "model")
	if err := as.fetch(context.Background(), other, io.Discard); err == nil {
		t.Error("damaged download accepted")
	}
	if _, err := os.Stat(other); err == nil {
		t.Error("damaged file was kept")
	}
}

func TestNeeds(t *testing.T) {
	a := &App{Home: t.TempDir()}
	needs := func(slug string) (runner.RunSpec, error) {
		s := runner.RunSpec{Cases: []progress.TestCase{{Slug: "aa1"}}}
		return s, a.addNeeds(context.Background(), slug, &s, io.Discard)
	}
	if s, _ := needs("redis"); s.Network != "" || s.CapAdd != nil {
		t.Errorf("redis = %+v, want no privileges", s)
	}
	if s, _ := needs("inference-engine"); s.DataDir != "" || s.ExtraMounts != nil {
		t.Error("assets fetched for a stage that does not use them")
	} else if s.LocalTester == nil || !s.LocalTester.Handles("gw0") || s.LocalTester.Handles("zf8") {
		t.Errorf("inference-engine LocalTester not wired properly: %#v", s.LocalTester)
	}
	if s, _ := needs("tokenizer"); s.DataDir != "" || s.ExtraMounts != nil {
		t.Error("tokenizer assets fetched for a stage that does not use them")
	} else if s.LocalTester == nil || !s.LocalTester.Handles("js8") || s.LocalTester.Handles("kx8") {
		t.Errorf("tokenizer LocalTester not wired properly: %#v", s.LocalTester)
	}
	// Pre-populate cached assets and verify addNeeds mounts them for the right stages without network.
	vocabDir := filepath.Join(a.Home, "assets", "gpt2-vocab")
	put(t, filepath.Join(vocabDir, "vocab.json"), strings.Repeat("a", int(gpt2Vocab.size)))
	put(t, filepath.Join(vocabDir, "merges.txt"), strings.Repeat("b", int(gpt2Merges.size)))
	clDir := filepath.Join(a.Home, "assets", "cl100k")
	put(t, filepath.Join(clDir, "cl100k_base.tiktoken"), strings.Repeat("c", int(cl100k.size)))

	tokSpec := runner.RunSpec{Cases: []progress.TestCase{{Slug: "js8"}, {Slug: "dg4"}}}
	if err := a.addNeeds(context.Background(), "tokenizer", &tokSpec, io.Discard); err != nil {
		t.Fatal(err)
	}
	if tokSpec.ExtraMounts["/craft/assets/gpt2-vocab"] != vocabDir || tokSpec.ExtraMounts["/craft/assets/cl100k"] != clDir {
		t.Errorf("tokenizer ExtraMounts = %v", tokSpec.ExtraMounts)
	}
	infSpec := runner.RunSpec{Cases: []progress.TestCase{{Slug: "gn7"}}}
	if err := a.addNeeds(context.Background(), "inference-engine", &infSpec, io.Discard); err != nil {
		t.Fatal(err)
	}
	if infSpec.DataDir != "" || infSpec.ExtraMounts["/craft/assets/gpt2-vocab"] != vocabDir {
		t.Errorf("inference-engine gn7 mounts: DataDir=%q ExtraMounts=%v", infSpec.DataDir, infSpec.ExtraMounts)
	}
	t.Setenv(openRouterKey, "")
	if _, err := needs("claude-code"); err == nil || !strings.Contains(err.Error(), openRouterKey) {
		t.Errorf("err = %v", err)
	}
	t.Setenv(openRouterKey, "sk-secret")
	if s, err := needs("claude-code"); err != nil || strings.Join(s.PassEnv, "") != openRouterKey || len(s.Env) != 0 {
		t.Errorf("%+v %v", s, err)
	}
}

// TestRealWeights downloads 548 MB into CRAFT_WEIGHTS_HOME (or reuses it) and gives it to the
// real tester. CRAFT_INFERENCE is a folder with {course,tester}. The starter cannot pass this
// stage, but the tester must get as far as running it.
func TestRealWeights(t *testing.T) {
	home, dir := os.Getenv("CRAFT_WEIGHTS_HOME"), os.Getenv("CRAFT_INFERENCE")
	if home == "" || dir == "" {
		t.Skip("CRAFT_WEIGHTS_HOME and CRAFT_INFERENCE are not set")
	}
	ctx := context.Background()
	src := map[string][]byte{"codecrafters.yml": []byte("debug: true\n"),
		".codecrafters/run.sh": []byte("#!/bin/sh\necho \"args: $@\"\nfind / -name model.safetensors 2>/dev/null | xargs ls -lL\n")}
	df := filepath.Join(t.TempDir(), "image", "Dockerfile")
	put(t, df, "FROM alpine\n")
	d := runner.Docker{}
	image, err := d.EnsureImage(ctx, runner.ImageSpec{Name: "weights-test", Dockerfile: df, StarterDir: filepath.Dir(df)}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	s := runner.RunSpec{Image: image, Source: src, TesterDir: filepath.Join(dir, "tester"),
		Cases: []progress.TestCase{{Slug: gpt2Stage, TesterLogPrefix: "t", Title: "GPT-2"}}}
	var out bytes.Buffer
	if err := (&App{Home: home}).addNeeds(ctx, "inference-engine", &s, &out); err != nil {
		t.Fatal(err)
	}
	res, err := d.Run(ctx, s, &out)
	t.Logf("%+v %v\n%s", res, err, out.String())
	if err != nil || res.Outcome != runner.Failed || !strings.Contains(out.String(), "548105171") {
		t.Fatal("the program did not see the weights")
	}
}
