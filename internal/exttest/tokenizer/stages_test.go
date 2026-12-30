package tokenizer

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"craft/internal/exttest/common"
	"craft/internal/progress"
	"craft/internal/runner"
)

// fakeTokEnv executes an in-process reference tokenizer CLI against files stored in a temp dir.
type fakeTokEnv struct {
	t        *testing.T
	root     string
	mounts   map[string]string
	bugStage string // optional slug to inject a bug
}

func newFakeTokEnv(t *testing.T, mounts map[string]string, bugStage string) *fakeTokEnv {
	t.Helper()
	return &fakeTokEnv{t: t, root: t.TempDir(), mounts: mounts, bugStage: bugStage}
}

func (f *fakeTokEnv) resolve(p string) string {
	for cPrefix, hostDir := range f.mounts {
		if p == cPrefix {
			return hostDir
		}
		if strings.HasPrefix(p, cPrefix+"/") {
			return filepath.Join(hostDir, filepath.FromSlash(strings.TrimPrefix(p, cPrefix+"/")))
		}
	}
	return filepath.Join(f.root, filepath.FromSlash(strings.TrimPrefix(p, "/")))
}

func (f *fakeTokEnv) PutFiles(_ context.Context, workDir string, files map[string][]byte) error {
	base := f.resolve(workDir)
	for rel, b := range files {
		p := filepath.Join(base, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(p, b, 0o644); err != nil {
			return err
		}
	}
	return nil
}

func (f *fakeTokEnv) Symlink(_ context.Context, target, linkPath string) error {
	src := f.resolve(target)
	dst := f.resolve(linkPath)
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	b, err := os.ReadFile(src)
	if err != nil {
		return err
	}
	return os.WriteFile(dst, b, 0o644)
}

func (f *fakeTokEnv) RemoveDir(_ context.Context, workDir string) error {
	return os.RemoveAll(f.resolve(workDir))
}

func (f *fakeTokEnv) Start(context.Context, string, ...string) (runner.Process, error) {
	return nil, fmt.Errorf("Start not supported in fakeTokEnv")
}

func (f *fakeTokEnv) Run(_ context.Context, workDir string, _ []byte, args ...string) (runner.ExecResult, error) {
	start := time.Now()
	dir := f.resolve(workDir)
	cmd := args[0]
	flagVal := func(name string) string {
		for i := 1; i+1 < len(args); i++ {
			if args[i] == name {
				return args[i+1]
			}
		}
		return ""
	}
	readPath := func(rel string) ([]byte, error) {
		return os.ReadFile(filepath.Join(dir, filepath.FromSlash(rel)))
	}
	okJSON := func(v any) (runner.ExecResult, error) {
		b, _ := json.Marshal(v)
		return runner.ExecResult{Stdout: append(b, '\n'), Duration: time.Since(start)}, nil
	}

	if f.bugStage == "uu0" && flagVal("--disallowed-special") == "all" {
		// Bug: fails to reject disallowed special token.
		return okJSON([]int{15496, 50256})
	}
	if f.bugStage == "pw5" && cmd == "encode" {
		return okJSON([]int{1, 2, 3})
	}

	switch cmd {
	case "decode":
		rawIDs, err := readPath(args[1])
		if err != nil {
			return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error())}, nil
		}
		var ids []int
		_ = json.Unmarshal(rawIDs, &ids)
		if ranks := flagVal("--ranks"); ranks != "" {
			v, err := LoadTiktokenRanks(filepath.Join(dir, filepath.FromSlash(ranks)))
			if err != nil {
				return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error())}, nil
			}
			if f.bugStage == "vg3" {
				return okJSON("wrong")
			}
			text, err := v.Decode(ids)
			if err != nil {
				return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error())}, nil
			}
			return okJSON(text)
		}
		vocabDir := filepath.Join(dir, filepath.FromSlash(flagVal("--vocab")))
		v, err := LoadGPT2Vocab(vocabDir)
		if err != nil {
			return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error())}, nil
		}
		var specials map[int]string
		if spPath := flagVal("--special-tokens"); spPath != "" {
			b, _ := readPath(spPath)
			var m map[string]int
			_ = json.Unmarshal(b, &m)
			specials = invertSpecials(m)
		}
		if f.bugStage == "js8" || f.bugStage == "pq3" {
			return okJSON("bad-decode")
		}
		text, err := v.Decode(ids, specials)
		if err != nil {
			return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error())}, nil
		}
		return okJSON(text)

	case "encode":
		textBytes, err := readPath(args[1])
		if err != nil {
			return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error())}, nil
		}
		text := string(textBytes)
		if ranks := flagVal("--ranks"); ranks != "" {
			v, err := LoadTiktokenRanks(filepath.Join(dir, filepath.FromSlash(ranks)))
			if err != nil {
				return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error())}, nil
			}
			if f.bugStage == "gw6" || f.bugStage == "eo5" || f.bugStage == "dg4" {
				return okJSON([]int{999999})
			}
			var ids []int
			if flagVal("--pretokenize") == "cl100k_base" {
				ids, err = v.EncodeCL100K(text)
			} else {
				ids, err = v.EncodeRaw(text)
			}
			if err != nil {
				return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error())}, nil
			}
			return okJSON(ids)
		}
		if vocab := flagVal("--vocab"); vocab != "" {
			v, err := LoadGPT2Vocab(filepath.Join(dir, filepath.FromSlash(vocab)))
			if err != nil {
				return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error())}, nil
			}
			var specials map[string]int
			if spPath := flagVal("--special-tokens"); spPath != "" {
				b, _ := readPath(spPath)
				_ = json.Unmarshal(b, &specials)
			}
			if f.bugStage == "aj3" {
				return okJSON([]int{0})
			}
			ids, err := v.EncodeWithSpecials(text, specials, flagVal("--disallowed-special"))
			if err != nil {
				return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error() + "\n")}, nil
			}
			return okJSON(ids)
		}
		if mergesPath := flagVal("--merges"); mergesPath != "" {
			b, _ := readPath(mergesPath)
			var merges [][2]int
			_ = json.Unmarshal(b, &merges)
			ids, err := EncodeMerges(text, merges, flagVal("--pretokenize") == "gpt2")
			if err != nil {
				return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error())}, nil
			}
			return okJSON(ids)
		}

	case "train":
		textBytes, _ := readPath(args[1])
		n, _ := strconv.Atoi(flagVal("--num-merges"))
		if f.bugStage == "zq7" {
			return okJSON([][2]int{{1, 2}})
		}
		merges, err := TrainPretokenized(string(textBytes), n)
		if err != nil {
			return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error())}, nil
		}
		return okJSON(merges)

	case "stats":
		textBytes, _ := readPath(args[1])
		text := string(textBytes)
		if f.bugStage == "so2" {
			return okJSON(Stats{Bytes: 1, Chars: 1, Tokens: 1, BytesPerToken: 1})
		}
		var ids []int
		if vocab := flagVal("--vocab"); vocab != "" {
			v, _ := LoadGPT2Vocab(filepath.Join(dir, filepath.FromSlash(vocab)))
			ids, _ = v.Encode(text)
		} else {
			b, _ := readPath(flagVal("--merges"))
			var merges [][2]int
			_ = json.Unmarshal(b, &merges)
			ids, _ = EncodeMerges(text, merges, flagVal("--pretokenize") == "gpt2")
		}
		return okJSON(ComputeStats(text, len(ids)))
	}
	return runner.ExecResult{ExitCode: 1, Stderr: []byte("unknown command")}, nil
}

// buildSyntheticAssets creates minimal valid GPT-2 vocab + cl100k ranks files
// containing all tokens needed to exercise all 11 tokenizer stage testers offline.
func buildSyntheticAssets(t *testing.T) common.Assets {
	t.Helper()
	dir := t.TempDir()
	gpt2Dir := filepath.Join(dir, "gpt2-vocab")
	cl100kDir := filepath.Join(dir, "cl100k")
	_ = os.MkdirAll(gpt2Dir, 0o755)
	_ = os.MkdirAll(cl100kDir, 0o755)

	// Build GPT-2 vocab with all 256 single bytes plus exact GPT-2 IDs used in stage assertions.
	vocab := map[string]int{}
	usedIDs := map[int]bool{
		15496: true, 995: true, 18435: true, 198: true, 6894: true,
		41840: true, 233: true, 50256: true,
	}
	vocab["Hello"] = 15496
	vocab[BytesToTokenString([]byte(" world"))] = 995
	vocab[BytesToTokenString([]byte(" Hello"))] = 18435
	vocab[BytesToTokenString([]byte("\n"))] = 198
	vocab["world"] = 6894
	vocab[BytesToTokenString([]byte{240, 159, 145})] = 41840
	vocab[BytesToTokenString([]byte{139})] = 233
	vocab["<|endoftext|>"] = 50256

	nextID := 0
	alloc := func(tok string) {
		if _, exists := vocab[tok]; exists {
			return
		}
		for usedIDs[nextID] {
			nextID++
		}
		vocab[tok] = nextID
		usedIDs[nextID] = true
		nextID++
	}
	for b := 0; b < 256; b++ {
		alloc(string(ByteToUnicode(byte(b))))
	}
	// Merges for " world" / " Hello" before unspaced "world" / "Hello" (matching GPT-2 rank order).
	mergesList := []string{
		"Ġ w", "Ġw o", "Ġwo r", "Ġwor l", "Ġworl d",
		"Ġ H", "ĠH e", "ĠHe l", "ĠHel l", "ĠHell o",
		"H e", "He l", "Hel l", "Hell o",
		"w o", "wo r", "wor l", "worl d",
	}
	for _, m := range mergesList {
		a, b, _ := strings.Cut(m, " ")
		alloc(a + b)
	}
	vb, _ := json.Marshal(vocab)
	_ = os.WriteFile(filepath.Join(gpt2Dir, "vocab.json"), vb, 0o644)
	_ = os.WriteFile(filepath.Join(gpt2Dir, "merges.txt"), []byte("#version: 0.2\n"+strings.Join(mergesList, "\n")+"\n"), 0o644)

	// Synthetic cl100k_base.tiktoken with all 256 single bytes + Hello (9906) + " world" (1917).
	var lines []string
	used := map[int]bool{9906: true, 1917: true}
	rID := 0
	for b := 0; b < 256; b++ {
		for used[rID] {
			rID++
		}
		lines = append(lines, tikLine([]byte{byte(b)}, rID))
		used[rID] = true
		rID++
	}
	clExtras := []struct {
		s string
		r int
	}{
		{"He", 300}, {"Hel", 301}, {"Hell", 302}, {"Hello", 9906},
		{" w", 303}, {" wo", 304}, {" wor", 305}, {" worl", 306}, {" world", 1917},
	}
	for _, e := range clExtras {
		lines = append(lines, tikLine([]byte(e.s), e.r))
	}
	_ = os.WriteFile(filepath.Join(cl100kDir, "cl100k_base.tiktoken"), []byte(strings.Join(lines, "\n")+"\n"), 0o644)

	return common.Assets{
		GPT2VocabHost:      gpt2Dir,
		GPT2VocabContainer: "/craft/assets/gpt2-vocab",
		CL100KHost:         filepath.Join(cl100kDir, "cl100k_base.tiktoken"),
		CL100KContainer:    "/craft/assets/cl100k",
	}
}

func TestAllTokenizerStagesPassAndCatchBugs(t *testing.T) {
	assets := buildSyntheticAssets(t)
	mounts := map[string]string{
		"/craft/assets/gpt2-vocab": assets.GPT2VocabHost,
		"/craft/assets/cl100k":     filepath.Dir(assets.CL100KHost),
	}
	slugs := []string{"js8", "aj3", "pq3", "uu0", "vg3", "gw6", "eo5", "dg4", "zq7", "so2", "pw5"}
	tester := NewTester(assets)

	for _, slug := range slugs {
		t.Run(slug+"/pass", func(t *testing.T) {
			if !tester.Handles(slug) {
				t.Fatalf("Handles(%s) = false", slug)
			}
			var out bytes.Buffer
			env := newFakeTokEnv(t, mounts, "")
			ok, err := tester.RunCase(context.Background(), env, progress.TestCase{
				Slug:            slug,
				TesterLogPrefix: "tester::#" + strings.ToUpper(slug),
				Title:           "Stage #" + strings.ToUpper(slug),
			}, &out)
			if err != nil || !ok {
				t.Fatalf("stage %s failed: ok=%v err=%v\n%s", slug, ok, err, out.String())
			}
			if !strings.Contains(out.String(), "Test passed.") {
				t.Errorf("missing pass banner:\n%s", out.String())
			}
		})

		t.Run(slug+"/catches_bug", func(t *testing.T) {
			var out bytes.Buffer
			env := newFakeTokEnv(t, mounts, slug)
			ok, err := tester.RunCase(context.Background(), env, progress.TestCase{
				Slug:            slug,
				TesterLogPrefix: "tester::#" + strings.ToUpper(slug),
				Title:           "Stage #" + strings.ToUpper(slug),
			}, &out)
			if err != nil {
				t.Fatalf("unexpected infra err: %v", err)
			}
			if ok {
				t.Fatalf("buggy implementation unexpectedly passed stage %s:\n%s", slug, out.String())
			}
		})
	}
}
