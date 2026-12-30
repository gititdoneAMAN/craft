package tokenizer

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"path"
	"reflect"
	"strings"
	"time"

	"craft/internal/exttest/common"
	"craft/internal/progress"
	"craft/internal/runner"
)

// Tester implements runner.LocalTester for craft's tokenizer extension stages.
type Tester struct {
	assets common.Assets
	gpt2   *GPT2Vocab
	cl100k *TiktokenVocab
}

// NewTester creates a LocalTester for tokenizer extensions.
func NewTester(assets common.Assets) *Tester {
	return &Tester{assets: assets}
}

var handledSlugs = map[string]bool{
	"js8": true, "aj3": true, "pq3": true, "uu0": true,
	"vg3": true, "gw6": true, "eo5": true, "dg4": true,
	"zq7": true, "so2": true, "pw5": true,
}

func (t *Tester) Handles(slug string) bool { return handledSlugs[slug] }

func (t *Tester) RunCase(ctx context.Context, env runner.ExecEnv, tc progress.TestCase, out io.Writer) (bool, error) {
	log := common.NewLogger(tc, out)
	log.Info("Running tests for %s", tc.Title)
	workDir := common.TempWorkDir(tc.Slug)
	defer func() { _ = env.RemoveDir(context.WithoutCancel(ctx), workDir) }()

	var (
		ok  bool
		err error
	)
	switch tc.Slug {
	case "js8":
		ok, err = t.testJS8(ctx, env, log, workDir)
	case "aj3":
		ok, err = t.testAJ3(ctx, env, log, workDir)
	case "pq3":
		ok, err = t.testPQ3(ctx, env, log, workDir)
	case "uu0":
		ok, err = t.testUU0(ctx, env, log, workDir)
	case "vg3":
		ok, err = t.testVG3(ctx, env, log, workDir)
	case "gw6":
		ok, err = t.testGW6(ctx, env, log, workDir)
	case "eo5":
		ok, err = t.testEO5(ctx, env, log, workDir)
	case "dg4":
		ok, err = t.testDG4(ctx, env, log, workDir)
	case "zq7":
		ok, err = t.testZQ7(ctx, env, log, workDir)
	case "so2":
		ok, err = t.testSO2(ctx, env, log, workDir)
	case "pw5":
		ok, err = t.testPW5(ctx, env, log, workDir)
	default:
		return false, fmt.Errorf("unknown tokenizer stage %q", tc.Slug)
	}
	if err != nil {
		return false, err
	}
	if ok {
		log.Pass()
	}
	return ok, nil
}

func (t *Tester) loadGPT2() (*GPT2Vocab, error) {
	if t.gpt2 != nil {
		return t.gpt2, nil
	}
	v, err := LoadGPT2Vocab(t.assets.GPT2VocabHost)
	if err != nil {
		return nil, fmt.Errorf("loading GPT-2 vocab: %w", err)
	}
	t.gpt2 = v
	return v, nil
}

func (t *Tester) loadCL100K() (*TiktokenVocab, error) {
	if t.cl100k != nil {
		return t.cl100k, nil
	}
	v, err := LoadTiktokenRanks(t.assets.CL100KHost)
	if err != nil {
		return nil, fmt.Errorf("loading cl100k_base.tiktoken: %w", err)
	}
	t.cl100k = v
	return v, nil
}

func (t *Tester) linkGPT2Vocab(ctx context.Context, env runner.ExecEnv, workDir string) error {
	if err := env.Symlink(ctx, path.Join(t.assets.GPT2VocabContainer, "vocab.json"), path.Join(workDir, "gpt2/vocab.json")); err != nil {
		return err
	}
	return env.Symlink(ctx, path.Join(t.assets.GPT2VocabContainer, "merges.txt"), path.Join(workDir, "gpt2/merges.txt"))
}

// Stage js8: Decode with GPT-2 vocab
func (t *Tester) testJS8(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	// 1. Hand-sized synthetic vocab directory.
	miniVocab := map[string]int{"Hi": 0, "Ġ!": 1, "Ċ": 2}
	vb, _ := json.Marshal(miniVocab)
	if err := env.PutFiles(ctx, workDir, map[string][]byte{
		"mini/vocab.json": vb,
		"mini/merges.txt": []byte("#version: 0.2\n"),
		"ids.json":        []byte("[0, 1, 2]"),
	}); err != nil {
		return false, err
	}
	got, _, ok, err := common.RunJSON[string](ctx, env, log, workDir, nil, 15*time.Second, "decode", "ids.json", "--vocab", "mini")
	if err != nil || !ok {
		return false, err
	}
	if want := "Hi !\n"; got != want {
		log.Fail("Expected %q, got %q", want, got)
		return false, nil
	}

	// 2. Real GPT-2 vocabulary cases.
	v, err := t.loadGPT2()
	if err != nil {
		return false, err
	}
	if err := t.linkGPT2Vocab(ctx, env, workDir); err != nil {
		return false, err
	}
	hindiIDs, err := v.Encode("नमस्ते दुनिया")
	if err != nil {
		return false, err
	}
	cases := []struct {
		name string
		ids  []int
		want string
	}{
		{"Hello world", []int{15496, 995}, "Hello world"},
		{"split multi-byte emoji 👋", []int{41840, 233}, "👋"},
		{"leading space and double newline", []int{18435, 198, 198, 6894}, " Hello\n\nworld"},
		{"Hindi sentence", hindiIDs, "नमस्ते दुनिया"},
		{"empty list", []int{}, ""},
		{"truncated 4-byte emoji", []int{41840}, "\uFFFD"},
	}
	for _, tc := range cases {
		log.Info("Testing %s", tc.name)
		idJSON, _ := json.Marshal(tc.ids)
		if err := env.PutFiles(ctx, workDir, map[string][]byte{"ids.json": idJSON}); err != nil {
			return false, err
		}
		got, _, ok, err := common.RunJSON[string](ctx, env, log, workDir, nil, 15*time.Second, "decode", "ids.json", "--vocab", "gpt2")
		if err != nil || !ok {
			return false, err
		}
		if got != tc.want {
			log.Fail("Case %q: expected %q, got %q", tc.name, tc.want, got)
			return false, nil
		}
	}
	return true, nil
}

// Stage aj3: Encode special tokens
func (t *Tester) testAJ3(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	v, err := t.loadGPT2()
	if err != nil {
		return false, err
	}
	if err := t.linkGPT2Vocab(ctx, env, workDir); err != nil {
		return false, err
	}
	cases := []struct {
		name     string
		text     string
		specials map[string]int
	}{
		{"worked example", "Hello<|endoftext|> world", map[string]int{"<|endoftext|>": 50256}},
		{"overlapping prefixes (longest first)", "<|im_start|>hi<|im|>", map[string]int{"<|im|>": 50257, "<|im_start|>": 50258}},
		{"adjacent and boundary specials", "<|endoftext|><|endoftext|>Hello<|endoftext|>", map[string]int{"<|endoftext|>": 50256}},
		{"near-miss literal", "Hello <|endoftex world", map[string]int{"<|endoftext|>": 50256}},
		{"empty specials map", "Hello world", map[string]int{}},
		{"pretokenization boundary reset", "don<|endoftext|>'t", map[string]int{"<|endoftext|>": 50256}},
	}
	for _, tc := range cases {
		log.Info("Testing %s", tc.name)
		want, err := v.EncodeWithSpecials(tc.text, tc.specials, "allow")
		if err != nil {
			return false, err
		}
		spJSON, _ := json.Marshal(tc.specials)
		if err := env.PutFiles(ctx, workDir, map[string][]byte{
			"text.txt":      []byte(tc.text),
			"specials.json": spJSON,
		}); err != nil {
			return false, err
		}
		got, _, ok, err := common.RunJSON[[]int](ctx, env, log, workDir, nil, 15*time.Second,
			"encode", "text.txt", "--vocab", "gpt2", "--special-tokens", "specials.json")
		if err != nil || !ok {
			return false, err
		}
		if !equalInts(got, want) {
			log.Fail("Case %q: expected %v, got %v", tc.name, want, got)
			return false, nil
		}
	}
	return true, nil
}

// Stage pq3: Decode special tokens
func (t *Tester) testPQ3(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	v, err := t.loadGPT2()
	if err != nil {
		return false, err
	}
	if err := t.linkGPT2Vocab(ctx, env, workDir); err != nil {
		return false, err
	}
	cases := []struct {
		name     string
		ids      []int
		specials map[string]int
		want     string
	}{
		{"worked example", []int{15496, 50256, 995}, map[string]int{"<|endoftext|>": 50256}, "Hello<|endoftext|> world"},
		{"consecutive and custom specials", []int{50257, 15496, 50258, 50256}, map[string]int{"<|endoftext|>": 50256, "<|system|>": 50257, "<|end|>": 50258}, "<|system|>Hello<|end|><|endoftext|>"},
		{"split UTF-8 flushed at special boundary", []int{41840, 50256, 233}, map[string]int{"<|endoftext|>": 50256}, "\uFFFD<|endoftext|>\uFFFD"},
		{"valid emoji before special", []int{41840, 233, 50256}, map[string]int{"<|endoftext|>": 50256}, "👋<|endoftext|>"},
	}
	for _, tc := range cases {
		log.Info("Testing %s", tc.name)
		// Sanity-check against oracle.
		inv := invertSpecials(tc.specials)
		oracleWant, err := v.Decode(tc.ids, inv)
		if err != nil {
			return false, err
		}
		if oracleWant != tc.want {
			return false, fmt.Errorf("oracle mismatch on %s: %q vs %q", tc.name, oracleWant, tc.want)
		}
		idJSON, _ := json.Marshal(tc.ids)
		spJSON, _ := json.Marshal(tc.specials)
		if err := env.PutFiles(ctx, workDir, map[string][]byte{
			"ids.json":      idJSON,
			"specials.json": spJSON,
		}); err != nil {
			return false, err
		}
		got, _, ok, err := common.RunJSON[string](ctx, env, log, workDir, nil, 15*time.Second,
			"decode", "ids.json", "--vocab", "gpt2", "--special-tokens", "specials.json")
		if err != nil || !ok {
			return false, err
		}
		if got != tc.want {
			log.Fail("Case %q: expected %q, got %q", tc.name, tc.want, got)
			return false, nil
		}
	}
	return true, nil
}

// Stage uu0: Reject disallowed special tokens
func (t *Tester) testUU0(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	v, err := t.loadGPT2()
	if err != nil {
		return false, err
	}
	if err := t.linkGPT2Vocab(ctx, env, workDir); err != nil {
		return false, err
	}
	specials := map[string]int{"<|endoftext|>": 50256, "<|system|>": 50257}
	spJSON, _ := json.Marshal(specials)

	// 1. Disallowed "all" with special token present -> must fail non-zero, empty stdout, stderr names token.
	log.Info("Testing --disallowed-special all rejects <|endoftext|>")
	if err := env.PutFiles(ctx, workDir, map[string][]byte{
		"text.txt":      []byte("Hello<|endoftext|>world"),
		"specials.json": spJSON,
	}); err != nil {
		return false, err
	}
	args := []string{"encode", "text.txt", "--vocab", "gpt2", "--special-tokens", "specials.json", "--disallowed-special", "all"}
	log.Info("$ %s", common.FormatCmd(args...))
	res, err := env.Run(ctx, workDir, nil, args...)
	log.ProgramLogs(res.Stderr)
	if err != nil {
		return false, err
	}
	if res.ExitCode == 0 {
		log.Fail("Expected non-zero exit code when disallowed special token appears, got 0 (stdout: %s)", common.Truncate(strings.TrimSpace(string(res.Stdout)), 200))
		return false, nil
	}
	if strings.TrimSpace(string(res.Stdout)) != "" {
		log.Fail("Expected empty stdout on error, got %q", common.Truncate(strings.TrimSpace(string(res.Stdout)), 200))
		return false, nil
	}
	if !strings.Contains(string(res.Stderr), "<|endoftext|>") {
		log.Fail("Expected stderr to mention offending special token <|endoftext|>")
		return false, nil
	}

	// 2. Disallowed "all" with clean text -> succeeds normally.
	log.Info("Testing --disallowed-special all accepts ordinary text")
	if err := env.PutFiles(ctx, workDir, map[string][]byte{"text.txt": []byte("Hello world")}); err != nil {
		return false, err
	}
	got, _, ok, err := common.RunJSON[[]int](ctx, env, log, workDir, nil, 15*time.Second, args...)
	if err != nil || !ok {
		return false, err
	}
	if want := []int{15496, 995}; !equalInts(got, want) {
		log.Fail("Expected %v, got %v", want, got)
		return false, nil
	}

	// 3. Disallowed "none" -> encodes special token as ordinary text.
	log.Info("Testing --disallowed-special none encodes <|endoftext|> as ordinary text")
	literalText := "Hello<|endoftext|>"
	wantLiteral, err := v.Encode(literalText)
	if err != nil {
		return false, err
	}
	if err := env.PutFiles(ctx, workDir, map[string][]byte{"text.txt": []byte(literalText)}); err != nil {
		return false, err
	}
	got, _, ok, err = common.RunJSON[[]int](ctx, env, log, workDir, nil, 15*time.Second,
		"encode", "text.txt", "--vocab", "gpt2", "--special-tokens", "specials.json", "--disallowed-special", "none")
	if err != nil || !ok {
		return false, err
	}
	if !equalInts(got, wantLiteral) {
		log.Fail("Expected literal BPE encoding %v, got %v", wantLiteral, got)
		return false, nil
	}

	// 4. Disallowed "allow" -> emits special token ID.
	log.Info("Testing --disallowed-special allow emits special token ID")
	got, _, ok, err = common.RunJSON[[]int](ctx, env, log, workDir, nil, 15*time.Second,
		"encode", "text.txt", "--vocab", "gpt2", "--special-tokens", "specials.json", "--disallowed-special", "allow")
	if err != nil || !ok {
		return false, err
	}
	if want := []int{15496, 50256}; !equalInts(got, want) {
		log.Fail("Expected %v, got %v", want, got)
		return false, nil
	}
	return true, nil
}

// Stage vg3: Decode a .tiktoken ranks file
func (t *Tester) testVG3(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	ranks := strings.Join([]string{
		tikLine([]byte("!"), 0),
		tikLine([]byte("Hello"), 9906),
		tikLine([]byte(" world"), 1917),
		tikLine([]byte{240, 159, 145}, 40000),
		tikLine([]byte{139}, 40001),
		tikLine([]byte{255}, 40002),
	}, "\n") + "\n"

	cases := []struct {
		name string
		ids  []int
		want string
	}{
		{"worked example", []int{9906, 1917}, "Hello world"},
		{"split multi-byte emoji 👋", []int{40000, 40001}, "👋"},
		{"truncated emoji + invalid byte", []int{40000, 40002}, "\uFFFD\uFFFD"},
		{"empty list", []int{}, ""},
	}
	for _, tc := range cases {
		log.Info("Testing %s", tc.name)
		idJSON, _ := json.Marshal(tc.ids)
		if err := env.PutFiles(ctx, workDir, map[string][]byte{
			"vocab.tiktoken": []byte(ranks),
			"ids.json":       idJSON,
		}); err != nil {
			return false, err
		}
		got, _, ok, err := common.RunJSON[string](ctx, env, log, workDir, nil, 15*time.Second,
			"decode", "ids.json", "--ranks", "vocab.tiktoken")
		if err != nil || !ok {
			return false, err
		}
		if got != tc.want {
			log.Fail("Case %q: expected %q, got %q", tc.name, tc.want, got)
			return false, nil
		}
	}
	return true, nil
}

// Stage gw6: Encode from token ranks
func (t *Tester) testGW6(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	// 1. Worked example from stage description.
	workedRanks := strings.Join([]string{
		tikLine([]byte("a"), 0),
		tikLine([]byte("b"), 1),
		tikLine([]byte("c"), 2),
		tikLine([]byte("ab"), 3),
		tikLine([]byte("bc"), 4),
		tikLine([]byte("abc"), 5),
	}, "\n") + "\n"

	// 2. Competing ranks: "ba" (3) outranks "ab" (4); "aa" (5).
	competeRanks := strings.Join([]string{
		tikLine([]byte("a"), 0),
		tikLine([]byte("b"), 1),
		tikLine([]byte("ba"), 3),
		tikLine([]byte("ab"), 4),
		tikLine([]byte("aa"), 5),
	}, "\n") + "\n"

	// 3. Multi-byte UTF-8 ranks.
	wave := []byte("👋")
	utf8Ranks := strings.Join([]string{
		tikLine(wave[0:1], 10),
		tikLine(wave[1:2], 11),
		tikLine(wave[2:3], 12),
		tikLine(wave[3:4], 13),
		tikLine(wave[0:2], 20),
		tikLine(wave[2:4], 21),
		tikLine(wave[0:4], 22),
	}, "\n") + "\n"

	cases := []struct {
		name  string
		ranks string
		text  string
		want  []int
	}{
		{"worked example abc", workedRanks, "abc", []int{5}},
		{"competing ranks ababa", competeRanks, "ababa", []int{0, 3, 3}},
		{"left-to-right non-overlapping aaa", competeRanks, "aaa", []int{5, 0}},
		{"multi-byte UTF-8 wave", utf8Ranks, "👋", []int{22}},
		{"empty text", workedRanks, "", []int{}},
	}
	for _, tc := range cases {
		log.Info("Testing %s", tc.name)
		if err := env.PutFiles(ctx, workDir, map[string][]byte{
			"vocab.tiktoken": []byte(tc.ranks),
			"text.txt":       []byte(tc.text),
		}); err != nil {
			return false, err
		}
		got, _, ok, err := common.RunJSON[[]int](ctx, env, log, workDir, nil, 15*time.Second,
			"encode", "text.txt", "--ranks", "vocab.tiktoken")
		if err != nil || !ok {
			return false, err
		}
		if !equalInts(got, tc.want) {
			log.Fail("Case %q: expected %v, got %v", tc.name, tc.want, got)
			return false, nil
		}
	}
	return true, nil
}

// Stage eo5: Split like GPT-4 (cl100k_base)
func (t *Tester) testEO5(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	// Build a self-contained ranks file with all 256 single bytes plus multi-byte
	// tokens crafted to expose any chunk-boundary error vs cl100k_base.
	var lines []string
	for b := 0; b < 256; b++ {
		lines = append(lines, tikLine([]byte{byte(b)}, b))
	}
	extras := []string{
		" 1", "19", "199", "99", "1999",
		"'T", "'t", "DON", "DO", "N'",
		".b", ".ba", ".bar", "fo", "foo", "o.",
		"  ", "   ", "    ", " d", " de", " def", " f",
		"()", "():", "():\n", "\r\n", "a\r",
	}
	for i, s := range extras {
		lines = append(lines, tikLine([]byte(s), 256+i))
	}
	ranksBytes := []byte(strings.Join(lines, "\n") + "\n")
	v, err := ParseTiktokenRanks(ranksBytes)
	if err != nil {
		return false, err
	}

	cases := []struct {
		name string
		text string
	}{
		{"space + 4 digits ( 1999)", " 1999"},
		{"uppercase contraction DON'T", "DON'T"},
		{"dot-prefixed word foo.bar", "foo.bar"},
		{"indented Python code", "    def f():\n"},
		{"CRLF line ending", "a\r\nb"},
		{"Hindi Devanagari", "हिंदी"},
	}
	for _, tc := range cases {
		log.Info("Testing %s", tc.name)
		want, err := v.EncodeCL100K(tc.text)
		if err != nil {
			return false, err
		}
		if err := env.PutFiles(ctx, workDir, map[string][]byte{
			"vocab.tiktoken": ranksBytes,
			"text.txt":       []byte(tc.text),
		}); err != nil {
			return false, err
		}
		got, _, ok, err := common.RunJSON[[]int](ctx, env, log, workDir, nil, 15*time.Second,
			"encode", "text.txt", "--ranks", "vocab.tiktoken", "--pretokenize", "cl100k_base")
		if err != nil || !ok {
			return false, err
		}
		if !equalInts(got, want) {
			log.Fail("Case %q: expected %v, got %v", tc.name, want, got)
			return false, nil
		}
	}
	return true, nil
}

// Stage dg4: Match GPT-4 (cl100k_base)
func (t *Tester) testDG4(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	v, err := t.loadCL100K()
	if err != nil {
		return false, err
	}
	if err := env.Symlink(ctx, path.Join(t.assets.CL100KContainer, "cl100k_base.tiktoken"), path.Join(workDir, "cl100k_base.tiktoken")); err != nil {
		return false, err
	}
	cases := []struct {
		name string
		text string
	}{
		{"Hello world", "Hello world"},
		{"numbers 1999 + 2026", " 1999 + 2026"},
		{"strawberry strawberry", "strawberry strawberry"},
		{"uppercase contraction DON'T stop!", "DON'T stop!"},
		{"indented Python code", "    def add(a, b):\n        return a + b\n"},
		{"Hindi + emoji", "नमस्ते 👋 world"},
	}
	for _, tc := range cases {
		log.Info("Testing cl100k_base encode+decode: %s", tc.name)
		wantIDs, err := v.EncodeCL100K(tc.text)
		if err != nil {
			return false, err
		}
		if err := env.PutFiles(ctx, workDir, map[string][]byte{"text.txt": []byte(tc.text)}); err != nil {
			return false, err
		}
		gotIDs, _, ok, err := common.RunJSON[[]int](ctx, env, log, workDir, nil, 30*time.Second,
			"encode", "text.txt", "--ranks", "cl100k_base.tiktoken", "--pretokenize", "cl100k_base")
		if err != nil || !ok {
			return false, err
		}
		if !equalInts(gotIDs, wantIDs) {
			log.Fail("Encode %q: expected %v, got %v", tc.name, wantIDs, gotIDs)
			return false, nil
		}

		idJSON, _ := json.Marshal(wantIDs)
		if err := env.PutFiles(ctx, workDir, map[string][]byte{"ids.json": idJSON}); err != nil {
			return false, err
		}
		gotText, _, ok, err := common.RunJSON[string](ctx, env, log, workDir, nil, 30*time.Second,
			"decode", "ids.json", "--ranks", "cl100k_base.tiktoken")
		if err != nil || !ok {
			return false, err
		}
		if gotText != tc.text {
			log.Fail("Decode %q: expected %q, got %q", tc.name, tc.text, gotText)
			return false, nil
		}
	}
	return true, nil
}

// Stage zq7: Pre-tokenized BPE training
func (t *Tester) testZQ7(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	cases := []struct {
		name      string
		corpus    string
		numMerges int
	}{
		{"worked example dog. dog! dog?", "dog. dog! dog?", 3},
		{"to the top of the tree", "to the top of the tree", 5},
		{"early stop when no pairs remain", "a b c", 5},
		{"multilingual corpus", "hola hola mundo! नमस्ते नमस्ते hello hello", 8},
	}
	for _, tc := range cases {
		log.Info("Testing %s", tc.name)
		want, err := TrainPretokenized(tc.corpus, tc.numMerges)
		if err != nil {
			return false, err
		}
		if err := env.PutFiles(ctx, workDir, map[string][]byte{"corpus.txt": []byte(tc.corpus)}); err != nil {
			return false, err
		}
		got, _, ok, err := common.RunJSON[[][2]int](ctx, env, log, workDir, nil, 15*time.Second,
			"train", "corpus.txt", "--num-merges", fmt.Sprintf("%d", tc.numMerges), "--pretokenize", "gpt2")
		if err != nil || !ok {
			return false, err
		}
		if !reflect.DeepEqual(got, want) && !(len(got) == 0 && len(want) == 0) {
			log.Fail("Case %q: expected %v, got %v", tc.name, want, got)
			return false, nil
		}
	}
	return true, nil
}

// Stage so2: Compare token counts across languages
func (t *Tester) testSO2(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	v, err := t.loadGPT2()
	if err != nil {
		return false, err
	}
	if err := t.linkGPT2Vocab(ctx, env, workDir); err != nil {
		return false, err
	}
	hindiText := "नमस्ते दुनिया, यह एक परीक्षण है।"
	hindiMerges, err := TrainPretokenized(hindiText+" "+hindiText+" "+hindiText, 12)
	if err != nil {
		return false, err
	}
	hindiMergesJSON, _ := json.Marshal(hindiMerges)
	if err := env.PutFiles(ctx, workDir, map[string][]byte{"hindi_merges.json": hindiMergesJSON}); err != nil {
		return false, err
	}

	type testCase struct {
		name string
		text string
		args []string
		want Stats
	}
	var cases []testCase

	for _, item := range []struct{ name, text string }{
		{"English with GPT-2", "to the top of the tree"},
		{"Hindi with GPT-2", hindiText},
		{"Emoji with GPT-2", "hi 👋"},
		{"Empty with GPT-2", ""},
	} {
		ids, err := v.Encode(item.text)
		if err != nil {
			return false, err
		}
		cases = append(cases, testCase{
			name: item.name,
			text: item.text,
			args: []string{"stats", "text.txt", "--vocab", "gpt2"},
			want: ComputeStats(item.text, len(ids)),
		})
	}
	customIDs, err := EncodeMerges(hindiText, hindiMerges, true)
	if err != nil {
		return false, err
	}
	cases = append(cases, testCase{
		name: "Hindi with custom trained merges",
		text: hindiText,
		args: []string{"stats", "text.txt", "--merges", "hindi_merges.json", "--pretokenize", "gpt2"},
		want: ComputeStats(hindiText, len(customIDs)),
	})

	for _, tc := range cases {
		log.Info("Testing %s", tc.name)
		if err := env.PutFiles(ctx, workDir, map[string][]byte{"text.txt": []byte(tc.text)}); err != nil {
			return false, err
		}
		got, _, ok, err := common.RunJSON[Stats](ctx, env, log, workDir, nil, 15*time.Second, tc.args...)
		if err != nil || !ok {
			return false, err
		}
		if got.Bytes != tc.want.Bytes || got.Chars != tc.want.Chars || got.Tokens != tc.want.Tokens || math.Abs(got.BytesPerToken-tc.want.BytesPerToken) > 1e-4 {
			log.Fail("Case %q: expected %+v, got %+v", tc.name, tc.want, got)
			return false, nil
		}
	}
	return true, nil
}

// Stage pw5: Fast BPE encoding
func (t *Tester) testPW5(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	v, err := t.loadGPT2()
	if err != nil {
		return false, err
	}
	if err := t.linkGPT2Vocab(ctx, env, workDir); err != nil {
		return false, err
	}

	// 1. ~100 KB realistic document with GPT-2's 50,000 merges.
	para := "The quick brown fox jumps over the lazy dog. In 1999, Python and Go programs processed tokens rapidly!\n" +
		"def encode_chunk(text):\n    return [ord(c) for c in text]\n"
	doc := strings.Repeat(para, 650) // ~105 KB
	wantDoc, err := v.Encode(doc)
	if err != nil {
		return false, err
	}
	log.Info("Testing ~100 KB document with GPT-2 vocab (budget: 5s)")
	if err := env.PutFiles(ctx, workDir, map[string][]byte{"large.txt": []byte(doc)}); err != nil {
		return false, err
	}
	gotDoc, dur1, ok, err := common.RunJSON[[]int](ctx, env, log, workDir, nil, 5*time.Second,
		"encode", "large.txt", "--vocab", "gpt2")
	if err != nil || !ok {
		return false, err
	}
	if !equalInts(gotDoc, wantDoc) {
		log.Fail("Large document mismatch: expected %d tokens, got %d tokens", len(wantDoc), len(gotDoc))
		return false, nil
	}
	log.Info("Encoded %d bytes into %d tokens in %s", len(doc), len(gotDoc), dur1.Round(time.Millisecond))

	// 2. Single 20,000-letter chunk (no spaces -> chunk caching cannot help).
	longChunk := strings.Repeat("abababac", 2500) // 20,000 ASCII letters, single chunk
	merges := [][2]int{
		{'a', 'b'}, // 256
		{256, 256}, // 257 ("abab")
		{257, 256}, // 258 ("ababab")
		{258, 'a'}, // 259 ("abababa")
		{259, 'c'}, // 260 ("abababac")
		{260, 260}, // 261
		{261, 261}, // 262
	}
	wantLong, err := EncodeMerges(longChunk, merges, true)
	if err != nil {
		return false, err
	}
	mergesJSON, _ := json.Marshal(merges)
	log.Info("Testing 20,000-byte single chunk (budget: 5s)")
	if err := env.PutFiles(ctx, workDir, map[string][]byte{
		"long_chunk.txt": []byte(longChunk),
		"merges.json":    mergesJSON,
	}); err != nil {
		return false, err
	}
	gotLong, dur2, ok, err := common.RunJSON[[]int](ctx, env, log, workDir, nil, 5*time.Second,
		"encode", "long_chunk.txt", "--merges", "merges.json", "--pretokenize", "gpt2")
	if err != nil || !ok {
		return false, err
	}
	if !equalInts(gotLong, wantLong) {
		log.Fail("Long chunk mismatch: expected %d tokens, got %d tokens", len(wantLong), len(gotLong))
		return false, nil
	}
	log.Info("Encoded 20,000-byte chunk into %d tokens in %s", len(gotLong), dur2.Round(time.Millisecond))
	return true, nil
}

func tikLine(raw []byte, rank int) string {
	return fmt.Sprintf("%s %d", base64.StdEncoding.EncodeToString(raw), rank)
}

func invertSpecials(m map[string]int) map[int]string {
	inv := make(map[int]string, len(m))
	for k, v := range m {
		inv[v] = k
	}
	return inv
}

func equalInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
