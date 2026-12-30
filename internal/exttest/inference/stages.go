package inference

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"path"
	"reflect"
	"strings"
	"time"

	"craft/internal/exttest/common"
	"craft/internal/exttest/tokenizer"
	"craft/internal/progress"
	"craft/internal/runner"
)

// Tester implements runner.LocalTester for craft's inference-engine extensions.
type Tester struct {
	assets common.Assets
	gpt2   *tokenizer.GPT2Vocab
}

// NewTester creates a LocalTester for inference-engine extensions.
func NewTester(assets common.Assets) *Tester {
	return &Tester{assets: assets}
}

var handledSlugs = map[string]bool{
	"gw0": true, "vq5": true,
	"gn7": true, "rv6": true, "ut0": true,
	"ko9": true, "du4": true,
	"ok5": true, "ag0": true,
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
	case "gw0":
		ok, err = t.testGW0(ctx, env, log, workDir)
	case "vq5":
		ok, err = t.testVQ5(ctx, env, log, workDir)
	case "gn7":
		ok, err = t.testGN7(ctx, env, log, workDir)
	case "rv6":
		ok, err = t.testRV6(ctx, env, log, workDir)
	case "ut0":
		ok, err = t.testUT0(ctx, env, log, workDir)
	case "ko9":
		ok, err = t.testKO9(ctx, env, log, workDir)
	case "du4":
		ok, err = t.testDU4(ctx, env, log, workDir)
	case "ok5":
		ok, err = t.testOK5(ctx, env, log, workDir)
	case "ag0":
		ok, err = t.testAG0(ctx, env, log, workDir)
	default:
		return false, fmt.Errorf("unknown inference-engine stage %q", tc.Slug)
	}
	if err != nil {
		return false, err
	}
	if ok {
		log.Pass()
	}
	return ok, nil
}

func (t *Tester) loadGPT2Vocab() (*tokenizer.GPT2Vocab, error) {
	if t.gpt2 != nil {
		return t.gpt2, nil
	}
	v, err := tokenizer.LoadGPT2Vocab(t.assets.GPT2VocabHost)
	if err != nil {
		return nil, fmt.Errorf("loading GPT-2 vocab: %w", err)
	}
	t.gpt2 = v
	return v, nil
}

func (t *Tester) linkGPT2Vocab(ctx context.Context, env runner.ExecEnv, workDir string) error {
	if err := env.Symlink(ctx, path.Join(t.assets.GPT2VocabContainer, "vocab.json"), path.Join(workDir, "gpt2/vocab.json")); err != nil {
		return err
	}
	return env.Symlink(ctx, path.Join(t.assets.GPT2VocabContainer, "merges.txt"), path.Join(workDir, "gpt2/merges.txt"))
}

// Stage gw0: Stop on an end-of-sequence token
func (t *Tester) testGW0(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	cfg := Config{NEmbd: 4, NHead: 2, NLayer: 2, NPositions: 16, VocabSize: 6}
	m := findModelWithVariedOutput(cfg, []int{0, 1}, 5)
	modelBytes, err := WriteSafetensors(m.ToTensors())
	if err != nil {
		return false, err
	}
	cfgJSON, _ := json.Marshal(cfg)
	prompt := []int{0, 1}
	idsJSON, _ := json.Marshal(prompt)
	full := m.Generate(prompt, TokensSpec{Count: 5}, nil)

	// 1. Stop mid-sequence at full[2].
	stopMid := full[2]
	// Ensure stopMid != full[0] and stopMid != full[1] so we genuinely stop at index 2.
	stopIdx := 2
	for i := 0; i < stopIdx; i++ {
		if full[i] == stopMid {
			stopIdx = i
			break
		}
	}
	// Pick a token that appears after step 0 for mid-sequence stop.
	for i := 1; i < len(full); i++ {
		firstOcc := true
		for j := 0; j < i; j++ {
			if full[j] == full[i] {
				firstOcc = false
				break
			}
		}
		if firstOcc {
			stopMid = full[i]
			stopIdx = i
			break
		}
	}
	wantMid := full[:stopIdx]

	// Find a token ID never generated in full, for the "never hits stop" case.
	neverHit := -1
	for cand := 0; cand < cfg.VocabSize; cand++ {
		seen := false
		for _, id := range full {
			if id == cand {
				seen = true
				break
			}
		}
		if !seen {
			neverHit = cand
			break
		}
	}

	// Sampled run hitting stop token at step 1.
	temp, topP := 1.0, 1.0
	sampleRands := []float64{0.15, 0.85, 0.40, 0.60}
	sampledFull := m.Generate(prompt, TokensSpec{Count: 4, Temperature: &temp, TopP: &topP}, sampleRands)
	stopSample := sampledFull[1]
	wantSample := sampledFull[:1]
	if sampledFull[0] == stopSample {
		wantSample = []int{}
	}

	type subcase struct {
		name  string
		spec  TokensSpec
		stdin []byte
		want  []int
	}
	stopFirst := full[0]
	cases := []subcase{
		{"stop mid-sequence", TokensSpec{Count: 5, StopTokenID: &stopMid}, nil, wantMid},
		{"stop on very first token", TokensSpec{Count: 5, StopTokenID: &stopFirst}, nil, []int{}},
		{"stop token never generated", TokensSpec{Count: 5, StopTokenID: &neverHit}, nil, full},
		{"sampled stop before count", TokensSpec{Count: 4, Temperature: &temp, TopP: &topP, StopTokenID: &stopSample}, formatFloats(sampleRands), wantSample},
	}

	for _, tc := range cases {
		log.Info("Testing %s", tc.name)
		tokJSON, _ := json.Marshal(tc.spec)
		if err := env.PutFiles(ctx, workDir, map[string][]byte{
			"model.safetensors": modelBytes,
			"config.json":       cfgJSON,
			"ids.json":          idsJSON,
			"tokens.json":       tokJSON,
		}); err != nil {
			return false, err
		}
		got, _, ok, err := common.RunJSON[[]int](ctx, env, log, workDir, tc.stdin, 20*time.Second,
			"generate", "model.safetensors", "config.json", "ids.json", "tokens.json")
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

type streamToken struct {
	TokenID int `json:"token_id"`
}

// Stage vq5: Stream tokens as they are generated
func (t *Tester) testVQ5(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	cfg := Config{NEmbd: 4, NHead: 2, NLayer: 2, NPositions: 16, VocabSize: 6}
	m := findModelWithVariedOutput(cfg, []int{0, 1}, 4)
	modelBytes, err := WriteSafetensors(m.ToTensors())
	if err != nil {
		return false, err
	}
	cfgJSON, _ := json.Marshal(cfg)
	prompt := []int{0, 1}
	idsJSON, _ := json.Marshal(prompt)

	// 1. Greedy streaming NDJSON.
	log.Info("Testing greedy --stream NDJSON output")
	wantGreedy := m.Generate(prompt, TokensSpec{Count: 4}, nil)
	tokJSON, _ := json.Marshal(TokensSpec{Count: 4})
	if err := env.PutFiles(ctx, workDir, map[string][]byte{
		"model.safetensors": modelBytes,
		"config.json":       cfgJSON,
		"ids.json":          idsJSON,
		"tokens.json":       tokJSON,
	}); err != nil {
		return false, err
	}
	args := []string{"generate", "model.safetensors", "config.json", "ids.json", "tokens.json", "--stream"}
	log.Info("$ %s", common.FormatCmd(args...))
	res, err := env.Run(ctx, workDir, nil, args...)
	log.ProgramLogs(res.Stderr)
	if err != nil {
		return false, err
	}
	if res.ExitCode != 0 {
		log.Fail("Expected exit code 0, got %d", res.ExitCode)
		return false, nil
	}
	gotIDs, ok := parseNDJSONTokens(res.Stdout, log)
	if !ok {
		return false, nil
	}
	if !equalInts(gotIDs, wantGreedy) {
		log.Fail("Greedy stream: expected %v, got %v", wantGreedy, gotIDs)
		return false, nil
	}

	// 2. Interactive lockstep streaming (sampling): feed 1 random number, wait for 1 flushed token line.
	log.Info("Testing interactive lockstep --stream flushing")
	temp, topP := 1.0, 1.0
	rands := []float64{0.12, 0.78, 0.45}
	wantSampled := m.Generate(prompt, TokensSpec{Count: 3, Temperature: &temp, TopP: &topP}, rands)
	tokSampleJSON, _ := json.Marshal(TokensSpec{Count: 3, Temperature: &temp, TopP: &topP})
	if err := env.PutFiles(ctx, workDir, map[string][]byte{"tokens.json": tokSampleJSON}); err != nil {
		return false, err
	}
	log.Info("$ %s (interactive stdin)", common.FormatCmd(args...))
	proc, err := env.Start(ctx, workDir, args...)
	if err != nil {
		return false, err
	}
	var stderrBuf bytes.Buffer
	stderrDone := make(chan struct{})
	go func() {
		_, _ = io.Copy(&stderrBuf, proc.Stderr())
		close(stderrDone)
	}()

	type lineRes struct {
		line string
		err  error
	}
	lineCh := make(chan lineRes, 16)
	go func() {
		sc := bufio.NewScanner(proc.Stdout())
		for sc.Scan() {
			lineCh <- lineRes{line: sc.Text()}
		}
		if err := sc.Err(); err != nil {
			lineCh <- lineRes{err: err}
		}
		close(lineCh)
	}()

	for step, r := range rands {
		if _, err := fmt.Fprintf(proc.Stdin(), "%.4f\n", r); err != nil {
			_ = proc.Kill()
			<-stderrDone
			log.ProgramLogs(stderrBuf.Bytes())
			log.Fail("Failed writing random number %d to stdin: %v", step+1, err)
			return false, nil
		}
		select {
		case lr, open := <-lineCh:
			if !open {
				_ = proc.Kill()
				<-stderrDone
				log.ProgramLogs(stderrBuf.Bytes())
				log.Fail("Program exited before streaming token %d of %d", step+1, len(rands))
				return false, nil
			}
			if lr.err != nil {
				_ = proc.Kill()
				<-stderrDone
				log.ProgramLogs(stderrBuf.Bytes())
				return false, lr.err
			}
			var st streamToken
			if err := json.Unmarshal([]byte(strings.TrimSpace(lr.line)), &st); err != nil {
				_ = proc.Kill()
				<-stderrDone
				log.ProgramLogs(stderrBuf.Bytes())
				log.Fail("Token %d: invalid NDJSON line %q: %v", step+1, lr.line, err)
				return false, nil
			}
			if st.TokenID != wantSampled[step] {
				_ = proc.Kill()
				<-stderrDone
				log.ProgramLogs(stderrBuf.Bytes())
				log.Fail("Token %d: expected token_id %d, got %d", step+1, wantSampled[step], st.TokenID)
				return false, nil
			}
		case <-time.After(8 * time.Second):
			_ = proc.Kill()
			<-stderrDone
			log.ProgramLogs(stderrBuf.Bytes())
			log.Fail("Timed out waiting for streamed token %d before stdin closed — read stdin one line per step and flush stdout after each token", step+1)
			return false, nil
		case <-ctx.Done():
			_ = proc.Kill()
			return false, ctx.Err()
		}
	}
	_ = proc.Stdin().Close()
	exitCode, waitErr := proc.Wait()
	<-stderrDone
	log.ProgramLogs(stderrBuf.Bytes())
	if waitErr != nil {
		return false, waitErr
	}
	if exitCode != 0 {
		log.Fail("Interactive stream exited with code %d, want 0", exitCode)
		return false, nil
	}

	// 3. Streaming with stop_token_id on step 0 emits zero lines.
	log.Info("Testing --stream with stop_token_id")
	stopFirst := wantGreedy[0]
	tokStopJSON, _ := json.Marshal(TokensSpec{Count: 4, StopTokenID: &stopFirst})
	if err := env.PutFiles(ctx, workDir, map[string][]byte{"tokens.json": tokStopJSON}); err != nil {
		return false, err
	}
	res, err = env.Run(ctx, workDir, nil, args...)
	log.ProgramLogs(res.Stderr)
	if err != nil {
		return false, err
	}
	if res.ExitCode != 0 || strings.TrimSpace(string(res.Stdout)) != "" {
		log.Fail("Expected exit 0 and empty stdout when first token is stop_token_id; got exit=%d stdout=%q", res.ExitCode, string(res.Stdout))
		return false, nil
	}
	return true, nil
}

// Stage gn7: Tokenize a text prompt
func (t *Tester) testGN7(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	// 1. Hand-sized synthetic vocab.
	miniVocab := map[string]int{"h": 0, "i": 1, "hi": 2, "Ġ": 3, "Ġh": 4, "Ġhi": 5, "!": 6}
	vb, _ := json.Marshal(miniVocab)
	if err := env.PutFiles(ctx, workDir, map[string][]byte{
		"mini/vocab.json": vb,
		"mini/merges.txt": []byte("#version: 0.2\nĠ h\nĠh i\nh i\n"),
		"prompt.txt":      []byte("hi hi!"),
	}); err != nil {
		return false, err
	}
	got, _, ok, err := common.RunJSON[[]int](ctx, env, log, workDir, nil, 15*time.Second, "tokenize", "mini", "prompt.txt")
	if err != nil || !ok {
		return false, err
	}
	if want := []int{2, 5, 6}; !equalInts(got, want) {
		log.Fail("Mini vocab tokenize: expected %v, got %v", want, got)
		return false, nil
	}

	// 2. Real GPT-2 vocab (ASCII prompts).
	v, err := t.loadGPT2Vocab()
	if err != nil {
		return false, err
	}
	if err := t.linkGPT2Vocab(ctx, env, workDir); err != nil {
		return false, err
	}
	prompts := []struct {
		name string
		text string
	}{
		{"The capital of France is", "The capital of France is"},
		{"Hello world", "Hello world"},
		{"contractions and punctuation", "don't stop! 123"},
		{"strawberry strawberry", "strawberry strawberry"},
		{"double newline", "Hello\n\nworld"},
		{"empty prompt", ""},
	}
	for _, tc := range prompts {
		log.Info("Testing tokenize %s", tc.name)
		want, err := v.Encode(tc.text)
		if err != nil {
			return false, err
		}
		if err := env.PutFiles(ctx, workDir, map[string][]byte{"prompt.txt": []byte(tc.text)}); err != nil {
			return false, err
		}
		got, _, ok, err := common.RunJSON[[]int](ctx, env, log, workDir, nil, 15*time.Second, "tokenize", "gpt2", "prompt.txt")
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

// Stage rv6: Detokenize generated IDs
func (t *Tester) testRV6(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	// 1. Hand-sized synthetic vocab.
	miniVocab := map[string]int{"Hi": 0, "Ġthere": 1, "Ċ": 2}
	vb, _ := json.Marshal(miniVocab)
	if err := env.PutFiles(ctx, workDir, map[string][]byte{
		"mini/vocab.json": vb,
		"mini/merges.txt": []byte("#version: 0.2\n"),
		"ids.json":        []byte("[0, 1, 2]"),
	}); err != nil {
		return false, err
	}
	got, _, ok, err := common.RunJSON[string](ctx, env, log, workDir, nil, 15*time.Second, "detokenize", "mini", "ids.json")
	if err != nil || !ok {
		return false, err
	}
	if want := "Hi there\n"; got != want {
		log.Fail("Mini vocab detokenize: expected %q, got %q", want, got)
		return false, nil
	}

	// 2. Real GPT-2 vocab.
	if _, err := t.loadGPT2Vocab(); err != nil {
		return false, err
	}
	if err := t.linkGPT2Vocab(ctx, env, workDir); err != nil {
		return false, err
	}
	cases := []struct {
		name string
		ids  []int
		want string
	}{
		{"GPT-2 continuation", []int{262, 3139, 286, 262, 4141, 2066}, " the capital of the French Republic"},
		{"Hello world", []int{15496, 995}, "Hello world"},
		{"split multi-byte emoji 👋", []int{41840, 233}, "👋"},
		{"double newline", []int{15496, 198, 198, 6894}, "Hello\n\nworld"},
		{"empty list", []int{}, ""},
		{"truncated UTF-8", []int{41840}, "\uFFFD"},
	}
	for _, tc := range cases {
		log.Info("Testing detokenize %s", tc.name)
		idJSON, _ := json.Marshal(tc.ids)
		if err := env.PutFiles(ctx, workDir, map[string][]byte{"ids.json": idJSON}); err != nil {
			return false, err
		}
		got, _, ok, err := common.RunJSON[string](ctx, env, log, workDir, nil, 15*time.Second, "detokenize", "gpt2", "ids.json")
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

type completeOutput struct {
	TokenIDs []int  `json:"token_ids"`
	Text     string `json:"text"`
}

// Stage ut0: Generate text with GPT-2
func (t *Tester) testUT0(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	// 1. Hand-sized tiny model + tiny vocab.
	log.Info("Testing complete on a tiny model")
	cfg := Config{NEmbd: 2, NHead: 1, NLayer: 1, NPositions: 8, VocabSize: 3}
	m := NewRandomModel(cfg, 42)
	miniVocab := map[string]int{"a": 0, "b": 1, "Ġok": 2}
	vb, _ := json.Marshal(miniVocab)
	miniMer := []byte("#version: 0.2\nĠ o\nĠo k\n")
	miniV, err := tokenizer.ParseGPT2Vocab(vb, miniMer)
	if err != nil {
		return false, err
	}
	promptText := "ab"
	promptIDs, err := miniV.Encode(promptText)
	if err != nil {
		return false, err
	}
	wantIDs := m.Generate(promptIDs, TokensSpec{Count: 3}, nil)
	wantText, err := miniV.Decode(wantIDs, nil)
	if err != nil {
		return false, err
	}
	modelBytes, err := WriteSafetensors(m.ToTensors())
	if err != nil {
		return false, err
	}
	cfgJSON, _ := json.Marshal(cfg)
	tokJSON, _ := json.Marshal(TokensSpec{Count: 3})
	if err := env.PutFiles(ctx, workDir, map[string][]byte{
		"mini/vocab.json":   vb,
		"mini/merges.txt":   miniMer,
		"model.safetensors": modelBytes,
		"config.json":       cfgJSON,
		"prompt.txt":        []byte(promptText),
		"tokens.json":       tokJSON,
	}); err != nil {
		return false, err
	}
	got, _, ok, err := common.RunJSON[completeOutput](ctx, env, log, workDir, nil, 20*time.Second,
		"complete", "model.safetensors", "config.json", "mini", "prompt.txt", "tokens.json")
	if err != nil || !ok {
		return false, err
	}
	if !equalInts(got.TokenIDs, wantIDs) || got.Text != wantText {
		log.Fail("Tiny complete: expected token_ids=%v text=%q, got token_ids=%v text=%q", wantIDs, wantText, got.TokenIDs, got.Text)
		return false, nil
	}

	// 2. Real GPT-2 124M weights (548 MB).
	if t.assets.GPT2WeightsContainer == "" || t.assets.GPT2VocabContainer == "" {
		return true, nil
	}
	log.Info("Testing complete on real GPT-2 weights (prompt: \"The capital of France is\")")
	if err := env.Symlink(ctx, path.Join(t.assets.GPT2WeightsContainer, "model.safetensors"), path.Join(workDir, "gpt2_model.safetensors")); err != nil {
		return false, err
	}
	if err := t.linkGPT2Vocab(ctx, env, workDir); err != nil {
		return false, err
	}
	gpt2Cfg := Config{NEmbd: 768, NHead: 12, NLayer: 12, NPositions: 1024, VocabSize: 50257}
	gpt2CfgJSON, _ := json.Marshal(gpt2Cfg)
	gpt2TokJSON, _ := json.Marshal(TokensSpec{Count: 6})
	if err := env.PutFiles(ctx, workDir, map[string][]byte{
		"gpt2_config.json": gpt2CfgJSON,
		"gpt2_prompt.txt":  []byte("The capital of France is"),
		"gpt2_tokens.json": gpt2TokJSON,
	}); err != nil {
		return false, err
	}
	gotGPT2, _, ok, err := common.RunJSON[completeOutput](ctx, env, log, workDir, nil, 300*time.Second,
		"complete", "gpt2_model.safetensors", "gpt2_config.json", "gpt2", "gpt2_prompt.txt", "gpt2_tokens.json")
	if err != nil || !ok {
		return false, err
	}
	wantGPT2IDs := []int{262, 3139, 286, 262, 4141, 2066}
	wantGPT2Text := " the capital of the French Republic"
	if !equalInts(gotGPT2.TokenIDs, wantGPT2IDs) || gotGPT2.Text != wantGPT2Text {
		log.Fail("GPT-2 complete: expected token_ids=%v text=%q, got token_ids=%v text=%q", wantGPT2IDs, wantGPT2Text, gotGPT2.TokenIDs, gotGPT2.Text)
		return false, nil
	}
	return true, nil
}

// Stage ko9: Masked attention with padding
func (t *Tester) testKO9(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	// 1. Worked 2-sequence left-padded batch with large poison values [100, 100] in pad slot.
	log.Info("Testing hand-sized left-padded batch with poison pad values")
	cfg1 := Config{NEmbd: 2, NHead: 1, NLayer: 1, NPositions: 4, VocabSize: 2}
	m1 := identityAttnModel(cfg1)
	batch1 := [][][]float64{
		{{100, 100}, {1, 0}, {0, 1}},
		{{1, 0}, {0, 1}, {1, 1}},
	}
	mask1 := [][]int{
		{0, 1, 1},
		{1, 1, 1},
	}
	if ok, err := runBatchAttnCase(ctx, env, log, workDir, m1, 0, batch1, mask1); err != nil || !ok {
		return false, err
	}

	// 2. Random-weight 2-layer, 2-head batch testing layer 0 and layer 1.
	cfg2 := Config{NEmbd: 4, NHead: 2, NLayer: 2, NPositions: 8, VocabSize: 4}
	m2 := NewRandomModel(cfg2, 77)
	batch2 := [][][]float64{
		{{50, -50, 50, -50}, {-50, 50, -50, 50}, {0.3, -0.7, 0.5, 0.1}, {0.8, 0.2, -0.4, 0.9}},
		{{99, 99, 99, 99}, {0.1, 0.2, 0.3, 0.4}, {-0.5, 0.6, -0.2, 0.7}, {0.4, -0.1, 0.2, -0.3}},
		{{0.2, -0.3, 0.4, -0.5}, {0.6, 0.1, -0.8, 0.3}, {-0.2, 0.9, 0.1, -0.4}, {0.5, -0.6, 0.7, 0.2}},
	}
	mask2 := [][]int{
		{0, 0, 1, 1},
		{0, 1, 1, 1},
		{1, 1, 1, 1},
	}
	for _, layer := range []int{0, 1} {
		log.Info("Testing random 2-head batch on layer %d", layer)
		if ok, err := runBatchAttnCase(ctx, env, log, workDir, m2, layer, batch2, mask2); err != nil || !ok {
			return false, err
		}
	}
	return true, nil
}

func runBatchAttnCase(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string, m *Model, layer int, batch [][][]float64, mask [][]int) (bool, error) {
	modelBytes, err := WriteSafetensors(m.ToTensors())
	if err != nil {
		return false, err
	}
	cfgJSON, _ := json.Marshal(m.Cfg)
	inJSON, _ := json.Marshal(batch)
	maskJSON, _ := json.Marshal(mask)
	if err := env.PutFiles(ctx, workDir, map[string][]byte{
		"model.safetensors": modelBytes,
		"config.json":       cfgJSON,
		"batch_input.json":  inJSON,
		"mask.json":         maskJSON,
	}); err != nil {
		return false, err
	}
	want := make([][][]float64, len(batch))
	for b := range batch {
		want[b] = m.MaskedAttention(layer, batch[b], mask[b])
	}
	got, _, ok, err := common.RunJSON[[][][]float64](ctx, env, log, workDir, nil, 20*time.Second,
		"batch-attn", "model.safetensors", "config.json", fmt.Sprintf("%d", layer), "batch_input.json", "mask.json")
	if err != nil || !ok {
		return false, err
	}
	if len(got) != len(want) {
		log.Fail("Batch size mismatch: expected %d, got %d", len(want), len(got))
		return false, nil
	}
	for b := range want {
		if len(got[b]) != len(want[b]) {
			log.Fail("Sequence %d length mismatch: expected %d, got %d", b, len(want[b]), len(got[b]))
			return false, nil
		}
		for pos := range want[b] {
			if len(got[b][pos]) != len(want[b][pos]) {
				log.Fail("Sequence %d pos %d width mismatch: expected %d, got %d", b, pos, len(want[b][pos]), len(got[b][pos]))
				return false, nil
			}
			for j := range want[b][pos] {
				if math.Abs(got[b][pos][j]-want[b][pos][j]) > 1e-4 {
					log.Fail("Mismatch at batch[%d][%d][%d]: expected %.6f, got %.6f", b, pos, j, want[b][pos][j], got[b][pos][j])
					return false, nil
				}
			}
		}
	}
	return true, nil
}

// Stage du4: Batched generation
func (t *Tester) testDU4(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	// 1. Variable-length 2-prompt batch where wrong position IDs (using padded index) fail.
	log.Info("Testing variable-length 2-prompt batch (position ID check)")
	cfg1 := Config{NEmbd: 4, NHead: 2, NLayer: 1, NPositions: 16, VocabSize: 6}
	m1 := findPositionSensitiveModel(cfg1, []int{0}, 2)
	prompts1 := [][]int{{0}, {0, 1, 0}}
	if ok, err := runBatchGenCase(ctx, env, log, workDir, m1, prompts1, 3); err != nil || !ok {
		return false, err
	}

	// 2. 3-prompt batch of lengths [1, 2, 4] on a 2-layer, 2-head model.
	log.Info("Testing 3-prompt batch of lengths [1, 2, 4] on 2-layer model")
	cfg2 := Config{NEmbd: 4, NHead: 2, NLayer: 2, NPositions: 16, VocabSize: 6}
	m2 := NewRandomModel(cfg2, 99)
	prompts2 := [][]int{{2}, {0, 3}, {1, 4, 0, 5}}
	return runBatchGenCase(ctx, env, log, workDir, m2, prompts2, 4)
}

func runBatchGenCase(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string, m *Model, prompts [][]int, count int) (bool, error) {
	modelBytes, err := WriteSafetensors(m.ToTensors())
	if err != nil {
		return false, err
	}
	cfgJSON, _ := json.Marshal(m.Cfg)
	promptsJSON, _ := json.Marshal(prompts)
	tokJSON, _ := json.Marshal(TokensSpec{Count: count})
	if err := env.PutFiles(ctx, workDir, map[string][]byte{
		"model.safetensors": modelBytes,
		"config.json":       cfgJSON,
		"prompts.json":      promptsJSON,
		"tokens.json":       tokJSON,
	}); err != nil {
		return false, err
	}
	want := make([][]int, len(prompts))
	for i, p := range prompts {
		want[i] = m.Generate(p, TokensSpec{Count: count}, nil)
	}
	got, _, ok, err := common.RunJSON[[][]int](ctx, env, log, workDir, nil, 25*time.Second,
		"batch-generate", "model.safetensors", "config.json", "prompts.json", "tokens.json")
	if err != nil || !ok {
		return false, err
	}
	if !reflect.DeepEqual(got, want) {
		log.Fail("Batched generation mismatch: expected %v, got %v", want, got)
		return false, nil
	}
	return true, nil
}

type dequantEntry struct {
	Name   string    `json:"name"`
	Shape  []int     `json:"shape"`
	Values []float64 `json:"values"`
}

// Stage ok5: Dequantize 8-bit tensors
func (t *Tester) testOK5(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	type subcase struct {
		name    string
		tensors []Tensor
		want    []dequantEntry
	}
	cases := []subcase{
		{
			name: "per-tensor signed I8 [-128, -1, 0, 127]",
			tensors: []Tensor{
				{Name: "vec", DType: "I8", Shape: []int{4}, I8: []int8{-128, -1, 0, 127}},
				{Name: "vec.scale", DType: "F32", Shape: []int{1}, F32: []float32{0.25}},
			},
			want: []dequantEntry{
				{Name: "vec", Shape: []int{4}, Values: []float64{-32.0, -0.25, 0.0, 31.75}},
			},
		},
		{
			name: "per-column [2, 3] with distinct column scales",
			tensors: []Tensor{
				{Name: "w", DType: "I8", Shape: []int{2, 3}, I8: []int8{-128, -1, 0, 127, 2, -4}},
				{Name: "w.scale", DType: "F32", Shape: []int{3}, F32: []float32{0.5, 0.25, 0.1}},
			},
			want: []dequantEntry{
				{Name: "w", Shape: []int{2, 3}, Values: []float64{-64.0, -0.25, 0.0, 63.5, 0.5, -0.4}},
			},
		},
		{
			name: "multiple sorted I8 tensors ignoring F32",
			tensors: []Tensor{
				{Name: "z_mat", DType: "I8", Shape: []int{2, 2}, I8: []int8{10, -20, 30, -40}},
				{Name: "z_mat.scale", DType: "F32", Shape: []int{2}, F32: []float32{0.1, 0.5}},
				{Name: "a_vec", DType: "I8", Shape: []int{2}, I8: []int8{-2, 4}},
				{Name: "a_vec.scale", DType: "F32", Shape: []int{1}, F32: []float32{0.5}},
				{Name: "bias", DType: "F32", Shape: []int{2}, F32: []float32{1.0, 2.0}},
			},
			want: []dequantEntry{
				{Name: "a_vec", Shape: []int{2}, Values: []float64{-1.0, 2.0}},
				{Name: "z_mat", Shape: []int{2, 2}, Values: []float64{1.0, -10.0, 3.0, -20.0}},
			},
		},
	}

	for _, tc := range cases {
		log.Info("Testing %s", tc.name)
		data, err := WriteSafetensors(tc.tensors)
		if err != nil {
			return false, err
		}
		if err := env.PutFiles(ctx, workDir, map[string][]byte{"model.safetensors": data}); err != nil {
			return false, err
		}
		got, _, ok, err := common.RunJSON[[]dequantEntry](ctx, env, log, workDir, nil, 15*time.Second, "dequantize", "model.safetensors")
		if err != nil || !ok {
			return false, err
		}
		if len(got) != len(tc.want) {
			log.Fail("Case %q: expected %d tensors, got %d", tc.name, len(tc.want), len(got))
			return false, nil
		}
		for i := range tc.want {
			if got[i].Name != tc.want[i].Name || !equalInts(got[i].Shape, tc.want[i].Shape) || len(got[i].Values) != len(tc.want[i].Values) {
				log.Fail("Case %q entry %d mismatch: expected name=%q shape=%v len=%d, got name=%q shape=%v len=%d",
					tc.name, i, tc.want[i].Name, tc.want[i].Shape, len(tc.want[i].Values), got[i].Name, got[i].Shape, len(got[i].Values))
				return false, nil
			}
			for j := range tc.want[i].Values {
				if math.Abs(got[i].Values[j]-tc.want[i].Values[j]) > 1e-4 {
					log.Fail("Case %q %s[%d]: expected %.6f, got %.6f", tc.name, tc.want[i].Name, j, tc.want[i].Values[j], got[i].Values[j])
					return false, nil
				}
			}
		}
	}
	return true, nil
}

// Stage ag0: Run quantized inference
func (t *Tester) testAG0(ctx context.Context, env runner.ExecEnv, log *common.Logger, workDir string) (bool, error) {
	configs := []struct {
		name   string
		cfg    Config
		seed   int64
		prompt []int
		count  int
	}{
		{"1-layer quantized model", Config{NEmbd: 4, NHead: 2, NLayer: 1, NPositions: 16, VocabSize: 6}, 17, []int{0, 2}, 3},
		{"2-layer multi-head quantized model", Config{NEmbd: 4, NHead: 2, NLayer: 2, NPositions: 16, VocabSize: 6}, 53, []int{1, 0, 3}, 4},
	}
	for _, tc := range configs {
		log.Info("Testing %s", tc.name)
		base := NewRandomModel(tc.cfg, tc.seed)
		qTensors, deqModel := base.ToQuantizedTensors()
		modelBytes, err := WriteSafetensors(qTensors)
		if err != nil {
			return false, err
		}
		cfgJSON, _ := json.Marshal(tc.cfg)
		idsJSON, _ := json.Marshal(tc.prompt)
		tokJSON, _ := json.Marshal(TokensSpec{Count: tc.count})
		if err := env.PutFiles(ctx, workDir, map[string][]byte{
			"model.safetensors": modelBytes,
			"config.json":       cfgJSON,
			"ids.json":          idsJSON,
			"tokens.json":       tokJSON,
		}); err != nil {
			return false, err
		}
		want := deqModel.Generate(tc.prompt, TokensSpec{Count: tc.count}, nil)
		got, _, ok, err := common.RunJSON[[]int](ctx, env, log, workDir, nil, 20*time.Second,
			"generate", "model.safetensors", "config.json", "ids.json", "tokens.json")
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

func identityAttnModel(cfg Config) *Model {
	e := cfg.NEmbd
	cAttn := make([]float32, e*3*e)
	cProj := make([]float32, e*e)
	for i := 0; i < e; i++ {
		cAttn[i*(3*e)+i] = 1
		cAttn[i*(3*e)+e+i] = 1
		cAttn[i*(3*e)+2*e+i] = 1
		cProj[i*e+i] = 1
	}
	ones := make([]float32, e)
	for i := range ones {
		ones[i] = 1
	}
	return &Model{
		Cfg:       cfg,
		WTE:       make([]float32, cfg.VocabSize*e),
		WPE:       make([]float32, cfg.NPositions*e),
		LNFWeight: ones,
		LNFBias:   make([]float32, e),
		Layers: []LayerWeights{{
			LN1Weight:   ones,
			LN1Bias:     make([]float32, e),
			CAttnWeight: cAttn,
			CAttnBias:   make([]float32, 3*e),
			CProjWeight: cProj,
			CProjBias:   make([]float32, e),
			LN2Weight:   ones,
			LN2Bias:     make([]float32, e),
			CFCWeight:   make([]float32, e*4*e),
			CFCBias:     make([]float32, 4*e),
			MProjWeight: make([]float32, 4*e*e),
			MProjBias:   make([]float32, e),
		}},
	}
}

func findModelWithVariedOutput(cfg Config, prompt []int, count int) *Model {
	for seed := int64(1); seed < 500; seed++ {
		m := NewRandomModel(cfg, seed)
		seq := m.Generate(prompt, TokensSpec{Count: count}, nil)
		uniq := map[int]bool{}
		for _, id := range seq {
			uniq[id] = true
		}
		if len(uniq) >= 3 && len(uniq) < cfg.VocabSize {
			return m
		}
	}
	return NewRandomModel(cfg, 1)
}

func findPositionSensitiveModel(cfg Config, shortPrompt []int, padOffset int) *Model {
	for seed := int64(1); seed < 500; seed++ {
		m := NewRandomModel(cfg, seed)
		good := m.Generate(shortPrompt, TokensSpec{Count: 1}, nil)[0]
		// Check what happens if pos 0 were mistakenly embedded using wpe[padOffset].
		e := cfg.NEmbd
		wrongRow := make([]float64, e)
		for j := 0; j < e; j++ {
			wrongRow[j] = float64(m.WTE[shortPrompt[0]*e+j]) + float64(m.WPE[padOffset*e+j])
		}
		rows := [][]float64{wrongRow}
		for l := 0; l < m.Cfg.NLayer; l++ {
			rows = m.Block(l, rows)
		}
		last := LayerNorm(rows[0], m.LNFWeight, m.LNFBias)
		logits := make([]float64, cfg.VocabSize)
		for tok := 0; tok < cfg.VocabSize; tok++ {
			for j := 0; j < e; j++ {
				logits[tok] += last[j] * float64(m.WTE[tok*e+j])
			}
		}
		if argmax(logits) != good {
			return m
		}
	}
	return NewRandomModel(cfg, 7)
}

func parseNDJSONTokens(raw []byte, log *common.Logger) ([]int, bool) {
	sc := bufio.NewScanner(bytes.NewReader(raw))
	var ids []int
	lineNo := 0
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		lineNo++
		var st streamToken
		if err := json.Unmarshal([]byte(line), &st); err != nil {
			log.Fail("NDJSON line %d is not valid {\"token_id\": <int>}: %q (%v)", lineNo, line, err)
			return nil, false
		}
		ids = append(ids, st.TokenID)
	}
	return ids, true
}

func formatFloats(vals []float64) []byte {
	var sb strings.Builder
	for _, v := range vals {
		fmt.Fprintf(&sb, "%.4f\n", v)
	}
	return []byte(sb.String())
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
