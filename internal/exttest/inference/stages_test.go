package inference

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	"craft/internal/exttest/common"
	"craft/internal/exttest/tokenizer"
	"craft/internal/progress"
	"craft/internal/runner"
)

type fakeInfEnv struct {
	t        *testing.T
	root     string
	mounts   map[string]string
	bugStage string
}

func newFakeInfEnv(t *testing.T, mounts map[string]string, bugStage string) *fakeInfEnv {
	t.Helper()
	return &fakeInfEnv{t: t, root: t.TempDir(), mounts: mounts, bugStage: bugStage}
}

func (f *fakeInfEnv) resolve(p string) string {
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

func (f *fakeInfEnv) PutFiles(_ context.Context, workDir string, files map[string][]byte) error {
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

func (f *fakeInfEnv) Symlink(_ context.Context, target, linkPath string) error {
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

func (f *fakeInfEnv) RemoveDir(_ context.Context, workDir string) error {
	return os.RemoveAll(f.resolve(workDir))
}

type parsedTensor struct {
	DType string
	Shape []int
	F32   []float32
	I8    []int8
}

func loadSafetensorsFile(path string) (map[string]parsedTensor, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	hlen := binary.LittleEndian.Uint64(b[:8])
	var hdr map[string]struct {
		DType       string `json:"dtype"`
		Shape       []int  `json:"shape"`
		DataOffsets [2]int `json:"data_offsets"`
	}
	if err := json.Unmarshal(b[8:8+hlen], &hdr); err != nil {
		return nil, err
	}
	data := b[8+hlen:]
	out := map[string]parsedTensor{}
	for name, info := range hdr {
		if name == "__metadata__" {
			continue
		}
		raw := data[info.DataOffsets[0]:info.DataOffsets[1]]
		pt := parsedTensor{DType: info.DType, Shape: info.Shape}
		switch info.DType {
		case "F32":
			pt.F32 = make([]float32, len(raw)/4)
			for i := range pt.F32 {
				pt.F32[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
			}
		case "I8":
			pt.I8 = make([]int8, len(raw))
			for i, by := range raw {
				pt.I8[i] = int8(by)
			}
		}
		out[name] = pt
	}
	return out, nil
}

func loadModelFromFiles(modelPath, cfgPath string, bugUnsigned bool) (*Model, error) {
	ts, err := loadSafetensorsFile(modelPath)
	if err != nil {
		return nil, err
	}
	cfgBytes, err := os.ReadFile(cfgPath)
	if err != nil {
		return nil, err
	}
	var cfg Config
	if err := json.Unmarshal(cfgBytes, &cfg); err != nil {
		return nil, err
	}
	getF32 := func(name string) []float32 {
		pt := ts[name]
		if pt.DType == "I8" {
			sc := ts[name+".scale"].F32
			if bugUnsigned {
				out := make([]float32, len(pt.I8))
				for i, v := range pt.I8 {
					out[i] = float32(uint8(v)) * sc[0]
				}
				return out
			}
			deq, _ := Dequantize(pt.I8, pt.Shape, sc)
			return deq
		}
		return pt.F32
	}
	m := &Model{
		Cfg:       cfg,
		WTE:       getF32("wte.weight"),
		WPE:       getF32("wpe.weight"),
		LNFWeight: getF32("ln_f.weight"),
		LNFBias:   getF32("ln_f.bias"),
		Layers:    make([]LayerWeights, cfg.NLayer),
	}
	for l := 0; l < cfg.NLayer; l++ {
		p := fmt.Sprintf("h.%d.", l)
		m.Layers[l] = LayerWeights{
			LN1Weight:   getF32(p + "ln_1.weight"),
			LN1Bias:     getF32(p + "ln_1.bias"),
			CAttnWeight: getF32(p + "attn.c_attn.weight"),
			CAttnBias:   getF32(p + "attn.c_attn.bias"),
			CProjWeight: getF32(p + "attn.c_proj.weight"),
			CProjBias:   getF32(p + "attn.c_proj.bias"),
			LN2Weight:   getF32(p + "ln_2.weight"),
			LN2Bias:     getF32(p + "ln_2.bias"),
			CFCWeight:   getF32(p + "mlp.c_fc.weight"),
			CFCBias:     getF32(p + "mlp.c_fc.bias"),
			MProjWeight: getF32(p + "mlp.c_proj.weight"),
			MProjBias:   getF32(p + "mlp.c_proj.bias"),
		}
	}
	return m, nil
}

func (f *fakeInfEnv) Run(_ context.Context, workDir string, stdin []byte, args ...string) (runner.ExecResult, error) {
	start := time.Now()
	dir := f.resolve(workDir)
	p := func(rel string) string { return filepath.Join(dir, filepath.FromSlash(rel)) }
	okJSON := func(v any) (runner.ExecResult, error) {
		b, _ := json.Marshal(v)
		return runner.ExecResult{Stdout: append(b, '\n'), Duration: time.Since(start)}, nil
	}

	switch args[0] {
	case "generate":
		stream := false
		for _, a := range args {
			if a == "--stream" {
				stream = true
			}
		}
		m, err := loadModelFromFiles(p(args[1]), p(args[2]), f.bugStage == "ag0")
		if err != nil {
			return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error())}, nil
		}
		var prompt []int
		var spec TokensSpec
		b1, _ := os.ReadFile(p(args[3]))
		b2, _ := os.ReadFile(p(args[4]))
		_ = json.Unmarshal(b1, &prompt)
		_ = json.Unmarshal(b2, &spec)
		if f.bugStage == "gw0" {
			spec.StopTokenID = nil
		}
		var rands []float64
		sc := bufio.NewScanner(bytes.NewReader(stdin))
		for sc.Scan() {
			if s := strings.TrimSpace(sc.Text()); s != "" {
				v, _ := strconv.ParseFloat(s, 64)
				rands = append(rands, v)
			}
		}
		ids := m.Generate(prompt, spec, rands)
		if stream {
			if f.bugStage == "vq5" {
				return okJSON(ids) // bug: prints JSON array instead of NDJSON
			}
			var sb strings.Builder
			for _, id := range ids {
				fmt.Fprintf(&sb, "{\"token_id\":%d}\n", id)
			}
			return runner.ExecResult{Stdout: []byte(sb.String()), Duration: time.Since(start)}, nil
		}
		return okJSON(ids)

	case "tokenize":
		v, err := tokenizer.LoadGPT2Vocab(p(args[1]))
		if err != nil {
			return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error())}, nil
		}
		b, _ := os.ReadFile(p(args[2]))
		if f.bugStage == "gn7" {
			return okJSON([]int{0})
		}
		ids, _ := v.Encode(string(b))
		return okJSON(ids)

	case "detokenize":
		v, err := tokenizer.LoadGPT2Vocab(p(args[1]))
		if err != nil {
			return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error())}, nil
		}
		b, _ := os.ReadFile(p(args[2]))
		var ids []int
		_ = json.Unmarshal(b, &ids)
		if f.bugStage == "rv6" {
			return okJSON("wrong")
		}
		txt, _ := v.Decode(ids, nil)
		return okJSON(txt)

	case "complete":
		m, err := loadModelFromFiles(p(args[1]), p(args[2]), false)
		if err != nil {
			return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error())}, nil
		}
		v, err := tokenizer.LoadGPT2Vocab(p(args[3]))
		if err != nil {
			return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error())}, nil
		}
		pb, _ := os.ReadFile(p(args[4]))
		tb, _ := os.ReadFile(p(args[5]))
		var spec TokensSpec
		_ = json.Unmarshal(tb, &spec)
		if f.bugStage == "ut0" {
			return okJSON(completeOutput{TokenIDs: []int{0}, Text: "bad"})
		}
		pIDs, _ := v.Encode(string(pb))
		gen := m.Generate(pIDs, spec, nil)
		txt, _ := v.Decode(gen, nil)
		return okJSON(completeOutput{TokenIDs: gen, Text: txt})

	case "batch-attn":
		m, err := loadModelFromFiles(p(args[1]), p(args[2]), false)
		if err != nil {
			return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error())}, nil
		}
		layer, _ := strconv.Atoi(args[3])
		var batch [][][]float64
		var mask [][]int
		b1, _ := os.ReadFile(p(args[4]))
		b2, _ := os.ReadFile(p(args[5]))
		_ = json.Unmarshal(b1, &batch)
		_ = json.Unmarshal(b2, &mask)
		out := make([][][]float64, len(batch))
		for b := range batch {
			if f.bugStage == "ko9" {
				out[b] = m.MaskedAttention(layer, batch[b], nil) // bug: ignores mask
			} else {
				out[b] = m.MaskedAttention(layer, batch[b], mask[b])
			}
		}
		return okJSON(out)

	case "batch-generate":
		m, err := loadModelFromFiles(p(args[1]), p(args[2]), false)
		if err != nil {
			return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error())}, nil
		}
		var prompts [][]int
		var spec TokensSpec
		b1, _ := os.ReadFile(p(args[3]))
		b2, _ := os.ReadFile(p(args[4]))
		_ = json.Unmarshal(b1, &prompts)
		_ = json.Unmarshal(b2, &spec)
		out := make([][]int, len(prompts))
		for i, pr := range prompts {
			if f.bugStage == "du4" {
				out[i] = make([]int, spec.Count) // bug: wrong tokens
			} else {
				out[i] = m.Generate(pr, spec, nil)
			}
		}
		return okJSON(out)

	case "dequantize":
		ts, err := loadSafetensorsFile(p(args[1]))
		if err != nil {
			return runner.ExecResult{ExitCode: 1, Stderr: []byte(err.Error())}, nil
		}
		var names []string
		for name, pt := range ts {
			if pt.DType == "I8" {
				names = append(names, name)
			}
		}
		sort.Strings(names)
		entries := make([]dequantEntry, 0, len(names))
		for _, name := range names {
			pt := ts[name]
			sc := ts[name+".scale"].F32
			vals, _ := Dequantize(pt.I8, pt.Shape, sc)
			f64 := make([]float64, len(vals))
			for i, v := range vals {
				if f.bugStage == "ok5" {
					f64[i] = float64(uint8(pt.I8[i])) * float64(sc[0])
				} else {
					f64[i] = float64(v)
				}
			}
			entries = append(entries, dequantEntry{Name: name, Shape: pt.Shape, Values: f64})
		}
		return okJSON(entries)
	}
	return runner.ExecResult{ExitCode: 1, Stderr: []byte("unknown command")}, nil
}

// Start simulates interactive lockstep streaming pipes for Stage vq5.
func (f *fakeInfEnv) Start(_ context.Context, workDir string, args ...string) (runner.Process, error) {
	dir := f.resolve(workDir)
	p := func(rel string) string { return filepath.Join(dir, filepath.FromSlash(rel)) }
	m, err := loadModelFromFiles(p(args[1]), p(args[2]), false)
	if err != nil {
		return nil, err
	}
	var prompt []int
	var spec TokensSpec
	b1, _ := os.ReadFile(p(args[3]))
	b2, _ := os.ReadFile(p(args[4]))
	_ = json.Unmarshal(b1, &prompt)
	_ = json.Unmarshal(b2, &spec)

	inR, inW := io.Pipe()
	outR, outW := io.Pipe()
	errR, errW := io.Pipe()
	done := make(chan int, 1)

	go func() {
		defer outW.Close()
		defer errW.Close()
		sc := bufio.NewScanner(inR)
		seq := append([]int(nil), prompt...)
		for step := 0; step < spec.Count; step++ {
			if !sc.Scan() {
				done <- 1
				return
			}
			r, _ := strconv.ParseFloat(strings.TrimSpace(sc.Text()), 64)
			logits := m.Logits(seq)
			topP := 1.0
			if spec.TopP != nil {
				topP = *spec.TopP
			}
			next := SampleToken(logits, *spec.Temperature, topP, r)
			if spec.StopTokenID != nil && next == *spec.StopTokenID {
				break
			}
			fmt.Fprintf(outW, "{\"token_id\":%d}\n", next)
			seq = append(seq, next)
		}
		done <- 0
	}()
	return &fakeProc{stdin: inW, stdout: outR, stderr: errR, done: done, inR: inR}, nil
}

type fakeProc struct {
	stdin  io.WriteCloser
	stdout io.ReadCloser
	stderr io.ReadCloser
	inR    io.ReadCloser
	done   chan int
}

func (p *fakeProc) Stdin() io.WriteCloser { return p.stdin }
func (p *fakeProc) Stdout() io.ReadCloser { return p.stdout }
func (p *fakeProc) Stderr() io.ReadCloser { return p.stderr }
func (p *fakeProc) Kill() error           { _ = p.inR.Close(); return p.stdin.Close() }
func (p *fakeProc) Wait() (int, error)    { return <-p.done, nil }

func buildSyntheticGPT2VocabForInf(t *testing.T) common.Assets {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "gpt2-vocab")
	_ = os.MkdirAll(dir, 0o755)
	vocab := map[string]int{
		"The": 464,
		tokenizer.BytesToTokenString([]byte(" capital")):  3139,
		tokenizer.BytesToTokenString([]byte(" of")):       286,
		tokenizer.BytesToTokenString([]byte(" France")):   4881,
		tokenizer.BytesToTokenString([]byte(" is")):       318,
		tokenizer.BytesToTokenString([]byte(" the")):      262,
		tokenizer.BytesToTokenString([]byte(" French")):   4141,
		tokenizer.BytesToTokenString([]byte(" Republic")): 2066,
		"Hello": 15496,
		tokenizer.BytesToTokenString([]byte(" world")): 995,
		tokenizer.BytesToTokenString([]byte("\n")):     198,
		"world": 6894,
		tokenizer.BytesToTokenString([]byte{240, 159, 145}): 41840,
		tokenizer.BytesToTokenString([]byte{139}):           233,
	}
	used := map[int]bool{}
	for _, id := range vocab {
		used[id] = true
	}
	nextID := 0
	for b := 0; b < 256; b++ {
		s := string(tokenizer.ByteToUnicode(byte(b)))
		if _, ok := vocab[s]; ok {
			continue
		}
		for used[nextID] {
			nextID++
		}
		vocab[s] = nextID
		used[nextID] = true
		nextID++
	}
	vb, _ := json.Marshal(vocab)
	_ = os.WriteFile(filepath.Join(dir, "vocab.json"), vb, 0o644)
	_ = os.WriteFile(filepath.Join(dir, "merges.txt"), []byte("#version: 0.2\n"), 0o644)
	return common.Assets{
		GPT2VocabHost:      dir,
		GPT2VocabContainer: "/craft/assets/gpt2-vocab",
	}
}

func TestAllInferenceStagesPassAndCatchBugs(t *testing.T) {
	assets := buildSyntheticGPT2VocabForInf(t)
	mounts := map[string]string{"/craft/assets/gpt2-vocab": assets.GPT2VocabHost}
	slugs := []string{"gw0", "vq5", "gn7", "rv6", "ut0", "ko9", "du4", "ok5", "ag0"}
	tester := NewTester(assets)

	for _, slug := range slugs {
		t.Run(slug+"/pass", func(t *testing.T) {
			if !tester.Handles(slug) {
				t.Fatalf("Handles(%s) = false", slug)
			}
			var out bytes.Buffer
			env := newFakeInfEnv(t, mounts, "")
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
			env := newFakeInfEnv(t, mounts, slug)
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
