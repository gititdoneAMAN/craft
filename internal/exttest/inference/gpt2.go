package inference

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
)

// Config matches GPT-2's config.json schema.
type Config struct {
	NEmbd      int `json:"n_embd"`
	NHead      int `json:"n_head"`
	NLayer     int `json:"n_layer"`
	NPositions int `json:"n_positions"`
	VocabSize  int `json:"vocab_size"`
}

// LayerWeights holds all tensors for one GPT-2 transformer block.
type LayerWeights struct {
	LN1Weight   []float32
	LN1Bias     []float32
	CAttnWeight []float32 // [n_embd, 3*n_embd]
	CAttnBias   []float32 // [3*n_embd]
	CProjWeight []float32 // [n_embd, n_embd]
	CProjBias   []float32 // [n_embd]
	LN2Weight   []float32
	LN2Bias     []float32
	CFCWeight   []float32 // [n_embd, 4*n_embd]
	CFCBias     []float32 // [4*n_embd]
	MProjWeight []float32 // [4*n_embd, n_embd]
	MProjBias   []float32 // [n_embd]
}

// Model holds a complete tiny GPT-2 model for deterministic reference execution.
type Model struct {
	Cfg       Config
	WTE       []float32 // [vocab_size, n_embd]
	WPE       []float32 // [n_positions, n_embd]
	Layers    []LayerWeights
	LNFWeight []float32 // [n_embd]
	LNFBias   []float32 // [n_embd]
}

// NewRandomModel creates a deterministic random-weight GPT-2 model with values in [-1, 1].
func NewRandomModel(cfg Config, seed int64) *Model {
	rng := rand.New(rand.NewSource(seed))
	randVec := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.Float64()*2 - 1)
		}
		return v
	}
	e := cfg.NEmbd
	m := &Model{
		Cfg:       cfg,
		WTE:       randVec(cfg.VocabSize * e),
		WPE:       randVec(cfg.NPositions * e),
		Layers:    make([]LayerWeights, cfg.NLayer),
		LNFWeight: randVec(e),
		LNFBias:   randVec(e),
	}
	for l := 0; l < cfg.NLayer; l++ {
		m.Layers[l] = LayerWeights{
			LN1Weight:   randVec(e),
			LN1Bias:     randVec(e),
			CAttnWeight: randVec(e * 3 * e),
			CAttnBias:   randVec(3 * e),
			CProjWeight: randVec(e * e),
			CProjBias:   randVec(e),
			LN2Weight:   randVec(e),
			LN2Bias:     randVec(e),
			CFCWeight:   randVec(e * 4 * e),
			CFCBias:     randVec(4 * e),
			MProjWeight: randVec(4 * e * e),
			MProjBias:   randVec(e),
		}
	}
	return m
}

// ToTensors converts the model to F32 safetensors entries.
func (m *Model) ToTensors() []Tensor {
	e := m.Cfg.NEmbd
	ts := []Tensor{
		{Name: "wte.weight", DType: "F32", Shape: []int{m.Cfg.VocabSize, e}, F32: m.WTE},
		{Name: "wpe.weight", DType: "F32", Shape: []int{m.Cfg.NPositions, e}, F32: m.WPE},
		{Name: "ln_f.weight", DType: "F32", Shape: []int{e}, F32: m.LNFWeight},
		{Name: "ln_f.bias", DType: "F32", Shape: []int{e}, F32: m.LNFBias},
	}
	for l, lw := range m.Layers {
		p := fmt.Sprintf("h.%d.", l)
		ts = append(ts,
			Tensor{Name: p + "ln_1.weight", DType: "F32", Shape: []int{e}, F32: lw.LN1Weight},
			Tensor{Name: p + "ln_1.bias", DType: "F32", Shape: []int{e}, F32: lw.LN1Bias},
			Tensor{Name: p + "attn.c_attn.weight", DType: "F32", Shape: []int{e, 3 * e}, F32: lw.CAttnWeight},
			Tensor{Name: p + "attn.c_attn.bias", DType: "F32", Shape: []int{3 * e}, F32: lw.CAttnBias},
			Tensor{Name: p + "attn.c_proj.weight", DType: "F32", Shape: []int{e, e}, F32: lw.CProjWeight},
			Tensor{Name: p + "attn.c_proj.bias", DType: "F32", Shape: []int{e}, F32: lw.CProjBias},
			Tensor{Name: p + "ln_2.weight", DType: "F32", Shape: []int{e}, F32: lw.LN2Weight},
			Tensor{Name: p + "ln_2.bias", DType: "F32", Shape: []int{e}, F32: lw.LN2Bias},
			Tensor{Name: p + "mlp.c_fc.weight", DType: "F32", Shape: []int{e, 4 * e}, F32: lw.CFCWeight},
			Tensor{Name: p + "mlp.c_fc.bias", DType: "F32", Shape: []int{4 * e}, F32: lw.CFCBias},
			Tensor{Name: p + "mlp.c_proj.weight", DType: "F32", Shape: []int{4 * e, e}, F32: lw.MProjWeight},
			Tensor{Name: p + "mlp.c_proj.bias", DType: "F32", Shape: []int{e}, F32: lw.MProjBias},
		)
	}
	return ts
}

// ToQuantizedTensors converts linear projection weights to I8 + per-column F32 scales
// and returns both the safetensors entries and the effective dequantized oracle model.
func (m *Model) ToQuantizedTensors() ([]Tensor, *Model) {
	e := m.Cfg.NEmbd
	ts := []Tensor{
		{Name: "wte.weight", DType: "F32", Shape: []int{m.Cfg.VocabSize, e}, F32: m.WTE},
		{Name: "wpe.weight", DType: "F32", Shape: []int{m.Cfg.NPositions, e}, F32: m.WPE},
		{Name: "ln_f.weight", DType: "F32", Shape: []int{e}, F32: m.LNFWeight},
		{Name: "ln_f.bias", DType: "F32", Shape: []int{e}, F32: m.LNFBias},
	}
	deq := &Model{
		Cfg:       m.Cfg,
		WTE:       m.WTE,
		WPE:       m.WPE,
		Layers:    make([]LayerWeights, len(m.Layers)),
		LNFWeight: m.LNFWeight,
		LNFBias:   m.LNFBias,
	}
	addQ := func(name string, rows, cols int, w []float32) []float32 {
		q, sc := QuantizePerColumn(rows, cols, w)
		ts = append(ts,
			Tensor{Name: name, DType: "I8", Shape: []int{rows, cols}, I8: q},
			Tensor{Name: name + ".scale", DType: "F32", Shape: []int{cols}, F32: sc},
		)
		dw, _ := Dequantize(q, []int{rows, cols}, sc)
		return dw
	}
	for l, lw := range m.Layers {
		p := fmt.Sprintf("h.%d.", l)
		ts = append(ts,
			Tensor{Name: p + "ln_1.weight", DType: "F32", Shape: []int{e}, F32: lw.LN1Weight},
			Tensor{Name: p + "ln_1.bias", DType: "F32", Shape: []int{e}, F32: lw.LN1Bias},
			Tensor{Name: p + "attn.c_attn.bias", DType: "F32", Shape: []int{3 * e}, F32: lw.CAttnBias},
			Tensor{Name: p + "attn.c_proj.bias", DType: "F32", Shape: []int{e}, F32: lw.CProjBias},
			Tensor{Name: p + "ln_2.weight", DType: "F32", Shape: []int{e}, F32: lw.LN2Weight},
			Tensor{Name: p + "ln_2.bias", DType: "F32", Shape: []int{e}, F32: lw.LN2Bias},
			Tensor{Name: p + "mlp.c_fc.bias", DType: "F32", Shape: []int{4 * e}, F32: lw.CFCBias},
			Tensor{Name: p + "mlp.c_proj.bias", DType: "F32", Shape: []int{e}, F32: lw.MProjBias},
		)
		deq.Layers[l] = LayerWeights{
			LN1Weight:   lw.LN1Weight,
			LN1Bias:     lw.LN1Bias,
			CAttnWeight: addQ(p+"attn.c_attn.weight", e, 3*e, lw.CAttnWeight),
			CAttnBias:   lw.CAttnBias,
			CProjWeight: addQ(p+"attn.c_proj.weight", e, e, lw.CProjWeight),
			CProjBias:   lw.CProjBias,
			LN2Weight:   lw.LN2Weight,
			LN2Bias:     lw.LN2Bias,
			CFCWeight:   addQ(p+"mlp.c_fc.weight", e, 4*e, lw.CFCWeight),
			CFCBias:     lw.CFCBias,
			MProjWeight: addQ(p+"mlp.c_proj.weight", 4*e, e, lw.MProjWeight),
			MProjBias:   lw.MProjBias,
		}
	}
	return ts, deq
}

func LayerNorm(x []float64, w, b []float32) []float64 {
	n := float64(len(x))
	mean := 0.0
	for _, v := range x {
		mean += v
	}
	mean /= n
	varSum := 0.0
	for _, v := range x {
		d := v - mean
		varSum += d * d
	}
	invStd := 1.0 / math.Sqrt(varSum/n+1e-5)
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = (v-mean)*invStd*float64(w[i]) + float64(b[i])
	}
	return out
}

func GELU(x float64) float64 {
	c := math.Sqrt(2.0 / math.Pi)
	return 0.5 * x * (1.0 + math.Tanh(c*(x+0.044715*x*x*x)))
}

func linear(x []float64, w, b []float32, outDim int) []float64 {
	inDim := len(x)
	out := make([]float64, outDim)
	for j := 0; j < outDim; j++ {
		sum := float64(b[j])
		for i := 0; i < inDim; i++ {
			sum += x[i] * float64(w[i*outDim+j])
		}
		out[j] = sum
	}
	return out
}

func Softmax(scores []float64) []float64 {
	maxS := scores[0]
	for _, s := range scores[1:] {
		if s > maxS {
			maxS = s
		}
	}
	exps := make([]float64, len(scores))
	sum := 0.0
	for i, s := range scores {
		e := math.Exp(s - maxS)
		exps[i] = e
		sum += e
	}
	for i := range exps {
		exps[i] /= sum
	}
	return exps
}

// Embed computes wte[id] + wpe[pos] for each token in ids.
func (m *Model) Embed(ids []int) [][]float64 {
	e := m.Cfg.NEmbd
	rows := make([][]float64, len(ids))
	for pos, id := range ids {
		row := make([]float64, e)
		for j := 0; j < e; j++ {
			row[j] = float64(m.WTE[id*e+j]) + float64(m.WPE[pos*e+j])
		}
		rows[pos] = row
	}
	return rows
}

// MaskedAttention runs causal multi-head attention over x using mask (0=pad, 1=real).
// If mask is nil, all positions are treated as real (mask == 1).
func (m *Model) MaskedAttention(layerIdx int, x [][]float64, mask []int) [][]float64 {
	lw := m.Layers[layerIdx]
	e := m.Cfg.NEmbd
	nHead := m.Cfg.NHead
	headDim := e / nHead
	scale := math.Sqrt(float64(headDim))
	T := len(x)

	qs := make([][]float64, T)
	ks := make([][]float64, T)
	vs := make([][]float64, T)
	for t := 0; t < T; t++ {
		if mask != nil && mask[t] == 0 {
			continue
		}
		qkv := linear(x[t], lw.CAttnWeight, lw.CAttnBias, 3*e)
		qs[t] = qkv[:e]
		ks[t] = qkv[e : 2*e]
		vs[t] = qkv[2*e:]
	}

	out := make([][]float64, T)
	for t := 0; t < T; t++ {
		if mask != nil && mask[t] == 0 {
			out[t] = make([]float64, e)
			continue
		}
		concat := make([]float64, e)
		for h := 0; h < nHead; h++ {
			off := h * headDim
			var validPos []int
			var scores []float64
			for j := 0; j <= t; j++ {
				if mask != nil && mask[j] == 0 {
					continue
				}
				dot := 0.0
				for d := 0; d < headDim; d++ {
					dot += qs[t][off+d] * ks[j][off+d]
				}
				validPos = append(validPos, j)
				scores = append(scores, dot/scale)
			}
			weights := Softmax(scores)
			for idx, j := range validPos {
				w := weights[idx]
				for d := 0; d < headDim; d++ {
					concat[off+d] += w * vs[j][off+d]
				}
			}
		}
		out[t] = linear(concat, lw.CProjWeight, lw.CProjBias, e)
	}
	return out
}

// Block runs one full transformer block (ln_1 + attn + residual + ln_2 + MLP + residual).
func (m *Model) Block(layerIdx int, x [][]float64) [][]float64 {
	lw := m.Layers[layerIdx]
	e := m.Cfg.NEmbd
	T := len(x)

	norm1 := make([][]float64, T)
	for t := 0; t < T; t++ {
		norm1[t] = LayerNorm(x[t], lw.LN1Weight, lw.LN1Bias)
	}
	attnOut := m.MaskedAttention(layerIdx, norm1, nil)
	mid := make([][]float64, T)
	for t := 0; t < T; t++ {
		mid[t] = make([]float64, e)
		for j := 0; j < e; j++ {
			mid[t][j] = x[t][j] + attnOut[t][j]
		}
	}

	out := make([][]float64, T)
	for t := 0; t < T; t++ {
		n2 := LayerNorm(mid[t], lw.LN2Weight, lw.LN2Bias)
		fc := linear(n2, lw.CFCWeight, lw.CFCBias, 4*e)
		for j := range fc {
			fc[j] = GELU(fc[j])
		}
		proj := linear(fc, lw.MProjWeight, lw.MProjBias, e)
		out[t] = make([]float64, e)
		for j := 0; j < e; j++ {
			out[t][j] = mid[t][j] + proj[j]
		}
	}
	return out
}

// Logits computes the next-token logits for ids.
func (m *Model) Logits(ids []int) []float64 {
	rows := m.Embed(ids)
	for l := 0; l < m.Cfg.NLayer; l++ {
		rows = m.Block(l, rows)
	}
	last := LayerNorm(rows[len(rows)-1], m.LNFWeight, m.LNFBias)
	e := m.Cfg.NEmbd
	logits := make([]float64, m.Cfg.VocabSize)
	for tok := 0; tok < m.Cfg.VocabSize; tok++ {
		dot := 0.0
		for j := 0; j < e; j++ {
			dot += last[j] * float64(m.WTE[tok*e+j])
		}
		logits[tok] = dot
	}
	return logits
}

// TokensSpec mirrors tokens.json.
type TokensSpec struct {
	Count       int      `json:"count"`
	Temperature *float64 `json:"temperature,omitempty"`
	TopP        *float64 `json:"top_p,omitempty"`
	StopTokenID *int     `json:"stop_token_id,omitempty"`
}

// Generate generates tokens according to spec and optional stdin random floats.
func (m *Model) Generate(prompt []int, spec TokensSpec, randoms []float64) []int {
	seq := append([]int(nil), prompt...)
	out := make([]int, 0, spec.Count)
	for step := 0; step < spec.Count; step++ {
		logits := m.Logits(seq)
		var next int
		if spec.Temperature == nil {
			next = argmax(logits)
		} else {
			topP := 1.0
			if spec.TopP != nil {
				topP = *spec.TopP
			}
			next = SampleToken(logits, *spec.Temperature, topP, randoms[step])
		}
		if spec.StopTokenID != nil && next == *spec.StopTokenID {
			break
		}
		out = append(out, next)
		seq = append(seq, next)
	}
	return out
}

// SampleToken implements the exact course sampler from extension_designs/base.md.
func SampleToken(logits []float64, temperature, topP, r float64) int {
	scaled := make([]float64, len(logits))
	for i, l := range logits {
		scaled[i] = l / temperature
	}
	probs := Softmax(scaled)
	order := make([]int, len(probs))
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool {
		if probs[order[i]] != probs[order[j]] {
			return probs[order[i]] > probs[order[j]]
		}
		return order[i] < order[j]
	})
	var kept []int
	mass := 0.0
	for _, id := range order {
		if probs[id] <= 0 && len(kept) > 0 {
			break
		}
		kept = append(kept, id)
		mass += probs[id]
		if mass >= topP {
			break
		}
	}
	total := 0.0
	for _, id := range kept {
		total += probs[id] / mass
		if total > r {
			return id
		}
	}
	return kept[len(kept)-1]
}

func argmax(v []float64) int {
	best := 0
	for i := 1; i < len(v); i++ {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}
