package inference

import (
	"math"
	"reflect"
	"testing"
)

func TestOracleMatchesUpstreamWorkedExamples(t *testing.T) {
	// Stage pq6: Embed tokens
	mEmbed := &Model{
		Cfg: Config{NEmbd: 2, NHead: 1, NLayer: 0, NPositions: 2, VocabSize: 2},
		WTE: []float32{1, 2, 3, 4},
		WPE: []float32{10, 20, 30, 40},
	}
	emb := mEmbed.Embed([]int{1, 0})
	if !reflect.DeepEqual(emb, [][]float64{{13, 24}, {31, 42}}) {
		t.Errorf("Embed = %v", emb)
	}

	// Stage mo0: Causal attention (1 head)
	mAttn1 := identityAttnModel(Config{NEmbd: 1, NHead: 1, NLayer: 1, NPositions: 4, VocabSize: 2})
	a1 := mAttn1.MaskedAttention(0, [][]float64{{1}, {2}}, nil)
	if math.Abs(a1[0][0]-1.0) > 1e-6 || math.Abs(a1[1][0]-1.8807970779778822) > 1e-6 {
		t.Errorf("mo0 attn = %v", a1)
	}

	// Stage bx7: Multi-head attention (2 heads)
	mAttn2 := identityAttnModel(Config{NEmbd: 2, NHead: 2, NLayer: 1, NPositions: 4, VocabSize: 2})
	a2 := mAttn2.MaskedAttention(0, [][]float64{{1, 0}, {0, 1}}, nil)
	if math.Abs(a2[1][0]-0.5) > 1e-6 || math.Abs(a2[1][1]-0.7310585786300049) > 1e-6 {
		t.Errorf("bx7 attn = %v", a2)
	}

	// Stage vb8 & hu4: Block residual + MLP
	mBlock := identityAttnModel(Config{NEmbd: 2, NHead: 1, NLayer: 1, NPositions: 4, VocabSize: 2})
	b1 := mBlock.Block(0, [][]float64{{1, 2}})
	if math.Abs(b1[0][0]-0.0) > 1e-4 || math.Abs(b1[0][1]-3.0) > 1e-4 {
		t.Errorf("vb8 block = %v", b1)
	}
	// Add MLP identity on first 2 dims of 8-wide hidden layer.
	mBlock.Layers[0].CFCWeight = make([]float32, 2*8)
	mBlock.Layers[0].CFCWeight[0*8+0] = 1
	mBlock.Layers[0].CFCWeight[1*8+1] = 1
	mBlock.Layers[0].MProjWeight = make([]float32, 8*2)
	mBlock.Layers[0].MProjWeight[0*2+0] = 1
	mBlock.Layers[0].MProjWeight[1*2+1] = 1
	b2 := mBlock.Block(0, [][]float64{{1, 2}})
	if math.Abs(b2[0][0]-(-0.15878819)) > 1e-4 || math.Abs(b2[0][1]-3.84116958) > 1e-4 {
		t.Errorf("hu4 block = %v", b2)
	}

	// Stage wi3: Logits
	mLogits := identityAttnModel(Config{NEmbd: 2, NHead: 1, NLayer: 1, NPositions: 4, VocabSize: 2})
	mLogits.WTE = []float32{1, 1, 1, -1}
	mLogits.LNFWeight = []float32{0, 0}
	mLogits.LNFBias = []float32{1, -1}
	lg := mLogits.Logits([]int{0})
	if math.Abs(lg[0]-0.0) > 1e-6 || math.Abs(lg[1]-2.0) > 1e-6 {
		t.Errorf("wi3 logits = %v", lg)
	}

	// Stage df2: SampleToken
	if got := SampleToken([]float64{0, 0}, 1.0, 1.0, 0.6); got != 1 {
		t.Errorf("df2 SampleToken = %d, want 1", got)
	}
	if got := SampleToken([]float64{0, 0}, 1.0, 1.0, 0.4); got != 0 {
		t.Errorf("df2 SampleToken = %d, want 0", got)
	}
}

func TestSafetensorsAndQuantizationRoundTrip(t *testing.T) {
	q, sc := QuantizePerColumn(2, 3, []float32{-64, -0.25, 0, 63.5, 0.5, -0.4})
	deq, err := Dequantize(q, []int{2, 3}, sc)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{-64, -0.25, 0, 63.5, 0.5, -0.4}
	for i := range want {
		if math.Abs(float64(deq[i]-want[i])) > 0.6 {
			t.Errorf("deq[%d] = %f, want ~%f", i, deq[i], want[i])
		}
	}
	raw, err := WriteSafetensors([]Tensor{
		{Name: "w", DType: "I8", Shape: []int{2, 3}, I8: q},
		{Name: "w.scale", DType: "F32", Shape: []int{3}, F32: sc},
	})
	if err != nil || len(raw) < 20 {
		t.Fatalf("WriteSafetensors: len=%d err=%v", len(raw), err)
	}
}
