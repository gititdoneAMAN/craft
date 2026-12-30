// Package inference implements safetensors encoding, a reference GPT-2 forward
// pass oracle, and stage testers for craft's inference-engine extensions.
package inference

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"sort"
)

// Tensor represents a single safetensors entry supporting F32, I32, and I8.
type Tensor struct {
	Name  string
	DType string // "F32", "I32", or "I8"
	Shape []int
	F32   []float32
	I32   []int32
	I8    []int8
}

// WriteSafetensors serializes tensors into the HuggingFace safetensors binary format.
func WriteSafetensors(tensors []Tensor) ([]byte, error) {
	sorted := make([]Tensor, len(tensors))
	copy(sorted, tensors)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].Name < sorted[j].Name })

	type entry struct {
		DType       string `json:"dtype"`
		Shape       []int  `json:"shape"`
		DataOffsets [2]int `json:"data_offsets"`
	}
	header := make(map[string]entry, len(sorted))
	var raw bytes.Buffer

	for _, t := range sorted {
		start := raw.Len()
		switch t.DType {
		case "F32":
			for _, v := range t.F32 {
				var b [4]byte
				binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
				raw.Write(b[:])
			}
		case "I32":
			for _, v := range t.I32 {
				var b [4]byte
				binary.LittleEndian.PutUint32(b[:], uint32(v))
				raw.Write(b[:])
			}
		case "I8":
			for _, v := range t.I8 {
				raw.WriteByte(byte(v))
			}
		default:
			return nil, fmt.Errorf("unsupported dtype %q for tensor %s", t.DType, t.Name)
		}
		header[t.Name] = entry{
			DType:       t.DType,
			Shape:       t.Shape,
			DataOffsets: [2]int{start, raw.Len()},
		}
	}

	headerBytes, err := json.Marshal(header)
	if err != nil {
		return nil, err
	}
	var out bytes.Buffer
	var hlen [8]byte
	binary.LittleEndian.PutUint64(hlen[:], uint64(len(headerBytes)))
	out.Write(hlen[:])
	out.Write(headerBytes)
	out.Write(raw.Bytes())
	return out.Bytes(), nil
}

// QuantizePerColumn performs symmetric INT8 absmax quantization per output column
// of a row-major [rows, cols] matrix.
func QuantizePerColumn(rows, cols int, weights []float32) ([]int8, []float32) {
	q := make([]int8, rows*cols)
	scales := make([]float32, cols)
	for c := 0; c < cols; c++ {
		maxAbs := float32(0)
		for r := 0; r < rows; r++ {
			v := float32(math.Abs(float64(weights[r*cols+c])))
			if v > maxAbs {
				maxAbs = v
			}
		}
		scale := maxAbs / 127.0
		if scale == 0 {
			scale = 1.0
		}
		scales[c] = scale
		for r := 0; r < rows; r++ {
			val := math.Round(float64(weights[r*cols+c]) / float64(scale))
			if val > 127 {
				val = 127
			} else if val < -128 {
				val = -128
			}
			q[r*cols+c] = int8(val)
		}
	}
	return q, scales
}

// Dequantize applies a per-tensor ([1]) or per-column ([cols]) F32 scale to I8 weights.
func Dequantize(q []int8, shape []int, scale []float32) ([]float32, error) {
	out := make([]float32, len(q))
	if len(scale) == 1 {
		s := scale[0]
		for i, v := range q {
			out[i] = float32(v) * s
		}
		return out, nil
	}
	if len(shape) == 2 && len(scale) == shape[1] {
		rows, cols := shape[0], shape[1]
		for r := 0; r < rows; r++ {
			for c := 0; c < cols; c++ {
				out[r*cols+c] = float32(q[r*cols+c]) * scale[c]
			}
		}
		return out, nil
	}
	return nil, fmt.Errorf("incompatible scale length %d for shape %v", len(scale), shape)
}
