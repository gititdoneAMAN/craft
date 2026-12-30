GPT-2's weights take 548 MB in 32-bit floats (`F32`). Storing each weight as a
signed 8-bit integer (`I8`) with a small floating-point scale shrinks linear
layers by nearly 4×. In this stage, you'll extend your safetensors loader for
`I8` tensors and implement `dequantize`.

### How symmetric INT8 quantization works

A quantized tensor `X` is stored in `model.safetensors` as:

- `X` with `"dtype": "I8"` — **signed** 8-bit two's-complement integers from
  `-128` to `127`, packed at **1 byte per number**.
- `X.scale` with `"dtype": "F32"` — the floating-point scale factor(s).

Two scale shapes are used:

1. **Per-tensor (`X.scale` has shape `[1]`)**: every element `q` in `X`
   dequantizes to:
   ```text
   value = float32(q) * scale[0]
   ```
2. **Per-column (`X` has 2D shape `[rows, cols]` and `X.scale` has shape
   `[cols]`)**: element at row `r`, column `c` dequantizes using column `c`'s
   scale:
   ```text
   value[r, c] = float32(X[r, c]) * scale[c]
   ```

Why per-column? In GPT-2, every linear weight matrix has shape
`[in_features, out_features]`, so each column `c` corresponds to one output
channel.

For example, suppose `w` has `dtype: "I8"`, `shape: [2, 3]`, values
`[-128, -1, 0, 127, 2, -4]`, and `w.scale` has `shape: [3]`, values
`[0.5, 0.25, 0.1]`:

| Row | Col 0 (`× 0.5`) | Col 1 (`× 0.25`) | Col 2 (`× 0.1`) |
| --- | --- | --- | --- |
| 0 | `-128 × 0.5 = -64.0` | `-1 × 0.25 = -0.25` | `0 × 0.1 = 0.0` |
| 1 | `127 × 0.5 = 63.5` | `2 × 0.25 = 0.5` | `-4 × 0.1 = -0.4` |

### The `dequantize` command

```bash
$ ./your_program.sh dequantize model.safetensors
```

Find every tensor in `model.safetensors` whose `dtype` is `"I8"`, dequantize it
using its companion `<name>.scale` tensor, and print a JSON array sorted by
tensor `name` (excluding `*.scale` and any non-`I8` tensors):

```json
[
  {
    "name": "w",
    "shape": [2, 3],
    "values": [-64.0, -0.25, 0.0, 63.5, 0.5, -0.4]
  }
]
```

`values` is the flat row-major list of dequantized floats.

### Tests

The tester will write `model.safetensors` and run:

```bash
$ ./your_program.sh dequantize model.safetensors
```

1. A per-tensor `I8` tensor with `[-128, -1, 0, 127]` and scale `[0.25]`
   (catches unsigned `uint8` bugs where `-1` reads as `255`).
2. The `[2, 3]` per-column matrix above with distinct column scales
   `[0.5, 0.25, 0.1]` (catches per-row vs per-column indexing bugs).
3. A file containing multiple `I8` tensors plus an `F32` tensor (verifies name
   sorting and that only `I8` tensors appear in the output).

The tester allows a tolerance of `0.0001` on each number.

### Notes

- Read `I8` as **signed** 8-bit integers (`int8` / `i8` / `struct` format `"b"`),
  not unsigned bytes (`uint8` / `u8` / `"B"`).
- Note that `I8` uses **1 byte** per element, unlike `F32` and `I32` which use
  4 bytes per element! Update your safetensors loader's byte-slice stride
  accordingly.
{{#lang_is_python}}
- `memoryview(data)[start:end].cast("b")` gives signed 8-bit integers without
  copying.
{{/lang_is_python}}
{{#lang_is_go}}
- Cast each byte with `int8(raw[i])` before converting to `float32`.
{{/lang_is_go}}
{{#lang_is_rust}}
- Cast each byte with `b as i8 as f32`.
{{/lang_is_rust}}
