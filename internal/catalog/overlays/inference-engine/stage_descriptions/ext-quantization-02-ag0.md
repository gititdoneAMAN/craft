Now that your engine can read and dequantize `I8` tensors, you'll update
`generate` to run mixed-precision models whose linear projection weights are
stored as 8-bit integers.

### Mixed-precision GPT-2 weights

In weight-only INT8 quantization, the big 2D projection matrices store signed
8-bit weights alongside per-column `F32` scales, while smaller sensitivity-heavy
tensors remain `F32`:

| Quantized (`I8` + `<name>.scale` `F32`) | Kept in `F32` |
| --- | --- |
| `h.<l>.attn.c_attn.weight` (`[n_embd, 3*n_embd]`) | `wte.weight`, `wpe.weight` |
| `h.<l>.attn.c_proj.weight` (`[n_embd, n_embd]`) | `h.<l>.ln_1.*`, `h.<l>.ln_2.*`, `ln_f.*` |
| `h.<l>.mlp.c_fc.weight` (`[n_embd, 4*n_embd]`) | all `*.bias` tensors |
| `h.<l>.mlp.c_proj.weight` (`[4*n_embd, n_embd]`) | |

When multiplying a row `x` of length `in_dim` by a quantized weight matrix `W`
of shape `[in_dim, out_dim]`:

```text
// Either dequantize W[k, j] = float32(W_i8[k, j]) * scale[j], or factor scale[j] out:
out[j] = (sum over k of x[k] * float32(W_i8[k, j])) * scale[j] + bias[j]
```

Factoring `scale[j]` outside the inner dot product gives the same result with
even fewer multiplications—and avoids ever materializing a full `F32` copy of
the weight matrix in memory!

### The `generate` command on quantized models

```bash
$ ./your_program.sh generate model.safetensors config.json ids.json tokens.json
```

Check each weight tensor's `dtype`:

- If `"F32"`, multiply as before (keeping full compatibility with every
  earlier stage).
- If `"I8"`, apply its `<name>.scale` tensor (either per-tensor `[1]` or
  per-column `[out_dim]`) during matrix multiplication.

### Tests

The tester will run `generate` on:

```bash
$ ./your_program.sh generate model.safetensors config.json ids.json tokens.json
```

1. A hand-sized 1-layer quantized model with negative `I8` weights and distinct
   per-column scales, verifying exact generated token IDs.
2. A 2-layer, 2-head quantized random-weight model generating 4 new tokens
   (constructed so ignoring scales, transposing scales, or reading `I8` as
   unsigned all change the generated tokens).

### Notes

- Keep `F32` models working unchanged: regression tests still run the base
  stages on `F32` files.
- Keep your KV cache working for quantized models as well—the cached keys and
  values are still `F32` vectors after `c_attn` finishes.
