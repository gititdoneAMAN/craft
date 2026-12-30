Real inference servers handle multiple prompts at once by stacking them into a
batch. Because prompts rarely have the same length, shorter ones are padded—and
attention must ignore every padded slot. In this stage, you'll implement
`batch-attn` to run masked causal multi-head attention over a batch of
sequences.

### Why an attention mask?

Suppose a batch contains two sequences of length 3, where sequence 0 is
left-padded with one unused slot:

```text
sequence 0    [PAD]  "Hi"   "there"     mask: [0, 1, 1]
sequence 1    "The"  "cat"  "sat"       mask: [1, 1, 1]
```

If sequence 0 ran ordinary causal attention, `"Hi"` and `"there"` would attend
to `[PAD]`, letting arbitrary padding numbers corrupt their softmax weights and
outputs. An attention mask prevents any token from attending to positions where
`mask[b][j] == 0`.

### The `batch-attn` command

```bash
$ ./your_program.sh batch-attn model.safetensors config.json <layer> batch_input.json mask.json
```

- `model.safetensors`, `config.json`, and `<layer>` are identical to `attn`.
- `batch_input.json` is a 3D JSON array of shape `[batch_size, seq_len, n_embd]`.
- `mask.json` is a 2D JSON array of shape `[batch_size, seq_len]` containing
  only `0` (padding) and `1` (real token).

For each sequence `b` in the batch and each position `t` from `0` to
`seq_len - 1`:

1. If `mask[b][t] == 0`, set `output[b][t]` to a row of `n_embd` zeros
   (`[0.0, ..., 0.0]`).
2. If `mask[b][t] == 1`:
   - Compute queries, keys, and values from `batch_input[b]` as in `attn`.
   - For each head, score position `t` **only** against positions `j <= t`
     where `mask[b][j] == 1` (equivalently, drop padded positions before
     softmax).
   - Softmax those kept scores into weights, take the weighted average of the
     corresponding value slices, concatenate heads, and project with
     `c_proj.weight` + `c_proj.bias`.

Print the 3D JSON array `output` of shape `[batch_size, seq_len, n_embd]`.

### Worked example

With `n_embd = 2`, `n_head = 1`, identity attention weights, `mask = [[0, 1, 1], [1, 1, 1]]`,
and sequence 0 carrying poison padding `[100, 100]` at position 0:

- Sequence 0, position 0 (`mask == 0`): outputs `[0.0, 0.0]`.
- Sequence 0, position 1 (`mask == 1`): only attends to position 1 (position 0
  is masked out!), so its output ignores `[100, 100]` completely.
- Sequence 0, position 2 (`mask == 1`): attends only to positions 1 and 2.

### Tests

The tester will run `batch-attn` on:

```bash
$ ./your_program.sh batch-attn model.safetensors config.json 0 batch_input.json mask.json
```

1. A hand-sized 2-sequence left-padded batch whose padding slot holds `[100, 100]`
   (so omitting the mask causes a large error).
2. A random-weight 2-layer, 2-head batch with different pad lengths per
   sequence, testing both layer `0` and layer `1`.

The tester allows a tolerance of `0.0001` on each number.

### Notes

- Be careful not to run softmax over an empty set of scores for padded rows
  (`mask[b][t] == 0`): handle `mask[b][t] == 0` directly by outputting zeros.
- Every sequence in the batch with `mask == 1` on its real suffix must match
  running single-sequence `attn` on those unpadded rows alone.
