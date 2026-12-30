In this stage, you'll implement `batch-generate` to generate continuations for
several prompts of different lengths in a single batched pass.

### Left-padding and position IDs

When batching prompts of different lengths—say `prompt 0 = [0]` (length 1) and
`prompt 1 = [0, 1, 0]` (length 3)—we align their **final** token at the right
edge by left-padding shorter prompts to `max_len = 3`:

```text
index           0      1      2
prompt 0:     [PAD]  [PAD]   [0]     mask: [0, 0, 1]   positions: [-, -, 0]
prompt 1:      [0]    [1]    [0]     mask: [1, 1, 1]   positions: [0, 1, 2]
```

Two rules make every prompt in the batch produce the **exact** same tokens as
running `generate` on each prompt independently:

1. **Real position IDs, not padded indices**: For prompt `b` with length `L_b`
   and `P_b = max_len - L_b` leading pad tokens, the real token at batch index
   `t >= P_b` uses `wpe.weight` row **`t - P_b`**, NOT row `t`! Above, prompt
   0's token at index 2 is its **first** token, so it must add `wpe.weight[0]`.
   Its first generated token will then sit at position `1` (`L_b`), its second
   at position `2` (`L_b + 1`), and so on.
2. **Masked causal attention**: Throughout every layer (prefill and every
   subsequent decode step), positions with `mask[b][j] == 0` are ignored in
   attention, and padded slots stay zeroed.

Because all prompts share the same rightmost index `max_len - 1`, one forward
pass scores the next token for every prompt in the batch simultaneously.

### The `batch-generate` command

```bash
$ ./your_program.sh batch-generate model.safetensors config.json prompts.json tokens.json
```

- `prompts.json` is a 2D JSON array of prompt token ID lists, each non-empty,
  possibly of different lengths:

```json
[
  [0],
  [0, 1, 0]
]
```

- `tokens.json` holds `{"count": N}` (greedy decoding, lowest ID on a tie).

Print a 2D JSON array of shape `[batch_size, count]` holding the newly
generated token IDs for each prompt, in prompt order:

```json
[
  [1, 0],
  [0, 1]
]
```

### Tests

The tester will run:

```bash
$ ./your_program.sh batch-generate model.safetensors config.json prompts.json tokens.json
```

1. A worked 2-prompt variable-length batch where using the padded index `t`
   instead of the real position `t - P_b` changes the generated tokens.
2. A 3-prompt batch of lengths `[1, 2, 4]` on a 2-layer, 2-head random-weight
   model generating 4 new tokens per prompt.

All token IDs must match exact greedy generation of each prompt.

### Notes

- Padded positions can embed as zeros (they are never attended to and their
  block outputs are never used for logits).
- If you maintain a batched KV cache, keep `mask[b]` alongside the cached keys
  and values so each decode step skips the leading `P_b` pad entries for
  sequence `b`—or store per-sequence KV caches of real tokens only.
