You now have every piece of a complete text-in, text-out LLM: GPT-2
tokenization, a KV-cached transformer forward pass, and GPT-2 detokenization.
In this stage, you'll tie them together in the `complete` command and generate
English text directly from GPT-2's real 548 MB weights.

### The `complete` command

```bash
$ ./your_program.sh complete model.safetensors config.json <vocab_dir> prompt.txt tokens.json
```

Execute the full pipeline:

1. Read the text prompt from `prompt.txt` and tokenize it using `<vocab_dir>`
   (`vocab.json` + `merges.txt`) into `prompt_ids`.
2. Run your KV-cached generator on `model.safetensors`, `config.json`,
   `prompt_ids`, and `tokens.json` (`{"count": N}`, and optional `temperature` /
   `top_p` with stdin random numbers) to produce `token_ids`.
3. Detokenize `token_ids` using `<vocab_dir>` into `text`.
4. Print a single JSON object to stdout:

```json
{
  "token_ids": [262, 3139, 286, 262, 4141, 2066],
  "text": " the capital of the French Republic"
}
```

### Tests

The tester runs two cases:

1. **Hand-sized tiny model + tiny vocab**: verifies your `complete` pipeline
   quickly before loading 548 MB of weights.
2. **Real GPT-2 (124M weights, 548 MB)**: links GPT-2's `model.safetensors` and
   GPT-2's `vocab.json` / `merges.txt`, writes `"The capital of France is"` to
   `prompt.txt` and `{"count": 6}` to `tokens.json`, and runs:

```bash
$ ./your_program.sh complete model.safetensors config.json gpt2 prompt.txt tokens.json
```

Your program must print:

```json
{
  "token_ids": [262, 3139, 286, 262, 4141, 2066],
  "text": " the capital of the French Republic"
}
```

### Notes

- `craft` reuses your cached 548 MB GPT-2 weights and ~1.5 MB GPT-2 vocabulary
  files automatically.
- Like the `Run GPT-2` stage, the real GPT-2 test has a 300-second timeout and
  2 GB memory limit, so keep your KV cache active and avoid unpacking the
  548 MB weights into per-float heap objects.
- `token_ids` and `text` hold only the **newly generated** continuation, not
  the prompt.
