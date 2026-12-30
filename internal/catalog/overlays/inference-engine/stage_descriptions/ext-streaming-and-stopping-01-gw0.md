So far, `generate` always produces the exact number of tokens in `count`. Real
language models also emit a special end-of-sequence (EOS) token—such as GPT-2's
`<|endoftext|>` (ID `50256`)—to signal that the answer is finished. In this
stage, you'll update `generate` to stop early when it generates `stop_token_id`.

### Why stop tokens?

Without a stop token, an engine asked for up to 200 tokens keeps rambling long
after finishing its answer. Checking each generated token against an optional
`stop_token_id` lets generation terminate cleanly the moment the model finishes.

### The `stop_token_id` field

`tokens.json` may now include an optional integer field `stop_token_id`:

```json
{ "count": 5, "stop_token_id": 2 }
```

Run `generate` as before:

```text
new_ids = []
repeat up to count times:
    next_id = pick next token (greedy, or sampled if temperature is present)
    if stop_token_id is set and next_id == stop_token_id:
        stop immediately (do NOT append next_id to new_ids)
    append next_id to new_ids
    feed next_id into the KV cache for the next step
print new_ids as a JSON array
```

Notice two important rules:

1. **Exclude `stop_token_id` from the output**: If the model produces tokens
   `0`, `1`, and then `2` (`stop_token_id: 2`), print `[0, 1]`. If the very
   first generated token is `stop_token_id`, print `[]`.
2. **Stop reading stdin on early exit**: When sampling (`temperature` and
   `top_p` are set), stop immediately without reading any further random numbers
   from stdin once `stop_token_id` is chosen.

When `stop_token_id` is omitted from `tokens.json`, `generate` keeps its exact
previous behavior.

### Tests

The tester will run `generate` with:

```bash
$ ./your_program.sh generate model.safetensors config.json ids.json tokens.json
```

1. A worked model where greedy decoding produces `0, 1, 2, ...` with
   `{"count": 5, "stop_token_id": 2}` → must print `[0, 1]`.
2. A model whose very first generated token equals `stop_token_id` → must print
   `[]`.
3. A model that never emits `stop_token_id` within `count` steps → must print
   all `count` generated tokens.
4. A sampled run (`temperature` and `top_p` present) that hits `stop_token_id`
   before `count` steps.

### Notes

- `stop_token_id` can be `0`, so check whether the field is **present** in
  `tokens.json` rather than treating `0` as "unset".
{{#lang_is_go}}
- Decode `StopTokenID *int` (`json:"stop_token_id"`) so a missing field is
  `nil` while `"stop_token_id": 0` is a non-nil pointer to `0`.
{{/lang_is_go}}
{{#lang_is_rust}}
- Use `Option<usize>` (or `Option<u32>`) for `stop_token_id`.
{{/lang_is_rust}}
{{#lang_is_python}}
- Check `stop_id = tokens_cfg.get("stop_token_id")` with `stop_id is not None`
  rather than `if stop_id:`.
{{/lang_is_python}}
