Your encoder can emit special token IDs. In this stage, you'll add
`--special-tokens` to `decode` so special token IDs render as their exact text.

### Decoding across special token boundaries

`specials.json` maps special token strings to IDs (for example
`{"<|endoftext|>": 50256}`). Invert it so you can look up special IDs while
walking `ids.json`.

A special token is an atomic boundary: regular token bytes **before** a special
token must be decoded to UTF-8 and flushed before emitting the special token's
text, and regular token bytes **after** it start a fresh byte buffer.

For example, take the wave emoji `👋` (`[41840, 233]` in GPT-2). Without a
special token in between, `[41840, 233]` joins all 4 bytes and decodes to `"👋"`.
With `<|endoftext|>` inserted between them (`[41840, 50256, 233]`):

1. Buffer `[41840]` (3 cut-off UTF-8 bytes) flushes before `50256` → `"\uFFFD"`.
2. Special token `50256` appends `"<|endoftext|>"`.
3. Buffer `[233]` (1 stray continuation byte) flushes at the end → `"\uFFFD"`.

The output is `"\uFFFD<|endoftext|>\uFFFD"`, **not** `"👋<|endoftext|>"`.

### The `decode --special-tokens` command

```bash
$ ./your_program.sh decode ids.json --vocab gpt2 --special-tokens specials.json
```

For `[15496, 50256, 995]` with `{"<|endoftext|>": 50256}`, your program prints:

```json
"Hello<|endoftext|> world"
```

### Tests

The tester will run `decode` with GPT-2's `vocab.json` and `specials.json`:

```bash
$ ./your_program.sh decode ids.json --vocab gpt2 --special-tokens specials.json
```

With `[15496, 50256, 995]`, your program must print:

```json
"Hello<|endoftext|> world"
```

The tester will also test consecutive special tokens, custom special tokens
outside GPT-2's `vocab.json` (like `50257`), round-trips with `encode`, and a
multi-byte emoji interrupted by a special token (`[41840, 50256, 233]`).

### Notes

- If an ID appears in both `vocab.json` and `specials.json` (like `50256` in
  GPT-2), `specials.json` takes precedence so it acts as a special-token
  boundary.
- Print the result as a JSON string using your JSON library.
