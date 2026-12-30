You can already decode `.tiktoken` files, merge byte pairs by rank, and split
text with GPT-4's pattern. In this stage, you'll run your encoder and decoder on
OpenAI's full `cl100k_base.tiktoken` file (100,256 tokens) and match GPT-4's
exact token IDs.

### Matching GPT-4

With `cl100k_base.tiktoken` and `--pretokenize cl100k_base`:

- `"Hello world"` encodes as `[9906, 1917]` (compared to GPT-2's `[15496, 995]`).
- `" 1999 + 2026"` splits numbers into 3-digit groups: `" "`, `"199"`, `"9"`,
  `" +"`, `" "`, `"202"`, `"6"`.
- `"    def add(a, b):\n        return a + b\n"` compresses 4-space and 8-space
  indentation into single tokens, using far fewer tokens than GPT-2.

### Tests

The tester will provide `cl100k_base.tiktoken` and run both `encode` and
`decode`:

```bash
$ ./your_program.sh encode text.txt --ranks cl100k_base.tiktoken --pretokenize cl100k_base
$ ./your_program.sh decode ids.json --ranks cl100k_base.tiktoken
```

For `"Hello world"`, `encode` must print:

```json
[9906, 1917]
```

And `decode` on `[9906, 1917]` must print:

```json
"Hello world"
```

The tester will also test `" 1999 + 2026"`, `"strawberry strawberry"`,
`"DON'T stop!"`, indented Python code, Hindi text, emojis, and round-trip
decoding of all generated token IDs back to the exact original strings.

### Notes

- `craft` downloads `cl100k_base.tiktoken` (~1.6 MB) once automatically and
  mounts it read-only inside the test container.
- All 100,256 entries in `cl100k_base.tiktoken` fit comfortably in memory as a
  hash map (`bytes → rank` and `rank → bytes`).
- None of the test inputs in this stage contain special tokens like
  `<|endoftext|>`.
