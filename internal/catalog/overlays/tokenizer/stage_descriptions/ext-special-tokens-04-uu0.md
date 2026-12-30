If untrusted user text contains `<|endoftext|>` or `<|system|>`, silently
turning it into a special token lets a user inject control tokens into a
model's prompt. In this stage, you'll add `--disallowed-special` to `encode`
to control how special tokens in input text are handled.

### Why reject disallowed special tokens?

OpenAI's `tiktoken` refuses to encode text containing a special token unless
the caller explicitly permits it. Production tokenizers expose three policies:

| Mode (`--disallowed-special`) | Behavior when a special token appears in `text.txt` |
| --- | --- |
| `allow` (or omitted) | Emit its special token ID (previous stage's behavior) |
| `none` | Treat it as ordinary text and BPE-encode its characters |
| `all` | Refuse to encode: exit non-zero, print an error naming the special token to stderr, and print nothing to stdout |

For example, encoding `"Hello<|endoftext|>"` with `{"<|endoftext|>": 50256}`:

- `--disallowed-special allow` → `[15496, 50256]` (exit 0)
- `--disallowed-special none` → `[15496, 27, 91, 437, 1659, 5239, 91, 29]` (exit 0)
- `--disallowed-special all` → exits non-zero, writes an error containing
  `<|endoftext|>` to stderr, and writes nothing to stdout

When `text.txt` contains **no** special token from `specials.json`,
`--disallowed-special all` succeeds normally and prints the token IDs.

### The `--disallowed-special` option

```bash
$ ./your_program.sh encode text.txt --vocab gpt2 --special-tokens specials.json --disallowed-special all
```

### Tests

The tester will run all three modes (`all`, `none`, `allow`) against GPT-2's
vocabulary and `specials.json`:

1. Text containing `<|endoftext|>` with `--disallowed-special all`: must exit
   with a non-zero exit code, print nothing to stdout, and mention
   `<|endoftext|>` on stderr.
2. Ordinary text without any special token with `--disallowed-special all`:
   must exit 0 and print the normal token IDs.
3. Text containing `<|endoftext|>` with `--disallowed-special none`: must exit 0
   and encode `<|endoftext|>` as ordinary subwords
   `[27, 91, 437, 1659, 5239, 91, 29]`.
4. Text containing `<|endoftext|>` with `--disallowed-special allow`: must exit
   0 and emit `[50256]`.

### Notes

- Make sure `--disallowed-special all` checks every key in `specials.json` and
  prints the offending token string to stderr so callers know which token
  triggered the rejection.
- Do not print partial JSON to stdout when rejecting an input.
