Language models reserve special tokens like `<|endoftext|>` to mark document
boundaries, roles, and control signals. In this stage, you'll add
`--special-tokens` to `encode` so special tokens map directly to their fixed
IDs instead of being split into subwords.

### Why special tokens?

Without special-token handling, GPT-2 splits `<|endoftext|>` into seven ordinary
tokens: `[27, 91, 437, 1659, 5239, 91, 29]`. During training and inference,
however, the model treats `<|endoftext|>` as a single atomic token with ID
`50256`.

### The `--special-tokens` option

```bash
$ ./your_program.sh encode text.txt --vocab gpt2 --special-tokens specials.json
```

`specials.json` is a JSON object mapping each special token string to its
integer ID:

```json
{
  "<|endoftext|>": 50256,
  "<|system|>": 50257
}
```

Encode `text.txt` like this:

1. Scan `text.txt` from left to right for occurrences of any key in
   `specials.json`. If two special tokens match at the same starting position,
   the **longest** match wins.
2. Each matched special token emits its exact ID from `specials.json`.
3. Each ordinary text slice between special tokens is pretokenized and
   BPE-encoded **independently** using `--vocab`.

Because each ordinary slice is encoded on its own, neither pretokenization nor
BPE merges can cross a special token boundary:

```text
"Hello<|endoftext|> world"
  ├─ "Hello"         → [15496]
  ├─ "<|endoftext|>" → [50256]
  └─ " world"        → [995]
output: [15496, 50256, 995]
```

And in `"don<|endoftext|>'t"`, the `'t` sits in its own slice, separate from
`don`.

### Tests

The tester will write `Hello<|endoftext|> world` to `text.txt` and
`{"<|endoftext|>": 50256}` to `specials.json`, then run:

```bash
$ ./your_program.sh encode text.txt --vocab gpt2 --special-tokens specials.json
```

Your program must print:

```json
[15496, 50256, 995]
```

The tester will also test:
- Multiple special tokens, including overlapping prefixes (`<|im|>` vs
  `<|im_start|>`) where longest-match-first matters
- Adjacent special tokens (`<|endoftext|><|endoftext|>`) and special tokens at
  the start and end of input
- Near-miss strings like `<|endoftex` (encoded as normal text)
- An empty `specials.json` (`{}`)
- Pretokenization reset across a special token boundary

### Notes

- If you build a regular expression by joining the keys of `specials.json` with
  `|`, **escape regex metacharacters** in each key first (`<|endoftext|>` itself
  contains `|`!), and sort keys by descending length so longer matches win.
- When `specials.json` is empty (`{}`), skip special-token splitting and encode
  the entire text normally.
