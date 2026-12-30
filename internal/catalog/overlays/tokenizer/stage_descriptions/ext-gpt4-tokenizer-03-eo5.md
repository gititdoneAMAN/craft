GPT-4's `cl100k_base` tokenizer splits text differently from GPT-2 before
merging. In this stage, you'll add `--pretokenize cl100k_base` to `encode` so
your tokenizer chunks text the way GPT-4 does.

### Why GPT-4 changed the split pattern

GPT-2's pattern had several quirks that hurt code, numbers, and uppercase text:

- `DON'T` split into `DON`, `'`, `T` because contractions were case-sensitive.
- Large numbers were one long chunk, so `1999` might be a single token while
  `2026` became `20` and `26` arbitrarily.
- Runs of indentation spaces in Python or JSON took one token per space.

GPT-4's `cl100k_base` pattern from
[`tiktoken`](https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py)
fixes all three:

```text
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

Compare each branch with GPT-2:

1. `(?i:'s|'t|'re|'ve|'m|'ll|'d)` — **case-insensitive contractions**: `DON'T`
   splits into `"DON"` and `"'T"`.
2. `[^\r\n\p{L}\p{N}]?\p{L}+` — **letters may absorb one leading non-newline
   character** (not only a space): `"foo.bar"` splits into `"foo"` and `".bar"`.
3. `\p{N}{1,3}` — **numbers split into 1–3 digit chunks, with no leading
   space**: `" 1999"` splits into `" "`, `"199"`, and `"9"`.
4. ` ?[^\s\p{L}\p{N}]+[\r\n]*` — **punctuation may include trailing newlines**:
   `"Hello!\n\n"` splits into `"Hello"` and `"!\n\n"`.
5. `\s*[\r\n]+` — **whitespace ending in newlines** stays together (`"  \r\n"`).
6. `\s+(?!\S)` and `\s+` — **runs of spaces** stay together up to the space
   claimed by the next word: `"    def"` splits into `"   "` and `" def"`.

### The `--pretokenize cl100k_base` option

```bash
$ ./your_program.sh encode text.txt --ranks vocab.tiktoken --pretokenize cl100k_base
```

Split `text.txt` into chunks using the `cl100k_base` pattern, encode each chunk
independently with `--ranks`, and concatenate the resulting token IDs.

For example, with a ranks file containing every ASCII byte plus `" 1"` (rank
300) and `"199"` (rank 301), encoding `" 1999"` splits into `" "`, `"199"`,
`"9"`: `" 1"` cannot merge across the chunk boundary, while `"199"` merges to
`301`.

### Tests

The tester will write ` 1999` and a small `.tiktoken` file to disk and run:

```bash
$ ./your_program.sh encode text.txt --ranks vocab.tiktoken --pretokenize cl100k_base
```

The tester will also verify:
- Case-insensitive contractions (`DON'T` → `"DON"`, `"'T"`)
- Non-space prefix on letters (`foo.bar` → `"foo"`, `".bar"`)
- Indented code (`"    def f():\n"` → `"   "`, `" def"`, `" f"`, `"():\n"`)
- CRLF line endings (`"a\r\nb"`) and Unicode letters/marks (`"हिंदी"`)

### Notes

{{#lang_is_python}}
- The `regex` package already installed in your project supports `(?i:...)`,
  `\p{L}`, `\p{N}`, and `(?!\S)` unchanged.
- Open `text.txt` with `open(path, "r", encoding="utf-8", newline="")` (or read
  bytes with `"rb"` and `.decode("utf-8")`) so Python's universal newlines mode
  does not silently turn `\r\n` into `\n`.
{{/lang_is_python}}
{{#lang_is_go}}
- `regexp2/v2` compiled with `regexp2.None` runs the pattern unchanged.
{{/lang_is_go}}
{{#lang_is_rust}}
- `fancy_regex::Regex::new` runs the pattern unchanged.
{{/lang_is_rust}}
{{#lang_is_typescript}}
- JavaScript's `RegExp` lacks inline `(?i:...)` modifiers in some runtimes;
  expand the contraction branch to
  `'(?:[sStTmMdD]|[rR][eE]|[vV][eE]|[lL][lL])`, replace `\s` with
  `\p{White_Space}` and `\S` with `\P{White_Space}`, and compile with flags
  `gu`.
{{/lang_is_typescript}}
{{#lang_is_java}}
- Compile with `Pattern.UNICODE_CHARACTER_CLASS` so `\s`, `\p{L}`, and `\p{N}`
  follow Unicode rules.
{{/lang_is_java}}
{{#lang_is_cpp}}
- Compile with `PCRE2_UTF | PCRE2_UCP` so `\s`, `\p{L}`, and `\p{N}` follow
  Unicode rules.
{{/lang_is_cpp}}
