Your inference engine turns token IDs into next token IDs, while humans type
text. In this stage, you'll implement the `tokenize` command to turn a plain
text prompt into GPT-2 token IDs using `vocab.json` and `merges.txt`.

### How GPT-2 tokenizes text

GPT-2 uses byte-level Byte-Pair Encoding (BPE) over two files in `<vocab_dir>`:

- **`vocab.json`**: maps each token string to its integer ID (e.g. `"Hello"` →
  `15496`, `"Ġworld"` → `995`).
- **`merges.txt`**: starts with a `#version: 0.2` header line, followed by
  50,000 merge pairs `left right` in rank order (line position = rank; lower
  rank merges first).

Because `vocab.json` stores tokens as UTF-8 JSON keys, GPT-2 maps every byte
`0–255` to a printable Unicode character:

- Bytes `33–126`, `161–172`, and `174–255` map to their own Unicode code point
  (`33` → `'!'`, `97` → `'a'`).
- The remaining 68 bytes (`0–32`, `127–160`, `173`), in increasing order, map
  to `U+0100` through `U+0143` (so space `32` → `'Ġ'` `U+0120`, newline `10` →
  `'Ċ'` `U+010A`, tab `9` → `'ĉ'` `U+0109`).

To tokenize text:

1. **Pretokenize** the text into chunks using GPT-2's split rules (applied left
   to right, in priority order):
   - Contractions (case-sensitive): `'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`
   - Optional single ASCII space (`' '`) followed by one or more letters
   - Optional single ASCII space (`' '`) followed by one or more digits
   - Optional single ASCII space (`' '`) followed by one or more non-letter,
     non-digit, non-whitespace characters (punctuation)
   - Whitespace runs: whitespace before non-whitespace leaves the last
     whitespace character alone (e.g. `"foo   bar"` → `"foo"`, `"  "`,
     `" bar"`); trailing whitespace stays together; standalone whitespace
     matches one character (so `"\n\n"` splits into `"\n"`, `"\n"`).
2. For each chunk:
   - Convert its UTF-8 bytes into a list of single-character strings via GPT-2's
     byte-to-character table.
   - Repeatedly find the adjacent pair `(sym[i], sym[i+1])` with the **lowest
     rank** in `merges.txt`, and merge all non-overlapping occurrences left to
     right into `sym[i] + sym[i+1]`, until no adjacent pair is in `merges.txt`.
   - Look up each resulting symbol in `vocab.json` to get its token ID.
3. Concatenate token IDs across all chunks and print as a JSON array.

For `"The capital of France is"`:

```text
"The"      → [464]
" capital" → [3139]
" of"      → [286]
" France"  → [4881]
" is"      → [318]
output: [464, 3139, 286, 4881, 318]
```

### The `tokenize` command

```bash
$ ./your_program.sh tokenize <vocab_dir> <prompt.txt>
```

### Tests

The tester will first run a tiny synthetic `<vocab_dir>`, then GPT-2's real
`vocab.json` and `merges.txt` on:

```bash
$ ./your_program.sh tokenize gpt2 prompt.txt
```

For `"The capital of France is"`, your program must print:

```json
[464, 3139, 286, 4881, 318]
```

The tester will also test `"Hello world"` (`[15496, 995]`), contractions and
punctuation (`"don't stop! 123"`), `"strawberry strawberry"`, double newlines
(`"Hello\n\nworld"` → `[15496, 198, 198, 6894]`), and an empty prompt (`[]`).

### Notes

- All test prompts in this extension are ASCII, so you can implement GPT-2's
  pretokenization in ~25 lines using only your language's standard library
  (zero external regex packages required!), or use a Unicode regex library —
  both produce identical chunks on ASCII text.
- In `merges.txt`, skip blank lines and only the **first** line (`#version: 0.2`);
  real merges such as `# #` also start with `#`.
