Your engine can tokenize text prompts into GPT-2 IDs. In this stage, you'll
implement `detokenize` to turn generated token IDs back into readable UTF-8
text.

### How GPT-2 detokenization works

Detokenization is the exact inverse of `tokenize`:

1. Read `vocab.json` from `<vocab_dir>` and invert it (`id → token_string`).
2. Build the inverse of GPT-2's byte-to-character table (`char → byte 0–255`),
   mapping `'Ġ'` (`U+0120`) back to byte `32` (space), `'Ċ'` (`U+010A`) back to
   byte `10` (newline), and printable characters to themselves.
3. For each token ID in `<ids.json>`, translate every character of its token
   string back to its byte and append all bytes into **one** combined byte
   buffer.
4. Decode the combined byte buffer as UTF-8, replacing incomplete or invalid
   byte sequences with `U+FFFD` (``), and print the result as a JSON string.

Joining bytes from all tokens before decoding UTF-8 is essential: GPT-2 splits
the 4-byte wave emoji `👋` across two tokens, `[41840, 233]`. Together their
bytes are `[240, 159, 145, 139]`, which decodes cleanly to `"👋"`.

### The `detokenize` command

```bash
$ ./your_program.sh detokenize <vocab_dir> <ids.json>
```

For GPT-2's continuation of `"The capital of France is"`,
`[262, 3139, 286, 262, 4141, 2066]`:

```json
" the capital of the French Republic"
```

### Tests

The tester will run `detokenize` on a tiny synthetic vocabulary and on GPT-2's
real `vocab.json`:

```bash
$ ./your_program.sh detokenize gpt2 ids.json
```

With `[262, 3139, 286, 262, 4141, 2066]`, your program must print:

```json
" the capital of the French Republic"
```

The tester will also test `[15496, 995]` (`"Hello world"`), split multi-byte
emoji `[41840, 233]` (`"👋"`), newlines and spaces, an empty list (`[]` → `""`),
and truncated UTF-8 (`[41840]` → `"\uFFFD"`).

### Notes

- Print the string through your JSON encoder so quotes, backslashes, and
  newlines are escaped properly.
{{#lang_is_python}}
- `bytes(raw).decode("utf-8", errors="replace")` implements UTF-8 replacement
  decoding.
{{/lang_is_python}}
{{#lang_is_rust}}
- `String::from_utf8_lossy(&raw)` implements UTF-8 replacement decoding.
{{/lang_is_rust}}
{{#lang_is_go}}
- Follow Unicode maximal-subpart replacement when decoding raw bytes: a cut-off
  multi-byte sequence like `[240, 159, 145]` produces a single `"\uFFFD"`, not
  three.
{{/lang_is_go}}
