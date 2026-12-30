Your encoder already produces GPT-2's exact token IDs with `--vocab`. In this
stage, you'll extend the `decode` command with `--vocab` to turn GPT-2 token IDs
back into text.

### Why invert GPT-2's vocabulary?

Earlier, `decode --merges` expanded IDs 0–255 as raw bytes and IDs 256+ from
`merges.json`. GPT-2's `vocab.json` numbers tokens differently: `!` is ID 0,
`a` is ID 64, a space `Ġ` is ID 220, and `" world"` (`Ġworld`) is ID 995.

To decode GPT-2 token IDs back into text:

1. Invert `vocab.json` so each integer ID maps to its token string.
2. Invert GPT-2's byte-to-character table so each character in a token string
   maps back to its original byte (`0–255`).
3. Concatenate the raw bytes of every token ID in `ids.json` into a single byte
   buffer.
4. Decode that combined byte buffer as UTF-8, replacing invalid or cut-off
   sequences with `U+FFFD` (``) using the same maximal-subpart rule as `decode
   --merges`.

Joining bytes before decoding UTF-8 matters just as much here. In GPT-2's
vocabulary, the wave emoji `👋` (`[240, 159, 145, 139]`) splits across two
tokens: `[41840, 233]`. Token `41840` holds the first three bytes and token
`233` holds the fourth. Decode them separately and you get two replacement
characters; join their bytes first and you get `"👋"`.

### The `decode --vocab` command

```bash
$ ./your_program.sh decode ids.json --vocab gpt2
```

The `--vocab` flag names the directory holding `vocab.json` (and `merges.txt`,
though `decode` only needs `vocab.json`).

For `[15496, 995]`, `15496` maps to `"Hello"` and `995` maps to `"Ġworld"`.
Replacing `Ġ` (`U+0120`) with byte `32` gives the bytes of `"Hello world"`, so
the output is:

```json
"Hello world"
```

### Tests

The tester will first run a tiny synthetic vocabulary directory (`[0, 1]` →
`"Hi!"`), then GPT-2's real `vocab.json` on:

```bash
$ ./your_program.sh decode ids.json --vocab gpt2
```

With `[15496, 995]`, your program must print:

```json
"Hello world"
```

The tester will also test `[41840, 233]` (`"👋"`), leading spaces and newlines
(`[18435, 198, 198, 6894]` → `" Hello\n\nworld"`), a Hindi sentence, an empty
list (`[]` → `""`), and a truncated multi-byte token (`[41840]` → `"\uFFFD"`).

### Notes

- The inverse character-to-byte table maps printable bytes `33–126`, `161–172`,
  and `174–255` to themselves, and `U+0100` through `U+0143` back to the 68
  remaining bytes in increasing order (`U+0100` → `0`, ..., `U+0120` → `32`,
  `U+0121` → `127`, ...).
- Keep the same maximal-subpart `U+FFFD` rule from the `Decode` stage: `[41840]`
  is 3 bytes of a cut-off 4-byte character, so it becomes one `"\uFFFD"`, not
  three.
{{#lang_is_typescript}}
- Pass `{ ignoreBOM: true }` to `new TextDecoder("utf-8", { ignoreBOM: true })`
  so a leading BOM byte sequence is preserved.
{{/lang_is_typescript}}
