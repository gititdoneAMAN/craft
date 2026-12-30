Different vocabularies compress different languages very unevenly. GPT-2 was
trained mostly on English, so English averages roughly 4 bytes per token while
Hindi or CJK text can drop close to 1 byte per token. In this stage, you'll
implement the `stats` command to measure how efficiently a vocabulary encodes
a file.

### The `stats` command

`stats` supports the same encoding options as `encode`:

```bash
$ ./your_program.sh stats text.txt --vocab gpt2
$ ./your_program.sh stats text.txt --merges merges.json
$ ./your_program.sh stats text.txt --merges merges.json --pretokenize gpt2
```

Encode `text.txt` with the given vocabulary or merges, and print a single JSON
object with four fields:

```json
{
  "bytes": 22,
  "chars": 22,
  "tokens": 6,
  "bytes_per_token": 3.6666666666666665
}
```

- `bytes`: the exact length of `text.txt` in UTF-8 bytes.
- `chars`: the number of Unicode code points (scalar values) in `text.txt`. For
  ASCII this equals `bytes`; for `"hi 👋"` it is `4` (`bytes` is `7`); for
  `"हिंदी"` it is `5` (`bytes` is `15`).
- `tokens`: the number of token IDs produced by encoding `text.txt`.
- `bytes_per_token`: `bytes / tokens` as a floating-point number, or `0` when
  `tokens` is `0` (an empty file).

### Tests

The tester will run `stats` on English (`"to the top of the tree"`), Hindi,
Spanish, emoji, and empty files using both GPT-2's `--vocab` and custom
`--merges` files (including merges trained on Hindi text, where `bytes_per_token`
improves dramatically compared to GPT-2):

```bash
$ ./your_program.sh stats text.txt --vocab gpt2
```

`bytes`, `chars`, and `tokens` must match exactly; `bytes_per_token` allows a
tolerance of `0.0001`.

### Notes

{{#lang_is_typescript}}
- `text.length` in JavaScript counts UTF-16 code units, so `"👋".length` is
  `2` instead of `1`. Count Unicode code points with `Array.from(text).length`
  or `[...text].length`.
{{/lang_is_typescript}}
{{#lang_is_java}}
- `text.length()` in Java counts UTF-16 `char` units. Use
  `text.codePointCount(0, text.length())` to count Unicode code points.
{{/lang_is_java}}
{{#lang_is_go}}
- Use `utf8.RuneCountInString(text)` for `chars` and `len(text)` for `bytes`.
{{/lang_is_go}}
{{#lang_is_rust}}
- Use `text.chars().count()` for `chars` and `text.len()` for `bytes`.
{{/lang_is_rust}}
{{#lang_is_python}}
- `len(text)` on a Python `str` counts Unicode code points, and
  `len(text.encode("utf-8"))` counts UTF-8 bytes.
{{/lang_is_python}}
{{#lang_is_cpp}}
- Count UTF-8 code points by counting bytes whose top two bits are not `10`
  (`(b & 0xC0) != 0x80`).
{{/lang_is_cpp}}
