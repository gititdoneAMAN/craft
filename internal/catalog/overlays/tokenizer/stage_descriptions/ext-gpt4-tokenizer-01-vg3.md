GPT-4's tokenizer (`cl100k_base`) replaced GPT-2's separate `vocab.json` and
`merges.txt` with a single `.tiktoken` ranks file. In this stage, you'll add
`--ranks` to `decode` to read a `.tiktoken` file and turn token IDs back into
text.

### The `.tiktoken` file format

GPT-2 needed a custom byte-to-character table (`Ġ` for space, `Ċ` for newline)
so arbitrary bytes could appear as JSON keys. A `.tiktoken` file avoids that
indirection by storing every token's raw bytes in standard
[Base64](https://www.rfc-editor.org/rfc/rfc4648):

```text
IQ== 0
Ig== 1
SGVsbG8= 9906
IHdvcmxk 1917
```

Each non-empty line has two fields separated by a single space:

1. The token's raw bytes, Base64-encoded (`SGVsbG8=` → `"Hello"`, `IHdvcmxk` →
   `" world"`).
2. Its integer rank (`9906`, `1917`). In `.tiktoken`, a token's rank is **both**
   its token ID and its BPE merge priority.

### The `decode --ranks` command

```bash
$ ./your_program.sh decode ids.json --ranks vocab.tiktoken
```

1. Parse every non-empty line of the `.tiktoken` file into a map from integer
   rank to raw bytes (`[]byte` / `bytes`).
2. Look up every ID in `ids.json` and append its raw bytes to a single buffer.
3. Decode the combined byte buffer as UTF-8 with maximal-subpart `U+FFFD`
   replacement, and print the result as a JSON string.

For example, given the four-line file above and `[9906, 1917]`:

- `9906` → bytes of `"Hello"`
- `1917` → bytes of `" world"`

Your program prints:

```json
"Hello world"
```

### Tests

The tester will first write a small `.tiktoken` file and `[9906, 1917]` to
`ids.json`, then run:

```bash
$ ./your_program.sh decode ids.json --ranks vocab.tiktoken
```

Your program must print:

```json
"Hello world"
```

The tester will also test a 4-byte emoji split across two tokens (`👋`), an
empty ID list (`[]` → `""`), and truncated / invalid UTF-8 byte tokens
producing `"\uFFFD"`.

### Notes

- Skip blank lines and strip `\r` if a file has CRLF line endings.
- Token bytes in `.tiktoken` are arbitrary raw bytes (not necessarily valid
  UTF-8 on their own), so decode Base64 directly into bytes and never convert
  individual tokens to UTF-8 strings before concatenating them.
{{#lang_is_typescript}}
- Use `new TextDecoder("utf-8", { ignoreBOM: true })` so a leading BOM is not
  stripped.
{{/lang_is_typescript}}
