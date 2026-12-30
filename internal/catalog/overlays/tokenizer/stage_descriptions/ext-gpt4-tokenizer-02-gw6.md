A `.tiktoken` file has no `merges.txt`. Instead, every token's integer rank
tells you the order in which byte pairs merge. In this stage, you'll add
`--ranks` to `encode` to perform rank-based byte-pair encoding.

### How rank-based BPE works

When you encoded with `merges.json` or `merges.txt`, each merge explicitly named
a pair `(left, right)` and its rank. In `.tiktoken`, the file only maps each
token's **byte sequence** to its **rank**:

```text
YQ== 0       # "a"
Yg== 1       # "b"
Yw== 2       # "c"
YWI= 3       # "ab"
YmM= 4       # "bc"
YWJj 5       # "abc"
```

Given a byte sequence (like `"abc"` → `["a", "b", "c"]`):

1. Start with a list of parts, one 1-byte slice per input byte.
2. Inspect every neighboring pair `(parts[i], parts[i+1])`, form their
   concatenated bytes `parts[i] + parts[i+1]`, and look that byte sequence up
   in the `bytes → rank` map.
3. If no neighboring pair exists in the map, stop.
4. Otherwise, find the pair with the **lowest rank** in the map (if the same
   lowest-rank pair appears at multiple positions, merge the leftmost first, or
   all non-overlapping occurrences left to right — both produce the same
   result) and combine those two parts into one.
5. Repeat from step 2.
6. Replace each remaining part with its rank from the map and print the JSON
   array of IDs.

For `"abc"` with the ranks above:

| Round | Parts | Candidate merges in map | Lowest rank |
| --- | --- | --- | --- |
| 1 | `["a", "b", "c"]` | `"ab"` (rank 3), `"bc"` (rank 4) | `"ab"` (3) |
| 2 | `["ab", "c"]` | `"abc"` (rank 5) | `"abc"` (5) |
| 3 | `["abc"]` | none | stop |

Result: `[5]`.

Now consider `"ababa"` where `"ba"` has rank `3` and `"ab"` has rank `4`:
`"ba"` merges before `"ab"` even though `"ab"` appears first from the left,
turning `["a", "b", "a", "b", "a"]` into `["a", "ba", "ba"]` → `[0, 3, 3]`.

### The `encode --ranks` command

```bash
$ ./your_program.sh encode text.txt --ranks vocab.tiktoken
```

Without `--pretokenize`, encode the file's entire UTF-8 byte sequence as one
chunk.

### Tests

The tester will write `abc` to `text.txt` and the 6-line ranks file above to
`vocab.tiktoken`, then run:

```bash
$ ./your_program.sh encode text.txt --ranks vocab.tiktoken
```

Your program must print:

```json
[5]
```

The tester will also test competing ranks (`ababa` where `"ba"` outranks
`"ab"`), repeated runs (`aaaa` → left-to-right non-overlapping), multi-byte
UTF-8, and an empty input file (`[]`).

### Notes

- Every single byte (`0–255`) present in the input has an entry in the ranks
  file, though not necessarily at ranks 0–255. Always look up single bytes in
  the ranks map too.
- An empty input file produces `[]`.
