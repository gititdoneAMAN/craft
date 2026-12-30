Earlier, you built `train` to learn BPE merges from a raw text file, and later
you added `--pretokenize gpt2` to `encode` so merges never cross chunk
boundaries. In this stage, you'll add `--pretokenize gpt2` to `train` — the way
GPT-2's vocabulary was actually learned.

### Why pretokenize during training?

Without pretokenization, training on `"dog. dog! dog?"` wastes merges on
punctuation glued to words (`g.`, `g!`). Splitting the corpus into chunks first
with GPT-2's pattern produces:

```text
"dog"  "."  " dog"  "!"  " dog"  "?"
```

Now every chunk is trained as its own isolated token list:

1. Split `corpus.txt` using GPT-2's pretokenization pattern.
2. Convert each chunk into a list of UTF-8 byte IDs (`0–255`).
3. Count neighboring pairs **strictly within each chunk** and sum counts across
   all chunks. Pairs never form between the end of one chunk and the start of
   the next.
4. On a tie, the pair that appears **first** when scanning chunks left to right
   (and positions within each chunk left to right) wins.
5. Replace every non-overlapping occurrence of the winning pair inside every
   chunk with the next new ID (`256`, `257`, ...).
6. Repeat steps 3–5 until `--num-merges` merges have been learned, or stop
   early if no chunk has length ≥ 2.

For `"dog. dog! dog?"` with `--num-merges 3`:

- Chunks: `["dog", ".", " dog", "!", " dog", "?"]`
- Round 1: `(100, 111)` (`do`) appears 3 times, `(111, 103)` (`og`) appears 3
  times; `(100, 111)` appears first → ID `256`.
- Round 2: `(256, 103)` (`dog`) appears 3 times → ID `257`.
- Round 3: `(32, 257)` (` dog`) appears 2 times → ID `258`.

No punctuation ever merged with `dog`:

```json
[
  [100, 111],
  [256, 103],
  [32, 257]
]
```

### The `train --pretokenize gpt2` command

```bash
$ ./your_program.sh train corpus.txt --num-merges 3 --pretokenize gpt2
```

Without `--pretokenize`, `train` keeps its previous behavior.

### Tests

The tester will write `dog. dog! dog?` to `corpus.txt` and run:

```bash
$ ./your_program.sh train corpus.txt --num-merges 3 --pretokenize gpt2
```

Your program must print:

```json
[
  [100, 111],
  [256, 103],
  [32, 257]
]
```

The tester will also test `"to the top of the tree"` (`--num-merges 5`),
cross-chunk tie-breaking, requesting more merges than available pairs (early
stop), and a multilingual Hindi + Spanish + English corpus.

### Notes

- Identical chunks can appear many times in a corpus. Counting each unique
  chunk's frequency speeds up training, as long as tie-breaking still respects
  first appearance order in the original corpus.
- If a corpus has no chunks with at least two bytes, return `[]`.
