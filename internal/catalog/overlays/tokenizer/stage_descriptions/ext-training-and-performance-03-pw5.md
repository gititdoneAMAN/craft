A naive BPE encoder works fine on a short sentence, but slows to a crawl on
real documents. In this stage, you'll optimize `encode` so it handles both
large multi-chunk documents with GPT-2's 50,000 merges and very long single
chunks within a few seconds.

### Where naive BPE spends its time

Two bottlenecks dominate naive encoders:

1. **Repeating work on common chunks**: In a 100 KB article or source file,
   chunks like `" the"`, `" of"`, `"\n"`, and `"    "` appear hundreds or
   thousands of times. Re-running BPE on every occurrence repeats identical
   work. Caching `chunk_text → token_ids` eliminates almost all of it.
2. **Quadratic rescanning inside a chunk**: Even on a single unique chunk of
   length $L$, scanning all $L$ symbols on every merge takes $O(L^2)$ time —
   and scanning all 50,000 merges in `merges.txt` takes $O(M \cdot L)$ time!
   Instead:
   - Store merge rules in a hash map `(left, right) → (rank, new_id)` for $O(1)$
     pair lookups.
   - Represent the chunk's tokens as a **doubly-linked list** (parallel `prev`
     and `next` index arrays) paired with a **min-heap (priority queue)** keyed
     by `(rank, left_index)`.
   - Pop the lowest-rank pair, verify both nodes are still live and still form
     that pair (lazy deletion), merge them in $O(1)$, and push only the two
     newly formed neighbor pairs `(prev[i], merged)` and `(merged, next[j])`.

That reduces single-chunk encoding from $O(L^2)$ or $O(M \cdot L)$ down to
$O(L \log L)$.

### Tests

This stage uses the exact `encode` commands you already implemented:

```bash
$ ./your_program.sh encode large.txt --vocab gpt2
$ ./your_program.sh encode long_chunk.txt --merges merges.json --pretokenize gpt2
```

The tester runs two timed benchmarks (each must produce the **exact** token IDs
within **5 seconds**):

1. **Large document (~100 KB) with GPT-2's 50,000 merges**: A realistic mix of
   prose and code. Chunk caching plus hash-map rank lookups completes this well
   under 1 second.
2. **Long single chunk (~20,000 letters with no spaces) with synthetic merges**:
   Every character sits in one single regex chunk, so chunk caching cannot help.
   A priority-queue + doubly-linked-list merger finishes in milliseconds, while
   an $O(L^2)$ rescan loop exceeds the time budget.

### Notes

- Watch tie-breaking in your priority queue: when the same lowest-rank pair
  appears at two positions in a chunk, pop the **smaller index** first so
  overlapping runs like `aaaa` merge left-to-right identically to earlier
  stages.
- Verify that lazy deletion checks both that the left and right nodes are still
  alive **and** that `next[left] == right` and their current token IDs still
  match the heap entry.
