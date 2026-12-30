Users don't wait for an entire paragraph before seeing the first word of a
model's response. In this stage, you'll add `--stream` to `generate` so your
engine emits and flushes each token as soon as it is generated.

### Why stream?

With a KV cache, your engine computes one token per forward pass. Waiting until
the loop finishes before printing anything hides every token behind the latency
of the whole response. Streaming writes each token to stdout immediately.

### The `--stream` flag

```bash
$ ./your_program.sh generate model.safetensors config.json ids.json tokens.json --stream
```

When `--stream` is passed:

1. Do **not** print a single JSON array at the end.
2. As soon as each token is chosen (and is not `stop_token_id`), print one JSON
   object on its own line (NDJSON) and **flush stdout immediately**:

```json
{"token_id": 1}
{"token_id": 0}
```

3. When sampling (`temperature` is present), read **one** random number line
   from stdin, compute and print that token's JSON line, flush stdout, and only
   then read the next random number from stdin.
4. If `stop_token_id` is chosen on the first step (or `count` is `0`), print no
   lines and exit 0.

Without `--stream`, `generate` keeps printing a JSON array as before.

### Tests

The tester will run `generate ... --stream` in three modes:

1. **Greedy streaming**: checks that each line of stdout is a valid JSON object
   `{"token_id": <int>}` matching the expected sequence.
2. **Interactive lockstep streaming (sampling)**: opens a live pipe to your
   program's stdin and stdout. It writes **one** random number to stdin without
   closing stdin, waits for your program to emit and flush line 1 on stdout,
   then writes the second random number and waits for line 2, and so on. If
   your program tries to read all of stdin up front or buffers stdout until
   exit, this test times out and reports which token failed to flush.
3. **Streaming with `stop_token_id`**: verifies that streaming stops before
   emitting `stop_token_id`.

### Notes

- Reading stdin all at once (such as `sys.stdin.read()`, `io.ReadAll`, or
  `read_to_string`) will deadlock the interactive test! Read stdin one line at
  a time inside the generation loop.
{{#lang_is_python}}
- Call `print(json.dumps({"token_id": next_id}), flush=True)` and read stdin
  with `sys.stdin.readline()` inside the loop.
{{/lang_is_python}}
{{#lang_is_go}}
- Read stdin line by line with a `bufio.Scanner` (or `bufio.Reader.ReadString('\n')`),
  and flush stdout after each line (for example `fmt.Println(...)` on `os.Stdout`
  or `w.Flush()` if using a `bufio.Writer`).
{{/lang_is_go}}
{{#lang_is_rust}}
- Call `stdout.flush().unwrap()` after writing each line, and read one line per
  step with `BufRead::read_line` rather than `read_to_string`.
{{/lang_is_rust}}
