package exttest_test

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"craft/internal/catalog"
	"craft/internal/exttest"
	"craft/internal/progress"
	"craft/internal/runner"
)

// TestDockerHybridEndToEnd exercises the real hybrid Docker runner (prepare-only
// init.sh + LocalTester via docker exec + real upstream tester/test.sh regression
// in the same container) for both tokenizer and inference-engine.
//
// Set CRAFT_DOCKER_EXTTEST=1 and CRAFT_HOME (defaults to %LOCALAPPDATA%\craft) to run.
func TestDockerHybridEndToEnd(t *testing.T) {
	if os.Getenv("CRAFT_DOCKER_EXTTEST") == "" {
		t.Skip("CRAFT_DOCKER_EXTTEST is not set")
	}
	home := os.Getenv("CRAFT_HOME")
	if home == "" {
		if d := os.Getenv("LOCALAPPDATA"); d != "" {
			home = filepath.Join(d, "craft")
		} else {
			h, _ := os.UserHomeDir()
			home = filepath.Join(h, ".local", "share", "craft")
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()

	d := runner.Docker{}
	if err := d.Check(ctx); err != nil {
		t.Fatalf("docker check: %v", err)
	}

	// Ensure real GPT-2 vocab and cl100k_base.tiktoken are cached in home/assets.
	vocabDir := filepath.Join(home, "assets", "gpt2-vocab")
	clDir := filepath.Join(home, "assets", "cl100k")
	mustDownload(t, "https://huggingface.co/openai-community/gpt2/resolve/main/vocab.json", filepath.Join(vocabDir, "vocab.json"))
	mustDownload(t, "https://huggingface.co/openai-community/gpt2/resolve/main/merges.txt", filepath.Join(vocabDir, "merges.txt"))
	mustDownload(t, "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken", filepath.Join(clDir, "cl100k_base.tiktoken"))

	cat := catalog.New(home)

	t.Run("tokenizer_hybrid_pass_and_fail", func(t *testing.T) {
		pin, err := cat.Latest("tokenizer")
		if err != nil {
			t.Fatalf("tokenizer not in catalog: %v", err)
		}
		ch, err := cat.Open(pin)
		if err != nil {
			t.Fatal(err)
		}
		df, err := ch.Dockerfile("python-3.14")
		if err != nil {
			t.Fatal(err)
		}
		src := readStarter(t, ch.StarterDir("python"))
		src["app/main.py"] = []byte(refTokenizerPython)

		var buildLog bytes.Buffer
		img, err := d.EnsureImage(ctx, runner.ImageSpec{
			Name:       "tokenizer-python",
			Dockerfile: df,
			StarterDir: ch.StarterDir("python"),
			Source:     src,
		}, &buildLog)
		if err != nil {
			t.Fatalf("EnsureImage: %v\n%s", err, buildLog.String())
		}

		assets := exttest.Assets{
			GPT2VocabHost:      vocabDir,
			GPT2VocabContainer: "/craft/assets/gpt2-vocab",
			CL100KHost:         filepath.Join(clDir, "cl100k_base.tiktoken"),
			CL100KContainer:    "/craft/assets/cl100k",
		}
		cases := []progress.TestCase{
			tc("js8", "Decode with GPT-2 vocab"),
			tc("aj3", "Encode special tokens"),
			tc("pq3", "Decode special tokens"),
			tc("uu0", "Reject disallowed special tokens"),
			tc("vg3", "Decode a .tiktoken ranks file"),
			tc("gw6", "Encode from token ranks"),
			tc("eo5", "Split like GPT-4"),
			tc("dg4", "Match GPT-4 (cl100k_base)"),
			tc("zq7", "Pre-tokenized BPE training"),
			tc("so2", "Compare token counts across languages"),
			tc("pw5", "Fast BPE encoding"),
			tc("kx8", "UTF-8 bytes"), // real upstream binary tester regression in same container!
		}
		var out bytes.Buffer
		res, err := d.Run(ctx, runner.RunSpec{
			Image:     img,
			Source:    src,
			TesterDir: cat.TesterDir(pin),
			Cases:     cases,
			ExtraMounts: map[string]string{
				"/craft/assets/gpt2-vocab": vocabDir,
				"/craft/assets/cl100k":     clDir,
			},
			LocalTester: exttest.ForChallenge("tokenizer", assets),
		}, &out)
		if err != nil || res.Outcome != runner.Passed {
			t.Fatalf("tokenizer hybrid run failed: res=%+v err=%v\n%s", res, err, out.String())
		}

		// Intentional failure check on untouched starter.
		badSrc := readStarter(t, ch.StarterDir("python"))
		var failOut bytes.Buffer
		failRes, err := d.Run(ctx, runner.RunSpec{
			Image:       img,
			Source:      badSrc,
			TesterDir:   cat.TesterDir(pin),
			Cases:       []progress.TestCase{tc("js8", "Decode with GPT-2 vocab")},
			ExtraMounts: map[string]string{"/craft/assets/gpt2-vocab": vocabDir},
			LocalTester: exttest.ForChallenge("tokenizer", assets),
		}, &failOut)
		if err != nil || failRes.Outcome != runner.Failed {
			t.Fatalf("expected Failed for starter, got res=%+v err=%v\n%s", failRes, err, failOut.String())
		}
		if !strings.Contains(failOut.String(), "[tester::#JS8]") {
			t.Errorf("missing tester prefix in failure output:\n%s", failOut.String())
		}
	})

	t.Run("inference_engine_hybrid_pass", func(t *testing.T) {
		pin, err := cat.Latest("inference-engine")
		if err != nil {
			t.Fatalf("inference-engine not in catalog: %v", err)
		}
		ch, err := cat.Open(pin)
		if err != nil {
			t.Fatal(err)
		}
		df, err := ch.Dockerfile("python-3.14")
		if err != nil {
			t.Fatal(err)
		}
		src := readStarter(t, ch.StarterDir("python"))
		src["app/main.py"] = []byte(refInferencePython)

		var buildLog bytes.Buffer
		img, err := d.EnsureImage(ctx, runner.ImageSpec{
			Name:       "inference-engine-python",
			Dockerfile: df,
			StarterDir: ch.StarterDir("python"),
			Source:     src,
		}, &buildLog)
		if err != nil {
			t.Fatalf("EnsureImage: %v\n%s", err, buildLog.String())
		}

		assets := exttest.Assets{
			GPT2VocabHost:      vocabDir,
			GPT2VocabContainer: "/craft/assets/gpt2-vocab",
		}
		cases := []progress.TestCase{
			tc("gw0", "Stop on an end-of-sequence token"),
			tc("vq5", "Stream tokens as they are generated"),
			tc("gn7", "Tokenize a text prompt"),
			tc("rv6", "Detokenize generated IDs"),
			tc("ko9", "Masked attention with padding"),
			tc("du4", "Batched generation"),
			tc("ok5", "Dequantize 8-bit tensors"),
			tc("ag0", "Run quantized inference"),
			tc("zf8", "Read safetensors"), // real upstream binary tester regression in same container!
		}
		var out bytes.Buffer
		res, err := d.Run(ctx, runner.RunSpec{
			Image:       img,
			Source:      src,
			TesterDir:   cat.TesterDir(pin),
			Cases:       cases,
			ExtraMounts: map[string]string{"/craft/assets/gpt2-vocab": vocabDir},
			LocalTester: exttest.ForChallenge("inference-engine", assets),
		}, &out)
		if err != nil || res.Outcome != runner.Passed {
			t.Fatalf("inference-engine hybrid run failed: res=%+v err=%v\n%s", res, err, out.String())
		}
	})
}

func tc(slug, name string) progress.TestCase {
	id := "#" + strings.ToUpper(slug)
	return progress.TestCase{Slug: slug, TesterLogPrefix: "tester::" + id, Title: "Stage " + id + " (" + name + ")"}
}

func readStarter(t *testing.T, dir string) map[string][]byte {
	t.Helper()
	files := map[string][]byte{}
	err := filepath.WalkDir(dir, func(p string, d os.DirEntry, err error) error {
		if err != nil || !d.Type().IsRegular() {
			return err
		}
		rel, _ := filepath.Rel(dir, p)
		b, err := os.ReadFile(p)
		files[filepath.ToSlash(rel)] = b
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	return files
}

func mustDownload(t *testing.T, url, dst string) {
	t.Helper()
	if info, err := os.Stat(dst); err == nil && info.Size() > 0 {
		return
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		t.Fatal(err)
	}
	resp, err := http.Get(url)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dst, data, 0o644); err != nil {
		t.Fatal(err)
	}
}

const refTokenizerPython = `import base64, heapq, json, os, re, sys
import regex

GPT2_PAT = regex.compile(r"'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s")
CL100K_PAT = regex.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

def byte_tables():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    return b2u, u2b

B2U, U2B = byte_tables()

def load_gpt2(vdir):
    with open(os.path.join(vdir, "vocab.json"), "r", encoding="utf-8") as f:
        vocab = json.load(f)
    inv = {}
    for tok, tid in vocab.items():
        inv[tid] = bytes(U2B[ch] for ch in tok)
    ranks = {}
    with open(os.path.join(vdir, "merges.txt"), "r", encoding="utf-8") as f:
        first = True
        r = 0
        for line in f:
            line = line.rstrip("\r\n")
            if first:
                first = False
                if line.startswith("#version"):
                    continue
            if not line:
                continue
            a, b = line.split(" ", 1)
            ranks[(a, b)] = r
            r += 1
    return vocab, inv, ranks

def bpe_fast_str(syms, ranks):
    n = len(syms)
    if n < 2:
        return syms
    parts = list(syms)
    prv = [i - 1 for i in range(n)]
    nxt = [i + 1 for i in range(n)]
    nxt[-1] = -1
    alive = [True] * n
    h = []
    def push(i):
        if i < 0 or not alive[i]: return
        j = nxt[i]
        if j < 0 or not alive[j]: return
        rk = ranks.get((parts[i], parts[j]))
        if rk is not None:
            heapq.heappush(h, (rk, i, j, len(parts[i]), len(parts[j])))
    for i in range(n - 1):
        push(i)
    while h:
        rk, i, j, li, lj = heapq.heappop(h)
        if not alive[i] or not alive[j] or nxt[i] != j or len(parts[i]) != li or len(parts[j]) != lj:
            continue
        parts[i] = parts[i] + parts[j]
        alive[j] = False
        nj = nxt[j]
        nxt[i] = nj
        if nj >= 0: prv[nj] = i
        push(prv[i])
        push(i)
    res, cur = [], 0
    while cur >= 0:
        res.append(parts[cur])
        cur = nxt[cur]
    return res

def bpe_fast_ids(raw, rank_map):
    n = len(raw)
    if n == 0: return []
    if n == 1: return [raw[0]]
    ids = list(raw)
    prv = [i - 1 for i in range(n)]
    nxt = [i + 1 for i in range(n)]
    nxt[-1] = -1
    alive = [True] * n
    h = []
    def push(i):
        if i < 0 or not alive[i]: return
        j = nxt[i]
        if j < 0 or not alive[j]: return
        rk = rank_map.get((ids[i], ids[j]))
        if rk is not None:
            heapq.heappush(h, (rk, i, j, ids[i], ids[j]))
    for i in range(n - 1):
        push(i)
    while h:
        rk, i, j, a, b = heapq.heappop(h)
        if not alive[i] or not alive[j] or nxt[i] != j or ids[i] != a or ids[j] != b:
            continue
        ids[i] = 256 + rk
        alive[j] = False
        nj = nxt[j]
        nxt[i] = nj
        if nj >= 0: prv[nj] = i
        push(prv[i])
        push(i)
    res, cur = [], 0
    while cur >= 0:
        res.append(ids[cur])
        cur = nxt[cur]
    return res

def load_ranks(path):
    b2r, r2b = {}, {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            b64, rk = line.split(" ", 1)
            raw = base64.b64decode(b64)
            ri = int(rk)
            b2r[raw] = ri
            r2b[ri] = raw
    return b2r, r2b

def encode_ranks_bytes(raw, b2r):
    n = len(raw)
    if n == 0: return []
    if raw in b2r: return [b2r[raw]]
    parts = [raw[i:i+1] for i in range(n)]
    prv = [i - 1 for i in range(n)]
    nxt = [i + 1 for i in range(n)]
    nxt[-1] = -1
    alive = [True] * n
    h = []
    def push(i):
        if i < 0 or not alive[i]: return
        j = nxt[i]
        if j < 0 or not alive[j]: return
        rk = b2r.get(parts[i] + parts[j])
        if rk is not None:
            heapq.heappush(h, (rk, i, j, len(parts[i]), len(parts[j])))
    for i in range(n - 1):
        push(i)
    while h:
        rk, i, j, li, lj = heapq.heappop(h)
        if not alive[i] or not alive[j] or nxt[i] != j or len(parts[i]) != li or len(parts[j]) != lj:
            continue
        parts[i] = parts[i] + parts[j]
        alive[j] = False
        nj = nxt[j]
        nxt[i] = nj
        if nj >= 0: prv[nj] = i
        push(prv[i])
        push(i)
    res, cur = [], 0
    while cur >= 0:
        res.append(b2r[parts[cur]])
        cur = nxt[cur]
    return res

def flag(args, name):
    for i in range(len(args) - 1):
        if args[i] == name:
            return args[i + 1]
    return None

def encode_gpt2_text(text, vocab, ranks, cache):
    out = []
    for m in GPT2_PAT.finditer(text):
        c = m.group(0)
        ids = cache.get(c)
        if ids is None:
            syms = [B2U[b] for b in c.encode("utf-8")]
            ids = [vocab[s] for s in bpe_fast_str(syms, ranks)]
            cache[c] = ids
        out.extend(ids)
    return out

def main():
    args = sys.argv[1:]
    cmd = args[0]
    if cmd == "bytes":
        with open(args[1], "rb") as f:
            print(json.dumps(list(f.read())))
    elif cmd == "decode":
        with open(args[1], "r", encoding="utf-8") as f:
            ids = json.load(f)
        ranks_path = flag(args, "--ranks")
        vocab_dir = flag(args, "--vocab")
        sp_path = flag(args, "--special-tokens")
        sp_inv = {}
        if sp_path:
            with open(sp_path, "r", encoding="utf-8") as f:
                sp_inv = {v: k for k, v in json.load(f).items()}
        if ranks_path:
            _, r2b = load_ranks(ranks_path)
            buf = bytearray()
            for i in ids:
                buf.extend(r2b[i])
            print(json.dumps(bytes(buf).decode("utf-8", errors="replace")))
        elif vocab_dir:
            _, inv, _ = load_gpt2(vocab_dir)
            out_parts, buf = [], bytearray()
            for i in ids:
                if i in sp_inv:
                    if buf:
                        out_parts.append(bytes(buf).decode("utf-8", errors="replace"))
                        buf.clear()
                    out_parts.append(sp_inv[i])
                else:
                    buf.extend(inv[i])
            if buf:
                out_parts.append(bytes(buf).decode("utf-8", errors="replace"))
            print(json.dumps("".join(out_parts)))
    elif cmd == "encode":
        with open(args[1], "r", encoding="utf-8", newline="") as f:
            text = f.read()
        ranks_path = flag(args, "--ranks")
        vocab_dir = flag(args, "--vocab")
        merges_path = flag(args, "--merges")
        pretok = flag(args, "--pretokenize")
        sp_path = flag(args, "--special-tokens")
        disallowed = flag(args, "--disallowed-special") or "allow"
        if ranks_path:
            b2r, _ = load_ranks(ranks_path)
            cache = {}
            if pretok == "cl100k_base":
                out = []
                for m in CL100K_PAT.finditer(text):
                    c = m.group(0)
                    ids = cache.get(c)
                    if ids is None:
                        ids = encode_ranks_bytes(c.encode("utf-8"), b2r)
                        cache[c] = ids
                    out.extend(ids)
                print(json.dumps(out))
            else:
                print(json.dumps(encode_ranks_bytes(text.encode("utf-8"), b2r)))
        elif vocab_dir:
            vocab, _, ranks = load_gpt2(vocab_dir)
            cache = {}
            specials = {}
            if sp_path:
                with open(sp_path, "r", encoding="utf-8") as f:
                    specials = json.load(f)
            if not specials or disallowed == "none":
                print(json.dumps(encode_gpt2_text(text, vocab, ranks, cache)))
            else:
                pat = re.compile("|".join(re.escape(k) for k in sorted(specials, key=len, reverse=True)))
                if disallowed == "all":
                    m = pat.search(text)
                    if m:
                        print(f"disallowed special token: {m.group(0)}", file=sys.stderr)
                        sys.exit(1)
                    print(json.dumps(encode_gpt2_text(text, vocab, ranks, cache)))
                else:
                    out, pos = [], 0
                    for m in pat.finditer(text):
                        if m.start() > pos:
                            out.extend(encode_gpt2_text(text[pos:m.start()], vocab, ranks, cache))
                        out.append(specials[m.group(0)])
                        pos = m.end()
                    if pos < len(text):
                        out.extend(encode_gpt2_text(text[pos:], vocab, ranks, cache))
                    print(json.dumps(out))
        elif merges_path:
            with open(merges_path, "r", encoding="utf-8") as f:
                merges = json.load(f)
            rmap = {(a, b): i for i, (a, b) in enumerate(merges)}
            if pretok == "gpt2":
                out, cache = [], {}
                for m in GPT2_PAT.finditer(text):
                    c = m.group(0)
                    ids = cache.get(c)
                    if ids is None:
                        ids = bpe_fast_ids(c.encode("utf-8"), rmap)
                        cache[c] = ids
                    out.extend(ids)
                print(json.dumps(out))
            else:
                print(json.dumps(bpe_fast_ids(text.encode("utf-8"), rmap)))
    elif cmd == "train":
        with open(args[1], "r", encoding="utf-8") as f:
            text = f.read()
        num = int(flag(args, "--num-merges"))
        seqs = [list(m.group(0).encode("utf-8")) for m in GPT2_PAT.finditer(text)]
        merges = []
        for step in range(num):
            counts = {}
            for s in seqs:
                for i in range(len(s) - 1):
                    p = (s[i], s[i + 1])
                    counts[p] = counts.get(p, 0) + 1
            if not counts:
                break
            best = max(counts.items(), key=lambda kv: kv[1])[0]
            merges.append(list(best))
            nid = 256 + step
            new_seqs = []
            for s in seqs:
                out, i = [], 0
                while i < len(s):
                    if i + 1 < len(s) and s[i] == best[0] and s[i + 1] == best[1]:
                        out.append(nid); i += 2
                    else:
                        out.append(s[i]); i += 1
                new_seqs.append(out)
            seqs = new_seqs
        print(json.dumps(merges))
    elif cmd == "stats":
        with open(args[1], "r", encoding="utf-8") as f:
            text = f.read()
        vocab_dir = flag(args, "--vocab")
        if vocab_dir:
            vocab, _, ranks = load_gpt2(vocab_dir)
            ids = encode_gpt2_text(text, vocab, ranks, {})
        else:
            with open(flag(args, "--merges"), "r", encoding="utf-8") as f:
                merges = json.load(f)
            rmap = {(a, b): i for i, (a, b) in enumerate(merges)}
            ids = []
            for m in GPT2_PAT.finditer(text):
                ids.extend(bpe_fast_ids(m.group(0).encode("utf-8"), rmap))
        nb = len(text.encode("utf-8"))
        nc = len(text)
        nt = len(ids)
        print(json.dumps({"bytes": nb, "chars": nc, "tokens": nt, "bytes_per_token": (nb / nt) if nt else 0.0}))

if __name__ == "__main__":
    main()
`

const refInferencePython = `import json, math, os, struct, sys

def load_tensors(path):
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        data = f.read()
    fmts = {"F32": "f", "I32": "i", "I8": "b"}
    out = {}
    for name, info in hdr.items():
        if name == "__metadata__": continue
        dt = info["dtype"]
        s, e = info["data_offsets"]
        vals = memoryview(data)[s:e].cast(fmts[dt])
        out[name] = {"dtype": dt, "shape": info["shape"], "values": vals}
    return out

def get_f32(tensors, name):
    t = tensors[name]
    if t["dtype"] == "I8":
        sc = tensors[name + ".scale"]["values"]
        vals = t["values"]
        shape = t["shape"]
        if len(sc) == 1:
            s0 = sc[0]
            return [float(v) * s0 for v in vals]
        rows, cols = shape
        return [float(vals[r * cols + c]) * sc[c] for r in range(rows) for c in range(cols)]
    return list(t["values"])

def layernorm(x, w, b):
    m = sum(x) / len(x)
    v = sum((xi - m) ** 2 for xi in x) / len(x)
    inv = 1.0 / math.sqrt(v + 1e-5)
    return [(x[i] - m) * inv * w[i] + b[i] for i in range(len(x))]

def gelu(x):
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + math.tanh(c * (x + 0.044715 * x * x * x)))

def linear(x, w, b, out_dim):
    in_dim = len(x)
    return [b[j] + sum(x[i] * w[i * out_dim + j] for i in range(in_dim)) for j in range(out_dim)]

def softmax(xs):
    mx = max(xs)
    es = [math.exp(x - mx) for x in xs]
    s = sum(es)
    return [e / s for e in es]

def masked_attn(ts, cfg, layer, rows, mask):
    e, nh = cfg["n_embd"], cfg["n_head"]
    hd = e // nh
    sc = math.sqrt(hd)
    p = f"h.{layer}."
    cw, cb = get_f32(ts, p + "attn.c_attn.weight"), get_f32(ts, p + "attn.c_attn.bias")
    pw, pb = get_f32(ts, p + "attn.c_proj.weight"), get_f32(ts, p + "attn.c_proj.bias")
    T = len(rows)
    qs, ks, vs = [None]*T, [None]*T, [None]*T
    for t in range(T):
        if mask is not None and mask[t] == 0: continue
        qkv = linear(rows[t], cw, cb, 3 * e)
        qs[t], ks[t], vs[t] = qkv[:e], qkv[e:2*e], qkv[2*e:]
    out = []
    for t in range(T):
        if mask is not None and mask[t] == 0:
            out.append([0.0] * e)
            continue
        cat = [0.0] * e
        for h in range(nh):
            off = h * hd
            vpos, scores = [], []
            for j in range(t + 1):
                if mask is not None and mask[j] == 0: continue
                dot = sum(qs[t][off+d] * ks[j][off+d] for d in range(hd))
                vpos.append(j)
                scores.append(dot / sc)
            ws = softmax(scores)
            for idx, j in enumerate(vpos):
                wj = ws[idx]
                for d in range(hd):
                    cat[off+d] += wj * vs[j][off+d]
        out.append(linear(cat, pw, pb, e))
    return out

def forward_logits(ts, cfg, ids):
    e = cfg["n_embd"]
    wte, wpe = get_f32(ts, "wte.weight"), get_f32(ts, "wpe.weight")
    rows = [[wte[tid*e+j] + wpe[pos*e+j] for j in range(e)] for pos, tid in enumerate(ids)]
    for l in range(cfg["n_layer"]):
        p = f"h.{l}."
        ln1w, ln1b = get_f32(ts, p + "ln_1.weight"), get_f32(ts, p + "ln_1.bias")
        n1 = [layernorm(r, ln1w, ln1b) for r in rows]
        ao = masked_attn(ts, cfg, l, n1, None)
        mid = [[rows[t][j] + ao[t][j] for j in range(e)] for t in range(len(rows))]
        ln2w, ln2b = get_f32(ts, p + "ln_2.weight"), get_f32(ts, p + "ln_2.bias")
        fcw, fcb = get_f32(ts, p + "mlp.c_fc.weight"), get_f32(ts, p + "mlp.c_fc.bias")
        mpw, mpb = get_f32(ts, p + "mlp.c_proj.weight"), get_f32(ts, p + "mlp.c_proj.bias")
        new_rows = []
        for r in mid:
            n2 = layernorm(r, ln2w, ln2b)
            fc = [gelu(v) for v in linear(n2, fcw, fcb, 4 * e)]
            pr = linear(fc, mpw, mpb, e)
            new_rows.append([r[j] + pr[j] for j in range(e)])
        rows = new_rows
    last = layernorm(rows[-1], get_f32(ts, "ln_f.weight"), get_f32(ts, "ln_f.bias"))
    return [sum(last[j] * wte[tok*e+j] for j in range(e)) for tok in range(cfg["vocab_size"])]

def sample_tok(logits, temp, top_p, r):
    probs = softmax([l / temp for l in logits])
    order = sorted(range(len(probs)), key=lambda i: (-probs[i], i))
    kept, mass = [], 0.0
    for i in order:
        if probs[i] <= 0 and kept: break
        kept.append(i); mass += probs[i]
        if mass >= top_p: break
    tot = 0.0
    for i in kept:
        tot += probs[i] / mass
        if tot > r: return i
    return kept[-1]

def byte_tables():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}, {chr(c): b for b, c in zip(bs, cs)}

B2U, U2B = byte_tables()

def split_gpt2_ascii(text):
    out, i, n = [], 0, len(text)
    contractions = ("'ll", "'ve", "'re", "'s", "'t", "'m", "'d")
    while i < n:
        matched = False
        for c in contractions:
            if text.startswith(c, i):
                out.append(c); i += len(c); matched = True; break
        if matched: continue
        # Optional space + letters/digits/punct
        start = i
        j = i + 1 if text[i] == " " else i
        if j < n and text[j].isalpha():
            while j < n and text[j].isalpha(): j += 1
            out.append(text[start:j]); i = j; continue
        if j < n and text[j].isdigit():
            while j < n and text[j].isdigit(): j += 1
            out.append(text[start:j]); i = j; continue
        if j < n and not text[j].isspace() and not text[j].isalnum():
            while j < n and not text[j].isspace() and not text[j].isalnum(): j += 1
            out.append(text[start:j]); i = j; continue
        # Whitespace
        j = i
        while j < n and text[j].isspace(): j += 1
        if j == n:
            out.append(text[i:j]); i = j
        elif j - i > 1:
            out.append(text[i:j-1]); i = j - 1
        else:
            out.append(text[i:i+1]); i += 1
    return out

def main():
    cmd = sys.argv[1]
    if cmd == "inspect":
        ts = load_tensors(sys.argv[2])
        print(json.dumps([{"name": k, "dtype": ts[k]["dtype"], "shape": ts[k]["shape"], "first": list(ts[k]["values"][:4])} for k in sorted(ts)]))
    elif cmd == "dequantize":
        ts = load_tensors(sys.argv[2])
        out = []
        for k in sorted(ts):
            if ts[k]["dtype"] == "I8":
                out.append({"name": k, "shape": ts[k]["shape"], "values": get_f32(ts, k)})
        print(json.dumps(out))
    elif cmd == "batch-attn":
        ts = load_tensors(sys.argv[2])
        cfg = json.load(open(sys.argv[3]))
        layer = int(sys.argv[4])
        batch = json.load(open(sys.argv[5]))
        masks = json.load(open(sys.argv[6]))
        print(json.dumps([masked_attn(ts, cfg, layer, batch[b], masks[b]) for b in range(len(batch))]))
    elif cmd == "batch-generate":
        ts = load_tensors(sys.argv[2])
        cfg = json.load(open(sys.argv[3]))
        prompts = json.load(open(sys.argv[4]))
        tok = json.load(open(sys.argv[5]))
        out = []
        for pr in prompts:
            seq, gen = list(pr), []
            for _ in range(tok["count"]):
                lg = forward_logits(ts, cfg, seq)
                nid = max(range(len(lg)), key=lambda i: (lg[i], -i))
                gen.append(nid); seq.append(nid)
            out.append(gen)
        print(json.dumps(out))
    elif cmd == "generate":
        stream = "--stream" in sys.argv
        ts = load_tensors(sys.argv[2])
        cfg = json.load(open(sys.argv[3]))
        seq = json.load(open(sys.argv[4]))
        tok = json.load(open(sys.argv[5]))
        stop = tok.get("stop_token_id")
        temp = tok.get("temperature")
        top_p = tok.get("top_p", 1.0)
        gen = []
        for _ in range(tok["count"]):
            lg = forward_logits(ts, cfg, seq)
            if temp is None:
                nid = max(range(len(lg)), key=lambda i: (lg[i], -i))
            else:
                line = sys.stdin.readline()
                nid = sample_tok(lg, temp, top_p, float(line.strip()))
            if stop is not None and nid == stop:
                break
            seq.append(nid)
            if stream:
                print(json.dumps({"token_id": nid}), flush=True)
            else:
                gen.append(nid)
        if not stream:
            print(json.dumps(gen))
    elif cmd == "tokenize":
        vdir, ppath = sys.argv[2], sys.argv[3]
        vocab = json.load(open(os.path.join(vdir, "vocab.json"), encoding="utf-8"))
        ranks = {}
        with open(os.path.join(vdir, "merges.txt"), encoding="utf-8") as f:
            first, r = True, 0
            for line in f:
                line = line.rstrip("\r\n")
                if first:
                    first = False
                    if line.startswith("#version"): continue
                if not line: continue
                a, b = line.split(" ", 1)
                ranks[(a, b)] = r; r += 1
        text = open(ppath, encoding="utf-8").read()
        out = []
        for ch in split_gpt2_ascii(text):
            syms = [B2U[b] for b in ch.encode("utf-8")]
            while len(syms) >= 2:
                best = None
                for i in range(len(syms) - 1):
                    rk = ranks.get((syms[i], syms[i+1]))
                    if rk is not None and (best is None or rk < best[0]):
                        best = (rk, syms[i], syms[i+1])
                if best is None: break
                _, a, b = best
                ns, i = [], 0
                while i < len(syms):
                    if i + 1 < len(syms) and syms[i] == a and syms[i+1] == b:
                        ns.append(a + b); i += 2
                    else:
                        ns.append(syms[i]); i += 1
                syms = ns
            out.extend(vocab[s] for s in syms)
        print(json.dumps(out))
    elif cmd == "detokenize":
        vdir, ipath = sys.argv[2], sys.argv[3]
        vocab = json.load(open(os.path.join(vdir, "vocab.json"), encoding="utf-8"))
        inv = {v: bytes(U2B[c] for c in k) for k, v in vocab.items()}
        ids = json.load(open(ipath))
        buf = bytearray()
        for i in ids:
            buf.extend(inv[i])
        print(json.dumps(bytes(buf).decode("utf-8", errors="replace")))

if __name__ == "__main__":
    main()
`
