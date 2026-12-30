// Package tokenizer implements reference BPE / GPT-2 / GPT-4 (cl100k_base)
// oracles and stage testers for craft's tokenizer challenge extensions.
package tokenizer

import (
	"bufio"
	"container/heap"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"unicode/utf8"

	"github.com/dlclark/regexp2"
)

const (
	// GPT2Pattern matches OpenAI's GPT-2 / r50k_base pretokenization regex.
	// Uses .NET atomic groups (?>...) equivalent to PCRE possessive quantifiers ++.
	GPT2Pattern = `'(?:[sdmt]|ll|ve|re)| ?(?>\p{L}+)| ?(?>\p{N}+)| ?(?>[^\s\p{L}\p{N}]+)|(?>\s+)$|\s+(?!\S)|\s`

	// CL100KPattern is OpenAI's official GPT-4 cl100k_base pretokenization regex.
	CL100KPattern = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
)

var (
	gpt2Regex   = regexp2.MustCompile(GPT2Pattern, regexp2.None)
	cl100kRegex = regexp2.MustCompile(CL100KPattern, regexp2.None)

	byteToRune [256]rune
	runeToByte map[rune]byte
)

func init() {
	runeToByte = make(map[rune]byte, 256)
	isPrintable := func(b int) bool {
		return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)
	}
	next := 256
	for b := 0; b < 256; b++ {
		var r rune
		if isPrintable(b) {
			r = rune(b)
		} else {
			r = rune(next)
			next++
		}
		byteToRune[b] = r
		runeToByte[r] = byte(b)
	}
}

// ByteToUnicode returns GPT-2's printable character for byte b.
func ByteToUnicode(b byte) rune { return byteToRune[b] }

// UnicodeToByte maps a GPT-2 printable character back to its original byte.
func UnicodeToByte(r rune) (byte, bool) {
	b, ok := runeToByte[r]
	return b, ok
}

// TokenStringToBytes converts a GPT-2 vocab token string back to raw bytes.
func TokenStringToBytes(s string) ([]byte, error) {
	out := make([]byte, 0, len(s))
	for _, r := range s {
		b, ok := runeToByte[r]
		if !ok {
			return nil, fmt.Errorf("unexpected rune %U in GPT-2 token %q", r, s)
		}
		out = append(out, b)
	}
	return out, nil
}

// BytesToTokenString converts raw bytes to a GPT-2 printable token string.
func BytesToTokenString(raw []byte) string {
	var sb strings.Builder
	for _, b := range raw {
		sb.WriteRune(byteToRune[b])
	}
	return sb.String()
}

// DecodeUTF8MaximalSubpart decodes raw bytes as UTF-8 replacing ill-formed
// byte sequences according to the Unicode Standard's maximal-subpart rule.
func DecodeUTF8MaximalSubpart(raw []byte) string {
	var sb strings.Builder
	sb.Grow(len(raw))
	for i := 0; i < len(raw); {
		b0 := raw[i]
		if b0 < 0x80 {
			sb.WriteByte(b0)
			i++
			continue
		}
		if b0 >= 0xC2 && b0 <= 0xDF {
			if i+1 < len(raw) && isCont(raw[i+1]) {
				r, _ := utf8.DecodeRune(raw[i : i+2])
				sb.WriteRune(r)
				i += 2
			} else {
				sb.WriteRune('\uFFFD')
				i++
			}
			continue
		}
		if b0 >= 0xE0 && b0 <= 0xEF {
			lo, hi := byte(0x80), byte(0xBF)
			if b0 == 0xE0 {
				lo = 0xA0
			} else if b0 == 0xED {
				hi = 0x9F
			}
			if i+1 < len(raw) && raw[i+1] >= lo && raw[i+1] <= hi {
				if i+2 < len(raw) && isCont(raw[i+2]) {
					r, _ := utf8.DecodeRune(raw[i : i+3])
					sb.WriteRune(r)
					i += 3
				} else {
					sb.WriteRune('\uFFFD')
					i += 2
				}
			} else {
				sb.WriteRune('\uFFFD')
				i++
			}
			continue
		}
		if b0 >= 0xF0 && b0 <= 0xF4 {
			lo, hi := byte(0x80), byte(0xBF)
			if b0 == 0xF0 {
				lo = 0x90
			} else if b0 == 0xF4 {
				hi = 0x8F
			}
			if i+1 < len(raw) && raw[i+1] >= lo && raw[i+1] <= hi {
				if i+2 < len(raw) && isCont(raw[i+2]) {
					if i+3 < len(raw) && isCont(raw[i+3]) {
						r, _ := utf8.DecodeRune(raw[i : i+4])
						sb.WriteRune(r)
						i += 4
					} else {
						sb.WriteRune('\uFFFD')
						i += 3
					}
				} else {
					sb.WriteRune('\uFFFD')
					i += 2
				}
			} else {
				sb.WriteRune('\uFFFD')
				i++
			}
			continue
		}
		sb.WriteRune('\uFFFD')
		i++
	}
	return sb.String()
}

func isCont(b byte) bool { return b >= 0x80 && b <= 0xBF }

// SplitPattern splits text into pretokenization chunks using re.
func SplitPattern(re *regexp2.Regexp, text string) ([]string, error) {
	var chunks []string
	m, err := re.FindStringMatch(text)
	for err == nil && m != nil {
		chunks = append(chunks, m.String())
		m, err = re.FindNextMatch(m)
	}
	return chunks, err
}

// SplitGPT2 splits text with GPT-2's pretokenization pattern.
func SplitGPT2(text string) ([]string, error) { return SplitPattern(gpt2Regex, text) }

// SplitCL100K splits text with GPT-4's cl100k_base pretokenization pattern.
func SplitCL100K(text string) ([]string, error) { return SplitPattern(cl100kRegex, text) }

// GPT2Vocab holds GPT-2's vocabulary and merge ranks.
type GPT2Vocab struct {
	TokenToID map[string]int
	IDToBytes map[int][]byte
	Ranks     map[strPair]int

	mu    sync.RWMutex
	cache map[string][]int
}

type strPair struct{ a, b string }

// LoadGPT2Vocab loads vocab.json and merges.txt from dir.
func LoadGPT2Vocab(dir string) (*GPT2Vocab, error) {
	vocabBytes, err := os.ReadFile(filepath.Join(dir, "vocab.json"))
	if err != nil {
		return nil, err
	}
	mergesBytes, err := os.ReadFile(filepath.Join(dir, "merges.txt"))
	if err != nil {
		return nil, err
	}
	return ParseGPT2Vocab(vocabBytes, mergesBytes)
}

// ParseGPT2Vocab parses raw vocab.json and merges.txt bytes.
func ParseGPT2Vocab(vocabJSON, mergesTxt []byte) (*GPT2Vocab, error) {
	var tokToID map[string]int
	if err := json.Unmarshal(vocabJSON, &tokToID); err != nil {
		return nil, fmt.Errorf("parse vocab.json: %w", err)
	}
	idToBytes := make(map[int][]byte, len(tokToID))
	for tok, id := range tokToID {
		raw, err := TokenStringToBytes(tok)
		if err != nil {
			// Skip special tokens like "<|endoftext|>" if they contain non-mapped chars?
			// Actually ASCII chars in "<|endoftext|>" ARE printable bytes 33..126, so they map fine.
			return nil, err
		}
		idToBytes[id] = raw
	}
	ranks := make(map[strPair]int)
	sc := bufio.NewScanner(strings.NewReader(string(mergesTxt)))
	firstLine := true
	rank := 0
	for sc.Scan() {
		line := strings.TrimSuffix(sc.Text(), "\r")
		if firstLine {
			firstLine = false
			if strings.HasPrefix(line, "#version") {
				continue
			}
		}
		if line == "" {
			continue
		}
		a, b, ok := strings.Cut(line, " ")
		if !ok {
			continue
		}
		ranks[strPair{a, b}] = rank
		rank++
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	return &GPT2Vocab{
		TokenToID: tokToID,
		IDToBytes: idToBytes,
		Ranks:     ranks,
		cache:     make(map[string][]int),
	}, nil
}

// Encode encodes text using GPT-2 pretokenization and BPE merges.
func (v *GPT2Vocab) Encode(text string) ([]int, error) {
	if text == "" {
		return []int{}, nil
	}
	chunks, err := SplitGPT2(text)
	if err != nil {
		return nil, err
	}
	out := make([]int, 0, len(chunks))
	for _, chunk := range chunks {
		ids, err := v.encodeChunk(chunk)
		if err != nil {
			return nil, err
		}
		out = append(out, ids...)
	}
	return out, nil
}

func (v *GPT2Vocab) encodeChunk(chunk string) ([]int, error) {
	v.mu.RLock()
	if cached, ok := v.cache[chunk]; ok {
		v.mu.RUnlock()
		return cached, nil
	}
	v.mu.RUnlock()

	raw := []byte(chunk)
	if len(raw) == 0 {
		return nil, nil
	}
	syms := make([]string, len(raw))
	for i, b := range raw {
		syms[i] = string(byteToRune[b])
	}
	merged := bpeMergeStrings(syms, v.Ranks)
	ids := make([]int, len(merged))
	for i, s := range merged {
		id, ok := v.TokenToID[s]
		if !ok {
			return nil, fmt.Errorf("symbol %q not found in vocab.json", s)
		}
		ids[i] = id
	}
	v.mu.Lock()
	v.cache[chunk] = ids
	v.mu.Unlock()
	return ids, nil
}

// EncodeWithSpecials encodes text honoring specials and disallowed mode ("allow", "none", "all").
func (v *GPT2Vocab) EncodeWithSpecials(text string, specials map[string]int, disallowed string) ([]int, error) {
	if len(specials) == 0 || disallowed == "none" {
		return v.Encode(text)
	}
	keys := make([]string, 0, len(specials))
	for k := range specials {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if len(keys[i]) != len(keys[j]) {
			return len(keys[i]) > len(keys[j])
		}
		return keys[i] < keys[j]
	})
	quoted := make([]string, len(keys))
	for i, k := range keys {
		quoted[i] = regexp.QuoteMeta(k)
	}
	re := regexp.MustCompile(strings.Join(quoted, "|"))
	locs := re.FindAllStringIndex(text, -1)
	if disallowed == "all" {
		if len(locs) > 0 {
			found := text[locs[0][0]:locs[0][1]]
			return nil, fmt.Errorf("disallowed special token %q encountered", found)
		}
		return v.Encode(text)
	}
	out := make([]int, 0)
	pos := 0
	for _, loc := range locs {
		if loc[0] > pos {
			part, err := v.Encode(text[pos:loc[0]])
			if err != nil {
				return nil, err
			}
			out = append(out, part...)
		}
		out = append(out, specials[text[loc[0]:loc[1]]])
		pos = loc[1]
	}
	if pos < len(text) {
		part, err := v.Encode(text[pos:])
		if err != nil {
			return nil, err
		}
		out = append(out, part...)
	}
	return out, nil
}

// Decode decodes token IDs using GPT-2's vocab and optional special token overrides.
func (v *GPT2Vocab) Decode(ids []int, specials map[int]string) (string, error) {
	var sb strings.Builder
	var buf []byte
	flush := func() {
		if len(buf) > 0 {
			sb.WriteString(DecodeUTF8MaximalSubpart(buf))
			buf = buf[:0]
		}
	}
	for _, id := range ids {
		if sp, ok := specials[id]; ok {
			flush()
			sb.WriteString(sp)
			continue
		}
		raw, ok := v.IDToBytes[id]
		if !ok {
			return "", fmt.Errorf("unknown token ID %d", id)
		}
		buf = append(buf, raw...)
	}
	flush()
	return sb.String(), nil
}

// TiktokenVocab holds a .tiktoken base64 ranks vocabulary (e.g. cl100k_base).
type TiktokenVocab struct {
	BytesToRank map[string]int
	RankToBytes map[int][]byte

	mu    sync.RWMutex
	cache map[string][]int
}

// LoadTiktokenRanks parses a .tiktoken file from disk.
func LoadTiktokenRanks(path string) (*TiktokenVocab, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return ParseTiktokenRanks(data)
}

// ParseTiktokenRanks parses raw .tiktoken bytes.
func ParseTiktokenRanks(data []byte) (*TiktokenVocab, error) {
	b2r := make(map[string]int)
	r2b := make(map[int][]byte)
	sc := bufio.NewScanner(strings.NewReader(string(data)))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		b64, rankStr, ok := strings.Cut(line, " ")
		if !ok {
			return nil, fmt.Errorf("malformed tiktoken line %q", line)
		}
		raw, err := base64.StdEncoding.DecodeString(b64)
		if err != nil {
			return nil, fmt.Errorf("decode base64 %q: %w", b64, err)
		}
		rank, err := strconv.Atoi(strings.TrimSpace(rankStr))
		if err != nil {
			return nil, fmt.Errorf("parse rank %q: %w", rankStr, err)
		}
		b2r[string(raw)] = rank
		r2b[rank] = raw
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	return &TiktokenVocab{
		BytesToRank: b2r,
		RankToBytes: r2b,
		cache:       make(map[string][]int),
	}, nil
}

// Decode decodes token IDs from a .tiktoken ranks vocabulary.
func (v *TiktokenVocab) Decode(ids []int) (string, error) {
	var raw []byte
	for _, id := range ids {
		b, ok := v.RankToBytes[id]
		if !ok {
			return "", fmt.Errorf("unknown rank %d", id)
		}
		raw = append(raw, b...)
	}
	return DecodeUTF8MaximalSubpart(raw), nil
}

// EncodeRaw encodes the full byte slice without pretokenization.
func (v *TiktokenVocab) EncodeRaw(text string) ([]int, error) {
	if text == "" {
		return []int{}, nil
	}
	return v.encodeBytes([]byte(text))
}

// EncodeCL100K splits text with GPT-4's cl100k_base regex and encodes each chunk.
func (v *TiktokenVocab) EncodeCL100K(text string) ([]int, error) {
	if text == "" {
		return []int{}, nil
	}
	chunks, err := SplitCL100K(text)
	if err != nil {
		return nil, err
	}
	out := make([]int, 0, len(chunks))
	for _, chunk := range chunks {
		ids, err := v.encodeChunk(chunk)
		if err != nil {
			return nil, err
		}
		out = append(out, ids...)
	}
	return out, nil
}

func (v *TiktokenVocab) encodeChunk(chunk string) ([]int, error) {
	v.mu.RLock()
	if cached, ok := v.cache[chunk]; ok {
		v.mu.RUnlock()
		return cached, nil
	}
	v.mu.RUnlock()

	if rank, ok := v.BytesToRank[chunk]; ok {
		ids := []int{rank}
		v.mu.Lock()
		v.cache[chunk] = ids
		v.mu.Unlock()
		return ids, nil
	}
	ids, err := v.encodeBytes([]byte(chunk))
	if err != nil {
		return nil, err
	}
	v.mu.Lock()
	v.cache[chunk] = ids
	v.mu.Unlock()
	return ids, nil
}

func (v *TiktokenVocab) encodeBytes(raw []byte) ([]int, error) {
	n := len(raw)
	if n == 0 {
		return []int{}, nil
	}
	if n == 1 {
		r, ok := v.BytesToRank[string(raw)]
		if !ok {
			return nil, fmt.Errorf("byte %d not found in ranks", raw[0])
		}
		return []int{r}, nil
	}
	// Linked list of byte slices + min-heap of mergeable adjacent pairs.
	parts := make([]string, n)
	prev := make([]int, n)
	next := make([]int, n)
	alive := make([]bool, n)
	for i := 0; i < n; i++ {
		parts[i] = string(raw[i : i+1])
		prev[i] = i - 1
		next[i] = i + 1
		alive[i] = true
	}
	next[n-1] = -1

	h := &mergeHeap{}
	heap.Init(h)
	pushIfValid := func(left int) {
		if left < 0 || !alive[left] {
			return
		}
		right := next[left]
		if right < 0 || !alive[right] {
			return
		}
		if rank, ok := v.BytesToRank[parts[left]+parts[right]]; ok {
			heap.Push(h, mergeItem{rank: rank, left: left, right: right, leftLen: len(parts[left]), rightLen: len(parts[right])})
		}
	}
	for i := 0; i < n-1; i++ {
		pushIfValid(i)
	}
	for h.Len() > 0 {
		it := heap.Pop(h).(mergeItem)
		if !alive[it.left] || !alive[it.right] || next[it.left] != it.right {
			continue
		}
		if len(parts[it.left]) != it.leftLen || len(parts[it.right]) != it.rightLen {
			continue
		}
		parts[it.left] = parts[it.left] + parts[it.right]
		alive[it.right] = false
		nr := next[it.right]
		next[it.left] = nr
		if nr >= 0 {
			prev[nr] = it.left
		}
		pushIfValid(prev[it.left])
		pushIfValid(it.left)
	}

	out := make([]int, 0)
	for i := 0; i >= 0; i = next[i] {
		r, ok := v.BytesToRank[parts[i]]
		if !ok {
			return nil, fmt.Errorf("piece %x not found in ranks", parts[i])
		}
		out = append(out, r)
	}
	return out, nil
}

// TrainPretokenized learns up to numMerges BPE merges strictly within GPT-2 chunks.
func TrainPretokenized(text string, numMerges int) ([][2]int, error) {
	chunks, err := SplitGPT2(text)
	if err != nil {
		return nil, err
	}
	seqs := make([][]int, 0, len(chunks))
	for _, c := range chunks {
		raw := []byte(c)
		if len(raw) == 0 {
			continue
		}
		seq := make([]int, len(raw))
		for i, b := range raw {
			seq[i] = int(b)
		}
		seqs = append(seqs, seq)
	}
	merges := make([][2]int, 0, numMerges)
	for step := 0; step < numMerges; step++ {
		counts := make(map[[2]int]int)
		var order [][2]int
		for _, seq := range seqs {
			for i := 0; i+1 < len(seq); i++ {
				p := [2]int{seq[i], seq[i+1]}
				if counts[p] == 0 {
					order = append(order, p)
				}
				counts[p]++
			}
		}
		if len(order) == 0 {
			break
		}
		best := order[0]
		bestCount := counts[best]
		for _, p := range order[1:] {
			if counts[p] > bestCount {
				best = p
				bestCount = counts[p]
			}
		}
		newID := 256 + step
		merges = append(merges, best)
		for ci, seq := range seqs {
			if len(seq) < 2 {
				continue
			}
			merged := make([]int, 0, len(seq))
			for i := 0; i < len(seq); {
				if i+1 < len(seq) && seq[i] == best[0] && seq[i+1] == best[1] {
					merged = append(merged, newID)
					i += 2
				} else {
					merged = append(merged, seq[i])
					i++
				}
			}
			seqs[ci] = merged
		}
	}
	return merges, nil
}

// EncodeMerges encodes text with learned merges (and optional GPT-2 pretokenization)
// using an O(L log L) linked-list + min-heap merger.
func EncodeMerges(text string, merges [][2]int, pretokenize bool) ([]int, error) {
	if text == "" {
		return []int{}, nil
	}
	rankMap := make(map[[2]int]int, len(merges))
	for i, p := range merges {
		rankMap[p] = i
	}
	encodeSlice := func(raw []byte) []int {
		n := len(raw)
		if n == 0 {
			return nil
		}
		if n == 1 {
			return []int{int(raw[0])}
		}
		ids := make([]int, n)
		prev := make([]int, n)
		next := make([]int, n)
		alive := make([]bool, n)
		for i, b := range raw {
			ids[i] = int(b)
			prev[i] = i - 1
			next[i] = i + 1
			alive[i] = true
		}
		next[n-1] = -1
		h := &mergeHeap{}
		heap.Init(h)
		pushIfValid := func(left int) {
			if left < 0 || !alive[left] {
				return
			}
			right := next[left]
			if right < 0 || !alive[right] {
				return
			}
			if rank, ok := rankMap[[2]int{ids[left], ids[right]}]; ok {
				heap.Push(h, mergeItem{rank: rank, left: left, right: right, leftLen: ids[left], rightLen: ids[right]})
			}
		}
		for i := 0; i < n-1; i++ {
			pushIfValid(i)
		}
		for h.Len() > 0 {
			it := heap.Pop(h).(mergeItem)
			if !alive[it.left] || !alive[it.right] || next[it.left] != it.right {
				continue
			}
			if ids[it.left] != it.leftLen || ids[it.right] != it.rightLen {
				continue
			}
			ids[it.left] = 256 + it.rank
			alive[it.right] = false
			nr := next[it.right]
			next[it.left] = nr
			if nr >= 0 {
				prev[nr] = it.left
			}
			pushIfValid(prev[it.left])
			pushIfValid(it.left)
		}
		out := make([]int, 0)
		for i := 0; i >= 0; i = next[i] {
			out = append(out, ids[i])
		}
		return out
	}

	if !pretokenize {
		return encodeSlice([]byte(text)), nil
	}
	chunks, err := SplitGPT2(text)
	if err != nil {
		return nil, err
	}
	cache := make(map[string][]int)
	out := make([]int, 0, len(chunks))
	for _, c := range chunks {
		ids, ok := cache[c]
		if !ok {
			ids = encodeSlice([]byte(c))
			cache[c] = ids
		}
		out = append(out, ids...)
	}
	return out, nil
}

// Stats holds the output schema of the `stats` command.
type Stats struct {
	Bytes         int     `json:"bytes"`
	Chars         int     `json:"chars"`
	Tokens        int     `json:"tokens"`
	BytesPerToken float64 `json:"bytes_per_token"`
}

func ComputeStats(text string, tokenCount int) Stats {
	b := len(text)
	c := utf8.RuneCountInString(text)
	bpt := 0.0
	if tokenCount > 0 {
		bpt = float64(b) / float64(tokenCount)
	}
	return Stats{Bytes: b, Chars: c, Tokens: tokenCount, BytesPerToken: bpt}
}

func bpeMergeStrings(syms []string, ranks map[strPair]int) []string {
	n := len(syms)
	if n < 2 {
		return syms
	}
	parts := make([]string, n)
	copy(parts, syms)
	prev := make([]int, n)
	next := make([]int, n)
	alive := make([]bool, n)
	for i := 0; i < n; i++ {
		prev[i] = i - 1
		next[i] = i + 1
		alive[i] = true
	}
	next[n-1] = -1

	h := &mergeHeap{}
	heap.Init(h)
	pushIfValid := func(left int) {
		if left < 0 || !alive[left] {
			return
		}
		right := next[left]
		if right < 0 || !alive[right] {
			return
		}
		if rank, ok := ranks[strPair{parts[left], parts[right]}]; ok {
			heap.Push(h, mergeItem{rank: rank, left: left, right: right, leftLen: len(parts[left]), rightLen: len(parts[right])})
		}
	}
	for i := 0; i < n-1; i++ {
		pushIfValid(i)
	}
	for h.Len() > 0 {
		it := heap.Pop(h).(mergeItem)
		if !alive[it.left] || !alive[it.right] || next[it.left] != it.right {
			continue
		}
		if len(parts[it.left]) != it.leftLen || len(parts[it.right]) != it.rightLen {
			continue
		}
		parts[it.left] = parts[it.left] + parts[it.right]
		alive[it.right] = false
		nr := next[it.right]
		next[it.left] = nr
		if nr >= 0 {
			prev[nr] = it.left
		}
		pushIfValid(prev[it.left])
		pushIfValid(it.left)
	}
	out := make([]string, 0)
	for i := 0; i >= 0; i = next[i] {
		out = append(out, parts[i])
	}
	return out
}

type mergeItem struct {
	rank     int
	left     int
	right    int
	leftLen  int
	rightLen int
}

type mergeHeap []mergeItem

func (h mergeHeap) Len() int { return len(h) }
func (h mergeHeap) Less(i, j int) bool {
	if h[i].rank != h[j].rank {
		return h[i].rank < h[j].rank
	}
	return h[i].left < h[j].left
}
func (h mergeHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *mergeHeap) Push(x any)   { *h = append(*h, x.(mergeItem)) }
func (h *mergeHeap) Pop() any {
	old := *h
	n := len(old)
	it := old[n-1]
	*h = old[:n-1]
	return it
}
