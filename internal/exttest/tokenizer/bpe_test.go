package tokenizer

import (
	"reflect"
	"strings"
	"testing"
)

func TestByteToUnicodeBijection(t *testing.T) {
	seen := map[rune]bool{}
	for b := 0; b < 256; b++ {
		r := ByteToUnicode(byte(b))
		if seen[r] {
			t.Fatalf("duplicate rune %U for byte %d", r, b)
		}
		seen[r] = true
		back, ok := UnicodeToByte(r)
		if !ok || back != byte(b) {
			t.Fatalf("round-trip failed for byte %d -> %U -> (%d, %v)", b, r, back, ok)
		}
	}
	checks := []struct {
		b byte
		r rune
	}{
		{'!', '!'},
		{'a', 'a'},
		{9, '\u0109'},
		{10, '\u010A'},
		{32, '\u0120'},
	}
	for _, c := range checks {
		if got := ByteToUnicode(c.b); got != c.r {
			t.Errorf("ByteToUnicode(%d) = %U, want %U", c.b, got, c.r)
		}
	}
}

func TestDecodeUTF8MaximalSubpart(t *testing.T) {
	tests := []struct {
		name string
		in   []byte
		want string
	}{
		{"valid emoji", []byte{240, 159, 145, 139}, "👋"},
		{"half emoji", []byte{240, 159}, "\uFFFD"},
		{"3/4 emoji", []byte{240, 159, 145}, "\uFFFD"},
		{"two invalid 255", []byte{255, 255}, "\uFFFD\uFFFD"},
		{"leading BOM preserved", []byte{239, 187, 191, 'a'}, "\uFEFFa"},
		{"stray continuation then ascii", []byte{139, 'x'}, "\uFFFDx"},
		{"overlong 2-byte", []byte{0xC0, 0xAF}, "\uFFFD\uFFFD"},
		{"UTF-8 encoded surrogate", []byte{0xED, 0xA0, 0x80}, "\uFFFD\uFFFD\uFFFD"},
	}
	for _, tc := range tests {
		if got := DecodeUTF8MaximalSubpart(tc.in); got != tc.want {
			t.Errorf("%s: got %q, want %q", tc.name, got, tc.want)
		}
	}
}

func TestSplitGPT2EdgeCases(t *testing.T) {
	tests := []struct {
		in   string
		want []string
	}{
		{"Hello world's 123!!", []string{"Hello", " world", "'s", " 123", "!!"}},
		{"foo   bar", []string{"foo", "  ", " bar"}},
		{"foo\u00A0bar", []string{"foo", "\u00A0", "bar"}},
		{"DON'T", []string{"DON", "'", "T"}},
		{"don't", []string{"don", "'t"}},
		{"Hello\n\nworld", []string{"Hello", "\n", "\n", "world"}},
		{"हिंदी", []string{"ह", "िं", "द", "ी"}},
	}
	for _, tc := range tests {
		got, err := SplitGPT2(tc.in)
		if err != nil {
			t.Fatalf("SplitGPT2(%q): %v", tc.in, err)
		}
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("SplitGPT2(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestSplitCL100KEdgeCases(t *testing.T) {
	tests := []struct {
		in   string
		want []string
	}{
		{" 1999", []string{" ", "199", "9"}},
		{"DON'T", []string{"DON", "'T"}},
		{"don't", []string{"don", "'t"}},
		{"foo.bar", []string{"foo", ".bar"}},
		{"    def f():\n", []string{"   ", " def", " f", "():\n"}},
		{"a\r\nb", []string{"a", "\r\n", "b"}},
		{"Hello!\n\n", []string{"Hello", "!\n\n"}},
	}
	for _, tc := range tests {
		got, err := SplitCL100K(tc.in)
		if err != nil {
			t.Fatalf("SplitCL100K(%q): %v", tc.in, err)
		}
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("SplitCL100K(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestTrainPretokenizedAndEncodeMerges(t *testing.T) {
	merges, err := TrainPretokenized("dog. dog! dog?", 3)
	if err != nil {
		t.Fatal(err)
	}
	want := [][2]int{{100, 111}, {256, 103}, {32, 257}}
	if !reflect.DeepEqual(merges, want) {
		t.Fatalf("TrainPretokenized = %v, want %v", merges, want)
	}
	ids, err := EncodeMerges("dog. dog!", merges, true)
	if err != nil {
		t.Fatal(err)
	}
	// "dog" -> [257], "." -> [46], " dog" -> [258], "!" -> [33]
	if wantIDs := []int{257, 46, 258, 33}; !reflect.DeepEqual(ids, wantIDs) {
		t.Errorf("EncodeMerges = %v, want %v", ids, wantIDs)
	}
	// Long single chunk performance sanity check.
	long := strings.Repeat("abababac", 2500)
	longIDs, err := EncodeMerges(long, [][2]int{{'a', 'b'}, {256, 256}}, true)
	if err != nil || len(longIDs) != 10000 {
		t.Fatalf("long chunk encode = len %d, err %v", len(longIDs), err)
	}
}
