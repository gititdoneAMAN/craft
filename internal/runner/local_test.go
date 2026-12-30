package runner

import (
	"archive/tar"
	"context"
	"io"
	"reflect"
	"testing"

	"craft/internal/progress"
)

type stubLocalTester map[string]bool

func (s stubLocalTester) Handles(slug string) bool { return s[slug] }
func (s stubLocalTester) RunCase(context.Context, ExecEnv, progress.TestCase, io.Writer) (bool, error) {
	return true, nil
}

func TestHasLocalCases(t *testing.T) {
	lt := stubLocalTester{"js8": true, "aj3": true}
	if hasLocalCases(RunSpec{Cases: []progress.TestCase{{Slug: "kx8"}}, LocalTester: lt}) {
		t.Error("upstream-only cases reported as local")
	}
	if !hasLocalCases(RunSpec{Cases: []progress.TestCase{{Slug: "js8"}, {Slug: "kx8"}}, LocalTester: lt}) {
		t.Error("local case not detected")
	}
	if hasLocalCases(RunSpec{Cases: []progress.TestCase{{Slug: "js8"}}}) {
		t.Error("nil LocalTester reported local")
	}
}

func TestGroupCasesPreservesOrder(t *testing.T) {
	lt := stubLocalTester{"aj3": true, "js8": true, "gw6": true}
	cases := []progress.TestCase{
		{Slug: "aj3"},
		{Slug: "js8"},
		{Slug: "as1"},
		{Slug: "wl7"},
		{Slug: "gw6"},
		{Slug: "kx8"},
	}
	groups := groupCases(cases, lt)
	if len(groups) != 5 {
		t.Fatalf("got %d groups, want 5: %+v", len(groups), groups)
	}
	if !groups[0].isLocal || groups[0].local.Slug != "aj3" {
		t.Errorf("group 0 = %+v", groups[0])
	}
	if !groups[1].isLocal || groups[1].local.Slug != "js8" {
		t.Errorf("group 1 = %+v", groups[1])
	}
	if groups[2].isLocal || !reflect.DeepEqual(groups[2].upstream, []progress.TestCase{{Slug: "as1"}, {Slug: "wl7"}}) {
		t.Errorf("group 2 = %+v", groups[2])
	}
	if !groups[3].isLocal || groups[3].local.Slug != "gw6" {
		t.Errorf("group 3 = %+v", groups[3])
	}
	if groups[4].isLocal || !reflect.DeepEqual(groups[4].upstream, []progress.TestCase{{Slug: "kx8"}}) {
		t.Errorf("group 4 = %+v", groups[4])
	}
}

func TestPutFilesTar(t *testing.T) {
	buf, err := putFilesTar("/tmp/craft-test-js8", map[string][]byte{
		"ids.json":      []byte("[1, 2]"),
		"sub/hello.txt": []byte("hi"),
	})
	if err != nil {
		t.Fatal(err)
	}
	tr := tar.NewReader(buf)
	got := map[string]string{}
	for {
		h, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		if h.Typeflag == tar.TypeReg {
			b, _ := io.ReadAll(tr)
			got[h.Name] = string(b)
		}
	}
	want := map[string]string{
		"tmp/craft-test-js8/ids.json":      "[1, 2]",
		"tmp/craft-test-js8/sub/hello.txt": "hi",
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}
}

func TestLimitedBufferCapsSize(t *testing.T) {
	lb := &limitedBuffer{max: 5}
	n, err := lb.Write([]byte("hello world"))
	if err != nil || n != 11 {
		t.Fatalf("Write = %d, %v", n, err)
	}
	if lb.buf.String() != "hello" {
		t.Errorf("got %q, want %q", lb.buf.String(), "hello")
	}
}
