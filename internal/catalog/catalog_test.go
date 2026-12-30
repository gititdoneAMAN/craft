package catalog

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
)

const (
	testSHA  = "0123456789abcdef0123456789abcdef01234567"
	testSHA2 = "89abcdef0123456789abcdef0123456789abcdef"

	commitPath   = "/api/repos/codecrafters-io/build-your-own-toy/commits/HEAD"
	releasePath  = "/api/repos/codecrafters-io/toy-tester/releases/latest"
	downloadPath = "/dl/codecrafters-io/toy-tester/releases/download/"
)

func coursePath(sha string) string {
	return "/codeload/codecrafters-io/build-your-own-toy/tar.gz/" + sha
}

func targz(t *testing.T, headers ...tar.Header) []byte {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	for _, h := range headers {
		// Tests put a file's content in Uname to keep the calls short.
		body := h.Uname
		h.Uname = ""
		if h.Typeflag == 0 {
			h.Typeflag = tar.TypeReg
		}
		h.Size = int64(len(body))
		if err := tw.WriteHeader(&h); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write([]byte(body)); err != nil {
			t.Fatal(err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func courseArchive(t *testing.T, extra ...tar.Header) []byte {
	t.Helper()
	headers := []tar.Header{
		{Name: "pax_global_header", Typeflag: tar.TypeXGlobalHeader, PAXRecords: map[string]string{"comment": testSHA}},
		{Name: "build-your-own-toy-x/", Typeflag: tar.TypeDir, Mode: 0o755},
	}
	files := toyFiles()
	for _, name := range slices.Sorted(maps.Keys(files)) {
		headers = append(headers, tar.Header{Name: "build-your-own-toy-x/" + name, Mode: 0o644, Uname: files[name]})
	}
	return targz(t, append(headers, extra...)...)
}

func testerArchive(t *testing.T) []byte {
	return targz(t,
		tar.Header{Name: "test.sh", Mode: 0o755, Uname: "#!/bin/sh\n"},
		tar.Header{Name: "tester", Mode: 0o755, Uname: "binary"})
}

func releaseJSON(tag string, assets ...string) []byte {
	type asset struct {
		Name string `json:"name"`
	}
	list := []asset{}
	for _, a := range assets {
		list = append(list, asset{a})
	}
	data, _ := json.Marshal(map[string]any{"tag_name": tag, "assets": list})
	return data
}

// upstream is a fake GitHub. Its map must not change during a request.
type upstream struct {
	*Catalog
	files    map[string][]byte
	requests []string
	handler  http.HandlerFunc // optional: answers instead of files
}

func newUpstream(t *testing.T) *upstream {
	t.Helper()
	t.Setenv("GITHUB_TOKEN", "")
	tester := testerArchive(t)
	u := &upstream{files: map[string][]byte{
		commitPath:          []byte(testSHA),
		coursePath(testSHA): courseArchive(t),
		releasePath:         releaseJSON("v7", "toy-tester_7_checksums.txt", "v7_linux_arm64.tar.gz", "v7_linux_amd64.tar.gz"),
		downloadPath + "v7/v7_linux_amd64.tar.gz":      tester,
		downloadPath + "v7/toy-tester_7_checksums.txt": fmt.Appendf(nil, "%064d  v7_linux_arm64.tar.gz\n%x  v7_linux_amd64.tar.gz\n", 0, sha256.Sum256(tester)),
	}}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		u.requests = append(u.requests, r.URL.Path)
		if got := r.Header.Get("User-Agent"); got != "craft" {
			t.Errorf("User-Agent = %q", got)
		}
		isAPI := strings.HasPrefix(r.URL.Path, "/api/")
		wantAuth := ""
		if token := os.Getenv("GITHUB_TOKEN"); isAPI && token != "" {
			wantAuth = "Bearer " + token
		}
		if got := r.Header.Get("Authorization"); got != wantAuth {
			t.Errorf("%s: Authorization = %q, want %q", r.URL.Path, got, wantAuth)
		}
		if u.handler != nil {
			u.handler(w, r)
			return
		}
		data, ok := u.files[r.URL.Path]
		if !ok {
			http.NotFound(w, r)
			return
		}
		w.Write(data)
	}))
	t.Cleanup(srv.Close)
	u.Catalog = New(filepath.Join(t.TempDir(), "with space"))
	u.APIBase, u.CodeloadBase, u.DownloadBase = srv.URL+"/api", srv.URL+"/codeload", srv.URL+"/dl"
	return u
}

// addFails runs Add, expects an error containing want, and checks that nothing
// usable or temporary stays behind.
func (u *upstream) addFails(t *testing.T, want string) {
	t.Helper()
	_, err := u.Add(context.Background(), "toy", nil)
	if err == nil || !strings.Contains(err.Error(), want) {
		t.Fatalf("Add error = %v, want it to contain %q", err, want)
	}
	if _, err := u.Latest("toy"); err == nil {
		t.Error("a failed Add left a current pin")
	}
	u.noTemp(t)
}

func (u *upstream) noTemp(t *testing.T) {
	t.Helper()
	for _, pattern := range []string{"catalog/*/.tmp*", "testers/*/.tmp*"} {
		if left, _ := filepath.Glob(filepath.Join(u.Root, filepath.FromSlash(pattern))); len(left) > 0 {
			t.Errorf("temporary files left: %v", left)
		}
	}
}

func TestAdd(t *testing.T) {
	u := newUpstream(t)
	t.Setenv("GITHUB_TOKEN", "secret")
	if pins, err := u.List(); err != nil || len(pins) != 0 {
		t.Fatalf("List before Add = %v, %v", pins, err)
	}
	if _, err := u.Latest("toy"); err == nil || !strings.Contains(err.Error(), "craft catalog add toy") {
		t.Fatalf("Latest before Add: %v", err)
	}

	var out bytes.Buffer
	pin, err := u.Add(context.Background(), "toy", &out)
	if err != nil {
		t.Fatal(err)
	}
	if want := (Pin{Slug: "toy", SHA: testSHA, TesterVersion: "v7"}); pin != want {
		t.Fatalf("pin = %+v, want %+v", pin, want)
	}
	if strings.Contains(out.String(), "warning") {
		t.Errorf("unexpected warning: %s", out.String())
	}
	u.noTemp(t)
	c, err := u.Open(pin)
	if err != nil {
		t.Fatal(err)
	}
	if c.Dir != filepath.Join(u.Root, "catalog", "toy", testSHA) || len(c.Stages) != 5 {
		t.Errorf("unexpected challenge: %+v", c)
	}
	if got, err := os.ReadFile(filepath.Join(u.TesterDir(pin), "tester")); err != nil || string(got) != "binary" {
		t.Errorf("tester = %q, %v", got, err)
	}
	if got, err := u.Latest("toy"); err != nil || got != pin {
		t.Errorf("Latest = %+v, %v", got, err)
	}

	// Adding the same version again only asks the API.
	u.requests = nil
	if _, err := u.Add(context.Background(), "toy", nil); err != nil {
		t.Fatal(err)
	}
	if want := []string{commitPath, releasePath}; !reflect.DeepEqual(u.requests, want) {
		t.Errorf("requests = %v, want %v", u.requests, want)
	}

	// A new commit becomes current; the old one stays usable.
	u.files[commitPath] = []byte(testSHA2)
	u.files[coursePath(testSHA2)] = u.files[coursePath(testSHA)]
	pin2, err := u.Add(context.Background(), "toy", nil)
	if err != nil {
		t.Fatal(err)
	}
	if pins, err := u.List(); err != nil || !reflect.DeepEqual(pins, []Pin{pin2}) || pin2.SHA != testSHA2 {
		t.Errorf("List = %v, %v", pins, err)
	}
	if _, err := u.Open(pin); err != nil {
		t.Errorf("open the old pin: %v", err)
	}
}

func TestAddRepairsDamagedFiles(t *testing.T) {
	u := newUpstream(t)
	pin, err := u.Add(context.Background(), "toy", nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(u.TesterDir(pin), "tester")); err != nil {
		t.Fatal(err)
	}
	if _, err := u.Add(context.Background(), "toy", nil); err != nil {
		t.Fatal(err)
	}
	if err := checkTester(u.TesterDir(pin)); err != nil {
		t.Error(err)
	}
}

func TestAddRejectsBadSlug(t *testing.T) {
	u := newUpstream(t)
	for _, slug := range []string{"", "..", "a/b", `a\b`, "Redis", "a b"} {
		if _, err := u.Add(context.Background(), slug, nil); err == nil {
			t.Errorf("Add(%q): no error", slug)
		}
	}
	if len(u.requests) > 0 {
		t.Errorf("requests were sent: %v", u.requests)
	}
}

func TestAddChecksums(t *testing.T) {
	const sums = downloadPath + "v7/toy-tester_7_checksums.txt"
	t.Run("mismatch", func(t *testing.T) {
		u := newUpstream(t)
		u.files[sums] = fmt.Appendf(nil, "%064d  v7_linux_amd64.tar.gz\n", 0)
		u.addFails(t, "checksum mismatch")
	})
	t.Run("missing entry", func(t *testing.T) {
		u := newUpstream(t)
		u.files[sums] = fmt.Appendf(nil, "%064d  other.tar.gz\n", 0)
		u.addFails(t, "no checksum for v7_linux_amd64.tar.gz")
	})
	t.Run("malformed", func(t *testing.T) {
		u := newUpstream(t)
		u.files[sums] = []byte("abc  v7_linux_amd64.tar.gz\n")
		u.addFails(t, "malformed checksum")
	})
	t.Run("listed but not downloadable", func(t *testing.T) {
		u := newUpstream(t)
		delete(u.files, sums)
		u.addFails(t, "404")
	})
	t.Run("no checksums asset", func(t *testing.T) {
		u := newUpstream(t)
		u.files[releasePath] = releaseJSON("v7", "v7_linux_amd64.tar.gz")
		var out bytes.Buffer
		if _, err := u.Add(context.Background(), "toy", &out); err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(out.String(), "warning: tester release v7 has no checksums file") {
			t.Errorf("no warning in %q", out.String())
		}
	})
}

func TestAddNotFound(t *testing.T) {
	u := newUpstream(t)
	delete(u.files, commitPath)
	u.addFails(t, `challenge "toy" not found`)

	u = newUpstream(t)
	delete(u.files, releasePath)
	u.addFails(t, "no published tester release")

	u = newUpstream(t)
	u.files[releasePath] = releaseJSON("v7", "v7_darwin_arm64.tar.gz")
	u.addFails(t, "no v7_linux_amd64.tar.gz")

	u = newUpstream(t)
	u.files[releasePath] = releaseJSON("../../x")
	u.addFails(t, "invalid tester version")
}

func TestAddRateLimit(t *testing.T) {
	for _, status := range []int{http.StatusForbidden, http.StatusTooManyRequests} {
		u := newUpstream(t)
		u.handler = func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("X-RateLimit-Remaining", "0")
			w.Header().Set("X-RateLimit-Reset", "1700000000")
			w.WriteHeader(status)
		}
		u.addFails(t, "rate limit")
		_, err := u.Add(context.Background(), "toy", nil)
		if !strings.Contains(err.Error(), "GITHUB_TOKEN") {
			t.Errorf("no hint about GITHUB_TOKEN: %v", err)
		}
	}
}

func TestTokenIsNotSentAcrossRedirects(t *testing.T) {
	u := newUpstream(t)
	t.Setenv("GITHUB_TOKEN", "secret")
	leaked := "unset"
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		leaked = r.Header.Get("Authorization")
		w.Write([]byte(testSHA))
	}))
	defer other.Close()
	u.handler = func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, other.URL, http.StatusFound)
	}
	if _, err := u.latestCommit(context.Background(), "toy"); err != nil {
		t.Fatal(err)
	}
	if leaked != "" {
		t.Errorf("the redirect target got Authorization %q", leaked)
	}
}

func TestAddRejectsUnsafeArchives(t *testing.T) {
	for _, name := range []string{
		"../evil", "top/../../evil", "top/a/../../../evil", "top/..", "/evil", "//host/evil",
		`top/..\..\evil`, `C:\evil`, "C:evil", "top/C:/evil", "top/file.txt:stream", "top/evil.", "top/evil ", "loose-file",
	} {
		t.Run(name, func(t *testing.T) {
			u := newUpstream(t)
			u.files[coursePath(testSHA)] = courseArchive(t, tar.Header{Name: name, Mode: 0o644, Uname: "evil"})
			u.addFails(t, "in archive")
			if entries, _ := os.ReadDir(filepath.Join(u.Root, "catalog", "toy")); len(entries) > 0 {
				t.Errorf("files left: %v", entries)
			}
		})
	}
}

func TestAddSkipsLinks(t *testing.T) {
	u := newUpstream(t)
	u.files[coursePath(testSHA)] = courseArchive(t,
		tar.Header{Name: "top/link", Typeflag: tar.TypeSymlink, Linkname: "../../../secret"},
		tar.Header{Name: "top/hard", Typeflag: tar.TypeLink, Linkname: "top/course-definition.yml"})
	var out bytes.Buffer
	pin, err := u.Add(context.Background(), "toy", &out)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"link", "hard"} {
		if !strings.Contains(out.String(), fmt.Sprintf("warning: skipped link %q", name)) {
			t.Errorf("no warning about %s in %q", name, out.String())
		}
		if _, err := os.Lstat(filepath.Join(u.courseDir(pin), name)); err == nil {
			t.Errorf("%s was created", name)
		}
	}
}

func TestAddInterruptedDownload(t *testing.T) {
	u := newUpstream(t)
	full := u.files[coursePath(testSHA)]
	u.files[coursePath(testSHA)] = full[:len(full)-6] // only the gzip trailer is cut
	u.addFails(t, "read archive")

	u.files[coursePath(testSHA)] = full
	if _, err := u.Add(context.Background(), "toy", nil); err != nil {
		t.Errorf("retry after an interrupted download: %v", err)
	}
}

func TestExtractLimits(t *testing.T) {
	data := targz(t,
		tar.Header{Name: "./", Typeflag: tar.TypeDir, Mode: 0o755},
		tar.Header{Name: "./a", Mode: 0o644, Uname: "12345"},
		tar.Header{Name: "./b", Mode: 0o644, Uname: "67890"})
	for _, tc := range []struct {
		lim limits
		ok  bool
	}{
		{limits{bytes: 10, entries: 10}, true},
		{limits{bytes: 9, entries: 10}, false},
		{limits{bytes: 10, entries: 2}, false},
	} {
		err := extract(bytes.NewReader(data), t.TempDir(), false, tc.lim, &bytes.Buffer{})
		if (err == nil) != tc.ok {
			t.Errorf("limits %+v: error %v", tc.lim, err)
		}
	}
	twice := targz(t, tar.Header{Name: "a", Mode: 0o644}, tar.Header{Name: "a", Mode: 0o644})
	if err := extract(bytes.NewReader(twice), t.TempDir(), false, testerLimits, &bytes.Buffer{}); err == nil {
		t.Error("duplicate member: no error")
	}
}

func TestLatestRejectsDamagedPin(t *testing.T) {
	c := New(t.TempDir())
	path := c.currentFile("toy")
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, text := range []string{"", "{}", `{"Slug":"toy","SHA":"../..","TesterVersion":"v1"}`,
		`{"Slug":"other","SHA":"` + testSHA + `","TesterVersion":"v1"}`} {
		if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
		if p, err := c.Latest("toy"); err == nil {
			t.Errorf("Latest with %q = %+v, want an error", text, p)
		}
	}
	if _, err := c.Open(Pin{Slug: "toy", SHA: testSHA, TesterVersion: "v1"}); err == nil || !strings.Contains(err.Error(), "craft catalog add toy") {
		t.Errorf("Open of a missing course: %v", err)
	}
}
