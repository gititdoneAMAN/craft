package catalog

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

const (
	org             = "codecrafters-io"
	userAgent       = "craft"
	apiTimeout      = 30 * time.Second
	downloadTimeout = 30 * time.Minute
	maxAPIResponse  = 8 << 20
	maxChecksums    = 1 << 20
	maxDownload     = 1 << 30 // the sqlite tester is about 350 MiB
)

// Catalog stores challenges under Root and downloads them from GitHub.
type Catalog struct {
	Root string
	HTTP *http.Client
	// Base URLs without a trailing slash; New sets the real GitHub ones.
	APIBase, CodeloadBase, DownloadBase string
}

// New returns a Catalog that stores its files under root.
func New(root string) *Catalog {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.DialContext = (&net.Dialer{Timeout: 15 * time.Second, KeepAlive: 30 * time.Second}).DialContext
	transport.TLSHandshakeTimeout = 15 * time.Second
	transport.ResponseHeaderTimeout = 30 * time.Second
	return &Catalog{
		Root:         root,
		HTTP:         &http.Client{Transport: transport},
		APIBase:      "https://api.github.com",
		CodeloadBase: "https://codeload.github.com",
		DownloadBase: "https://github.com",
	}
}

type release struct {
	Tag    string `json:"tag_name"`
	Assets []struct {
		Name string `json:"name"`
		Size int64  `json:"size"`
	} `json:"assets"`
}

type statusError struct {
	url    string
	status int
	hint   string
}

func (e *statusError) Error() string {
	msg := fmt.Sprintf("GET %s: HTTP %d %s", e.url, e.status, http.StatusText(e.status))
	if e.hint != "" {
		msg += ": " + e.hint
	}
	return msg
}

func isNotFound(err error) bool {
	var se *statusError
	return errors.As(err, &se) && se.status == http.StatusNotFound
}

// get sends a GET request and returns the body of a 200 response. With api set
// it also sends the GitHub token, if there is one.
func (c *Catalog) get(ctx context.Context, url, accept string, api bool) (io.ReadCloser, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", userAgent)
	if accept != "" {
		req.Header.Set("Accept", accept)
	}
	hasToken := false
	if token := strings.TrimSpace(os.Getenv("GITHUB_TOKEN")); api && token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
		hasToken = true
	}

	client := http.Client{}
	if c.HTTP != nil {
		client = *c.HTTP
	}
	next := client.CheckRedirect
	client.CheckRedirect = func(r *http.Request, via []*http.Request) error {
		// net/http keeps the header for subdomains and other ports; we do not.
		if r.URL.Host != req.URL.Host || r.URL.Scheme != req.URL.Scheme {
			r.Header.Del("Authorization")
		}
		if next != nil {
			return next(r, via)
		}
		if len(via) >= 10 {
			return errors.New("stopped after 10 redirects")
		}
		return nil
	}

	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode == http.StatusOK {
		return resp.Body, nil
	}
	resp.Body.Close()
	return nil, &statusError{url: url, status: resp.StatusCode, hint: statusHint(resp, hasToken)}
}

func statusHint(resp *http.Response, hasToken bool) string {
	h := resp.Header
	switch resp.StatusCode {
	case http.StatusUnauthorized:
		if hasToken {
			return "GitHub rejected GITHUB_TOKEN; fix or unset it"
		}
	case http.StatusForbidden, http.StatusTooManyRequests:
		limited := resp.StatusCode == http.StatusTooManyRequests ||
			h.Get("X-RateLimit-Remaining") == "0" || h.Get("Retry-After") != ""
		if !limited {
			return "GitHub refused the request"
		}
		hint := "GitHub rate limit reached; try again later"
		if secs, err := strconv.Atoi(h.Get("Retry-After")); err == nil {
			hint = fmt.Sprintf("GitHub rate limit reached; try again in %d seconds", secs)
		} else if at, err := strconv.ParseInt(h.Get("X-RateLimit-Reset"), 10, 64); err == nil {
			hint = "GitHub rate limit reached; try again after " + time.Unix(at, 0).Format("15:04")
		}
		if !hasToken {
			hint += ", or set GITHUB_TOKEN for a higher limit"
		}
		return hint
	}
	return ""
}

func (c *Catalog) getAPI(ctx context.Context, path, accept string) ([]byte, error) {
	ctx, cancel := context.WithTimeout(ctx, apiTimeout)
	defer cancel()
	body, err := c.get(ctx, c.APIBase+path, accept, true)
	if err != nil {
		return nil, err
	}
	defer body.Close()
	return readLimited(body, maxAPIResponse)
}

func readLimited(r io.Reader, limit int64) ([]byte, error) {
	data, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err == nil && int64(len(data)) > limit {
		err = fmt.Errorf("response is larger than %d bytes", limit)
	}
	return data, err
}

func (c *Catalog) latestCommit(ctx context.Context, slug string) (string, error) {
	path := fmt.Sprintf("/repos/%s/build-your-own-%s/commits/HEAD", org, slug)
	data, err := c.getAPI(ctx, path, "application/vnd.github.sha")
	if isNotFound(err) {
		return "", fmt.Errorf("challenge %q not found: there is no public repo %s/build-your-own-%s (check the spelling): %w", slug, org, slug, err)
	}
	if err != nil {
		return "", fmt.Errorf("look up challenge %s: %w", slug, err)
	}
	sha := strings.TrimSpace(string(data))
	if !shaPattern.MatchString(sha) {
		return "", fmt.Errorf("look up challenge %s: GitHub did not return a commit SHA", slug)
	}
	return sha, nil
}

func (c *Catalog) latestRelease(ctx context.Context, slug string) (release, error) {
	var rel release
	path := fmt.Sprintf("/repos/%s/%s-tester/releases/latest", org, slug)
	data, err := c.getAPI(ctx, path, "application/vnd.github+json")
	if isNotFound(err) {
		return rel, fmt.Errorf("challenge %q has no published tester release in %s/%s-tester: %w", slug, org, slug, err)
	}
	if err != nil {
		return rel, fmt.Errorf("look up tester for %s: %w", slug, err)
	}
	if err := json.Unmarshal(data, &rel); err != nil {
		return rel, fmt.Errorf("look up tester for %s: %w", slug, err)
	}
	return rel, nil
}

func (c *Catalog) fetchCourse(ctx context.Context, p Pin, dir string, out io.Writer) error {
	ctx, cancel := context.WithTimeout(ctx, downloadTimeout)
	defer cancel()
	url := fmt.Sprintf("%s/%s/build-your-own-%s/tar.gz/%s", c.CodeloadBase, org, p.Slug, p.SHA)
	body, err := c.get(ctx, url, "", false)
	if err != nil {
		return err
	}
	defer body.Close()
	return extract(body, dir, true, courseLimits, out)
}

func (c *Catalog) fetchTester(ctx context.Context, slug string, rel release, dir string, out io.Writer) error {
	ctx, cancel := context.WithTimeout(ctx, downloadTimeout)
	defer cancel()

	archive := rel.Tag + "_linux_amd64.tar.gz"
	hasArchive, size, checksums := false, int64(0), ""
	for _, a := range rel.Assets {
		if a.Name == archive {
			hasArchive, size = true, a.Size
		}
		if strings.HasSuffix(a.Name, "checksums.txt") {
			if checksums != "" {
				return fmt.Errorf("release has several checksums files: %s and %s", checksums, a.Name)
			}
			checksums = a.Name
		}
	}
	if !hasArchive {
		return fmt.Errorf("release has no %s", archive)
	}
	if strings.ContainsAny(checksums, "/\\?#%") {
		return fmt.Errorf("unexpected checksums file name %q", checksums)
	}
	fmt.Fprintf(out, "Downloading tester %s (%.1f MiB)...\n", rel.Tag, float64(size)/(1<<20))
	base := fmt.Sprintf("%s/%s/%s-tester/releases/download/%s/", c.DownloadBase, org, slug, rel.Tag)

	want := ""
	if checksums == "" {
		fmt.Fprintf(out, "warning: tester release %s has no checksums file, so the download cannot be verified\n", rel.Tag)
	} else {
		body, err := c.get(ctx, base+checksums, "", false)
		if err != nil {
			return err
		}
		data, err := readLimited(body, maxChecksums)
		body.Close()
		if err != nil {
			return fmt.Errorf("download %s: %w", checksums, err)
		}
		if want, err = findChecksum(data, archive); err != nil {
			return fmt.Errorf("%s: %w", checksums, err)
		}
	}

	// Verify the whole file before unpacking any of it.
	body, err := c.get(ctx, base+archive, "", false)
	if err != nil {
		return err
	}
	defer body.Close()
	file, err := os.CreateTemp(filepath.Dir(dir), ".tmp-download-*")
	if err != nil {
		return err
	}
	defer os.Remove(file.Name())
	defer file.Close()
	hash := sha256.New()
	n, err := io.Copy(io.MultiWriter(file, hash), io.LimitReader(body, maxDownload+1))
	if err != nil {
		return fmt.Errorf("download %s: %w", archive, err)
	}
	if n > maxDownload {
		return fmt.Errorf("%s is larger than the %d MiB allowed", archive, maxDownload>>20)
	}
	if got := hex.EncodeToString(hash.Sum(nil)); want != "" && got != want {
		return fmt.Errorf("checksum mismatch for %s: expected %s, got %s", archive, want, got)
	}
	if _, err := file.Seek(0, io.SeekStart); err != nil {
		return err
	}
	return extract(file, dir, false, testerLimits, out)
}

// findChecksum reads sha256sum output ("<hex>  <name>").
func findChecksum(data []byte, name string) (string, error) {
	sc := bufio.NewScanner(bytes.NewReader(data))
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) != 2 || strings.TrimPrefix(fields[1], "*") != name {
			continue
		}
		sum := strings.ToLower(fields[0])
		if raw, err := hex.DecodeString(sum); err != nil || len(raw) != sha256.Size {
			return "", fmt.Errorf("malformed checksum for %s", name)
		}
		return sum, nil
	}
	if err := sc.Err(); err != nil {
		return "", err
	}
	return "", fmt.Errorf("no checksum for %s", name)
}
