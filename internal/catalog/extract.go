package catalog

import (
	"archive/tar"
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"strings"
)

type limits struct {
	bytes   int64 // total extracted size, which also bounds the raw tar stream
	entries int
}

var (
	courseLimits = limits{bytes: 512 << 20, entries: 100_000}
	testerLimits = limits{bytes: 3 << 30, entries: 10_000} // sqlite's holds a 1 GB database
)

// safeName checks an archive member name and returns it cleaned. The rules are
// the same on every OS, so an archive is accepted everywhere or nowhere.
func safeName(name string) (string, error) {
	bad := func(why string) (string, error) {
		return "", fmt.Errorf("unsafe path %q in archive: %s", name, why)
	}
	if name == "" || strings.HasPrefix(name, "/") {
		return bad("absolute or empty path")
	}
	if strings.ContainsAny(name, "\\:\x00") {
		return bad(`contains a backslash, a colon or a NUL`)
	}
	for part := range strings.SplitSeq(name, "/") {
		if part == ".." {
			return bad(`contains ".."`)
		}
		// Windows drops trailing dots and spaces, so "x." would alias "x".
		if part != "." && strings.TrimRight(part, ". ") != part {
			return bad("a name ends in a dot or a space")
		}
	}
	clean := path.Clean(name)
	if !filepath.IsLocal(filepath.FromSlash(clean)) { // also rejects NUL, COM1, ... on Windows
		return bad("not a local path")
	}
	return clean, nil
}

// extract unpacks a .tar.gz into the existing directory dir. With strip set, the
// single top-level folder that GitHub adds is removed. Links are not created:
// each one is reported on out and skipped.
func extract(r io.Reader, dir string, strip bool, lim limits, out io.Writer) error {
	gz, err := gzip.NewReader(r)
	if err != nil {
		return fmt.Errorf("read archive: %w", err)
	}
	defer gz.Close()
	root, err := os.OpenRoot(dir)
	if err != nil {
		return err
	}
	defer root.Close()

	// Headers and padding need some room on top of the file contents.
	stream := &io.LimitedReader{R: gz, N: lim.bytes + int64(lim.entries)*2048}
	tooBig := func() error {
		return fmt.Errorf("archive is larger than the %d MiB / %d entries allowed", lim.bytes>>20, lim.entries)
	}
	tr := tar.NewReader(stream)
	remaining := lim.bytes
	for n := 0; ; n++ {
		h, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			if stream.N <= 0 {
				return tooBig()
			}
			return fmt.Errorf("read archive: %w", err)
		}
		if n >= lim.entries {
			return tooBig()
		}
		if h.Typeflag == tar.TypeXGlobalHeader {
			continue
		}
		name, err := safeName(h.Name)
		if err != nil {
			return err
		}
		if strip {
			_, rest, ok := strings.Cut(name, "/")
			if !ok {
				if h.Typeflag == tar.TypeDir {
					continue
				}
				return fmt.Errorf("unexpected top-level file %q in archive", h.Name)
			}
			name = rest
		}

		switch h.Typeflag {
		case tar.TypeDir:
			if err := root.MkdirAll(name, 0o755); err != nil {
				return err
			}
		case tar.TypeReg:
			if h.Size > remaining {
				return tooBig()
			}
			remaining -= h.Size
			if err := writeMember(root, name, h, tr); err != nil {
				return fmt.Errorf("extract %s: %w", name, err)
			}
		case tar.TypeSymlink, tar.TypeLink:
			fmt.Fprintf(out, "warning: skipped link %q -> %q in archive\n", name, h.Linkname)
		default:
			fmt.Fprintf(out, "warning: skipped special file %q in archive\n", name)
		}
	}
	// Read to the end so gzip verifies its checksum and truncation is noticed.
	if _, err := io.Copy(io.Discard, stream); err != nil {
		return fmt.Errorf("read archive: %w", err)
	}
	if stream.N <= 0 {
		return tooBig()
	}
	return nil
}

func writeMember(root *os.Root, name string, h *tar.Header, r io.Reader) error {
	if err := root.MkdirAll(path.Dir(name), 0o755); err != nil {
		return err
	}
	mode := os.FileMode(0o644)
	if h.Mode&0o111 != 0 {
		mode = 0o755
	}
	// O_EXCL: two members with one name (or names differing only in case on
	// Windows) are an error, not a silent overwrite.
	f, err := root.OpenFile(name, os.O_CREATE|os.O_EXCL|os.O_WRONLY, mode)
	if err != nil {
		return err
	}
	_, err = io.Copy(f, r)
	return errors.Join(err, f.Close())
}
