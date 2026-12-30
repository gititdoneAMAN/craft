package runner

import (
	"archive/tar"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"time"
)

// fillMu stops two runs in this process from filling the same volume. Between processes the
// caller's run lock does that.
var fillMu sync.Mutex

// ensureVolumes prepares a volume per container path and returns the mount flags.
func ensureVolumes(ctx context.Context, dirs map[string]string, image string, refill bool) ([]string, error) {
	dsts := make([]string, 0, len(dirs))
	for dst := range dirs {
		dsts = append(dsts, dst)
	}
	sort.Strings(dsts)
	var flags []string
	for _, dst := range dsts {
		volume, err := ensureVolume(ctx, dirs[dst], image, refill)
		if err != nil {
			return nil, err
		}
		flags = append(flags, "--mount", "type=volume,src="+volume+",dst="+dst+",readonly")
	}
	return flags, nil
}

// ensureVolume copies a directory into a Docker volume once and returns the volume's name.
// Testers can be large (SQLite's is about 1 GB), so copying one on every run is too slow.
func ensureVolume(ctx context.Context, dir, image string, refill bool) (string, error) {
	volume, err := volumeName(dir)
	if err != nil {
		return "", fmt.Errorf("reading test files: %w", err)
	}
	fillMu.Lock()
	defer fillMu.Unlock()
	if refill {
		if _, err := output(ctx, nil, "volume", "rm", "-f", volume); err != nil {
			return "", err
		}
	} else if _, err := output(ctx, nil, "volume", "inspect", volume); err == nil {
		return volume, nil
	}

	name, err := containerName()
	if err != nil {
		return "", err
	}
	defer remove(name)
	// This container is never started. It only gives `docker cp` a way into the volume.
	if _, err := output(ctx, nil, "create", "--name", name, "--label", Label+"=1", "--entrypoint", "/bin/sh",
		"--mount", "type=volume,src="+volume+",dst=/craft/volume", image); err != nil {
		return "", fmt.Errorf("creating a test volume: %w", err)
	}
	pr, pw := io.Pipe()
	go func() { pw.CloseWithError(tarDir(dir, pw)) }()
	_, err = output(ctx, pr, "cp", "-", name+":/craft/volume")
	pr.CloseWithError(errors.New("copy ended")) // unblocks the writer if docker stopped early
	if err != nil {
		return "", fmt.Errorf("copying test files into Docker: %w", err)
	}
	return volume, nil
}

// volumeName is derived from the file list, so changed content gets a new volume.
func volumeName(dir string) (string, error) {
	h := sha256.New()
	n := 0
	err := walkFiles(dir, func(rel, _ string, info fs.FileInfo) error {
		n++
		_, err := fmt.Fprintf(h, "%q %d %d\n", rel, info.Size(), info.ModTime().UnixNano())
		return err
	})
	if err == nil && n == 0 {
		err = fmt.Errorf("%s is empty", dir)
	}
	return "craft-tester-" + hex.EncodeToString(h.Sum(nil))[:16], err
}

// tarDir streams a directory, ending with the marker that proves the copy is complete.
func tarDir(dir string, w io.Writer) error {
	tw := tar.NewWriter(w)
	dirs := map[string]bool{}
	err := walkFiles(dir, func(rel, path string, info fs.FileInfo) error {
		if d := filepath.ToSlash(filepath.Dir(filepath.FromSlash(rel))); d != "." && !dirs[d] {
			dirs[d] = true
			if err := tw.WriteHeader(&tar.Header{Typeflag: tar.TypeDir, Name: d + "/", Mode: 0o755, ModTime: info.ModTime()}); err != nil {
				return err
			}
		}
		// Windows loses executable bits, and some testers ship helper programs.
		if err := tw.WriteHeader(&tar.Header{Typeflag: tar.TypeReg, Name: rel, Mode: 0o755, Size: info.Size(), ModTime: info.ModTime()}); err != nil {
			return err
		}
		f, err := os.Open(path)
		if err != nil {
			return err
		}
		defer f.Close()
		_, err = io.Copy(tw, f)
		return err
	})
	if err != nil {
		return err
	}
	if err := tw.WriteHeader(&tar.Header{Typeflag: tar.TypeReg, Name: testerMarker, Mode: 0o644, ModTime: time.Now()}); err != nil {
		return err
	}
	return tw.Close()
}

func walkFiles(dir string, f func(rel, path string, info fs.FileInfo) error) error {
	return filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil || !d.Type().IsRegular() {
			return err
		}
		info, err := d.Info()
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(dir, p)
		if err != nil {
			return err
		}
		return f(filepath.ToSlash(rel), p, info)
	})
}
