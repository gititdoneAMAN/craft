package app

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"time"

	"craft/internal/runner"
)

// Challenges lists every CodeCrafters challenge with public content and tests.
var Challenges = []string{"redis", "git", "shell", "grep", "sqlite", "http-server", "dns-server", "kafka",
	"bittorrent", "interpreter", "docker", "claude-code", "tokenizer", "firewall", "inference-engine", "mcp-server"}

const openRouterKey = "CODECRAFTERS_SECRET_OPENROUTER_API_KEY"

// GPT-2 weights for the last base stage of inference-engine. The tester would download them on
// every run and give up after 90 seconds, so craft keeps a copy. Values are from the tester.
var gpt2 = asset{
	url:    "https://storage.googleapis.com/codecrafters-gpt2-weights-production/model.safetensors",
	sha256: "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
	size:   548105171,
}

const gpt2Stage = "zr7"

// addNeeds gives a run what its challenge needs beyond a plain container without a network.
func (a *App) addNeeds(ctx context.Context, challenge string, s *runner.RunSpec, out io.Writer) error {
	switch challenge {
	case "git", "bittorrent": // clone from GitHub, talk to a tracker
		s.Network = "bridge"
	case "docker":
		// The learner's program creates namespaces and pulls an image.
		s.Network = "bridge"
		s.CapAdd = []string{"SYS_ADMIN"}
	case "claude-code":
		if os.Getenv(openRouterKey) == "" {
			return fmt.Errorf("this challenge talks to a real AI model through OpenRouter, which charges for use. Set %s to your OpenRouter API key and try again", openRouterKey)
		}
		s.Network = "bridge"
		s.PassEnv = []string{openRouterKey}
	case "inference-engine":
		for _, c := range s.Cases {
			if c.Slug != gpt2Stage {
				continue
			}
			dir := filepath.Join(a.Home, "assets", "gpt2")
			if err := gpt2.fetch(ctx, filepath.Join(dir, "model.safetensors"), out); err != nil {
				return fmt.Errorf("downloading the GPT-2 weights: %w", err)
			}
			s.DataDir = dir
			s.Env = []string{"CODECRAFTERS_GPT2_WEIGHTS_PATH=/craft/data/model.safetensors"}
		}
	}
	return nil
}

type asset struct {
	url, sha256 string
	size        int64
}

// fetch downloads the asset unless it is already there. An interrupted download resumes.
// The partial file lives outside path's folder, because that folder is copied into Docker.
func (as asset) fetch(ctx context.Context, path string, out io.Writer) error {
	if info, err := os.Stat(path); err == nil && info.Size() == as.size {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	partial := filepath.Dir(path) + ".partial"
	f, err := os.OpenFile(partial, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	have, err := f.Seek(0, io.SeekEnd)
	if err != nil {
		return err
	}
	if have < as.size {
		fmt.Fprintf(out, "Downloading a %d MB file this challenge needs. This happens once.\n", as.size>>20)
		ctx, cancel := context.WithTimeout(ctx, time.Hour)
		defer cancel()
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, as.url, nil)
		if err != nil {
			return err
		}
		req.Header.Set("User-Agent", "craft")
		if have > 0 {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-", have))
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			return err
		}
		defer resp.Body.Close()
		switch resp.StatusCode {
		case http.StatusPartialContent:
		case http.StatusOK: // the server ignored the range, so start again
			if err := f.Truncate(0); err != nil {
				return err
			}
			if _, err := f.Seek(0, io.SeekStart); err != nil {
				return err
			}
		default:
			return errors.New(resp.Status)
		}
		if _, err := io.Copy(f, io.LimitReader(resp.Body, as.size+1)); err != nil {
			return fmt.Errorf("%w (run again to continue where it stopped)", err)
		}
	}
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return err
	}
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	if hex.EncodeToString(h.Sum(nil)) != as.sha256 {
		os.Remove(partial)
		return errors.New("the file is damaged and was removed. Try again")
	}
	return os.Rename(partial, path)
}
