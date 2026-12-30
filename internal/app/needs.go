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
	"slices"
	"time"

	"craft/internal/exttest"
	"craft/internal/progress"
	"craft/internal/runner"
)

// Challenges lists every CodeCrafters challenge with public content and tests.
var Challenges = []string{"redis", "git", "shell", "grep", "sqlite", "http-server", "dns-server", "kafka",
	"bittorrent", "interpreter", "docker", "claude-code", "tokenizer", "firewall", "inference-engine", "mcp-server"}

const openRouterKey = "CODECRAFTERS_SECRET_OPENROUTER_API_KEY"

// GPT-2 weights for the "Run GPT-2" and end-to-end "Generate text with GPT-2" stages.
// The upstream tester would download them on every run and give up after 90 seconds, so craft keeps a copy.
var gpt2 = asset{
	url:    "https://storage.googleapis.com/codecrafters-gpt2-weights-production/model.safetensors",
	sha256: "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
	size:   548105171,
}

// GPT-2 vocabulary files used by craft's tokenizer and inference-engine extensions.
var gpt2Vocab = asset{
	url:    "https://huggingface.co/openai-community/gpt2/resolve/main/vocab.json",
	sha256: "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
	size:   1042301,
}

var gpt2Merges = asset{
	url:    "https://huggingface.co/openai-community/gpt2/resolve/main/merges.txt",
	sha256: "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
	size:   456318,
}

// OpenAI GPT-4 cl100k_base ranks file used by craft's gpt4-tokenizer extension.
var cl100k = asset{
	url:    "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
	sha256: "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
	size:   1681126,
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
		assets := exttest.Assets{}
		if hasAnyCase(s.Cases, gpt2Stage, "ut0") {
			dir := filepath.Join(a.Home, "assets", "gpt2")
			weightsPath := filepath.Join(dir, "model.safetensors")
			if err := gpt2.fetch(ctx, weightsPath, out); err != nil {
				return fmt.Errorf("downloading the GPT-2 weights: %w", err)
			}
			s.DataDir = dir
			s.Env = append(s.Env, "CODECRAFTERS_GPT2_WEIGHTS_PATH=/craft/data/model.safetensors")
			assets.GPT2WeightsHost = weightsPath
			assets.GPT2WeightsContainer = "/craft/data"
		}
		if hasAnyCase(s.Cases, "gn7", "rv6", "ut0") {
			vocabDir, err := a.ensureGPT2Vocab(ctx, out)
			if err != nil {
				return err
			}
			addMount(s, "/craft/assets/gpt2-vocab", vocabDir)
			assets.GPT2VocabHost = vocabDir
			assets.GPT2VocabContainer = "/craft/assets/gpt2-vocab"
		}
		s.LocalTester = exttest.ForChallenge(challenge, assets)
	case "tokenizer":
		assets := exttest.Assets{}
		if hasAnyCase(s.Cases, "js8", "aj3", "pq3", "uu0", "so2", "pw5") {
			vocabDir, err := a.ensureGPT2Vocab(ctx, out)
			if err != nil {
				return err
			}
			addMount(s, "/craft/assets/gpt2-vocab", vocabDir)
			assets.GPT2VocabHost = vocabDir
			assets.GPT2VocabContainer = "/craft/assets/gpt2-vocab"
		}
		if hasAnyCase(s.Cases, "dg4") {
			dir := filepath.Join(a.Home, "assets", "cl100k")
			ranksPath := filepath.Join(dir, "cl100k_base.tiktoken")
			if err := cl100k.fetch(ctx, ranksPath, out); err != nil {
				return fmt.Errorf("downloading cl100k_base.tiktoken: %w", err)
			}
			addMount(s, "/craft/assets/cl100k", dir)
			assets.CL100KHost = ranksPath
			assets.CL100KContainer = "/craft/assets/cl100k"
		}
		s.LocalTester = exttest.ForChallenge(challenge, assets)
	}
	return nil
}

func (a *App) ensureGPT2Vocab(ctx context.Context, out io.Writer) (string, error) {
	dir := filepath.Join(a.Home, "assets", "gpt2-vocab")
	if err := gpt2Vocab.fetch(ctx, filepath.Join(dir, "vocab.json"), out); err != nil {
		return "", fmt.Errorf("downloading GPT-2 vocab.json: %w", err)
	}
	if err := gpt2Merges.fetch(ctx, filepath.Join(dir, "merges.txt"), out); err != nil {
		return "", fmt.Errorf("downloading GPT-2 merges.txt: %w", err)
	}
	return dir, nil
}

func hasAnyCase(cases []progress.TestCase, slugs ...string) bool {
	for _, c := range cases {
		if slices.Contains(slugs, c.Slug) {
			return true
		}
	}
	return false
}

func addMount(s *runner.RunSpec, dst, hostDir string) {
	if s.ExtraMounts == nil {
		s.ExtraMounts = make(map[string]string)
	}
	s.ExtraMounts[dst] = hostDir
}

type asset struct {
	url, sha256 string
	size        int64
}

// partialPath places the in-progress download outside path's folder so partial
// files are never copied into a Docker volume, while staying unique per file.
func partialPath(path string) string {
	dir := filepath.Dir(path)
	return filepath.Join(filepath.Dir(dir), "."+filepath.Base(dir)+"-"+filepath.Base(path)+".partial")
}

func formatAssetSize(n int64) string {
	if n >= 1<<20 {
		return fmt.Sprintf("%.1f MB", float64(n)/(1<<20))
	}
	return fmt.Sprintf("%d KB", max(1, n>>10))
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
	partial := partialPath(path)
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
		fmt.Fprintf(out, "Downloading %s (%s) for this challenge. This happens once.\n", filepath.Base(path), formatAssetSize(as.size))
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
