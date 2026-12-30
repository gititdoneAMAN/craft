package catalog

import (
	"context"
	"os"
	"strings"
	"testing"
)

// TestLiveAdd downloads from the real GitHub into CRAFT_LIVE_DIR, which must be
// outside this repository. CRAFT_LIVE_SLUGS is a comma-separated list.
func TestLiveAdd(t *testing.T) {
	dir := os.Getenv("CRAFT_LIVE_DIR")
	if dir == "" {
		t.Skip("CRAFT_LIVE_DIR is not set")
	}
	slugs := os.Getenv("CRAFT_LIVE_SLUGS")
	if slugs == "" {
		slugs = "redis,git"
	}
	c := New(dir)
	for slug := range strings.SplitSeq(slugs, ",") {
		pin, err := c.Add(context.Background(), slug, t.Output())
		if err != nil {
			t.Error(err)
			continue
		}
		if _, err := c.Open(pin); err != nil {
			t.Error(err)
		}
	}
}
