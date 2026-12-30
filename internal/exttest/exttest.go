// Package exttest registers craft's built-in extension testers.
package exttest

import (
	"craft/internal/exttest/common"
	"craft/internal/exttest/inference"
	"craft/internal/exttest/tokenizer"
	"craft/internal/runner"
)

// Assets re-exports common.Assets so callers only import exttest.
type Assets = common.Assets

// ForChallenge returns the LocalTester for challenge slug, or nil if craft has
// no local extension stages for it.
func ForChallenge(slug string, assets Assets) runner.LocalTester {
	switch slug {
	case "tokenizer":
		return tokenizer.NewTester(assets)
	case "inference-engine":
		return inference.NewTester(assets)
	default:
		return nil
	}
}
