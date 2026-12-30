# craft

Build your own Redis, Git, shell and more, one tested stage at a time, entirely on your own machine.

`craft` runs the public [CodeCrafters](https://codecrafters.io) challenges locally. It downloads the
course content and the real test programs, runs your code against them in Docker, and tracks your progress.

## Requirements

- Git
- Docker Desktop, running
- Go, to build `craft`

## Install

```
go install ./cmd/craft
```

This puts `craft` in Go's `bin` folder (`go env GOPATH`), which must be on your `PATH`.
Then run `craft doctor` to check your setup.

## Use

```
craft start redis --lang go     create a project in ~/craft/redis-go
cd ~/craft/redis-go
craft stage                     read the current stage
craft test                      test your code; progress does not change
git commit -am "..."
git push                        test, and move on if everything passes
```

`craft submit` commits everything and pushes in one step.

| Command | What it does |
|---|---|
| `craft status` | Progress and recent runs |
| `craft stage <slug>` | Read any stage |
| `craft extension list`, `add`, `remove` | Choose what follows the base stages |
| `craft catalog list` | List all challenges |
| `craft catalog add <challenge>` | Download or update a challenge |
| `craft doctor` | Check the setup and repair git hooks |

## Challenges

`craft catalog list` shows all 16, and `craft catalog add --all` downloads them. `craft start`
also downloads a challenge if you do not have it.

- **Live:** `redis`, `git`, `shell`, `grep`, `sqlite`, `http-server`, `dns-server`, `kafka`, `bittorrent`, `interpreter`
- **Beta, early access or alpha:** `claude-code`, `tokenizer`, `firewall`, `inference-engine`, `mcp-server`
- **Retired by CodeCrafters, still works:** `docker`

`craft` also includes built-in extensions and test harnesses for two early-access challenges:

- **`tokenizer`** (8 base + 11 extension stages): *GPT-2 Decode & Special Tokens*, *GPT-4's Tokenizer (`cl100k_base`)*, and *Pre-tokenized Training & Fast BPE*
- **`inference-engine`** (11 base + 9 extension stages): *Streaming & Stop Tokens*, *Text-to-Text Generation*, *Batched Inference*, and *8-bit Quantized Weights*

Enable any of them inside your project with `craft extension list` and `craft extension add <slug>`.

Some need more than the usual container without a network:

| Challenge | Needs |
|---|---|
| `git`, `bittorrent` | Internet access |
| `docker` | Internet access and the `SYS_ADMIN` capability inside its container |
| `claude-code` | An OpenRouter API key in `CODECRAFTERS_SECRET_OPENROUTER_API_KEY`. OpenRouter charges for use |
| `inference-engine` | A one-time 548 MB download for the "Run GPT-2" / "Generate text with GPT-2" stages, and ~1.5 MB of GPT-2 vocabulary files for text-generation extensions |
| `tokenizer` | One-time downloads of GPT-2 vocabulary files (~1.5 MB) and GPT-4 `cl100k_base.tiktoken` (~1.6 MB) when running those extensions |
| `sqlite` | About 1 GB of disk space, and the same again in Docker |

## Good to know

Only pushes to `master` run the tests. A push is accepted even if the tests fail.

## Where things are kept

Data is in `%LOCALAPPDATA%\craft` (or `~/.local/share/craft`). Set `CRAFT_HOME` to change it.
Keep it out of folders synced by tools such as OneDrive.

Each project stays on the course and tester version it started with, even after `craft catalog add`.

Course content is MIT licensed. Most of the test programs have no licence, so use them privately
and do not commit or share them.

## Develop

```
go test ./...
```

Docker tests need downloaded content and are skipped without it:

- `CRAFT_REDIS_COURSE`, `CRAFT_REDIS_TESTER`: folders with the Redis course and tester
- `CRAFT_COURSES`: a folder laid out as `<challenge>/{course,tester}`
- `CRAFT_REDIS_SLUGS`: stages to check against a genuine Redis server

Run them with `-parallel 3`; each container may use 2 GB of memory.
