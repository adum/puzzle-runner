# Puzzle Runner

Iterative benchmark orchestrator for AI coding agents.

Backends: OpenAI Codex CLI, Claude Code, Google Antigravity CLI, Gemini CLI, OpenCode, and OpenRouter API.

Requires Python 3.10 or newer.

## Quick Start

```sh
cp config.example.toml runner.toml
PYTHONPATH=src python3 -m puzzle_runner --config runner.toml
```

On Windows, run this inside WSL.

The runner clones `https://github.com/adum/coilbench.git` into a new run workspace, runs `download_full_levels.sh` there, prompts Codex, runs `evaluate_full.py`, logs each round, and stops after the configured number of no-progress rounds. The benchmark's `evaluate_full.py` always evaluates `./run_solver`.

Fresh git workspaces are checked out with `core.autocrlf=false` and LF endings before downloads, builds, or guard baselines. This keeps agents from needing to touch protected evaluator scripts just to make shebangs runnable on WSL/macOS.

Fresh cloned runs generate an ephemeral password for `download_full_levels.sh` and `evaluate_full.py`. Set `COIL_FULL_PASSWORD` only when using an existing encrypted level archive.

The standard CoilBench installer reuses its downloaded level ZIP across runs. The default cache is `.puzzle-runs/level-cache/`, alongside the log directory. Each workspace still gets its own public levels and encrypted private archive. Delete the cache to force a fresh download.

Each evaluation uses a private temporary directory inside its round's log directory,
passed through `TMPDIR`, `TMP`, and `TEMP`. This prevents macOS's scheduled
temporary-file cleanup from deleting extracted levels with old archive timestamps.
The runner removes the directory after the evaluation exits, including on failure
or timeout. Keep `log_root` outside system temporary directories.

By default, later full evaluations start at `max(1, best_score - 20)`, using the
best score from earlier rounds of the same run. For example, after passing level
450, the next evaluation starts at 430. The first evaluation starts at 1, and
regressions do not move the starting point backward. Skipped levels are assumed
solved; changes that break those earlier levels will not be detected in this mode.
Scores remain absolute level numbers. A failure at the starting level credits
the skipped prefix (for example, 429 if level 430 fails); startup errors earn no
credit.

These optional top-level TOML settings control the behavior:

```toml
evaluation_resume_from_best = true
evaluation_backtrack_levels = 20
```

Set `evaluation_resume_from_best = false` to start every evaluation at level 1.

The harness stops with `all_levels_solved` as soon as a successful evaluation
passes the final benchmark level with no failing level or reported error.
`evaluation_final_level` defaults to `1208`, the last Mortal Coil level. Override
it for another level set, or set it to `0` to disable this stop condition.
Resumed evaluations retain the usual trusted-prefix semantics. Completion takes
precedence over stale-round and agent-failure stops, but never over evaluation
failures, process timeouts, or forbidden edits.
You can also override the config with `--no-evaluation-resume-from-best`,
`--evaluation-resume-from-best`, or `--evaluation-backtrack-levels 20`.
The backtrack must be non-negative; 0 starts at the best previously passed level.
The selected starting level is recorded in the run's status and evaluation events.

Optional install:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
puzzle-runner --config runner.toml
```

## Output

Default output goes under `.puzzle-runs/`.

Per-run logs include:

- prompts
- agent stdout/stderr
- evaluation stdout/stderr
- parsed scores
- git diffs
- final result

Top-level final summaries append to `final_results.md`.

Claude stream JSON runs show live assistant text, thinking, tool inputs, and tool
results in the terminal by default. Full JSON events remain in `agent.stdout.log`.
Set `echo_agent_progress = false` to silence this readable output, or
`echo_agent_output = true` to print the raw stream instead.

For stream JSON runs, `Agent Chars` counts assistant text content only, not the
raw JSON event envelope.

## Live Status

The runner updates these files throughout the run:

```text
.puzzle-runs/current/status.md
.puzzle-runs/current/status.json
```

Use them to track phase, round, best score, last score, stale count, remaining no-progress tries, and latest log paths.

```sh
watch -n 5 cat .puzzle-runs/current/status.md
```

For a terminal dashboard with colors:

```sh
PYTHONPATH=src python3 -m puzzle_runner watch
```

or after installing:

```sh
puzzle-runner watch
```

## Claude Code

Use the Claude config:

```sh
cp config.claude.example.toml runner.claude.toml
PYTHONPATH=src python3 -m puzzle_runner --config runner.claude.toml
```

Watch that run with:

```sh
PYTHONPATH=src python3 -m puzzle_runner watch --config runner.claude.toml
```

The Claude config pipes Puzzle Runner's prompt to:

```sh
claude --print --no-session-persistence --verbose --output-format stream-json --include-partial-messages --dangerously-skip-permissions --model claude-sonnet-4-6 --effort xhigh
```

The command goes through `scripts/claude-code`, which sources `nvm` first when available. This keeps unattended WSL runs from accidentally using an older system Node. Claude agent output is raw stream JSON in the logs; use the watcher for a readable live view. Edit the model value or `effort` in `[agent]` when desired.

## Gemini via Antigravity CLI

Use the Gemini config:

```sh
cp config.gemini.example.toml runner.gemini.toml
PYTHONPATH=src python3 -m puzzle_runner --config runner.gemini.toml
```

Watch that run with:

```sh
PYTHONPATH=src python3 -m puzzle_runner watch --config runner.gemini.toml
```

Install and authenticate Antigravity CLI before running, for example:

```sh
curl -fsSL https://antigravity.google/cli/install.sh | bash
agy
```

The Gemini config uses Antigravity's `agy` CLI with Gemini 3.5 Flash (High) as
the default model. Puzzle Runner's wrapper keeps model selection local to the
benchmark run by writing a temporary `settings.json` in an isolated `HOME`, so
it does not mutate your normal Antigravity session settings.

The command goes through `scripts/antigravity-cli`, which:

- passes stdin prompts into `agy --print`
- disables AGY's separate print-mode timeout (`0`), leaving the runner's configured wall-clock and idle limits in control
- applies the configured model by writing a temporary `settings.json`
- adds the benchmark workspace to `trustedWorkspaces`
- keeps auth in sync by copying the local Antigravity login state into that
  temporary runtime

Edit the model value in `[agent]` when desired. With AGY 1.4.4 or newer, optional
`effort` values are `low`, `medium`, `high`, `xhigh`, or `max`. Headless
`AGY_ERROR` diagnostics on stderr use the runner's shared authentication and
transient-error classification.

## Legacy Gemini CLI

If you still want the original Gemini CLI instead of Antigravity, use the
legacy config:

```sh
cp config.gemini-cli.example.toml runner.gemini-cli.toml
PYTHONPATH=src python3 -m puzzle_runner --config runner.gemini-cli.toml
```

That config pipes Puzzle Runner's prompt to:

```sh
gemini --model gemini-3.1-pro-preview --approval-mode yolo --skip-trust --output-format stream-json
```

The command goes through `scripts/gemini-cli`, which sources `nvm` first when
available and prefers a Node 20+ Gemini install. When Puzzle Runner pipes the
prompt on stdin, the wrapper passes it to Gemini as `--prompt` so Gemini runs
in headless mode instead of its interactive UI. Gemini agent output is raw
stream JSON in the logs; use the watcher for a readable live view.

## OpenCode

Use the OpenCode config:

```sh
cp config.opencode.example.toml runner.opencode.toml
export OPENROUTER_API_KEY=...
PYTHONPATH=src python3 -m puzzle_runner --config runner.opencode.toml
```

Watch that run with:

```sh
PYTHONPATH=src python3 -m puzzle_runner watch --config runner.opencode.toml
```

The OpenCode config pipes Puzzle Runner's prompt to:

```sh
opencode run --title <run-id> --format json --dangerously-skip-permissions --model openrouter/google/gemini-3-flash-preview --variant high
```

The command goes through `scripts/opencode`, which sources `nvm` first when available. The wrapper supports OpenCode v1 and v2; on v2 it translates the permission flag to `--auto` and the model/effort to `--model openrouter/google/gemini-3-flash-preview#high`. Model preflight uses `opencode models`, supported by both versions. OpenCode agent output is raw JSON events in the logs; use the watcher for a readable live view. Edit `model` and `effort` in `[agent]` when desired.

## Grok Build

Use the Grok Build config:

```sh
cp config.grok-build.example.toml runner.grok-build.toml
PYTHONPATH=src python3 -m puzzle_runner --config runner.grok-build.toml
```

Pass an effort value for a run with `--effort`; Puzzle Runner displays the
resolved value at startup and passes it to Grok Build as `--effort`:

```sh
PYTHONPATH=src python3 -m puzzle_runner --config runner.grok-build.toml --effort high
```

Watch that run with:

```sh
PYTHONPATH=src python3 -m puzzle_runner watch --config runner.grok-build.toml
```

The Grok Build config passes Puzzle Runner's prompt file to:

```sh
grok --prompt-file <round-dir>/prompt.md --output-format streaming-json --permission-mode bypassPermissions --always-approve --max-turns 512 --effort high --model composer-2.5-fast
```

Grok emits raw NDJSON session updates, including tool activity, so ongoing work
resets the runner’s output-idle timer even when there is no assistant text.

Puzzle Runner records this harness as `grokbuild` in `final_results.md`.

## OpenRouter

Use the OpenRouter config:

```sh
cp config.openrouter.example.toml runner.openrouter.toml
export OPENROUTER_API_KEY=...
PYTHONPATH=src python3 -m puzzle_runner --config runner.openrouter.toml
```

The OpenRouter backend calls the chat completions API directly and runs a small JSON-action loop around the model so it can read files, run shell commands, write files, and return control. Configure the model with `[agent].model`; the example starts with `poolside/laguna-xs.2:free`.

Each OpenRouter response is logged as `openrouter-response-*.json`. When the response has a generation id, Puzzle Runner also asks OpenRouter for `/generation` metadata and logs `openrouter-generation-*.json`. The watcher and final results use that metadata for API calls, token counts, cost, provider, latency, and metadata fetch failures.

## Benchmark Source

Default config clones the benchmark per run.

For local development, set:

```toml
benchmark_path = "../cb_base"
download_full_levels = false
```

When `benchmark_path` is set, the runner creates an isolated worktree or copy from that local checkout.

If `download_full_levels = false`, the runner cannot generate a useful password for an existing encrypted archive. Set `COIL_FULL_PASSWORD` in that case.

## Agent Feedback

The agent receives score-only full-evaluation feedback:

- last highest passed level
- whether that improved
- best score so far
- stale count

The agent does not receive private level contents, private checker traces, or private failure details.
