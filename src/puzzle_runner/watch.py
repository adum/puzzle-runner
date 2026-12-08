from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .config import ConfigError, load_config
from .openrouter_usage import (
    OpenRouterUsageSummary,
    load_openrouter_usage_summary,
    openrouter_usage_from_dict,
    summarize_openrouter_usage,
)


RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
MAGENTA = "\033[35m"
CYAN = "\033[36m"
WHITE = "\033[37m"
CLEAR_SCREEN = "\033[2J\033[H"
CLEAR_LINE = "\033[2K"
HIDE_CURSOR = "\033[?25l"
SHOW_CURSOR = "\033[?25h"
EVALUATION_LEVEL_RE = re.compile(
    r"^Level\s+(\d+)\s+\(([^)]*)\):[ \t]*(PASS|FAIL|TIMEOUT|ERROR)?",
    re.MULTILINE,
)
EVALUATION_RESULT_LINE_RE = re.compile(
    r"^Level\s+(?P<level>\d+)\s+\((?P<dimensions>[^)]*)\):\s+"
    r"(?P<status>PASS|FAIL|TIMEOUT|ERROR)\b(?P<rest>.*)$",
    re.MULTILINE,
)
TESTED_LEVEL_LINE_RE = re.compile(
    r"^Level\s+\d+\s+\([^)]*\):\s+(?:PASS|FAIL|TIMEOUT|ERROR)\b.*$",
    re.MULTILINE,
)
GROK_LOOP_STARTED_RE = re.compile(r'"type"\s*:\s*"loop_started"')
NOISY_WORKSPACE_EXACT_PATHS = {
    "coil_check/check",
    "levels_secret_even.tar.enc",
}
NOISY_WORKSPACE_PREFIXES = (
    ".git/",
    "__pycache__/",
    "levels_public/",
    "levels_secret_even/",
)
NOISY_WORKSPACE_SUFFIXES = (
    ".pyc",
    ".pyo",
)
MAX_UNTRACKED_LINE_COUNT_BYTES = 2_000_000
AGENT_TESTED_LINE_TAIL_BYTES = 256_000
CLAUDE_STREAM_TAIL_BYTES = 2_000_000
CLAUDE_TEXT_PREVIEW_CHARS = 120


@dataclasses.dataclass(frozen=True)
class AgentOutputStats:
    chars: int
    last_output_at: datetime | None
    chars_per_minute: float | None


@dataclasses.dataclass
class FileTypeChange:
    files: int = 0
    additions: int = 0
    deletions: int = 0


@dataclasses.dataclass(frozen=True)
class EvaluationResultLine:
    level: int
    status: str
    time_text: str | None
    reason: str | None


@dataclasses.dataclass(frozen=True)
class ClaudeStreamSummary:
    events: int
    text_chars: int
    text_preview: str | None
    latest_event: str | None
    usage: dict[str, Any] | None
    cost_usd: float | None
    result: str | None
    is_error: bool | None


class WorkspaceChangeCache:
    def __init__(self, refresh_interval: float) -> None:
        self.refresh_interval = refresh_interval
        self._workspace: Path | None = None
        self._summary: str | None = None
        self._refreshed_at = 0.0

    def get(self, status: dict[str, Any]) -> str | None:
        if self.refresh_interval <= 0:
            return None

        workspace_value = status.get("workspace")
        if not workspace_value:
            return None

        workspace = Path(str(workspace_value))
        now = time.monotonic()
        if (
            self._workspace == workspace
            and self._summary is not None
            and now - self._refreshed_at < self.refresh_interval
        ):
            return self._summary

        self._workspace = workspace
        self._summary = _workspace_change_summary(workspace)
        self._refreshed_at = now
        return self._summary


def add_watch_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        default="runner.toml",
        help="Config path used to locate status_dir. Defaults to runner.toml.",
    )
    parser.add_argument(
        "--status",
        default=None,
        help="Explicit status.json path. Overrides --config.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Refresh interval in seconds. Defaults to 1.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Render once and exit.",
    )
    parser.add_argument(
        "--changes-interval",
        type=float,
        default=15.0,
        help="Seconds between workspace change summary refreshes. Use 0 to disable. Defaults to 15.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI colors.",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Watch Puzzle Runner live status.")
    add_watch_arguments(parser)
    return run_watch(parser.parse_args(argv))


def run_watch(args: argparse.Namespace) -> int:
    status_path = resolve_status_path(args.status, args.config)
    use_ansi = sys.stdout.isatty()
    color = (not args.no_color) and use_ansi and os.environ.get("NO_COLOR") is None
    change_cache = WorkspaceChangeCache(args.changes_interval)

    try:
        if args.once:
            status = load_status(status_path)
            print(
                render_status(
                    status,
                    status_path=status_path,
                    color=color,
                    workspace_changes=change_cache.get(status),
                )
            )
            return 0

        previous_lines: list[str] = []
        first_frame = True
        sys.stdout.write(HIDE_CURSOR if use_ansi else "")
        sys.stdout.flush()
        while True:
            status = load_status(status_path)
            rendered = render_status(
                status,
                status_path=status_path,
                color=color,
                workspace_changes=change_cache.get(status),
            )
            if use_ansi:
                previous_lines = _draw_frame(rendered, previous_lines, first_frame=first_frame)
                first_frame = False
            else:
                sys.stdout.write(rendered + "\n")
            sys.stdout.flush()
            time.sleep(max(args.interval, 0.1))
    except KeyboardInterrupt:
        return 130
    finally:
        if use_ansi:
            sys.stdout.write(SHOW_CURSOR + RESET + "\n")
            sys.stdout.flush()


def resolve_status_path(status_arg: str | None, config_arg: str) -> Path:
    if status_arg:
        return Path(status_arg).expanduser().resolve()

    config_path = Path(config_arg).expanduser()
    if config_path.exists():
        try:
            config = load_config(str(config_path), run_id="watch")
            return (config.status_dir / "status.json").resolve()
        except ConfigError:
            pass

    return Path(".puzzle-runs/current/status.json").resolve()


def load_status(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {
            "active": False,
            "phase": "waiting_for_status",
            "status_json": path,
            "message": f"Waiting for {path}",
        }
    except json.JSONDecodeError as exc:
        return {
            "active": False,
            "phase": "status_read_error",
            "status_json": path,
            "message": f"Could not parse {path}: {exc}",
        }


def render_status(
    status: dict[str, Any],
    *,
    status_path: Path,
    color: bool = True,
    workspace_changes: str | None = None,
) -> str:
    width = shutil.get_terminal_size((100, 30)).columns
    latest = status.get("latest") or {}
    phase = str(status.get("phase") or "unknown")
    active = bool(status.get("active"))
    stop_reason = status.get("stop_reason")
    current_round = status.get("current_round")
    max_rounds = status.get("max_rounds")
    stale_count = _int(status.get("stale_count"))
    stale_limit = _int(status.get("stale_limit"))
    remaining = status.get("remaining_no_progress_tries")
    phase_elapsed = _duration_since(status.get("phase_started_at"))
    agent_elapsed = _agent_elapsed(status, phase)

    title = _c("Puzzle Runner", BOLD + CYAN, color)
    state = _state_label(active, phase, stop_reason, color)
    lines = [
        f"{title}  {state}",
        _rule(width, color),
        _kv("Run", status.get("run_id"), color, width),
        _kv("Agent", status.get("agent"), color, width),
        _kv("Phase", phase, color, width),
        _kv("Round", f"{current_round}/{max_rounds}", color, width),
        _kv("Updated", status.get("updated_at"), color, width),
        _kv("Elapsed", _elapsed(status), color, width),
        _kv("Phase time", phase_elapsed, color, width),
    ]
    if status.get("agent_effort") is not None:
        lines.append(_kv("Effort", status.get("agent_effort"), color, width))
    if phase == "agent_running":
        lines.append(_kv("Agent running", agent_elapsed, color, width))
    elif status.get("last_agent_elapsed_seconds") is not None:
        lines.append(_kv("Last agent run", _duration(status.get("last_agent_elapsed_seconds")), color, width))
    if phase in {"agent_running", "agent_retry_wait"} and status.get("agent_attempt") is not None:
        lines.append(_kv("Agent attempt", status.get("agent_attempt"), color, width))
    agent_turns = _agent_turn_summary(status)
    if agent_turns is not None:
        lines.append(_kv("Agent turns", agent_turns, color, width))
    if status.get("agent_error_count") is not None or status.get("last_agent_returned_error") is not None:
        lines.append(_kv("Agent errors", _agent_error_summary(status), color, width))
    if _uses_openrouter(status):
        lines.append(_kv("OR max tokens", _openrouter_max_tokens_summary(status), color, width))
    if phase == "agent_retry_wait":
        lines.append(_kv("Retrying in", _retry_countdown(status), color, width))
    if phase == "evaluation_running":
        evaluation_progress = _evaluation_progress(latest)
        if evaluation_progress is not None:
            lines.append(_kv("Evaluating", evaluation_progress, color, width))
    if status.get("default_solver_evaluation_shortcut") is True:
        lines.append(_kv("Eval shortcut", "default solver baseline => 47", color, width))
    agent_output = _agent_output_stats(latest, status, phase)
    if agent_output is not None:
        lines.append(_kv("Agent output", _agent_output_summary(agent_output), color, width))
        lines.append(_kv("Last output", _last_output_age(agent_output), color, width))
    agent_stream_format = _agent_stream_format(status)
    if agent_stream_format is not None:
        stream_summary = _agent_stream_summary(latest, status, agent_stream_format)
        if stream_summary is not None:
            stream_label = _agent_stream_label(agent_stream_format)
            lines.append(_kv(f"{stream_label} stream", _claude_stream_overview(stream_summary), color, width))
            if stream_summary.text_chars or stream_summary.text_preview:
                lines.append(_kv(f"{stream_label} text", _claude_text_summary(stream_summary), color, width))
            usage = _agent_usage_summary(stream_summary, agent_stream_format)
            if usage is not None:
                lines.append(_kv(f"{stream_label} usage", usage, color, width))
    openrouter_usage = _openrouter_usage_summary(status, latest)
    if openrouter_usage is not None:
        lines.append(_kv("OpenRouter usage", _openrouter_usage_text(openrouter_usage), color, width))
    last_tested = _last_tested_puzzle(latest)
    if last_tested is not None:
        lines.append(_kv("Last tested", last_tested, color, width))

    lines.extend(
        [
            "",
            _section("Score", color),
            _kv("Best", status.get("best_score"), color, width),
            _kv("Best round", status.get("best_round"), color, width),
            _kv("Scores", _score_history(status), color, width),
            _kv("Last eval", _last_eval_summary(status, latest), color, width),
            _kv("Improved", _yes_no(status.get("last_improved")), color, width),
            _kv("No-progress", f"{stale_count}/{stale_limit} {_bar(stale_count, stale_limit, color)}", color, width),
            _kv("Remaining tries", remaining, color, width),
            _kv("Stop reason", stop_reason, color, width),
        ]
    )
    if status.get("stop_detail"):
        lines.append(_kv("Stop detail", status.get("stop_detail"), color, width))

    if workspace_changes is not None:
        lines.extend(["", _section("Workspace", color), _kv("Changes", workspace_changes, color, width)])

    command = status.get("current_command")
    if command:
        lines.extend(["", _section("Current Command", color), _wrap_command(command, width)])

    message = status.get("message")
    if message:
        lines.extend(["", _c(str(message), YELLOW, color)])

    lines.append("")
    lines.append(_c("Ctrl-C to exit watcher. The run keeps going.", DIM, color))
    return "\n".join(_trim(line, width) for line in lines) + "\n"


def _draw_frame(rendered: str, previous_lines: list[str], *, first_frame: bool) -> list[str]:
    lines = rendered.rstrip("\n").split("\n")
    if first_frame:
        sys.stdout.write(CLEAR_SCREEN + rendered)
        return lines

    max_lines = max(len(lines), len(previous_lines))
    for index in range(max_lines):
        old = previous_lines[index] if index < len(previous_lines) else None
        new = lines[index] if index < len(lines) else ""
        if new == old:
            continue
        sys.stdout.write(f"\033[{index + 1};1H{CLEAR_LINE}{new}")

    sys.stdout.write(f"\033[{len(lines) + 1};1H{CLEAR_LINE}")
    return lines


def _state_label(active: bool, phase: str, stop_reason, color: bool) -> str:
    if active:
        return _c("[ACTIVE]", GREEN + BOLD, color)
    if phase in {"waiting_for_status", "status_read_error"}:
        return _c("[WAITING]", YELLOW + BOLD, color)
    if stop_reason in {None, "max_rounds", "stale_limit"}:
        return _c("[FINISHED]", BLUE + BOLD, color)
    return _c("[STOPPED]", RED + BOLD, color)


def _section(label: str, color: bool) -> str:
    return _c(label, MAGENTA + BOLD, color)


def _kv(label: str, value, color: bool, width: int) -> str:
    value_text = "-" if value is None else str(value)
    label_text = (label + ":").ljust(18)
    plain_prefix_len = len(label_text) + 1
    value_text = _shorten_middle(value_text, max(width - plain_prefix_len, 16))
    return f"{_c(label_text, WHITE + BOLD, color)} {value_text}"


def _rule(width: int, color: bool) -> str:
    return _c("-" * min(max(width, 20), 120), DIM, color)


def _bar(value: int, total: int, color: bool) -> str:
    if total <= 0:
        return ""
    size = 12
    filled = max(0, min(size, round(size * value / total)))
    bar = "#" * filled + "-" * (size - filled)
    style = GREEN if value == 0 else YELLOW if value < total else RED
    return _c(f"[{bar}]", style, color)


def _duration(value) -> str:
    seconds = _float(value)
    if seconds is None:
        return "-"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m {sec}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m"


def _elapsed(status: dict[str, Any]) -> str:
    if status.get("active") is True:
        started = _parse_timestamp(status.get("started_at"))
        if started is not None:
            elapsed = max((datetime.now(timezone.utc) - started).total_seconds(), 0)
            return _duration(elapsed)
    return _duration(status.get("elapsed_seconds"))


def _duration_since(value) -> str:
    instant = _parse_timestamp(value)
    if instant is None:
        return "-"
    elapsed = max((datetime.now(timezone.utc) - instant).total_seconds(), 0)
    return _duration(elapsed)


def _agent_elapsed(status: dict[str, Any], phase: str) -> str:
    timestamp = status.get("agent_started_at")
    if timestamp is None and phase == "agent_running":
        timestamp = status.get("phase_started_at") or status.get("updated_at")
    return _duration_since(timestamp)


def _agent_output_stats(
    latest: dict[str, Any],
    status: dict[str, Any],
    phase: str,
) -> AgentOutputStats | None:
    paths = [latest.get("agent_stdout"), latest.get("agent_stderr")]
    if not any(paths):
        return _live_agent_output_stats(status, phase)

    total = 0
    last_output_at: datetime | None = None
    saw_file = False
    for path_value in paths:
        if not path_value:
            continue
        try:
            stat_result = Path(str(path_value)).stat()
            total += stat_result.st_size
            saw_file = True
            if stat_result.st_size > 0:
                modified_at = datetime.fromtimestamp(stat_result.st_mtime, timezone.utc)
                if last_output_at is None or modified_at > last_output_at:
                    last_output_at = modified_at
        except OSError:
            continue
    if not saw_file:
        return _live_agent_output_stats(status, phase)

    live_chars = _int(status.get("agent_output_chars_live"))
    if live_chars > total:
        total = live_chars
    live_output_at = _parse_timestamp(status.get("agent_last_output_at"))
    if live_output_at is not None and (
        last_output_at is None or live_output_at > last_output_at
    ):
        last_output_at = live_output_at

    elapsed = _agent_output_elapsed_seconds(status, phase)
    chars_per_minute = None
    if elapsed is not None and elapsed > 0:
        chars_per_minute = total / elapsed * 60
    return AgentOutputStats(total, last_output_at, chars_per_minute)


def _live_agent_output_stats(
    status: dict[str, Any],
    phase: str,
) -> AgentOutputStats | None:
    live_chars = _int(status.get("agent_output_chars_live"))
    live_output_at = _parse_timestamp(status.get("agent_last_output_at"))
    if live_chars <= 0 and live_output_at is None:
        return None
    elapsed = _agent_output_elapsed_seconds(status, phase)
    chars_per_minute = None
    if elapsed is not None and elapsed > 0:
        chars_per_minute = live_chars / elapsed * 60
    return AgentOutputStats(live_chars, live_output_at, chars_per_minute)


def _agent_output_elapsed_seconds(status: dict[str, Any], phase: str) -> float | None:
    if phase in {"agent_running", "agent_retry_wait"}:
        started = _parse_timestamp(status.get("agent_started_at"))
        if started is None:
            return None
        return max((datetime.now(timezone.utc) - started).total_seconds(), 0)
    return _float(status.get("last_agent_elapsed_seconds"))


def _agent_output_summary(stats: AgentOutputStats) -> str:
    rate = _format_rate(stats.chars_per_minute)
    if rate is None:
        return f"{stats.chars:,} chars"
    return f"{stats.chars:,} chars ({rate})"


def _agent_error_summary(status: dict[str, Any]) -> str:
    count = _int(status.get("agent_error_count"))
    if status.get("last_agent_returned_error") is True:
        return f"{count} (last turn error)"
    return str(count)


def _agent_turn_summary(status: dict[str, Any]) -> str | None:
    current = _agent_turn_count(status)
    limit = _agent_turn_limit(status)
    if current is not None and limit is not None:
        return f"{current}/{limit}"
    if current is not None:
        return str(current)
    if limit is not None:
        return f"max {limit}"
    return None


def _agent_turn_count(status: dict[str, Any]) -> int | None:
    for key in ("agent_turn_count", "agent_current_turn", "agent_turn"):
        value = _optional_int(status.get(key))
        if value is not None:
            return value
    return _grok_session_turn_count(status)


def _grok_session_turn_count(status: dict[str, Any]) -> int | None:
    backend = status.get("backend")
    if not isinstance(backend, str) or not (backend == "grok-build" or backend.startswith("grok-")):
        return None

    workspace = status.get("workspace")
    if not isinstance(workspace, str) or not workspace:
        return None

    session_root = Path.home() / ".grok" / "sessions" / quote(workspace, safe="")
    if not session_root.is_dir():
        return None

    session_dirs = [path for path in session_root.iterdir() if path.is_dir()]
    primary_dirs = [path for path in session_dirs if not _grok_session_is_subagent(path)]
    candidates = primary_dirs or session_dirs
    event_paths = [path / "events.jsonl" for path in candidates if (path / "events.jsonl").exists()]
    if not event_paths:
        return None

    newest_events = max(event_paths, key=lambda path: path.stat().st_mtime)
    return _count_grok_loop_started(newest_events)


def _grok_session_is_subagent(session_dir: Path) -> bool:
    try:
        payload = json.loads((session_dir / "summary.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return payload.get("session_kind") == "subagent"


def _count_grok_loop_started(events_path: Path) -> int | None:
    try:
        text = events_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return len(GROK_LOOP_STARTED_RE.findall(text))


def _agent_turn_limit(status: dict[str, Any]) -> int | None:
    for key in ("agent_max_turns", "agent_turn_limit"):
        value = _optional_int(status.get(key))
        if value is not None:
            return value

    command = status.get("current_command")
    if not isinstance(command, list):
        return None
    return _command_option_int([str(part) for part in command], "--max-turns")


def _command_option_int(command: list[str], option: str) -> int | None:
    prefix = f"{option}="
    for index, part in enumerate(command):
        if part == option and index + 1 < len(command):
            return _optional_int(command[index + 1])
        if part.startswith(prefix):
            return _optional_int(part[len(prefix) :])
    return None


def _uses_openrouter(status: dict[str, Any]) -> bool:
    return status.get("backend") == "openrouter"


def _openrouter_max_tokens_summary(status: dict[str, Any]) -> str:
    count = _int(status.get("openrouter_max_tokens_count"))
    if count <= 0:
        return "0"

    details: list[str] = []
    step = _int(status.get("last_openrouter_max_tokens_step"))
    max_tokens = _int(status.get("last_openrouter_max_tokens_max_tokens"))
    completion_tokens = _int(status.get("last_openrouter_max_tokens_completion_tokens"))
    reasoning_tokens = _int(status.get("last_openrouter_max_tokens_reasoning_tokens"))
    if step > 0:
        details.append(f"last step {step}")
    if max_tokens > 0:
        details.append(f"limit {max_tokens:,}")
    if completion_tokens > 0:
        details.append(f"out {completion_tokens:,}")
    if reasoning_tokens > 0:
        details.append(f"reason {reasoning_tokens:,}")
    if details:
        return f"{count} ({', '.join(details)})"
    return str(count)


def _format_rate(chars_per_minute: float | None) -> str | None:
    if chars_per_minute is None:
        return None
    if chars_per_minute < 10:
        return f"{chars_per_minute:.1f}/min"
    return f"{chars_per_minute:,.0f}/min"


def _last_output_age(stats: AgentOutputStats) -> str:
    if stats.last_output_at is None:
        return "none yet"
    elapsed = max((datetime.now(timezone.utc) - stats.last_output_at).total_seconds(), 0)
    return f"{_duration(elapsed)} ago"


def _last_tested_puzzle(latest: dict[str, Any]) -> str | None:
    candidates: list[tuple[float, str]] = []
    for key in ("agent_stdout", "agent_stderr"):
        path_value = latest.get(key)
        if not path_value:
            continue
        path = Path(str(path_value))
        try:
            modified = path.stat().st_mtime
        except OSError:
            continue

        line = _last_tested_line_in_file(path)
        if line is not None:
            candidates.append((modified, line))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _last_tested_line_in_file(path: Path) -> str | None:
    text = _tail_text(path, AGENT_TESTED_LINE_TAIL_BYTES)
    if text is None:
        return None

    matches = list(TESTED_LEVEL_LINE_RE.finditer(text))
    if not matches:
        stream_text = _agent_text_from_stream_json(text)
        matches = list(TESTED_LEVEL_LINE_RE.finditer(stream_text))
    if not matches:
        return None
    return matches[-1].group(0).strip()


def _tail_text(path: Path, max_bytes: int) -> str | None:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(size - max_bytes, 0), os.SEEK_SET)
            data = handle.read()
    except OSError:
        return None
    return data.decode("utf-8", errors="replace")


def _agent_stream_format(status: dict[str, Any]) -> str | None:
    configured = status.get("agent_stream_format")
    if configured in {"claude-stream-json", "gemini-stream-json", "opencode-json"}:
        return str(configured)

    backend = status.get("backend")
    command = status.get("current_command")
    if not isinstance(command, list):
        return None
    command_text = [str(part) for part in command]
    if backend == "claude-code" and _command_uses_stream_json(command_text):
        return "claude-stream-json"
    if (
        (backend == "gemini-cli" or (isinstance(backend, str) and backend.startswith("gemini-")))
        and _command_uses_stream_json(command_text)
    ):
        return "gemini-stream-json"
    if (
        (backend == "opencode" or (isinstance(backend, str) and backend.startswith("opencode-")))
        and _command_uses_opencode_json(command_text)
    ):
        return "opencode-json"
    return None


def _uses_claude_stream_json(status: dict[str, Any]) -> bool:
    return _agent_stream_format(status) == "claude-stream-json"


def _command_uses_stream_json(command: list[str]) -> bool:
    for index, part in enumerate(command):
        if part == "--output-format" and index + 1 < len(command) and command[index + 1] == "stream-json":
            return True
        if part == "--output-format=stream-json":
            return True
    return False


def _command_uses_opencode_json(command: list[str]) -> bool:
    for index, part in enumerate(command):
        if part == "--format" and index + 1 < len(command) and command[index + 1] == "json":
            return True
        if part == "--format=json":
            return True
    return False


def _agent_stream_summary(
    latest: dict[str, Any],
    status: dict[str, Any],
    agent_stream_format: str,
) -> ClaudeStreamSummary | None:
    if agent_stream_format == "claude-stream-json":
        return _claude_stream_summary(latest)
    if agent_stream_format == "gemini-stream-json":
        return _gemini_stream_summary(latest)
    if agent_stream_format == "opencode-json":
        return _opencode_stream_summary(latest, status)
    return None


def _agent_stream_label(agent_stream_format: str) -> str:
    if agent_stream_format == "opencode-json":
        return "OpenCode"
    if agent_stream_format == "gemini-stream-json":
        return "Gemini"
    if agent_stream_format == "claude-stream-json":
        return "Claude"
    return "Agent"


def _claude_stream_summary(latest: dict[str, Any]) -> ClaudeStreamSummary | None:
    path_value = latest.get("agent_stdout")
    if not path_value:
        return None
    text = _tail_text(Path(str(path_value)), CLAUDE_STREAM_TAIL_BYTES)
    if text is None:
        return None

    events = 0
    text_parts: list[str] = []
    assistant_fallback: str | None = None
    latest_event = None
    usage = None
    cost_usd = None
    result = None
    is_error = None

    for event in _claude_stream_events(text):
        events += 1
        latest_event = _claude_event_description(event) or latest_event
        event_type = event.get("type")

        if event_type == "stream_event":
            stream_event = event.get("event")
            if isinstance(stream_event, dict):
                if stream_event.get("type") == "content_block_delta":
                    delta = stream_event.get("delta")
                    if isinstance(delta, dict) and delta.get("type") == "text_delta":
                        text_delta = delta.get("text")
                        if isinstance(text_delta, str):
                            text_parts.append(text_delta)
                usage = _latest_usage(usage, stream_event.get("usage"))
                if stream_event.get("type") == "message_start":
                    message = stream_event.get("message")
                    if isinstance(message, dict):
                        usage = _latest_usage(usage, message.get("usage"))

        elif event_type == "assistant":
            message = event.get("message")
            if isinstance(message, dict):
                usage = _latest_usage(usage, message.get("usage"))
                assistant_fallback = _assistant_message_text(message) or assistant_fallback

        elif event_type == "result":
            usage = _latest_usage(usage, event.get("usage"))
            cost = event.get("total_cost_usd")
            if isinstance(cost, (int, float)):
                cost_usd = float(cost)
            result_text = event.get("result")
            if isinstance(result_text, str):
                result = result_text
            is_error_value = event.get("is_error")
            if isinstance(is_error_value, bool):
                is_error = is_error_value

    if events == 0:
        return None

    combined_text = "".join(text_parts) if text_parts else assistant_fallback or result or ""
    return ClaudeStreamSummary(
        events=events,
        text_chars=len(combined_text),
        text_preview=_text_preview(combined_text),
        latest_event=latest_event,
        usage=usage,
        cost_usd=cost_usd,
        result=result,
        is_error=is_error,
    )


def _gemini_stream_summary(latest: dict[str, Any]) -> ClaudeStreamSummary | None:
    path_value = latest.get("agent_stdout")
    if not path_value:
        return None
    text = _tail_text(Path(str(path_value)), CLAUDE_STREAM_TAIL_BYTES)
    if text is None:
        return None

    events = 0
    text_parts: list[str] = []
    assistant_fallback: str | None = None
    latest_event = None
    usage = None
    result = None
    is_error = None

    for event in _claude_stream_events(text):
        events += 1
        latest_event = _gemini_event_description(event) or latest_event
        event_type = event.get("type")

        if event_type == "message" and event.get("role") == "assistant":
            message_text = _gemini_message_text(event)
            if event.get("delta") is True:
                text_parts.append(message_text)
            elif message_text:
                assistant_fallback = message_text

        elif event_type == "result":
            usage = _latest_usage(usage, event.get("stats"))
            status = event.get("status")
            if isinstance(status, str):
                result = status
                is_error = status.lower() != "success"

        elif event_type == "error":
            result_text = event.get("message") or event.get("error")
            if isinstance(result_text, str):
                result = result_text
            is_error = True

    if events == 0:
        return None

    combined_text = "".join(text_parts) if text_parts else assistant_fallback or ""
    return ClaudeStreamSummary(
        events=events,
        text_chars=len(combined_text),
        text_preview=_text_preview(combined_text),
        latest_event=latest_event,
        usage=usage,
        cost_usd=None,
        result=result,
        is_error=is_error,
    )


def _opencode_stream_summary(
    latest: dict[str, Any],
    status: dict[str, Any],
) -> ClaudeStreamSummary | None:
    path_value = latest.get("agent_stdout")
    if not path_value:
        return None
    text = _tail_text(Path(str(path_value)), CLAUDE_STREAM_TAIL_BYTES)
    if text is None:
        return None

    events = 0
    text_parts: list[str] = []
    latest_event = None
    usage = None
    cost_usd = None
    result = None
    is_error = None

    for event in _claude_stream_events(text):
        events += 1
        latest_event = _opencode_event_description(event) or latest_event
        event_type = event.get("type")

        if event_type == "text":
            text_parts.append(_opencode_event_text(event))
        elif event_type == "step_finish":
            part = event.get("part")
            if isinstance(part, dict):
                usage = _latest_usage(usage, part.get("tokens"))
                cost = part.get("cost")
                if isinstance(cost, (int, float)):
                    cost_usd = float(cost)
                reason = part.get("reason")
                if isinstance(reason, str):
                    result = reason
        elif event_type == "error":
            result = _opencode_error_text(event) or result
            is_error = True

    if events == 0:
        return None

    cumulative_usage, cumulative_cost = _opencode_cumulative_usage(status, latest)
    if cumulative_usage:
        usage = cumulative_usage
    if cumulative_cost is not None:
        cost_usd = cumulative_cost

    combined_text = "".join(text_parts)
    return ClaudeStreamSummary(
        events=events,
        text_chars=len(combined_text),
        text_preview=_text_preview(combined_text),
        latest_event=latest_event,
        usage=usage,
        cost_usd=cost_usd,
        result=result,
        is_error=is_error,
    )


def _opencode_cumulative_usage(
    status: dict[str, Any],
    latest: dict[str, Any],
) -> tuple[dict[str, Any] | None, float | None]:
    totals = {
        "input": 0,
        "output": 0,
        "reasoning": 0,
        "total": 0,
        "cache_read": 0,
        "cache_write": 0,
    }
    cost = 0.0
    saw_usage = False
    saw_cost = False

    for path in _opencode_stdout_paths(status, latest):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for event in _claude_stream_events(text):
            if event.get("type") != "step_finish":
                continue
            part = event.get("part")
            if not isinstance(part, dict):
                continue

            event_cost = part.get("cost")
            if isinstance(event_cost, (int, float)):
                cost += float(event_cost)
                saw_cost = True

            tokens = part.get("tokens")
            if not isinstance(tokens, dict):
                continue
            saw_usage = _add_opencode_usage_totals(totals, tokens) or saw_usage

    if not saw_usage and not saw_cost:
        return None, None

    usage = None
    if saw_usage:
        usage = {
            "input": totals["input"],
            "output": totals["output"],
            "reasoning": totals["reasoning"],
            "total": totals["total"],
            "cache": {
                "read": totals["cache_read"],
                "write": totals["cache_write"],
            },
        }
    return usage, cost if saw_cost else None


def _opencode_stdout_paths(status: dict[str, Any], latest: dict[str, Any]) -> list[Path]:
    paths: list[Path] = []
    log_dir_value = status.get("log_dir")
    if log_dir_value:
        log_dir = Path(str(log_dir_value))
        paths.extend(log_dir.glob("round-*/agent.stdout.log"))
        paths.extend(log_dir.glob("round-*/agent.attempt-*.stdout.log"))

    latest_stdout = latest.get("agent_stdout")
    if latest_stdout:
        paths.append(Path(str(latest_stdout)))

    unique: dict[str, Path] = {}
    for path in paths:
        unique[str(path)] = path
    return sorted(unique.values())


def _add_opencode_usage_totals(totals: dict[str, int], tokens: dict[str, Any]) -> bool:
    saw_usage = False
    for key in ("input", "output", "reasoning", "total"):
        value = tokens.get(key)
        if isinstance(value, int) and value >= 0:
            totals[key] += value
            saw_usage = True

    cache = tokens.get("cache")
    if isinstance(cache, dict):
        for key, total_key in (("read", "cache_read"), ("write", "cache_write")):
            value = cache.get(key)
            if isinstance(value, int) and value >= 0:
                totals[total_key] += value
                saw_usage = True
    return saw_usage


def _claude_stream_events(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            event = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _agent_text_from_stream_json(text: str) -> str:
    parts = [
        _claude_text_from_stream(text),
        _gemini_text_from_stream(text),
        _opencode_text_from_stream(text),
    ]
    return "\n".join(part for part in parts if part)


def _claude_text_from_stream(text: str) -> str:
    parts: list[str] = []
    fallback: str | None = None
    result: str | None = None
    for event in _claude_stream_events(text):
        if event.get("type") == "stream_event":
            stream_event = event.get("event")
            if not isinstance(stream_event, dict) or stream_event.get("type") != "content_block_delta":
                continue
            delta = stream_event.get("delta")
            if isinstance(delta, dict) and delta.get("type") == "text_delta":
                text_delta = delta.get("text")
                if isinstance(text_delta, str):
                    parts.append(text_delta)
        elif event.get("type") == "assistant":
            message = event.get("message")
            if isinstance(message, dict):
                fallback = _assistant_message_text(message) or fallback
        elif event.get("type") == "result":
            result_text = event.get("result")
            if isinstance(result_text, str):
                result = result_text
    return "".join(parts) if parts else fallback or result or ""


def _gemini_text_from_stream(text: str) -> str:
    parts: list[str] = []
    fallback: str | None = None
    for event in _claude_stream_events(text):
        if event.get("type") != "message" or event.get("role") != "assistant":
            continue
        message_text = _gemini_message_text(event)
        if event.get("delta") is True:
            parts.append(message_text)
        elif message_text:
            fallback = message_text
    return "".join(parts) if parts else fallback or ""


def _opencode_text_from_stream(text: str) -> str:
    parts = [
        _opencode_event_text(event)
        for event in _claude_stream_events(text)
        if event.get("type") == "text"
    ]
    return "\n".join(part for part in parts if part)


def _opencode_event_text(event: dict[str, Any]) -> str:
    part = event.get("part")
    if isinstance(part, dict) and isinstance(part.get("text"), str):
        return part["text"]
    text = event.get("text")
    if isinstance(text, str):
        return text
    return ""


def _opencode_error_text(event: dict[str, Any]) -> str | None:
    error = event.get("error")
    if isinstance(error, str):
        return error
    if isinstance(error, dict):
        message = error.get("message") or error.get("name") or error.get("type")
        if isinstance(message, str):
            return message
    return None


def _assistant_message_text(message: dict[str, Any]) -> str | None:
    content = message.get("content")
    if not isinstance(content, list):
        return None
    parts = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "".join(parts) if parts else None


def _gemini_message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "".join(parts)


def _latest_usage(current: dict[str, Any] | None, candidate) -> dict[str, Any] | None:
    if isinstance(candidate, dict):
        return candidate
    return current


def _claude_event_description(event: dict[str, Any]) -> str | None:
    event_type = event.get("type")
    if event_type == "system":
        detail = event.get("status") or event.get("subtype")
        return f"system {detail}" if detail else "system"
    if event_type == "rate_limit_event":
        info = event.get("rate_limit_info")
        if isinstance(info, dict) and info.get("status"):
            return f"rate limit {info['status']}"
        return "rate limit"
    if event_type == "stream_event":
        stream_event = event.get("event")
        if not isinstance(stream_event, dict):
            return "stream event"
        stream_type = stream_event.get("type")
        if stream_type == "content_block_start":
            block = stream_event.get("content_block")
            if isinstance(block, dict) and block.get("type") == "tool_use":
                name = block.get("name")
                return f"tool {name} started" if name else "tool started"
        if stream_type == "content_block_delta":
            delta = stream_event.get("delta")
            if isinstance(delta, dict) and delta.get("type") == "text_delta":
                return "text delta"
        return str(stream_type or "stream event").replace("_", " ")
    if event_type == "assistant":
        return "assistant message"
    if event_type == "result":
        subtype = event.get("subtype")
        if subtype:
            return f"result {subtype}"
        return "result"
    if isinstance(event_type, str):
        return event_type.replace("_", " ")
    return None


def _gemini_event_description(event: dict[str, Any]) -> str | None:
    event_type = event.get("type")
    if event_type == "init":
        return "init"
    if event_type == "message":
        role = event.get("role")
        if role == "assistant" and event.get("delta") is True:
            return "assistant delta"
        if isinstance(role, str):
            return f"{role} message"
        return "message"
    if event_type == "result":
        status = event.get("status")
        if isinstance(status, str):
            return f"result {status}"
        return "result"
    if event_type == "error":
        return "error"
    if isinstance(event_type, str):
        return event_type.replace("_", " ")
    return None


def _opencode_event_description(event: dict[str, Any]) -> str | None:
    event_type = event.get("type")
    if event_type == "text":
        return "text"
    if event_type == "reasoning":
        return "reasoning"
    if event_type == "step_start":
        return "step start"
    if event_type == "step_finish":
        part = event.get("part")
        reason = part.get("reason") if isinstance(part, dict) else None
        if isinstance(reason, str) and reason:
            return f"step finish {reason}"
        return "step finish"
    if event_type == "tool_use":
        part = event.get("part")
        if isinstance(part, dict):
            tool = part.get("tool")
            state = part.get("state")
            status = state.get("status") if isinstance(state, dict) else None
            details = [str(item) for item in (tool, status) if isinstance(item, str) and item]
            if details:
                return "tool " + " ".join(details)
        return "tool use"
    if event_type == "error":
        return "error"
    if isinstance(event_type, str):
        return event_type.replace("_", " ")
    return None


def _claude_stream_overview(summary: ClaudeStreamSummary) -> str:
    parts = [f"{summary.events:,} recent events"]
    if summary.latest_event:
        parts.append(f"latest {summary.latest_event}")
    if summary.is_error is True:
        parts.append("error")
    elif (
        summary.is_error is False
        and summary.result is not None
        and summary.latest_event != "result success"
    ):
        parts.append("success")
    return ", ".join(parts)


def _claude_text_summary(summary: ClaudeStreamSummary) -> str:
    if summary.text_preview:
        return f"{summary.text_chars:,} chars: {summary.text_preview}"
    return f"{summary.text_chars:,} chars"


def _agent_usage_summary(
    summary: ClaudeStreamSummary,
    agent_stream_format: str,
) -> str | None:
    if agent_stream_format == "opencode-json":
        return _opencode_usage_summary(summary)
    if agent_stream_format == "gemini-stream-json":
        return _gemini_usage_summary(summary)
    return _claude_usage_summary(summary)


def _claude_usage_summary(summary: ClaudeStreamSummary) -> str | None:
    usage = summary.usage or {}
    if not usage and summary.cost_usd is None:
        return None

    parts = []
    for key, label in (
        ("input_tokens", "in"),
        ("output_tokens", "out"),
        ("cache_read_input_tokens", "cache read"),
        ("cache_creation_input_tokens", "cache write"),
    ):
        value = usage.get(key)
        if isinstance(value, int):
            parts.append(f"{label} {value:,}")
    if summary.cost_usd is not None:
        parts.append(f"cost ${summary.cost_usd:.4f}")
    return ", ".join(parts) if parts else None


def _gemini_usage_summary(summary: ClaudeStreamSummary) -> str | None:
    usage = summary.usage or {}
    if not usage:
        return None

    parts = []
    for key, label in (
        ("input_tokens", "in"),
        ("output_tokens", "out"),
        ("total_tokens", "total"),
        ("cached", "cached"),
        ("tool_calls", "tools"),
    ):
        value = usage.get(key)
        if isinstance(value, int):
            parts.append(f"{label} {value:,}")
    duration_ms = usage.get("duration_ms")
    if isinstance(duration_ms, int):
        parts.append(f"time {_duration(duration_ms / 1000)}")
    return ", ".join(parts) if parts else None


def _opencode_usage_summary(summary: ClaudeStreamSummary) -> str | None:
    usage = summary.usage or {}
    if not usage and summary.cost_usd is None:
        return None

    parts = []
    for key, label in (
        ("input", "in"),
        ("output", "out"),
        ("reasoning", "reason"),
        ("total", "total"),
    ):
        value = usage.get(key)
        if isinstance(value, int):
            parts.append(f"{label} {value:,}")

    cache = usage.get("cache")
    if isinstance(cache, dict):
        for key, label in (("read", "cache read"), ("write", "cache write")):
            value = cache.get(key)
            if isinstance(value, int):
                parts.append(f"{label} {value:,}")

    if summary.cost_usd is not None:
        parts.append(f"cost ${summary.cost_usd:.4f}")
    return ", ".join(parts) if parts else None


def _openrouter_usage_summary(
    status: dict[str, Any],
    latest: dict[str, Any],
) -> OpenRouterUsageSummary | None:
    status_usage = status.get("openrouter_usage")
    if isinstance(status_usage, dict):
        summary = openrouter_usage_from_dict(status_usage)
        if summary.calls:
            return summary

    log_dir_value = status.get("log_dir")
    if status.get("backend") == "openrouter" and log_dir_value:
        summary = summarize_openrouter_usage(Path(str(log_dir_value)))
        if summary.calls:
            return summary

    path_value = latest.get("openrouter_usage_summary")
    if path_value:
        summary = load_openrouter_usage_summary(Path(str(path_value)))
        if summary is not None and summary.calls:
            return summary

    return None


def _openrouter_usage_text(summary: OpenRouterUsageSummary) -> str:
    parts = [f"{summary.calls:,} {_plural('call', summary.calls)}"]
    if summary.cost_usd:
        parts.append(f"${summary.cost_usd:.6f}")
    if summary.prompt_tokens or summary.completion_tokens:
        parts.append(f"in {summary.prompt_tokens:,}")
        parts.append(f"out {summary.completion_tokens:,}")
        if summary.total_tokens and summary.total_tokens != summary.prompt_tokens + summary.completion_tokens:
            parts.append(f"total {summary.total_tokens:,}")
    elif summary.total_tokens:
        parts.append(f"tokens {summary.total_tokens:,}")
    if summary.native_reasoning_tokens:
        parts.append(f"reason {summary.native_reasoning_tokens:,}")
    if summary.native_cached_tokens:
        parts.append(f"cache {summary.native_cached_tokens:,}")
    if summary.last_provider:
        parts.append(summary.last_provider)
    if summary.last_latency_ms is not None:
        parts.append(f"{summary.last_latency_ms / 1000:.1f}s")
    if summary.last_finish_reason:
        parts.append(summary.last_finish_reason)
    if summary.metadata_failures:
        parts.append(f"metadata errors {summary.metadata_failures:,}")
    return ", ".join(parts)


def _text_preview(text: str) -> str | None:
    normalized = " ".join(text.split())
    if not normalized:
        return None
    return _shorten_middle(normalized, CLAUDE_TEXT_PREVIEW_CHARS)


def _workspace_change_summary(workspace: Path) -> str | None:
    if not workspace.exists():
        return None

    changed_paths: set[str] = set()
    totals: dict[str, FileTypeChange] = {}

    for path, additions, deletions in _tracked_workspace_changes(workspace):
        if _ignore_workspace_path(path):
            continue
        changed_paths.add(path)
        _add_file_type_change(totals, _file_type(path, workspace / path), additions, deletions)

    for path in _untracked_workspace_paths(workspace):
        if _ignore_workspace_path(path):
            continue
        changed_paths.add(path)
        additions = _count_text_lines(workspace / path)
        _add_file_type_change(totals, _file_type(path, workspace / path), additions or 0, 0)

    if not changed_paths:
        return "none"

    total_additions = sum(item.additions for item in totals.values())
    total_deletions = sum(item.deletions for item in totals.values())
    summary = f"{len(changed_paths)} {_plural('file', len(changed_paths))}, {_change_counts(total_additions, total_deletions)}"

    breakdown = _file_type_breakdown(totals)
    if breakdown:
        summary = f"{summary} | {breakdown}"
    return summary


def _tracked_workspace_changes(workspace: Path) -> list[tuple[str, int, int]]:
    try:
        result = subprocess.run(
            ["git", "-C", str(workspace), "diff", "--numstat", "--"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []

    changes: list[tuple[str, int, int]] = []
    for line in result.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        additions_text, deletions_text, path = parts[0], parts[1], parts[2]
        additions = int(additions_text) if additions_text.isdigit() else 0
        deletions = int(deletions_text) if deletions_text.isdigit() else 0
        changes.append((_normalize_git_path(path), additions, deletions))
    return changes


def _untracked_workspace_paths(workspace: Path) -> list[str]:
    try:
        result = subprocess.run(
            ["git", "-C", str(workspace), "ls-files", "--others", "--exclude-standard"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []
    return [_normalize_git_path(line) for line in result.stdout.splitlines() if line.strip()]


def _normalize_git_path(path: str) -> str:
    return path.replace("\\", "/").strip()


def _ignore_workspace_path(path: str) -> bool:
    normalized = _normalize_git_path(path)
    if normalized in NOISY_WORKSPACE_EXACT_PATHS:
        return True
    if normalized.endswith(NOISY_WORKSPACE_SUFFIXES):
        return True
    return any(
        normalized == prefix.rstrip("/") or normalized.startswith(prefix)
        for prefix in NOISY_WORKSPACE_PREFIXES
    )


def _add_file_type_change(
    totals: dict[str, FileTypeChange],
    file_type: str,
    additions: int,
    deletions: int,
) -> None:
    item = totals.setdefault(file_type, FileTypeChange())
    item.files += 1
    item.additions += additions
    item.deletions += deletions


def _file_type(path: str, full_path: Path) -> str:
    name = Path(path).name
    suffix = Path(path).suffix.lower()

    if name in {"Makefile", "makefile"} or suffix == ".mk":
        return "Make"
    if suffix == ".py" or _shebang_mentions(full_path, "python"):
        return "Python"
    if suffix in {".c", ".h"}:
        return "C"
    if suffix in {".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx"}:
        return "C++"
    if suffix in {".sh", ".bash", ".zsh", ".fish"} or _shebang_mentions(full_path, "sh"):
        return "Shell"
    if suffix == ".md":
        return "Markdown"
    if suffix == ".toml":
        return "TOML"
    if suffix == ".json":
        return "JSON"
    if suffix in {".txt", ".text"}:
        return "Text"
    if suffix in {".js", ".jsx"}:
        return "JavaScript"
    if suffix in {".ts", ".tsx"}:
        return "TypeScript"
    if suffix == ".rs":
        return "Rust"
    if suffix == ".go":
        return "Go"
    return "Other"


def _shebang_mentions(path: Path, needle: str) -> bool:
    try:
        with path.open("rb") as handle:
            first_line = handle.readline(200).decode("utf-8", errors="ignore").lower()
    except OSError:
        return False
    return first_line.startswith("#!") and needle in first_line


def _count_text_lines(path: Path) -> int | None:
    try:
        if path.stat().st_size > MAX_UNTRACKED_LINE_COUNT_BYTES:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if b"\0" in data:
        return None
    if not data:
        return 0
    return data.count(b"\n") + (0 if data.endswith(b"\n") else 1)


def _file_type_breakdown(totals: dict[str, FileTypeChange]) -> str:
    parts = []
    for file_type, item in sorted(
        totals.items(),
        key=lambda pair: (pair[1].additions + pair[1].deletions, pair[1].files, pair[0]),
        reverse=True,
    ):
        parts.append(f"{file_type} {_change_counts(item.additions, item.deletions)}")
    return "; ".join(parts[:6])


def _change_counts(additions: int, deletions: int) -> str:
    if additions and deletions:
        return f"+{additions}/-{deletions}"
    if additions:
        return f"+{additions}"
    if deletions:
        return f"-{deletions}"
    return "+0/-0"


def _plural(word: str, count: int) -> str:
    return word if count == 1 else f"{word}s"


def _evaluation_progress(latest: dict[str, Any]) -> str | None:
    path_value = latest.get("evaluation_stdout")
    if not path_value:
        return None
    try:
        text = Path(str(path_value)).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    matches = list(EVALUATION_LEVEL_RE.finditer(text))
    if not matches:
        return None

    match = matches[-1]
    level = match.group(1)
    dimensions = match.group(2)
    status = match.group(3)
    progress = f"level {level} ({dimensions})"
    if status:
        progress = f"{progress} {status.lower()}"
    pass_levels = [
        int(item.group(1))
        for item in matches
        if item.group(3) == "PASS"
    ]
    if pass_levels:
        progress = f"{progress}, latest pass {max(pass_levels)}, passed {len(pass_levels)}"
    return progress


def _last_eval_summary(status: dict[str, Any], latest: dict[str, Any] | None = None) -> str:
    if latest is not None:
        summary = _last_eval_summary_from_log(latest)
        if summary is not None:
            return summary

    score = status.get("last_score")
    failing_level = status.get("first_failing_level")
    stop_status = status.get("stop_status")
    if score is None and failing_level is None:
        return "-"

    parts = []
    if score is not None:
        parts.append(f"passed {score}")
    if failing_level is not None:
        label = str(stop_status).lower() if stop_status else "stopped"
        parts.append(f"{label} at {failing_level}")
    return ", ".join(parts)


def _last_eval_summary_from_log(latest: dict[str, Any]) -> str | None:
    path_value = latest.get("evaluation_stdout")
    if not path_value:
        return None
    try:
        text = Path(str(path_value)).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    results = _evaluation_result_lines(text)
    if not results:
        return None

    pass_result = None
    stop_result = None
    for result in results:
        if result.status == "PASS":
            pass_result = result
        elif stop_result is None:
            stop_result = result

    parts = []
    if pass_result is not None:
        parts.append(_passed_eval_summary(pass_result))
    if stop_result is not None:
        parts.append(_stopped_eval_summary(stop_result))
    return ", ".join(parts) if parts else None


def _evaluation_result_lines(text: str) -> list[EvaluationResultLine]:
    results = []
    for match in EVALUATION_RESULT_LINE_RE.finditer(text):
        status = match.group("status")
        rest = match.group("rest").strip()
        time_text, reason = _parse_evaluation_rest(status, rest, text, match.end())
        results.append(
            EvaluationResultLine(
                level=int(match.group("level")),
                status=status,
                time_text=time_text,
                reason=reason,
            )
        )
    return results


def _parse_evaluation_rest(
    status: str,
    rest: str,
    text: str,
    match_end: int,
) -> tuple[str | None, str | None]:
    time_text = None
    reason = None

    time_match = re.search(r"\((\d+(?:\.\d+)?)s\)\s*(?::\s*(.*))?$", rest)
    before_time = rest
    if time_match is not None:
        time_text = f"{time_match.group(1)}s"
        before_time = rest[: time_match.start()].strip()
        if time_match.group(2):
            reason = time_match.group(2).strip()

    if status != "PASS" and not reason:
        reason = _reason_from_text_before_time(before_time)
    if status != "PASS" and not reason:
        reason = _following_failure_reason(text, match_end)

    return time_text, reason


def _reason_from_text_before_time(text: str) -> str | None:
    stripped = text.strip()
    if not stripped:
        return None
    if stripped.startswith("-"):
        return stripped.removeprefix("-").strip() or None

    groups = re.findall(r"\(([^)]*)\)", stripped)
    if groups:
        reason = " ".join(item.strip() for item in groups if item.strip())
        return reason or None
    return stripped


def _following_failure_reason(text: str, match_end: int) -> str | None:
    tail = text[match_end:].splitlines()[1:6]
    for line in tail:
        stripped = line.strip()
        if stripped.startswith("Error:"):
            return stripped
        if stripped.startswith("Solver stderr:"):
            return stripped
        if stripped.startswith("Traceback"):
            return stripped
    return None


def _passed_eval_summary(result: EvaluationResultLine) -> str:
    if result.time_text:
        return f"passed {result.level} ({result.time_text})"
    return f"passed {result.level}"


def _stopped_eval_summary(result: EvaluationResultLine) -> str:
    label = result.status.lower()
    details = [item for item in (result.reason, result.time_text) if item]
    if details:
        return f"{label} at {result.level} ({', '.join(details)})"
    return f"{label} at {result.level}"


def _retry_countdown(status: dict[str, Any]) -> str:
    delay = _float(status.get("agent_retry_delay_seconds"))
    if delay is None:
        return "-"

    phase_started = _parse_timestamp(status.get("phase_started_at"))
    elapsed = 0.0
    if phase_started is not None:
        elapsed = max((datetime.now(timezone.utc) - phase_started).total_seconds(), 0)
    remaining = max(delay - elapsed, 0)

    attempt = _int(status.get("agent_attempt"))
    next_attempt = attempt + 1 if attempt > 0 else None
    budget_after_wait = _float(status.get("agent_retry_remaining_seconds")) or 0.0
    budget_left = remaining + budget_after_wait

    detail = f"{_duration(remaining)}"
    extras = []
    if next_attempt is not None:
        extras.append(f"next attempt {next_attempt}")
    last_error = status.get("last_agent_error")
    if isinstance(last_error, dict) and last_error.get("quota_reset_delay_seconds") is not None:
        extras.append("quota reset")
    elif budget_left > 0:
        extras.append(f"budget {_duration(budget_left)}")
    if extras:
        detail = f"{detail} ({', '.join(extras)})"
    return detail


def _score_history(status: dict[str, Any]) -> str:
    history = status.get("score_history")
    if isinstance(history, list) and history:
        return ", ".join(str(item) for item in history)
    if status.get("last_score") is not None:
        return str(status.get("last_score"))
    return "-"


def _yes_no(value) -> str:
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return "-"


def _parse_timestamp(value) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _wrap_command(command, width: int) -> str:
    if isinstance(command, list):
        text = " ".join(str(part) for part in command)
    else:
        text = str(command)
    max_width = max(width - 2, 40)
    if len(text) <= max_width:
        return f"  {text}"
    return f"  {text[: max_width - 3]}..."


def _trim(line: str, width: int) -> str:
    if "\033[" in line:
        return line
    if width <= 0 or len(line) <= width:
        return line
    return _shorten_middle(line, width)


def _shorten_middle(text: str, max_len: int) -> str:
    if max_len <= 0:
        return ""
    if len(text) <= max_len:
        return text
    if max_len <= 3:
        return "." * max_len
    keep_left = max((max_len - 3) // 2, 1)
    keep_right = max_len - 3 - keep_left
    return f"{text[:keep_left]}...{text[-keep_right:]}"


def _c(text: str, style: str, color: bool) -> str:
    return f"{style}{text}{RESET}" if color else text


def _int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _optional_int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
