"""Runs Claude Code headless as the driver of a session.

Claude gets the MCP server's tools and nothing else: no built-in tools, no files, no user settings.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import logging
import os
import queue
import re
import subprocess
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from .session import DrivingSession

logger = logging.getLogger(__name__)

SERVER_NAME = "planner"
START = "Start driving. Call `observe` first, then `drive` once per situation until the drive has ended."
CONTINUE = "The drive has not ended. Call `observe` and go on driving."

_LIMIT = re.compile(r"hit your .{0,40}limit", re.IGNORECASE)
_RESET = re.compile(r"resets\s+(\d{1,2})(?::(\d{2}))?\s*([ap]m)\s*\(UTC\)", re.IGNORECASE)


@dataclass(frozen=True)
class AgentConfig:
    """Settings of the driving agent.

    Attributes:
        server_command: Command that starts the MCP server on stdio.
        system_prompt: System prompt, normally `prompts/driver_brief.md`.
        model: Exact model id. The drive is aborted if another model answers.
        effort: Reasoning effort.
        claude_bin: Claude Code binary.
        silence_timeout: Seconds without any output after which Claude is restarted.
        max_restarts: Restarts, errors or idle turns in a row without a decision before the drive is aborted.
        max_limit_wait: Longest total wait for a usage limit in seconds, then the drive is aborted.
        retry_delay: Seconds to wait after an error.
    """

    server_command: Sequence[str]
    system_prompt: str
    model: str = "claude-opus-5-6"
    effort: str = "medium"
    claude_bin: str = "claude"
    silence_timeout: float = 300.0
    max_restarts: int = 3
    max_limit_wait: float = 5.5 * 3600
    retry_delay: float = 20.0


def claude_command(config: AgentConfig) -> list[str]:
    """Return the command line of the Claude Code process."""
    servers = {SERVER_NAME: {"command": config.server_command[0], "args": list(config.server_command[1:])}}
    return [
        config.claude_bin,
        "--print",
        "--verbose",
        *("--input-format", "stream-json", "--output-format", "stream-json"),
        "--no-session-persistence",
        *("--setting-sources", ""),
        *("--tools", ""),
        "--strict-mcp-config",
        *("--mcp-config", json.dumps({"mcpServers": servers})),
        *("--allowedTools", f"mcp__{SERVER_NAME}"),
        *("--permission-mode", "dontAsk"),
        *("--model", config.model),
        *("--effort", config.effort),
        *("--system-prompt", config.system_prompt),
    ]


def claude_environment() -> dict[str, str]:
    """Return the environment of the Claude Code process.

    `drive` blocks while the simulator runs, so tool calls need a long timeout. An observation with its
    images is larger than the default limit for MCP results.
    """
    return dict(
        os.environ,
        MCP_TIMEOUT="60000",
        MCP_TOOL_TIMEOUT="3600000",
        MAX_MCP_OUTPUT_TOKENS="100000",
        ENABLE_TOOL_SEARCH="false",
        CLAUDE_CODE_DISABLE_CLAUDE_MDS="1",
        CLAUDE_CODE_DISABLE_AUTO_MEMORY="1",
    )


def seconds_until_reset(text: str, now: dt.datetime | None = None) -> float | None:
    """Return the seconds until the time in "resets 4:20pm (UTC)", or None if the text names no time."""
    match = _RESET.search(text)
    if not match:
        return None
    hour = int(match.group(1)) % 12 + (12 if match.group(3).lower() == "pm" else 0)
    now = now or dt.datetime.now(dt.timezone.utc)
    reset = now.replace(hour=hour, minute=int(match.group(2) or 0), second=0, microsecond=0)
    if reset <= now:
        reset += dt.timedelta(days=1)
    return (reset - now).total_seconds()


class ClaudeCodeAgent:
    """Drives a session with Claude Code until the drive has ended. Use it as a context manager.

    Args:
        session: The drive. Its bridge must already be serving.
        config: Settings of the agent.
        log_dir: Folder for Claude's event stream and error output.
    """

    def __init__(self, session: DrivingSession, config: AgentConfig, log_dir: Path) -> None:
        self._session = session
        self._config = config
        self._log_dir = log_dir
        self._process: _ClaudeProcess | None = None
        self._closing = threading.Event()
        self._thread = threading.Thread(target=self._run, name="planner-mcp-agent", daemon=True)

    def __enter__(self) -> ClaudeCodeAgent:
        """Start Claude in the background."""
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Stop Claude."""
        self._closing.set()
        self._stop_process()
        self._thread.join(timeout=30)

    def _run(self) -> None:
        try:
            self._drive()
        except Exception as e:  # the simulator thread waits for this thread: never die silently
            logger.exception("driving agent failed")
            self._session.abort(f"agent failed: {type(e).__name__}: {e}")

    def _drive(self) -> None:
        failures, decisions, waited = 0, 0, 0.0
        while not self._over():
            result = self._turn(START if self._session.decisions == 0 else CONTINUE)
            if self._over():
                return
            text = str((result or {}).get("result") or "")
            if _LIMIT.search(text):
                delay = seconds_until_reset(text)
                if delay is None or waited + delay > self._config.max_limit_wait:
                    self._session.abort(f"usage limit: {text.strip()[:200]}")
                    return
                logger.warning("usage limit, waiting %.0f min", delay / 60)
                waited += delay + 60
                self._closing.wait(delay + 60)
                continue
            if self._session.decisions > decisions:
                failures, decisions = 0, self._session.decisions
            failures += 1
            logger.warning("Claude stopped driving (%d in a row): %s", failures, text[:200] or "no result")
            if failures > self._config.max_restarts:
                self._session.abort(f"Claude stopped driving {failures} times in a row, last: {text[:200]!r}")
                return
            if result is None or result.get("is_error"):
                self._stop_process()
                self._closing.wait(self._config.retry_delay)

    def _turn(self, message: str) -> dict[str, Any] | None:
        """Send a message and follow the events until Claude's turn ends. None if Claude died or hung."""
        if self._process is None:
            self._process = _ClaudeProcess(self._config, self._log_dir)
        process = self._process
        if not process.send(message):
            self._stop_process()
            return None
        while True:
            event = process.next_event(self._config.silence_timeout)
            if event is None:
                self._stop_process()
                return None
            if event.get("type") == "assistant":
                self._check_model(event)
            if event.get("type") == "result":
                return event

    def _check_model(self, event: dict[str, Any]) -> None:
        model = (event.get("message") or {}).get("model")
        if model in (None, "<synthetic>"):  # Claude Code's own messages, such as usage limits
            return
        self._session.agent_model = model
        if model != self._config.model:
            self._session.abort(f"answer from {model}, requested {self._config.model}")

    def _over(self) -> bool:
        return self._closing.is_set() or self._session.ended

    def _stop_process(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            process.close()


class _ClaudeProcess:
    """A `claude --print` process that speaks stream-json. Events are also written to a log file."""

    def __init__(self, config: AgentConfig, log_dir: Path) -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        self._events_log = (log_dir / "claude_events.jsonl").open("a")
        self._stderr_log = (log_dir / "claude_stderr.log").open("a")
        self._process = subprocess.Popen(
            claude_command(config),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_log,
            text=True,
            bufsize=1,
            cwd=os.environ.get("TMPDIR", "/tmp"),
            env=claude_environment(),
        )
        self._events: queue.Queue[dict[str, Any] | None] = queue.Queue()
        assert self._process.stdout is not None
        self._reader = threading.Thread(target=self._read, args=(self._process.stdout,), daemon=True)
        self._reader.start()

    def _read(self, stream: IO[str]) -> None:
        for line in stream:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") != "user":  # tool results: the observations are logged by the session
                self._events_log.write(json.dumps(dict(event, received=time.time())) + "\n")
                self._events_log.flush()
            self._events.put(event)
        self._events.put(None)

    def send(self, text: str) -> bool:
        """Send a user message; return False if the process has died."""
        message = {"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": text}]}}
        assert self._process.stdin is not None
        try:
            self._process.stdin.write(json.dumps(message) + "\n")
            self._process.stdin.flush()
        except OSError:
            return False
        return True

    def next_event(self, timeout: float) -> dict[str, Any] | None:
        """Return the next event, or None after the timeout or if the process has ended."""
        try:
            return self._events.get(timeout=timeout)
        except queue.Empty:
            logger.warning("no output from Claude for %.0f s", timeout)
            return None

    def close(self) -> None:
        """End the process and close the logs."""
        assert self._process.stdin is not None
        with contextlib.suppress(OSError):
            self._process.stdin.close()
        try:
            self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._reader.join(timeout=10)
        self._events_log.close()
        self._stderr_log.close()
