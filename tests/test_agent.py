"""The launcher is tested with a stand-in for the `claude` binary."""

import datetime as dt
import json
import sys
import threading

import pytest

from planner_mcp.agent import AgentConfig, ClaudeCodeAgent, claude_command, seconds_until_reset
from planner_mcp.bridge import BridgeServer
from planner_mcp.demo import DemoWorld, run_demo
from planner_mcp.session import DrivingSession

FAKE_CLAUDE = """#!{python}
import json, sys
sys.path.insert(0, {repo!r})
from pathlib import Path
from planner_mcp.actions import Action
from planner_mcp.bridge import BridgeClient
client, turns = BridgeClient(Path({socket!r})), 0
for line in sys.stdin:
    turns += 1
    print(json.dumps({{"type": "assistant", "message": {{"model": {model!r}}}}}), flush=True)
    text = {text!r}
    if not text:
        reply = client.observe()
        for _ in range(2):  # stops early: the launcher has to ask it to go on
            if not reply.finished:
                reply = client.drive(Action("lattice", speed="slow"))
    print(json.dumps({{"type": "result", "result": text, "is_error": False}}), flush=True)
"""


@pytest.fixture
def drive(tmp_path, request):
    """Run a demo drive with a fake Claude and return the session and the last message."""

    def run(model="claude-test", text=""):
        socket = tmp_path / "s.sock"
        binary = tmp_path / "claude"
        repo = str(request.config.rootpath)
        binary.write_text(
            FAKE_CLAUDE.format(python=sys.executable, repo=repo, socket=str(socket), model=model, text=text)
        )
        binary.chmod(0o755)
        config = AgentConfig(["server"], "brief", model="claude-test", claude_bin=str(binary), retry_delay=0)
        session = DrivingSession()
        with BridgeServer(session, socket), ClaudeCodeAgent(session, config, tmp_path):
            simulator = threading.Thread(target=run_demo, args=(session, DemoWorld(route_length=25.0)), daemon=True)
            simulator.start()
            simulator.join(90)
            assert not simulator.is_alive()
        return session, session.observe().text

    return run


def test_agent_is_asked_to_go_on_until_the_drive_ends(drive):
    session, end = drive()
    assert "route completed" in end
    assert session.agent_model == "claude-test"


def test_wrong_model_aborts(drive):
    assert "answer from other-model" in drive(model="other-model")[1]


def test_agent_that_never_drives_aborts(drive):
    assert "stopped driving 4 times" in drive(text="I would rather not.")[1]


def test_usage_limit_without_a_time_aborts(drive):
    assert "usage limit" in drive(text="You've hit your weekly limit")[1]


def test_claude_gets_only_the_planner_tools():
    command = claude_command(AgentConfig(["python", "-m", "planner_mcp", "serve"], "brief"))
    options = dict(zip(command, command[1:]))
    assert options["--tools"] == ""
    assert options["--setting-sources"] == ""
    assert options["--allowedTools"] == "mcp__planner"
    assert "--strict-mcp-config" in command
    server = json.loads(options["--mcp-config"])["mcpServers"]["planner"]
    assert server == {"command": "python", "args": ["-m", "planner_mcp", "serve"]}


def test_seconds_until_reset():
    now = dt.datetime(2026, 12, 24, 16, 0, tzinfo=dt.timezone.utc)
    assert seconds_until_reset("resets 4:20pm (UTC)", now) == 20 * 60
    assert seconds_until_reset("resets 3pm (UTC)", now) == 23 * 3600
    assert seconds_until_reset("weekly limit", now) is None
