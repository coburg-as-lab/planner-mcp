"""HUGSIM client: UniAD perceives, a language model chooses, cplan's planners drive.

HUGSIM starts this through `e2e.sh`, in UniAD's environment. For every simulator step it writes a pickled
(observation, info) to `<output>/obs_pipe` and reads a pickled plan from `<output>/plan_pipe`: six positions at
0.5 to 3 s in the lidar frame, x right and y forward. `None` tells HUGSIM that the client failed, and the string
"Done" instead of an observation ends the drive.

Logs in `<output>/planner_mcp/`: `config.json`, `frames.jsonl` with one line per step, `decisions/`, and the
agent's events.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import pickle
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import cplan  # noqa: E402
from uniad_adapter.perception import UniadPerception  # noqa: E402

from planner_mcp.agent import AgentConfig, ClaudeCodeAgent  # noqa: E402
from planner_mcp.bridge import BridgeServer  # noqa: E402
from planner_mcp.messages import DriveAbortedError  # noqa: E402
from planner_mcp.prompts import driver_brief  # noqa: E402
from planner_mcp.render import CameraImages  # noqa: E402
from planner_mcp.session import DrivingSession, SessionConfig  # noqa: E402

logger = logging.getLogger("client")

CHAINS = 2  # HUGSIM steps are 0.25 s; two alternating histories and planners each see steps of 0.5 s


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True, help="output folder of the scenario, with the pipes")
    parser.add_argument("--agent", choices=("claude", "replay"), default="claude", help="who drives")
    parser.add_argument("--model", default="claude-opus-5-6", help="Claude model")
    parser.add_argument("--effort", default="medium", help="Claude's reasoning effort")
    parser.add_argument("--claude-bin", default="claude", help="Claude Code binary")
    parser.add_argument("--replay", type=Path, help="with --agent replay: decisions folder of a finished drive")
    args = parser.parse_args()
    if args.agent == "replay" and args.replay is None:
        parser.error("--agent replay needs --replay")
    return args


def git_commit(folder: Path) -> str:
    """Return the commit of a checkout, marked if files were changed, or an empty string without git."""
    command = ["git", "-C", str(folder), "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    return subprocess.run(command, capture_output=True, text=True).stdout.strip()


@contextlib.contextmanager
def replay_agent(command: list[str], session: DrivingSession, log_dir: Path) -> Iterator[None]:
    """Repeat a finished drive through the MCP server."""
    with (log_dir / "replay.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)

        def watch() -> None:
            code = process.wait()
            if not session.ended:
                session.abort(f"replay agent exited with code {code}")

        threading.Thread(target=watch, daemon=True).start()
        yield
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()


class Driver:
    """Answers HUGSIM's observations with the plan of the agent's current action.

    Args:
        perception: UniAD.
        session: The drive the agent takes part in.
        log_dir: Folder for `frames.jsonl`.
    """

    def __init__(self, perception: UniadPerception, session: DrivingSession, log_dir: Path) -> None:
        from threadpoolctl import ThreadpoolController

        self._perception = perception
        self._session = session
        self._log = (log_dir / "frames.jsonl").open("w", buffering=1)
        self._threads = ThreadpoolController()

    def plan(self, observation: dict[str, Any], info: dict[str, Any]) -> np.ndarray:
        """Return the plan for one observation. Blocks while the agent decides."""
        start = time.monotonic()
        frame, images = self._perception.perceive(observation, info)
        perceived = time.monotonic()
        cameras = CameraImages(
            front=images["CAM_FRONT"], front_left=images["CAM_FRONT_LEFT"], front_right=images["CAM_FRONT_RIGHT"]
        )
        with self._threads.limit(limits=1, user_api="blas"):  # the planners' small matrices are faster on one thread
            plan = np.asarray(self._session.plan(frame, cameras).traj, dtype=np.float32)
        record = {
            "time": float(info["timestamp"]),
            "speed": round(frame.ego_speed, 4),
            "command": frame.command,
            "objects": len(frame.agents),
            "plan": plan.round(4).tolist(),
            "uniad_plan": frame.uniad_plan.round(4).tolist(),
            "perception_seconds": round(perceived - start, 3),
            "decision_seconds": round(time.monotonic() - perceived, 3),
        }
        self._log.write(json.dumps(record) + "\n")
        return plan


def serve(driver: Driver, output: Path) -> int:
    """Answer HUGSIM until the drive ends. Returns the exit code."""
    observations, plans = output / "obs_pipe", output / "plan_pipe"
    for pipe in (observations, plans):
        if not pipe.exists():
            os.mkfifo(pipe)
    logger.info("ready")
    while True:
        message = pickle.loads(observations.read_bytes())
        if isinstance(message, str) and message == "Done":
            return 0
        try:
            plan = driver.plan(*message)
        except Exception as error:
            traceback.print_exc()
            if isinstance(error, DriveAbortedError):
                (output / "planner_mcp" / "ABORTED").write_text(f"{error}\n")  # run_list.sh stops on this file
            plans.write_bytes(pickle.dumps(None))
            return 1
        plans.write_bytes(pickle.dumps(plan))


def main() -> int:
    """Run one HUGSIM scenario."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    args = parse_args()
    output = args.output.resolve()
    log_dir = output / "planner_mcp"
    log_dir.mkdir(parents=True, exist_ok=True)
    uniad, checkpoint = Path(os.environ["UNIAD_DIR"]), Path(os.environ["UNIAD_CHECKPOINT"])
    commits = {"planner_mcp": REPO, "cplan": Path(cplan.__file__).parent, "uniad": uniad}
    config = {key: str(value) for key, value in vars(args).items()}
    config.update({f"{name}_commit": git_commit(folder) for name, folder in commits.items()})
    config.update(cplan_path=str(commits["cplan"]), checkpoint=str(checkpoint))
    (log_dir / "config.json").write_text(json.dumps(config, indent=1))

    perception = UniadPerception(uniad, checkpoint, output.name, CHAINS)
    session = DrivingSession(SessionConfig(chains=CHAINS, perception_name="UniAD perception"), log_dir / "decisions")
    python = os.environ["SERVER_PYTHON"]
    with tempfile.TemporaryDirectory(prefix="planner-mcp-") as folder:
        socket = Path(folder) / "drive.sock"
        server = ["env", f"PYTHONPATH={REPO}", python, "-m", "planner_mcp", "serve", "--socket", str(socket)]
        agent: Any
        if args.agent == "claude":
            agent_config = AgentConfig(server, driver_brief(), args.model, args.effort, args.claude_bin)
            agent = ClaudeCodeAgent(session, agent_config, log_dir)
        else:
            script = Path(__file__).with_name("replay_agent.py")
            agent = replay_agent([python, str(script), str(args.replay), *server], session, log_dir)
        with BridgeServer(session, socket), agent:
            try:
                return serve(Driver(perception, session, log_dir), output)
            finally:
                session.finish()


if __name__ == "__main__":
    sys.exit(main())
