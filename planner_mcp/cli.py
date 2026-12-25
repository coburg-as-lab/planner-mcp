"""Command line: `planner-mcp plan`, `planner-mcp demo` and `planner-mcp serve`."""

from __future__ import annotations

import argparse
import logging
import threading
from collections.abc import Sequence
from pathlib import Path

from . import __version__


def main(argv: Sequence[str] | None = None) -> None:
    """Start an MCP server on stdio."""
    parser = argparse.ArgumentParser(prog="planner-mcp", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan", help="serve one tool that plans a path from A to B")
    serve = commands.add_parser("serve", help="serve the driving session of a running simulator")
    serve.add_argument("--socket", type=Path, required=True, help="socket of the simulator's BridgeServer")
    demo = commands.add_parser("demo", help="serve a small synthetic world, no simulator needed")
    demo.add_argument("--log-dir", type=Path, help="folder for the logs of every decision")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING)  # to stderr: stdout carries the MCP messages
    if args.command == "plan":
        from .path_server import mcp

        mcp.run("stdio")
        return

    from .server import create_server

    if args.command == "serve":
        from .bridge import BridgeClient

        create_server(BridgeClient(args.socket)).run("stdio")
        return

    from .demo import DemoWorld, run_demo
    from .session import DrivingSession

    session = DrivingSession(log_dir=args.log_dir)
    threading.Thread(target=run_demo, args=(session, DemoWorld()), daemon=True).start()
    create_server(session).run("stdio")
