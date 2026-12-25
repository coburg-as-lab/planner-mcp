"""Connects the MCP server to a driving session in another process, over a Unix socket.

The simulator often needs an old Python version and heavy libraries, while the MCP SDK needs Python 3.10
or newer. Each request opens its own connection: one JSON line there, one JSON line back.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import socketserver
import threading
from pathlib import Path
from types import TracebackType
from typing import Any

from .actions import Action
from .messages import DriveTools, NotReadyError, Reply


class _Handler(socketserver.StreamRequestHandler):
    server: _Server

    def handle(self) -> None:
        line = self.rfile.readline()
        if not line:
            return
        response: dict[str, Any]
        try:
            response = {"reply": _call(self.server.tools, json.loads(line)).to_json()}
        except NotReadyError as e:
            response = {"not_ready": str(e)}
        except (ValueError, KeyError, TypeError) as e:
            response = {"invalid": f"{type(e).__name__}: {e}"}
        with contextlib.suppress(BrokenPipeError):  # the agent gave up waiting
            self.wfile.write(json.dumps(response).encode() + b"\n")


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path: str, tools: DriveTools) -> None:
        self.tools = tools
        super().__init__(path, _Handler)


def _call(tools: DriveTools, request: dict[str, Any]) -> Reply:
    method = request["method"]
    if method == "observe":
        return tools.observe(request.get("timeout"))
    action = Action(**request["action"])
    if method == "preview":
        return tools.preview(action, bool(request.get("show_view", False)))
    if method == "drive":
        return tools.drive(action, str(request.get("reason", "")), request.get("timeout"))
    raise ValueError(f"unknown method {method!r}")


class BridgeServer:
    """Offers a driving session on a Unix socket. Use it as a context manager.

    Args:
        tools: The session.
        path: Socket path, at most about 100 characters. Only the current user can connect.
    """

    def __init__(self, tools: DriveTools, path: Path) -> None:
        self.path = path
        self._server = _Server(str(path), tools)
        os.chmod(path, 0o600)
        self._thread = threading.Thread(target=self._server.serve_forever, name="planner-mcp-bridge", daemon=True)

    def __enter__(self) -> BridgeServer:
        """Start serving in the background."""
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Stop serving and remove the socket."""
        self._server.shutdown()
        self._server.server_close()
        self.path.unlink()


class BridgeClient:
    """The agent's end of the bridge; offers the same methods as the session.

    Args:
        path: Socket path of the `BridgeServer`.
    """

    def __init__(self, path: Path) -> None:
        self._path = path

    def observe(self, timeout: float | None = None) -> Reply:
        """Return the current situation; see `DrivingSession.observe`."""
        return self._request({"method": "observe", "timeout": timeout})

    def preview(self, action: Action, show_view: bool = False) -> Reply:
        """Plan an action without driving it; see `DrivingSession.preview`."""
        return self._request({"method": "preview", "action": action.to_dict(), "show_view": show_view})

    def drive(self, action: Action, reason: str = "", timeout: float | None = None) -> Reply:
        """Drive an action and return the next situation; see `DrivingSession.drive`."""
        return self._request({"method": "drive", "action": action.to_dict(), "reason": reason, "timeout": timeout})

    def _request(self, request: dict[str, Any]) -> Reply:
        try:
            with socket.socket(socket.AF_UNIX) as connection:
                connection.connect(str(self._path))
                connection.sendall(json.dumps(request).encode() + b"\n")
                with connection.makefile("rb") as stream:
                    line = stream.readline()
        except (FileNotFoundError, ConnectionError):
            line = b""
        if not line:
            return Reply("The simulator has closed the connection. The drive is over.", finished=True)
        response = json.loads(line)
        if "not_ready" in response:
            raise NotReadyError(response["not_ready"])
        if "invalid" in response:
            raise ValueError(response["invalid"])
        return Reply.from_json(response["reply"])
