"""What the simulator side sends to the agent side. Pure Python, no planning stack needed."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Any, Protocol

from .actions import Action


@dataclass(frozen=True)
class ImageData:
    """An encoded image; `format` is `png` or `jpeg`."""

    data: bytes
    format: str


@dataclass(frozen=True)
class Reply:
    """Text and images for the agent.

    Attributes:
        text: What the agent reads.
        images: Images in the order in which the text refers to them.
        finished: True if the drive is over and no further decision is possible.
    """

    text: str
    images: list[ImageData] = field(default_factory=list)
    finished: bool = False

    def to_json(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary."""
        images = [{"format": i.format, "data": base64.b64encode(i.data).decode()} for i in self.images]
        return {"text": self.text, "images": images, "finished": self.finished}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Reply:
        """Rebuild a reply from `to_json`."""
        images = [ImageData(base64.b64decode(i["data"]), i["format"]) for i in data["images"]]
        return cls(data["text"], images, data["finished"])


class DriveTools(Protocol):
    """What the agent can do. Implemented by `DrivingSession` and, over a socket, by `BridgeClient`."""

    def observe(self, timeout: float | None = None) -> Reply:
        """Return the current situation."""
        ...

    def preview(self, action: Action, show_view: bool = False) -> Reply:
        """Plan an action without driving it."""
        ...

    def drive(self, action: Action, reason: str = "", timeout: float | None = None) -> Reply:
        """Drive an action and return the next situation."""
        ...


class NotReadyError(RuntimeError):
    """The agent asked for something that needs a current observation first."""


class DriveAbortedError(RuntimeError):
    """The drive was given up, for example because the agent stopped answering."""
