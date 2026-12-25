"""Prompts for driving agents."""

from __future__ import annotations

from pathlib import Path


def driver_brief() -> str:
    """Return the system prompt for a driving agent."""
    return Path(__file__).with_name("driver_brief.md").read_text(encoding="utf-8")
