"""An agent without a model: repeats the logged decisions of a finished drive through the MCP server.

python replay_agent.py <folder with NNNN.json> <MCP server command...>
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters


async def replay(decisions: list[dict[str, str]], server: list[str]) -> None:
    """Drive with the given decisions; the last one is repeated if the drive goes on."""
    async with Client(StdioServerParameters(command=server[0], args=server[1:])) as client:
        result = await client.call_tool("observe")
        count = 0
        # an observation starts with the time; the message that ends a drive does not
        while not result.is_error and result.content[0].text.startswith("Time "):
            result = await client.call_tool("drive", decisions[min(count, len(decisions) - 1)])
            count += 1
        print(f"{count} decisions, {len(decisions)} logged; last message: {result.content[0].text}")


def main() -> None:
    """Read the decisions and drive."""
    records = [json.loads(path.read_text()) for path in sorted(Path(sys.argv[1]).glob("[0-9]*.json"))]
    decisions = [{"lane": "keep", **record["action"], "reason": record.get("reason") or ""} for record in records]
    asyncio.run(replay(decisions, sys.argv[2:]))


if __name__ == "__main__":
    main()
