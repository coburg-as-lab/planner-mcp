"""A small MCP server with one stateless tool: a path from A to B. Needs no simulator.

planner-mcp plan
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .open_space import Obstacle, Path, SearchName
from .open_space import plan_path as search_path

mcp = MCPServer("planner")


@mcp.tool()
def plan_path(
    start: tuple[float, float],
    goal: tuple[float, float],
    planner: SearchName = "hybrid_astar",
    obstacles: list[Obstacle] | None = None,
    steps: int = 10,
) -> Path:
    """Plan a path for a car from start to goal around standing obstacles. All values in metres.

    The goal must be 5 to 45 m away. Check the result: `reached` must be true and `min_gap` positive or null,
    otherwise try the other planner or go via a point in between.
    """
    try:
        return search_path(start, goal, planner, obstacles or (), steps)
    except ValueError as e:
        raise ToolError(str(e)) from e
