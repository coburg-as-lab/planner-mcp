"""Classical motion planners as MCP tools for a driving agent.

The package has two halves that may run in different processes and Python versions:

* the simulator side: `planner_mcp.session.DrivingSession` holds the planners, builds the
  observations and waits for the agent's decisions (needs cplan);
* the agent side: `planner_mcp.server` offers them as MCP tools (needs the MCP SDK).

`planner_mcp.bridge` connects the two over a local Unix socket.
"""

__version__ = "0.1.0"
