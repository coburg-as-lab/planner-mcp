# Changelog

## 0.1.0

First public version.

- `planner-mcp serve`: the tools `observe`, `preview_action` and `drive` for a running simulator. Three planners,
  turn, speed, firm braking, lane changes, and warnings based on measured motion.
- `planner-mcp demo`: the same tools in a synthetic world that needs no simulator.
- `planner-mcp plan`: one tool that plans a path from A to B around obstacles.
- `ClaudeCodeAgent`: lets Claude Code drive with nothing but these tools.
- HUGSIM example with UniAD as perception.
