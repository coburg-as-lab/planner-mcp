# Architecture

```
simulator process (Python >= 3.9, cplan)                 agent side (Python >= 3.10, MCP SDK)

simulator loop ── plan(frame, cameras) ──► DrivingSession
                                             │  ▲
                                       BridgeServer ◄── Unix socket ──► BridgeClient
                                                                            │
                                                                        MCP server ◄── stdio ──► Claude Code
```

There are two processes because they have conflicting needs: perception models often pin an old Python,
while the MCP SDK needs 3.10. Everything that computes something stays in the simulator process. The MCP
server only checks arguments and passes text and images on. If one environment can hold both, no socket is
needed: `create_server(session)` accepts a `DrivingSession` directly, as `planner-mcp demo` does.

| Module | Content |
|---|---|
| `actions.py` | the action space |
| `planning.py`, `turn.py`, `brake.py`, `lane.py` | from an action to a trajectory |
| `motion.py` | warnings from measured motion |
| `describe.py`, `render.py` | text and images of an observation |
| `session.py` | one drive: meeting point of simulator and agent, and the logs |
| `bridge.py` | the socket |
| `server.py` | the MCP tools |
| `agent.py` | runs Claude Code headless |
| `demo.py` | the synthetic world |
| `open_space.py`, `path_server.py` | the simple server with `plan_path`, independent of the rest |

## One decision

1. The simulator calls `session.plan(frame, cameras)` at every step (0.25 s). At every fourth step, the
   session previews the candidates, builds the observation and blocks.
2. The agent's `observe` or `drive` call returns this observation.
3. The agent calls `drive`. The simulator thread continues with the new action, and the agent's call blocks
   until the next decision step.

Simulated time stands still while the agent thinks, so its latency does not affect the drive.

## Who may do what

`ClaudeCodeAgent` starts Claude Code with the three MCP tools and nothing else: no built-in tools, no files,
no user settings, no project instructions. A drive is aborted, not silently continued, if

- a model other than the requested one answers,
- Claude stops driving four times in a row without a decision, or
- a usage limit would take too long to reset (5.5 h by default; shorter waits are sat out).

The socket is reachable by every process of the same user. It accepts only the three calls above.

## Logs

`DrivingSession(log_dir=...)` writes `NNNN.json` per decision (text, facts of all candidates, extra previews,
action, reason, model, timing) and the two images next to it. `ClaudeCodeAgent` writes Claude's event stream
to `claude_events.jsonl`.
