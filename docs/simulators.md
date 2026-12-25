# Connecting a simulator

The simulator needs to call one method per step and drive the trajectory it returns:

```python
from pathlib import Path

from planner_mcp.agent import AgentConfig, ClaudeCodeAgent
from planner_mcp.bridge import BridgeServer
from planner_mcp.prompts import driver_brief
from planner_mcp.session import DrivingSession

socket = Path("/tmp/drive.sock")
session = DrivingSession(log_dir=Path("logs/decisions"))
config = AgentConfig(["planner-mcp", "serve", "--socket", str(socket)], driver_brief())

with BridgeServer(session, socket), ClaudeCodeAgent(session, config, Path("logs")):
    while not simulator.done:
        frame, cameras = simulator.perceive()
        plan = session.plan(frame, cameras)
        simulator.step(plan.traj)
    session.finish("The drive has ended.")
```

- `frame` is cplan's `PerceptionFrame`: ego state, objects with forecasts, drivable area, lanes and the
  navigation command, in ego coordinates.
- `cameras` is a `CameraImages` with front, front-left and front-right images, or None.
- `plan.traj` holds six waypoints, 0.5 s apart.
- If the simulator does not step every 0.25 s, set `step_seconds`, `decide_every` and `chains` in
  `SessionConfig`.
- `plan` raises `DriveAbortedError` if the agent gave up. Let it end the run, so that an aborted drive is not
  scored as a finished one.

`demo.py` is a complete small example. [examples/hugsim](../examples/hugsim/README.md) connects HUGSIM.

Unix socket paths are limited to about 100 characters. Use a short folder.
