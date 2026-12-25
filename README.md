# planner-mcp

Classical motion planners as [MCP](https://modelcontextprotocol.io) tools. A language model such as Claude
drives a simulated car: once per second it looks at the cameras and a bird's-eye view and chooses a planner,
a turn, a speed and a lane. The planner turns that choice into a trajectory. The model is not trained for it.

![Claude passes an oncoming car that turns into its lane](docs/assets/teaser.webp)

*Claude Opus 5.6 drives in the simulator [HUGSIM](https://github.com/hyzhou404/HUGSIM) (PandaSet scene
`053_extreme_00`, played at simulated speed; the simulation waits while Claude thinks). An oncoming car turns into
its lane; Claude passes on the left and returns. Right: the plan of the classical planner (blue) and the other car
(red). Below: the action Claude chose and its reason.*

On all 436 HUGSIM scenarios, Claude Opus 5.6 reaches an HD-Score of 58.6 with these tools; hybrid A*
without a model reaches 40.4. See the [evaluation](docs/evaluation.md).

## Install

Linux, Python 3.10 or 3.11. The planners come from [cplan](https://github.com/coburg-as-lab/cplan), our library
of classical motion planners, which is not on PyPI:

```bash
pip install git+https://github.com/coburg-as-lab/cplan
git clone https://github.com/coburg-as-lab/planner-mcp && cd planner-mcp
pip install -e ".[planning,server]"
```

With Python 3.9 everything except the MCP server works. A simulator that needs an old Python can therefore run
in its own environment, see [Architecture](docs/architecture.md).

## Try it without a simulator

[`.mcp.json`](.mcp.json) defines two servers. [Claude Code](https://code.claude.com/docs) finds it when
started in this folder; other MCP clients can start the commands on stdio.

**`planner-mcp plan`** has one tool, `plan_path`: a path for a car from A to B around obstacles.

```bash
claude -p "Plan a path from (0,0) to (40,0) around an obstacle of radius 2 at (20,0)" \
  --tools "" --strict-mcp-config --mcp-config ./.mcp.json --allowedTools "mcp__planner__*"
```

**`planner-mcp demo`** lets the model drive on a straight road with a parked and an oncoming car. Start
`claude` and ask: *"Use the planner-demo tools to drive until the drive has ended."*

## Driving tools

A simulator is connected with `planner-mcp serve`; the demo has the same tools.

| Tool | What it does |
|---|---|
| `observe` | returns the current situation: images, text, and previews of candidate plans |
| `drive` | drives an action for one second and returns the next situation |
| `preview_action` | shows what an action would do, without driving it |

An action is `planner` × `turn` × `speed` × `lane`, for example
`rrt_star_optim`, `auto`, `slow`, `half_left`. See [Tools and action space](docs/tools.md).

## Documentation

- [Tools and action space](docs/tools.md)
- [Architecture](docs/architecture.md): processes, threads, isolation of the agent, logs
- [Connecting a simulator](docs/simulators.md)
- [HUGSIM example](examples/hugsim/README.md): closed-loop driving with UniAD as perception
- [Evaluation](docs/evaluation.md): how well Claude drives with these tools
- [Contributing](CONTRIBUTING.md)

## Limits

- For research in simulation. Simulated time stands still while the model thinks; a decision takes several
  seconds, so this cannot drive a real car.
- The planners expect a perception frame with objects, forecasts and a drivable area. The quality of the
  drive depends on that perception.

## License

MIT, see [LICENSE](LICENSE). Two files of the HUGSIM example adapt Apache-2.0 code from UniAD, see
[its README](examples/hugsim/README.md#licenses).
