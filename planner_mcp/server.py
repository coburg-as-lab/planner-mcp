"""The MCP server: `observe`, `preview_action` and `drive`.

This module needs the MCP SDK (`pip install planner-mcp[server]`) but not the planning stack.
"""

from __future__ import annotations

import functools
from typing import Annotated, Any, Callable, TypeVar

import anyio.to_thread
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from . import __version__
from .actions import Action, Lane, PlannerName, Speed, Turn
from .messages import DriveTools, NotReadyError, Reply
from .prompts import driver_brief

INSTRUCTIONS = """\
You drive a simulated car. Call `observe` to see the situation, then call `drive` once per decision; it \
returns the next situation. `preview_action` tries an action without driving it. The prompt `driver_brief` \
explains the images, the action space and how driving is judged."""

T = TypeVar("T")

PlannerArg = Annotated[PlannerName, Field(description="Planner that turns the decision into a trajectory.")]
TurnArg = Annotated[Turn, Field(description="Heading change over the next 40 m; auto = the planner's choice.")]
SpeedArg = Annotated[Speed, Field(description="Desired speed; brake = 3 m/s^2 to standstill.")]
LaneArg = Annotated[Lane, Field(description="keep, or shift 2 m (half_*) or 3.5 m (change_*) to the side.")]


def create_server(tools: DriveTools) -> MCPServer:
    """Build the MCP server for one drive.

    Args:
        tools: The driving session, local or behind a bridge.
    """
    server: MCPServer = MCPServer(name="planner-mcp", version=__version__, instructions=INSTRUCTIONS)

    @server.tool(structured_output=False, annotations=ToolAnnotations(read_only_hint=True))
    async def observe() -> list[Any]:
        """Get the current situation: text with previews of candidate plans, camera images, bird's-eye view.

        Needed once at the start; afterwards `drive` returns the next situation.
        """
        return _content(await _in_thread(tools.observe))

    @server.tool(structured_output=False, annotations=ToolAnnotations(read_only_hint=True))
    async def preview_action(
        planner: PlannerArg,
        turn: TurnArg = "auto",
        speed: SpeedArg = "auto",
        lane: LaneArg = "keep",
        show_view: Annotated[bool, Field(description="Also draw the plan in a bird's-eye view.")] = False,
    ) -> list[Any]:
        """Plan an action without driving it, e.g. a combination that the observation does not list.

        Returns the same facts as the observation's candidates. Simulated time does not advance.
        """
        action = Action(planner, turn, speed, lane)
        return _content(await _in_thread(functools.partial(tools.preview, action, show_view)))

    @server.tool(
        structured_output=False,
        annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False),
    )
    async def drive(
        planner: PlannerArg,
        turn: TurnArg,
        speed: SpeedArg,
        lane: LaneArg,
        reason: Annotated[str, Field(description="Why, in at most 20 words.")],
    ) -> list[Any]:
        """Drive an action for one second of simulated time and get the next situation.

        Call it once per situation, until it reports that the drive has ended.
        """
        action = Action(planner, turn, speed, lane)
        return _content(await _in_thread(functools.partial(tools.drive, action, reason)))

    server.prompt(name="driver_brief", description="System prompt for a driving agent.")(driver_brief)
    return server


async def _in_thread(call: Callable[[], T]) -> T:
    try:
        return await anyio.to_thread.run_sync(call, abandon_on_cancel=True)
    except NotReadyError as e:
        raise ToolError(str(e)) from e


def _content(reply: Reply) -> list[Any]:
    return [reply.text, *(Image(data=image.data, format=image.format) for image in reply.images)]
