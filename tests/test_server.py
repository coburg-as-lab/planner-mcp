"""The MCP server, through a real MCP client: in-process and as a subprocess on stdio."""

import asyncio
import sys
import threading

import pytest
from mcp import Client, StdioServerParameters

from planner_mcp.demo import DemoWorld, run_demo
from planner_mcp.server import create_server, driver_brief
from planner_mcp.session import DrivingSession

DRIVE = {"planner": "lattice", "turn": "auto", "speed": "slow", "lane": "keep", "reason": "test"}


@pytest.fixture
def server():
    session = DrivingSession()
    threading.Thread(target=run_demo, args=(session, DemoWorld(route_length=20.0)), daemon=True).start()
    yield create_server(session)
    session.finish()


def test_tools_and_schema(server):
    async def check():
        async with Client(server) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            assert set(tools) == {"observe", "preview_action", "drive"}
            schema = tools["drive"].input_schema
            assert set(schema["required"]) == {"planner", "turn", "speed", "lane", "reason"}
            assert schema["properties"]["speed"]["enum"][-1] == "brake"
            prompt = await client.get_prompt("driver_brief")
            assert prompt.messages[0].content.text == driver_brief()

    asyncio.run(check())


def test_drive_to_the_end(server):
    async def check():
        async with Client(server) as client:
            early = await client.call_tool("drive", DRIVE)
            assert early.is_error
            assert "call observe first" in early.content[0].text
            result = await client.call_tool("observe")
            assert [block.type for block in result.content] == ["text", "image"]
            assert result.content[1].mime_type == "image/png"
            wrong = await client.call_tool("preview_action", {"planner": "teleport"})
            assert wrong.is_error
            preview = await client.call_tool("preview_action", {"planner": "lattice", "show_view": True})
            assert preview.content[0].text.startswith("X: lattice / auto / auto")
            for _ in range(40):
                result = await client.call_tool("drive", DRIVE)
                assert not result.is_error, result.content
                if "ended" in result.content[0].text:
                    break
            assert "route completed" in result.content[0].text

    asyncio.run(check())


def test_demo_command_on_stdio():
    async def check():
        parameters = StdioServerParameters(command=sys.executable, args=["-m", "planner_mcp", "demo"])
        async with Client(parameters) as client:
            result = await client.call_tool("observe")
            assert "Navigation command: STRAIGHT" in result.content[0].text

    asyncio.run(check())
