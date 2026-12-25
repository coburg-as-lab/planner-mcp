import json
import threading
import time

import pytest

from planner_mcp.actions import Action
from planner_mcp.bridge import BridgeClient, BridgeServer
from planner_mcp.demo import DemoWorld, run_demo
from planner_mcp.messages import DriveAbortedError, NotReadyError, Reply
from planner_mcp.session import DrivingSession, SessionConfig


def in_background(target, *args):
    thread = threading.Thread(target=target, args=args, daemon=True)
    thread.start()
    return thread


def test_reply_survives_json(frame, cameras):
    session = DrivingSession()
    in_background(session.plan, frame, cameras)
    reply = session.observe(60)
    session.finish()
    assert [image.format for image in reply.images] == ["jpeg", "png"]
    assert Reply.from_json(json.loads(json.dumps(reply.to_json()))) == reply


def test_agent_must_look_before_it_drives(frame):
    session = DrivingSession()
    with pytest.raises(NotReadyError):
        session.drive(Action("lattice"))
    in_background(session.plan, frame)
    time.sleep(0.1)
    with pytest.raises(NotReadyError):
        session.preview(Action("lattice"))
    session.observe(60)
    assert session.preview(Action("lattice", speed="slow"), show_view=True).images
    session.finish()


def test_no_decision_in_time_aborts_the_drive(frame):
    session = DrivingSession(SessionConfig(decision_timeout=0.1))
    with pytest.raises(DriveAbortedError, match="no decision within"):
        session.plan(frame)
    assert session.observe().finished


def test_observe_times_out_without_a_simulator():
    with pytest.raises(NotReadyError, match="no decision is due"):
        DrivingSession().observe(0.05)


def test_action_is_held_between_decisions(frame, tmp_path):
    session = DrivingSession(log_dir=tmp_path)
    infos = []

    def simulate():
        infos.extend(session.plan(frame).info["planner_mcp"]["action"]["speed"] for _ in range(5))
        session.finish()

    simulator = in_background(simulate)
    session.observe(60)
    reply = session.drive(Action("lattice", speed="slow"), "x" * 400, 60)
    assert "(decision 1)" in reply.text
    assert session.drive(Action("lattice", speed="fast"), "", 60).finished
    simulator.join(60)
    assert infos == ["slow"] * 4 + ["fast"]
    record = json.loads((tmp_path / "0000.json").read_text())
    assert record["action"]["speed"] == "slow"
    assert len(record["reason"]) == 300


def test_full_drive_through_the_bridge(tmp_path):
    session = DrivingSession()
    with BridgeServer(session, tmp_path / "drive.sock"):
        client = BridgeClient(tmp_path / "drive.sock")
        world = DemoWorld(route_length=20.0)
        simulator = in_background(run_demo, session, world)
        reply = client.observe(60)
        assert client.preview(Action("lattice", lane="change_left")).text.startswith("X: lattice")
        while not reply.finished:
            reply = client.drive(Action("lattice", speed="slow"), "", 60)
        simulator.join(60)
    assert "route completed" in reply.text
    assert client.observe().finished, "a closed bridge means that the drive is over"


def test_bridge_reports_mistakes(tmp_path):
    with BridgeServer(DrivingSession(), tmp_path / "drive.sock"):
        client = BridgeClient(tmp_path / "drive.sock")
        with pytest.raises(NotReadyError):
            client.drive(Action("lattice"))
        with pytest.raises(ValueError, match="unknown method"):
            client._request({"method": "fly", "action": {"planner": "lattice"}})
