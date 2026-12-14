"""The cover hold starts the e-nose smell over TCP."""

import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "firmware" / "enose_trigger"))

from enose_trigger import TriggerServer, parse_frame  # noqa: E402

from app.main import create_app
from test_arm import client_for, fast_config, wait_mission


def test_a_twelve_bit_frame_is_scaled_like_the_livestock_firmware():
    assert parse_frame("400 800 1200 1600 2000 2400 2800 3200") == [
        400,
        800,
        1200,
        1600,
        2000,
        2400,
        2800,
        3200,
    ]
    scaled = parse_frame("400 800 1200 1600 2000 2400 2800 3200", adc_bits=12)
    assert scaled == [100, 200, 300, 400, 500, 600, 700, 800]


def test_the_cover_hold_triggers_the_enose_over_tcp():
    def read_frame():
        return [1, 2, 3, 4, 5, 6, 7, 8]

    server = TriggerServer("127.0.0.1", 0, read_frame, poll_s=0.05)
    server.start()
    try:
        cfg = fast_config()
        cfg.enose_mode = "hardware"
        cfg.enose_base_url = f"tcp://127.0.0.1:{server.port}"
        cfg.sample_hold_s = 0.2
        with client_for(cfg) as client:
            client.post("/api/command", json={"text": "Grab the orange fruit and smell it."})
            client.post("/api/run")
            state = wait_mission(client, timeout=20)
        assert state["mission"]["status"] == "complete"
        text = " ".join(item["message"] for item in state["mission"]["timeline"])
        assert "Triggered the e-nose" in text
        assert "tcp://127.0.0.1:" in text
        assert "R0 1.00" in text
        assert "R7 8.00" in text
        assert server.commands == ["baseline", "trigger", "cleanup"]
        assert "clean-air baseline" in text.lower()
        assert "cleaning the e-nose" in text.lower()
        assert state["robot"]["angles"]["cylinder"] == 73
        fruit = next(item for item in state["observation"]["items"] if item["id"] == "orange_fruit")
        assert fruit["held"] is False
    finally:
        server.close()


def test_the_console_status_uses_the_same_words_as_the_enose_screen():
    from app.enose import console_view

    idle = console_view(
        {
            "state": "idle",
            "valve": False,
            "pump": 0,
            "phase": "",
            "phase_countdown": "00:00",
            "prepare": {"running": False, "complete": True},
        },
        {"s1": 1.25, "s2": 2, "s3": 3, "s4": 4, "s5": 5, "s6": 6, "s7": 7, "s8": 8.2},
    )
    assert idle["reachable"] is True
    assert idle["state"] == "IDLE"
    assert idle["pump"] == 0
    assert idle["valve"] == "CLOSE"
    assert idle["channels"][0] == 1.25
    assert len(idle["channels"]) == 8
    smelling = console_view(
        {"state": "idle", "valve": True, "pump": 50, "phase": "sampling", "phase_countdown": "00:07"},
        None,
    )
    assert smelling["valve"] == "OPEN"
    assert smelling["phase"] == "Smell"
    assert smelling["pump"] == 50
    assert console_view(None, None)["reachable"] is False


def test_the_dashboard_can_choose_an_enose_address(monkeypatch):
    from app.enose import enose_tcp_url, reset_enose_scan

    assert enose_tcp_url("192.168.1.166") == "tcp://192.168.1.166:8091"
    reset_enose_scan()
    monkeypatch.setattr("app.ollama.local_ipv4_targets", lambda: ["192.168.1.166", "10.0.0.9"])
    monkeypatch.setattr(
        "app.enose.probe_enose",
        lambda ip, port=8091: {"ip": ip, "base_url": f"tcp://{ip}:{port}"} if ip == "192.168.1.166" else None,
    )
    with client_for() as client:
        started = client.get("/api/enose/scan", params={"refresh": True}).json()
        assert started["scanning"] is True
        deadline = time.time() + 3
        found = started
        while time.time() < deadline:
            found = client.get("/api/enose/scan").json()
            if not found["scanning"]:
                break
            time.sleep(0.02)
        assert found["hosts"] == [{"ip": "192.168.1.166", "base_url": "tcp://192.168.1.166:8091"}]
        saved = client.post(
            "/api/settings",
            json={"enose_mode": "hardware", "enose_base_url": "tcp://192.168.1.166:8091"},
        ).json()
        assert saved["settings"]["enose_base_url"] == "tcp://192.168.1.166:8091"
        assert saved["settings"]["enose_mode"] == "hardware"
    reset_enose_scan()


def test_a_missing_trigger_listener_is_reported_and_does_not_invent_a_smell():
    cfg = fast_config()
    cfg.enose_mode = "hardware"
    cfg.enose_base_url = "tcp://127.0.0.1:1"
    cfg.enose_timeout_s = 0.3
    cfg.sample_hold_s = 0.05
    app = create_app(cfg)
    with TestClient(app) as client:
        client.post("/api/command", json={"text": "Grab the orange fruit and smell it."})
        client.post("/api/run")
        state = wait_mission(client, timeout=20)
    text = " ".join(item["message"] for item in state["mission"]["timeline"])
    assert state["mission"]["status"] == "complete"
    assert "did not answer" in text
    assert "Saved the smell" not in text
