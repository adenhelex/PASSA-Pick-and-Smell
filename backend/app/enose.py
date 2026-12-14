"""Mock and hardware MUI E-nose adapter.

Mock readings are always labeled as synthetic. An unavailable adapter does not
invent a smell.
"""

from __future__ import annotations

import base64
import ipaddress
import json
import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import httpx

from app.config import Config

PATTERNS = {
    "orange_fruit": [1.22, 0.81, 1.15, 1.48, 0.64, 0.91, 1.33, 0.77],
    "orange_cup": [1.05, 0.97, 1.40, 0.92, 1.18, 0.73, 0.88, 1.26],
    "blue_cup": [0.88, 1.33, 1.02, 1.11, 0.79, 1.21, 0.95, 1.08],
    "green_block": [1.10, 1.10, 0.75, 1.25, 0.98, 0.84, 1.16, 0.91],
    "red_block": [0.96, 1.18, 1.07, 0.84, 1.29, 0.77, 1.02, 1.14],
}
_LABELS = ("R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7")
_PHASE_NAMES = {
    "baseline": "Clean air",
    "reference": "Clean air",
    "sampling": "Smell",
    "sample": "Smell",
    "cleanup": "Clean",
    "clearing": "Clean",
}


def _read_line(sock: socket.socket, timeout: float) -> str:
    sock.settimeout(max(0.2, float(timeout)))
    buf = b""
    while b"\n" not in buf:
        chunk = sock.recv(256)
        if not chunk:
            break
        buf += chunk
        if len(buf) > 8192:
            break
    line, _, _ = buf.partition(b"\n")
    return line.decode("utf-8", errors="replace").strip()


def _channels_from_done(line: str) -> list[float] | None:
    values: dict[str, float] = {}
    for token in line.split()[1:]:
        if "=" not in token:
            continue
        name, _, raw = token.partition("=")
        try:
            values[name.upper()] = float(raw)
        except ValueError:
            continue
    if not all(name in values for name in _LABELS):
        return None
    return eight_channels(values)


def eight_channels(value) -> list[float] | None:
    """Pull R0–R7 out of a list or a dict. Missing sensors stay at 0."""
    nums: list[float] = []
    if isinstance(value, dict):
        labeled = []
        for name in _LABELS:
            if name in value or name.lower() in value:
                labeled.append(value.get(name, value.get(name.lower())))
        if len(labeled) == 8:
            nums = labeled
        elif isinstance(value.get("channels"), list):
            nums = value["channels"]
        else:
            return None
    elif isinstance(value, list):
        nums = value
    else:
        return None
    out: list[float] = []
    for item in nums:
        try:
            out.append(float(item))
        except (TypeError, ValueError):
            out.append(0.0)
    out = (out + [0.0] * 8)[:8]
    return [round(item, 4) for item in out]


class ENose:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.mode = cfg.enose_mode
        self.base_url = cfg.enose_base_url
        self.timeout_s = cfg.enose_timeout_s
        self.last_error = ""
        self.connected = cfg.enose_mode == "hardware"
        self._smell_sock: socket.socket | None = None
        self._smell_seconds = 0.0
        self._console = ConsoleWatch()

    def export(self) -> dict:
        if self.mode == "mock":
            detail = "Mock adapter. Every reading is synthetic."
            connected = False
        elif self.mode == "unavailable":
            detail = "Not connected."
            connected = False
        else:
            if self.uses_tcp():
                detail = self.last_error or f"TCP smell trigger at {self.base_url}."
            else:
                detail = self.last_error or "Hardware adapter configured."
            connected = self.connected and not self.last_error
        console = None
        if self.mode == "hardware" and self.uses_tcp():
            address = self._tcp_address()
            if address is not None:
                self._console.follow(address[0])
                console = self._console.view()
        return {
            "mode": self.mode,
            "connected": connected,
            "base_url": self.base_url,
            "detail": detail,
            "console": console,
        }

    def baseline(self, cancel, immediate: bool = False) -> dict:
        if self.mode == "unavailable":
            return self._unavailable()
        if self.mode == "mock":
            if not immediate:
                self._wait(cancel)
            return {
                "ok": True,
                "source": "mock",
                "stage": "baseline",
                "channels": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                "detail": "Mock E-nose baseline (not a real measurement): R0–R7 held at 1.00.",
            }
        return self._hardware("baseline", {})

    def sample(self, object_id: str, object_name: str, cancel, immediate: bool = False) -> dict:
        if self.mode == "unavailable":
            return self._unavailable()
        if self.mode == "mock":
            if not immediate:
                self._wait(cancel)
            channels = eight_channels(PATTERNS.get(object_id, [1.1, 1.0, 0.9, 1.2, 1.0, 1.0, 1.0, 1.0]))
            text = ", ".join(f"R{index} {value:.2f}" for index, value in enumerate(channels or []))
            return {
                "ok": True,
                "source": "mock",
                "stage": "sample",
                "channels": channels,
                "detail": (
                    f"Mock E-nose result (not a real measurement): synthetic pattern for "
                    f"the {object_name}: {text}."
                ),
            }
        return self._hardware("sample", {"object": object_name})

    def purge(self, cancel, immediate: bool = False) -> dict:
        if self.mode == "unavailable":
            return self._unavailable()
        if self.mode == "mock":
            if not immediate:
                self._wait(cancel)
            return {
                "ok": True,
                "source": "mock",
                "stage": "purge",
                "detail": "Mock E-nose purge (not a real measurement): channels returned to baseline.",
            }
        return self._hardware("purge", {})

    def uses_tcp(self) -> bool:
        return self._tcp_address() is not None

    def begin_stage(self, stage: str, seconds: float, object_name: str, cancel) -> dict:
        """Start one smell stage. baseline and cleanup use those words; sample sends trigger."""
        command = {"baseline": "baseline", "sample": "trigger", "cleanup": "cleanup"}.get(stage, stage)
        self.cancel_trigger()
        if cancel is not None and cancel.is_set():
            return {"ok": False, "source": "hardware", "detail": "Stop cancelled the e-nose trigger."}
        address = self._tcp_address()
        if address is None:
            return {
                "ok": False,
                "source": "hardware",
                "detail": "The e-nose address is not a tcp://host:port trigger.",
            }
        host, port = address
        try:
            sock = socket.create_connection((host, port), timeout=self.timeout_s)
            sock.sendall(f"{command} {float(seconds):.3f} {object_name}\n".encode())
            line = _read_line(sock, self.timeout_s)
        except OSError as exc:
            self.connected = False
            self.last_error = str(exc)
            return {
                "ok": False,
                "source": "hardware",
                "detail": f"The e-nose trigger at {self.base_url} did not answer. {exc}",
            }
        if not line.upper().startswith("OK"):
            sock.close()
            self.connected = False
            self.last_error = line or "no reply"
            return {
                "ok": False,
                "source": "hardware",
                "detail": line or f"The e-nose at {self.base_url} refused the smell trigger.",
            }
        self._smell_sock = sock
        self._smell_seconds = max(0.0, float(seconds))
        self.connected = True
        self.last_error = ""
        return {
            "ok": True,
            "source": "hardware",
            "detail": f"Triggered the e-nose {command} at {self.base_url} for {float(seconds):g} s.",
        }

    def begin_trigger(self, seconds: float, object_name: str, cancel) -> dict:
        """Tell the e-nose to start the sample. The cover hold runs while it samples."""
        return self.begin_stage("sample", seconds, object_name, cancel)

    def finish_trigger(self, cancel) -> dict:
        """Read the DONE line from the trigger started by begin_trigger."""
        sock = self._smell_sock
        seconds = self._smell_seconds
        self._smell_sock = None
        if sock is None:
            return {
                "ok": False,
                "source": "hardware",
                "detail": "The e-nose trigger was not started.",
            }
        if cancel is not None and cancel.is_set():
            self._close_smell(sock, tell_stop=True)
            return {"ok": False, "source": "hardware", "detail": "Stop cancelled the e-nose trigger."}
        try:
            line = _read_line(sock, seconds + self.timeout_s)
        except OSError as exc:
            self.connected = False
            self.last_error = str(exc)
            return {
                "ok": False,
                "source": "hardware",
                "detail": f"The e-nose trigger ended before a reading arrived. {exc}",
            }
        finally:
            self._close_smell(sock, tell_stop=False)
        if not line.upper().startswith("DONE"):
            self.connected = False
            self.last_error = line or "no reading"
            return {
                "ok": False,
                "source": "hardware",
                "detail": line or "The e-nose closed the smell trigger without a reading.",
            }
        channels = _channels_from_done(line)
        if channels is None:
            return {
                "ok": False,
                "source": "hardware",
                "detail": f"The e-nose reply had no R0–R7 reading. {line}",
            }
        self.connected = True
        self.last_error = ""
        text = ", ".join(f"R{index} {value:.2f}" for index, value in enumerate(channels))
        return {
            "ok": True,
            "source": "hardware",
            "stage": "sample",
            "channels": channels,
            "detail": f"E-nose smell over TCP: {text}.",
        }

    def cancel_trigger(self) -> None:
        sock = self._smell_sock
        self._smell_sock = None
        if sock is not None:
            self._close_smell(sock, tell_stop=True)

    def _close_smell(self, sock: socket.socket, tell_stop: bool) -> None:
        try:
            if tell_stop:
                sock.sendall(b"stop\n")
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass

    def _tcp_address(self) -> tuple[str, int] | None:
        raw = (self.base_url or "").strip()
        if not raw.lower().startswith("tcp://"):
            return None
        parsed = urlparse(raw)
        host = parsed.hostname
        port = parsed.port
        if not host or port is None:
            return None
        return host, int(port)

    def _unavailable(self) -> dict:
        return {
            "ok": False,
            "source": "unavailable",
            "detail": "Sampling could not be performed. The MUI E-nose is not connected.",
        }

    def _wait(self, cancel) -> None:
        deadline = time.time() + self.cfg.enose_step_s
        while time.time() < deadline:
            if cancel.is_set():
                return
            time.sleep(0.02)

    def _hardware(self, stage: str, payload: dict) -> dict:
        url = self.base_url.rstrip("/") + "/" + stage
        try:
            response = httpx.post(url, json=payload, timeout=self.timeout_s)
            response.raise_for_status()
            body = response.json()
        except Exception as exc:
            self.connected = False
            self.last_error = str(exc)
            return {
                "ok": False,
                "source": "hardware",
                "detail": f"Sampling could not be performed. The MUI E-nose adapter did not respond ({stage}).",
            }
        self.connected = True
        self.last_error = ""
        detail = body.get("detail") or f"E-nose {stage} completed."
        reading = {"ok": True, "source": "hardware", "stage": stage, "detail": detail, "raw": body}
        channels = eight_channels(body)
        if channels is not None:
            reading["channels"] = channels
        return reading


_SCAN_LOCK = threading.Lock()
_enose_hosts: list[dict] = []
_enose_scanning = False
_enose_error = ""


def enose_tcp_url(ip: str, port: int = 8091) -> str:
    """tcp:// address the arm uses for one e-nose."""
    text = (ip or "").strip()
    if text.lower().startswith("tcp://"):
        parsed = urlparse(text)
        host = parsed.hostname or "127.0.0.1"
        return f"tcp://{host}:{parsed.port or port}"
    host = text.split(":")[0] if text else "127.0.0.1"
    return f"tcp://{host}:{port}"


def probe_enose(ip: str, port: int = 8091) -> dict | None:
    """An address is an e-nose when it answers the smell-command greeting."""
    sock = socket.socket()
    sock.settimeout(0.35)
    try:
        sock.connect((ip, port))
        sock.sendall(b"ping\n")
        sock.settimeout(0.6)
        data = sock.recv(160)
    except OSError:
        return None
    finally:
        sock.close()
    text = data.decode("utf-8", errors="replace").lower()
    if "baseline" not in text and not text.startswith("err"):
        return None
    return {"ip": ip, "base_url": f"tcp://{ip}:{port}"}


def discover_enose_hosts() -> list[dict]:
    from app.ollama import local_ipv4_targets

    targets = local_ipv4_targets()
    found = []
    workers = min(64, max(1, len(targets)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(probe_enose, targets):
            if result is not None:
                found.append(result)
    found.sort(key=lambda item: ipaddress.IPv4Address(item["ip"]))
    return found


def scan_enose(refresh: bool = False) -> dict:
    """Return e-nose addresses found so far. The first call, and refresh, start a scan."""
    global _enose_scanning, _enose_error
    with _SCAN_LOCK:
        start = (refresh or (not _enose_hosts and not _enose_scanning and not _enose_error)) and not _enose_scanning
        if start:
            _enose_scanning = True
            _enose_error = ""
            threading.Thread(target=_scan_enose, name="enose-scan", daemon=True).start()
        return {"scanning": _enose_scanning, "hosts": list(_enose_hosts), "error": _enose_error}


def reset_enose_scan() -> None:
    global _enose_hosts, _enose_scanning, _enose_error
    with _SCAN_LOCK:
        _enose_hosts = []
        _enose_scanning = False
        _enose_error = ""


def _scan_enose() -> None:
    global _enose_hosts, _enose_scanning, _enose_error
    try:
        found = discover_enose_hosts()
        error = "" if found else "No e-nose answered on this network."
    except Exception as exc:
        found = []
        error = f"The e-nose scan failed. {exc.__class__.__name__}"
    with _SCAN_LOCK:
        _enose_hosts = found
        _enose_error = error
        _enose_scanning = False


def console_view(status: dict | None, sensors: dict | None, error: str = "") -> dict:
    """The same words the e-nose console uses: IDLE, pump percent, OPEN or CLOSE."""
    if not status:
        return {
            "reachable": False,
            "state": "",
            "pump": None,
            "valve": "",
            "phase": "",
            "phase_time": "",
            "warmup": "",
            "channels": [],
            "detail": error or "The e-nose console did not answer.",
        }
    phase = str(status.get("phase") or "")
    prepare = status.get("prepare") if isinstance(status.get("prepare"), dict) else {}
    warmup = ""
    if prepare and prepare.get("running") and not prepare.get("complete"):
        left = str(prepare.get("remaining_mmss") or "").strip()
        warmup = f"Warming up {left}".strip()
    channels: list[float] = []
    if isinstance(sensors, dict):
        try:
            channels = [round(float(sensors[f"s{index}"]), 2) for index in range(1, 9)]
        except (KeyError, TypeError, ValueError):
            channels = []
    try:
        pump = int(status.get("pump") or 0)
    except (TypeError, ValueError):
        pump = 0
    return {
        "reachable": True,
        "state": str(status.get("state") or "idle").upper(),
        "pump": pump,
        "valve": "OPEN" if status.get("valve") else "CLOSE",
        "phase": _PHASE_NAMES.get(phase, phase),
        "phase_time": str(status.get("phase_countdown") or "00:00"),
        "warmup": warmup,
        "channels": channels,
        "detail": "",
    }


def _ws_payload(sock: socket.socket, buffered: bytes) -> bytes | None:
    data = buffered
    while True:
        while len(data) < 2:
            chunk = sock.recv(4096)
            if not chunk:
                return None
            data += chunk
        opcode = data[0] & 0x0F
        header = 2
        length = data[1] & 0x7F
        if length == 126:
            header = 4
        elif length == 127:
            header = 10
        while len(data) < header:
            chunk = sock.recv(4096)
            if not chunk:
                return None
            data += chunk
        if length == 126:
            length = int.from_bytes(data[2:4], "big")
        elif length == 127:
            length = int.from_bytes(data[2:10], "big")
        if length > 1_000_000:
            return None
        while len(data) < header + length:
            chunk = sock.recv(65536)
            if not chunk:
                return None
            data += chunk
        if opcode == 1:
            return data[header:header + length]
        if opcode == 8:
            return None
        data = data[header + length:]


def _ws_json(host: str, port: int, path: str, timeout: float) -> dict | None:
    sock = socket.create_connection((host, port), timeout=timeout)
    sock.settimeout(timeout)
    key = base64.b64encode(os.urandom(16)).decode()
    request = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n"
    )
    try:
        sock.sendall(request.encode())
        data = b""
        while b"\r\n\r\n" not in data:
            chunk = sock.recv(4096)
            if not chunk:
                return None
            data += chunk
            if len(data) > 65536:
                return None
        header, data = data.split(b"\r\n\r\n", 1)
        if b" 101 " not in header.split(b"\r\n", 1)[0]:
            return None
        payload = _ws_payload(sock, data)
        if payload is None:
            return None
        parsed = json.loads(payload)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    finally:
        sock.close()
    return parsed if isinstance(parsed, dict) else None


class ConsoleWatch:
    """Poll the e-nose console the way its own screen does, without blocking the arm."""

    def __init__(self) -> None:
        self.host = ""
        self._lock = threading.Lock()
        self._view = console_view(None, None, "Reading the e-nose console.")
        self._thread: threading.Thread | None = None

    def follow(self, host: str) -> None:
        self.host = host or ""
        if not self.host or os.environ.get("PYTEST_CURRENT_TEST"):
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name="enose-console", daemon=True)
        self._thread.start()

    def view(self) -> dict:
        with self._lock:
            return dict(self._view)

    def _loop(self) -> None:
        while True:
            host = self.host
            if host:
                try:
                    # The console sends the first frame after a one-second tick.
                    status = _ws_json(host, 8000, "/ws/status", 2.5)
                    sensors = _ws_json(host, 8000, "/ws/sensors", 2.5) if status else None
                    view = console_view(status, sensors)
                except Exception:
                    view = console_view(None, None)
                with self._lock:
                    self._view = view
            time.sleep(1)
