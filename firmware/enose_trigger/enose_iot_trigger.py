"""TCP smell commands from the PASSA arm.

The arm opens one connection per stage and sends a single line:

    baseline <seconds> <object name>
    trigger <seconds> <object name>
    cleanup <seconds> <object name>

This service answers ``OK <stage>`` at once, then runs that stage on the
hardware: the pump turns on, the valve goes to clean air for baseline and
cleanup and to the sample path for trigger, and the same tones the measurement
screen uses are played. It averages the live s1–s8 reading for the commanded
seconds and answers ``DONE R0=… R7=…``. The pump stops when the stage ends.
The serial port stays with the existing reader. ``stop`` ends the capture early.
A measurement or calibration that already owns the pump is left alone.
"""

from __future__ import annotations

import logging
import select
import socket
import threading
import time

from app.services.state import app_state

logger = logging.getLogger(__name__)

HOST = "0.0.0.0"
PORT = 8091
STAGES = {"baseline": "baseline", "trigger": "sampling", "cleanup": "cleanup"}


def _channels(reading) -> list[float] | None:
    if reading is None:
        return None
    values: list[float] = []
    for index in range(1, 9):
        raw = getattr(reading, f"s{index}", None)
        if raw is None:
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        values.append(value)
    return values


def _done(frames: list[list[float]]) -> str:
    count = len(frames)
    means = [sum(frame[index] for frame in frames) / count for index in range(8)]
    parts = " ".join(f"R{index}={value:.4f}" for index, value in enumerate(means))
    return f"DONE {parts}\n"


def _stopped(conn: socket.socket) -> bool:
    ready, _, _ = select.select([conn], [], [], 0)
    if not ready:
        return False
    try:
        data = conn.recv(64, socket.MSG_PEEK)
    except OSError:
        return True
    text = data.decode("utf-8", errors="replace").lstrip().lower()
    return text.startswith("stop") or data == b""


class PassaTrigger:
    """One listener. The arm is the only client."""

    def __init__(self, host: str = HOST, port: int = PORT):
        self.host = host
        self.port = int(port)
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._alive = False

    def start(self) -> bool:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((self.host, self.port))
        except OSError as exc:
            logger.error("PASSA smell trigger could not listen on %s:%s. %s", self.host, self.port, exc)
            sock.close()
            return False
        sock.listen(1)
        sock.settimeout(0.5)
        self._sock = sock
        self._alive = True
        self._thread = threading.Thread(target=self._serve, name="passa-smell", daemon=True)
        self._thread.start()
        logger.warning("PASSA smell trigger listening on %s:%s", self.host, self.port)
        return True

    def stop(self) -> None:
        self._alive = False
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1)

    def _serve(self) -> None:
        while self._alive and self._sock is not None:
            try:
                conn, _addr = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            try:
                self._handle(conn)
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def _handle(self, conn: socket.socket) -> None:
        conn.settimeout(5)
        try:
            buf = b""
            while b"\n" not in buf:
                chunk = conn.recv(256)
                if not chunk:
                    return
                buf += chunk
                if len(buf) > 1024:
                    break
            line = buf.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
            parts = line.split(maxsplit=2)
            command = parts[0].lower() if parts else ""
            stage = STAGES.get(command)
            if stage is None:
                conn.sendall(b"ERR expected baseline, trigger, or cleanup\n")
                return
            try:
                seconds = float(parts[1]) if len(parts) > 1 else 10.0
            except ValueError:
                conn.sendall(b"ERR seconds must be a number\n")
                return
            seconds = min(120.0, max(0.05, seconds))
            name = parts[2] if len(parts) > 2 else ""
            logger.warning("PASSA smell %s for %.3f s (%s)", command, seconds, name)
            conn.sendall(f"OK {stage}\n".encode())
            owned = False
            try:
                owned = _engage(command)
                conn.sendall(self._capture(conn, seconds).encode())
            finally:
                if owned:
                    _release()
        except OSError as exc:
            logger.warning("PASSA smell trigger closed. %s", exc)

    def _capture(self, conn: socket.socket, seconds: float) -> str:
        frames: list[list[float]] = []
        seen = None
        deadline = time.time() + seconds
        while time.time() < deadline:
            if _stopped(conn):
                return "ERR stopped\n"
            reading = app_state.latest_reading
            stamp = getattr(reading, "timestamp", None) if reading is not None else None
            if stamp is not None and stamp != seen:
                channels = _channels(reading)
                if channels is not None:
                    frames.append(channels)
                    seen = stamp
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            time.sleep(min(0.05, remaining))
        if not frames:
            return "ERR no e-nose frame\n"
        return _done(frames)


def _hardware_busy() -> bool:
    return bool(
        app_state.running
        or app_state.calib_running
        or app_state.cust_running
        or app_state.fc_running
    )


def _valve_default() -> bool:
    try:
        from app.routers.measurement import _valve_default as configured
        return bool(configured())
    except Exception:
        return False


def _pump_level() -> int:
    try:
        from app.routers.prediction import get_pump
        return int(get_pump())
    except Exception:
        return 50


def _engage(command: str) -> bool:
    """Move the pump and valve for this stage. False means another job owns them."""
    if _hardware_busy():
        logger.warning("PASSA smell left the pump alone because another job is using it")
        return False
    from app.services import gpio_control, sound_control

    default = _valve_default()
    valve = (not default) if command == "trigger" else default
    pump = _pump_level()
    gpio_control.set_valve(valve)
    gpio_control.set_pump(pump)
    app_state.valve = valve
    app_state.pump = pump
    app_state.phase = STAGES.get(command, command)
    if command == "baseline":
        sound_control.notify_measuring_zero()
    elif command == "trigger":
        sound_control.notify_measuring_sample()
    else:
        sound_control.notify_cleansing()
    logger.warning("PASSA smell hardware %s: pump %s%%, valve %s", command, pump, "sample" if command == "trigger" else "reference")
    return True


def _release() -> None:
    from app.services import gpio_control

    default = _valve_default()
    try:
        gpio_control.set_pump(0)
        gpio_control.set_valve(default)
    except Exception as exc:
        logger.warning("PASSA smell could not stop the pump. %s", exc)
    app_state.pump = 0
    app_state.valve = default
    app_state.phase = ""
