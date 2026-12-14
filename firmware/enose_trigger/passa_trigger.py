"""TCP smell commands for the livestock e-nose firmware.

Copy this file to ``firmware/passa_trigger.py`` in the MUI livestock
firmware. ``main.py`` starts it when ``passa.enabled`` is true. The arm
sends ``baseline``, ``trigger``, and ``cleanup``. The station answers
``OK`` and then ``DONE R0=… R7=…``.

This copy is the source kept with the PASSA arm. Do not push it to the
livestock firmware repository unless that change is requested.
"""

from __future__ import annotations

import logging
import select
import socket
import threading
import time

logger = logging.getLogger(__name__)

STAGES = {"baseline": "baseline", "trigger": "sampling", "cleanup": "cleanup"}


def channels_of(reading: dict | None) -> list[float] | None:
    """Eight chamber channels. s1 is R0. Returns None when the frame is unusable."""
    if not isinstance(reading, dict):
        return None
    values: list[float] = []
    for index in range(1, 9):
        raw = reading.get(f"s{index}")
        if raw is None:
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        if value < 0:
            return None
        values.append(value)
    return values


def done_line(frames: list[list[float]]) -> str:
    count = len(frames)
    means = [sum(frame[index] for frame in frames) / count for index in range(8)]
    parts = " ".join(f"R{index}={value:.4f}" for index, value in enumerate(means))
    return f"DONE {parts}\n"


class PassaTrigger:
    """Listens for the arm and borrows the station's e-nose reader."""

    def __init__(self, reader, host: str = "0.0.0.0", port: int = 8091):
        self.reader = reader
        self.host = host
        self.port = int(port)
        self._read_lock = threading.Lock()
        self._holding = threading.Event()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._alive = False

    def start(self) -> bool:
        """Bind the command port. Returns False when the port is already taken."""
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
        logger.info("PASSA smell trigger listening on %s:%s", self.host, self.port)
        return True

    def close(self) -> None:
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

    def read_for_station(self):
        """Chamber read for the livestock loop. None while the arm owns the port."""
        if self._holding.is_set():
            return None
        with self._read_lock:
            if self._holding.is_set():
                return None
            return self.reader.read()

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
            conn.sendall(f"OK {stage}\n".encode())
            conn.sendall(self._capture(conn, seconds).encode())
        except OSError as exc:
            logger.warning("PASSA smell trigger closed. %s", exc)

    def _capture(self, conn: socket.socket, seconds: float) -> str:
        """Poll the chamber until the stage ends. The livestock loop waits."""
        self._holding.set()
        frames: list[list[float]] = []
        deadline = time.time() + seconds
        try:
            while time.time() < deadline:
                if _stopped(conn):
                    return "ERR stopped\n"
                try:
                    with self._read_lock:
                        reading = self.reader.read()
                except Exception as exc:
                    return f"ERR {exc}\n"
                channels = channels_of(reading)
                if channels is not None:
                    frames.append(channels)
                remaining = deadline - time.time()
                if remaining <= 0:
                    break
                time.sleep(min(0.2, remaining))
        finally:
            self._holding.clear()
        if not frames:
            return "ERR no e-nose frame\n"
        return done_line(frames)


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
