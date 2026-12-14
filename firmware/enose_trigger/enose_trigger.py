#!/usr/bin/env python3
"""TCP smell trigger for the PASSA cover hold.

The arm sends one line per smell stage. The arm itself does not move for these:

    baseline <seconds> <object name>
    trigger <seconds> <object name>
    cleanup <seconds> <object name>

Baseline is the clean-air reading before the arm moves in. Trigger is the
sample while the cover holds. Cleanup is the purge after the cup is clear.
This process answers ``OK <stage>``, polls the chamber for that many seconds,
then answers ``DONE R0=… R7=…``. ``stop`` ends the capture early.

The poll is the same request the MUI livestock firmware uses in
``readers/enose_serial.py``: write ``1\\n`` and read one line of eight sensor
counts (s1 is R0). Run this on the e-nose computer. Stop that firmware's main
loop first so it is not also holding the serial port. Do not push this file
to the livestock firmware repository.
"""

from __future__ import annotations

import argparse
import select
import socket
import threading
import time

HOST = "0.0.0.0"
PORT = 8091


def parse_frame(raw: str, adc_bits: int = 10) -> list[float] | None:
    """Eight sensor counts from one chamber line. s1 becomes R0."""
    tokens = (raw or "").replace(",", " ").split()
    if len(tokens) not in (8, 10, 11):
        return None
    try:
        values = [float(token) for token in tokens]
    except ValueError:
        return None
    if any(value < 0 for value in values[:8]):
        return None
    bits = adc_bits if isinstance(adc_bits, int) and adc_bits >= 10 else 10
    divisor = float(2 ** (bits - 10))
    return [values[index] / divisor for index in range(8)]


def _mean(frames: list[list[float]]) -> list[float]:
    count = len(frames)
    return [round(sum(frame[index] for frame in frames) / count, 4) for index in range(8)]


def _done_line(channels: list[float]) -> str:
    parts = " ".join(f"R{index}={value:.4f}" for index, value in enumerate(channels))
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


def capture(conn: socket.socket, seconds: float, read_frame, poll_s: float) -> str:
    """Sample until the hold ends. Returns the line to send, without writing it."""
    deadline = time.time() + max(0.05, float(seconds))
    frames: list[list[float]] = []
    while time.time() < deadline:
        if _stopped(conn):
            return "ERR stopped\n"
        try:
            frame = read_frame()
        except Exception as exc:
            return f"ERR {exc}\n"
        if frame and len(frame) >= 8:
            frames.append([float(frame[index]) for index in range(8)])
        remaining = deadline - time.time()
        if remaining <= 0:
            break
        time.sleep(min(poll_s, remaining))
    if not frames:
        return "ERR no e-nose frame\n"
    return _done_line(_mean(frames))


def handle_connection(conn: socket.socket, read_frame, poll_s: float, commands: list[str] | None = None) -> None:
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
        if commands is not None:
            commands.append(command)
        stage = {"baseline": "baseline", "trigger": "sampling", "cleanup": "cleanup"}.get(command)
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
        conn.sendall(capture(conn, seconds, read_frame, poll_s).encode())
    except OSError:
        return
    finally:
        try:
            conn.close()
        except OSError:
            pass


class TriggerServer:
    """One TCP listener. Tests pass a read_frame; the device uses the serial poll."""

    def __init__(self, host: str, port: int, read_frame, poll_s: float = 1.0):
        self.host = host
        self.poll_s = poll_s
        self.read_frame = read_frame
        self.commands: list[str] = []
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(1)
        self.port = self._sock.getsockname()[1]
        self._alive = True
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._serve, name="enose-trigger", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._alive = False
        try:
            self._sock.close()
        except OSError:
            pass
        if self._thread is not None:
            self._thread.join(timeout=1)

    def _serve(self) -> None:
        self._sock.settimeout(0.3)
        while self._alive:
            try:
                conn, _addr = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            handle_connection(conn, self.read_frame, self.poll_s, self.commands)


def serial_reader(port: str, baud: int, adc_bits: int):
    """Poll the chamber the way the livestock firmware does."""
    import serial

    link = serial.Serial(port, baud, timeout=2)

    def read_frame():
        link.reset_input_buffer()
        link.write(b"1\n")
        raw = link.readline().decode("utf-8", errors="replace")
        return parse_frame(raw, adc_bits)

    return read_frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Listen for the PASSA smell trigger.")
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--serial", default="/dev/enose")
    parser.add_argument("--baud", type=int, default=9600)
    parser.add_argument("--adc-bits", type=int, default=10)
    parser.add_argument("--poll", type=float, default=1.0)
    args = parser.parse_args()
    server = TriggerServer(args.host, args.port, serial_reader(args.serial, args.baud, args.adc_bits), args.poll)
    server.start()
    print(f"e-nose trigger listening on {args.host}:{server.port}", flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        server.close()


if __name__ == "__main__":
    main()
