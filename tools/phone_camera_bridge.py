"""Serve the connected Android phone's camera preview as a local MJPEG source.

The dashboard never reads a phone camera directly: the backend opens a source
URL. ``adb exec-out screenrecord`` can stream the phone display (with the stock
camera app in foreground) as H.264 over USB. This tool converts that stream to
MJPEG and exposes it on ``http://127.0.0.1:<port>/video`` so the backend can
consume it through its existing ``adb://<port>/video`` source syntax.

Example:

    python tools/phone_camera_bridge.py --port 8080

Keep the camera app in the foreground on the phone. The capture includes the
phone screen, so notifications may briefly appear in the stream.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

SOI = b'\xff\xd8\xff'
EOI = b'\xff\xd9'


class PhoneFrames:
    """Continuously convert the phone screen H.264 pipe into JPEG frames."""

    def __init__(
        self,
        serial: str,
        size: str,
        bitrate: int,
        fps: int,
        width: int,
        launch_package: str,
        keep_foreground: bool,
    ) -> None:
        self.serial = serial
        self.size = size
        self.bitrate = bitrate
        self.fps = fps
        self.width = width
        self.launch_package = launch_package
        self.keep_foreground = keep_foreground
        self._condition = threading.Condition()
        self._frame: bytes | None = None
        self._updated = 0.0
        self.count = 0
        self.error = ''
        self._running = True
        self._adb: subprocess.Popen | None = None
        self._ffmpeg: subprocess.Popen | None = None
        self._thread = threading.Thread(target=self._pump, name='phone-frames', daemon=True)
        self._guard = threading.Thread(target=self._guard_foreground, name='phone-foreground', daemon=True)
        if launch_package:
            self._launch_camera()
        self._spawn()
        self._thread.start()
        if launch_package and keep_foreground:
            self._guard.start()

    def _adb_prefix(self) -> list[str]:
        return ['adb', '-s', self.serial] if self.serial else ['adb']

    def _launch_camera(self) -> None:
        command = [
            *self._adb_prefix(), 'shell', 'monkey', '-p', self.launch_package,
            '-c', 'android.intent.category.LAUNCHER', '1',
        ]
        with suppress_subprocess():
            subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)

    def _guard_foreground(self) -> None:
        """Bring the camera app back if the user switches to another app."""
        while self._running:
            time.sleep(10)
            if not self._running:
                break
            try:
                result = subprocess.run(
                    [*self._adb_prefix(), 'shell', 'dumpsys', 'window', '|', 'grep', 'mCurrentFocus'],
                    capture_output=True, text=True, timeout=6,
                )
            except (OSError, subprocess.SubprocessError):
                continue
            if result.returncode == 0 and self.launch_package not in result.stdout:
                self._launch_camera()

    def _spawn(self) -> None:
        adb_command = [
            *self._adb_prefix(), 'exec-out', 'screenrecord', '--output-format=h264',
            '--size', self.size, '--bit-rate', str(self.bitrate), '-',
        ]
        ffmpeg_command = [
            'ffmpeg', '-hide_banner', '-loglevel', 'error',
            '-f', 'h264', '-framerate', '30', '-i', 'pipe:0',
            '-vf', f'fps={self.fps},scale={self.width}:-2',
            '-q:v', '6', '-f', 'mjpeg', 'pipe:1',
        ]
        adb = subprocess.Popen(adb_command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert adb.stdout is not None
        # FFmpeg takes ownership of the pipe; the Python side must not read it.
        ffmpeg = subprocess.Popen(
            ffmpeg_command, stdin=adb.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        adb.stdout.close()
        self._adb, self._ffmpeg = adb, ffmpeg

    def _terminate(self) -> None:
        for process in (self._ffmpeg, self._adb):
            if process is not None and process.poll() is None:
                with suppress_subprocess():
                    process.terminate()

    def _pump(self) -> None:
        buffer = bytearray()
        while self._running:
            process = self._ffmpeg
            pipe = process.stdout if process is not None else None
            if pipe is None:
                break
            chunk = pipe.read(65536)
            if not chunk:
                if not self._running:
                    break
                self._terminate()
                time.sleep(0.5)
                if self._running:
                    try:
                        self._spawn()
                    except OSError as exc:
                        self._set_error(f'Could not restart the phone capture: {exc}')
                        break
                continue
            buffer.extend(chunk)
            while True:
                start = buffer.find(SOI)
                if start < 0:
                    buffer.clear()
                    break
                if start:
                    del buffer[:start]
                end = buffer.find(EOI, len(SOI))
                if end < 0:
                    # Never let a malformed frame grow without bound.
                    if len(buffer) > 8 * 1024 * 1024:
                        buffer.clear()
                    break
                frame = bytes(buffer[:end + len(EOI)])
                del buffer[:end + len(EOI)]
                with self._condition:
                    self._frame = frame
                    self._updated = time.monotonic()
                    self.count += 1
                    self._condition.notify_all()

    def _set_error(self, message: str) -> None:
        with self._condition:
            self.error = message
            self._condition.notify_all()

    def wait_frame(self, timeout: float) -> bytes | None:
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._running:
                if self._frame is not None and self.error == '':
                    return self._frame
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)
            return None

    @property
    def age(self) -> float:
        return time.monotonic() - self._updated if self._updated else -1.0

    def close(self) -> None:
        self._running = False
        with self._condition:
            self._condition.notify_all()
        self._terminate()
        self._thread.join(timeout=3)
        if self._guard.is_alive():
            self._guard.join(timeout=3)


class suppress_subprocess:
    """Ignore expected cleanup/launch failures without hiding real errors."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return isinstance(exc, (OSError, subprocess.SubprocessError))


def make_handler(frames: PhoneFrames) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write('[phone-bridge] ' + (fmt % args) + '\n')

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == '/health':
                import json
                payload = json.dumps({
                    'ok': frames.age >= 0 and frames.age < 5 and not frames.error,
                    'frames': frames.count,
                    'age_seconds': round(max(frames.age, 0), 2),
                    'error': frames.error,
                    'source': frames.serial or 'auto',
                }).encode()
                self.send_response(200 if json.loads(payload)['ok'] else 503)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if path == '/':
                page = b'<html><body><img src="/video" alt="Phone camera"></body></html>'
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(page)))
                self.end_headers()
                self.wfile.write(page)
                return
            if path != '/video':
                self.send_error(404)
                return

            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'close')
            self.end_headers()
            interval = 1.0 / max(1, frames.fps)
            next_frame = time.monotonic()
            try:
                while True:
                    frame = frames.wait_frame(5.0)
                    if frame is None:
                        message = frames.error or 'No frames from the phone camera'
                        self.wfile.write(
                            b'--frame\r\nContent-Type: text/plain\r\n\r\n' + message.encode() + b'\r\n'
                        )
                        break
                    self.wfile.write(
                        b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                        + str(len(frame)).encode() + b'\r\n\r\n' + frame + b'\r\n'
                    )
                    next_frame += interval
                    delay = next_frame - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    else:
                        next_frame = time.monotonic()
            except OSError:
                # The browser closes an MJPEG connection whenever it stops a stream.
                pass

    return Handler


def detect_serial() -> str:
    result = subprocess.run(
        ['adb', 'devices'], capture_output=True, text=True, timeout=15,
    )
    devices = [
        line.split('\t', 1)[0]
        for line in result.stdout.splitlines()
        if line.endswith('\tdevice')
    ]
    if not devices:
        raise RuntimeError('No authorized Android device found. Check USB debugging and the RSA prompt.')
    if len(devices) > 1:
        raise RuntimeError(f'Multiple devices found ({", ".join(devices)}). Pass --serial explicitly.')
    return devices[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial', default='', help='ADB device serial (auto-detected by default)')
    parser.add_argument('--port', type=int, default=8080, help='Local MJPEG port (default: 8080)')
    parser.add_argument('--size', default='1280x720', help='screenrecord size (default: 1280x720)')
    parser.add_argument('--bitrate', type=int, default=4_000_000, help='screenrecord bit rate')
    parser.add_argument('--fps', type=int, default=12, help='MJPEG frame rate (default: 12)')
    parser.add_argument('--width', type=int, default=960, help='MJPEG frame width (default: 960)')
    parser.add_argument(
        '--launch-package', default='com.sec.android.app.camera',
        help='Camera app to bring to foreground; pass an empty string to skip',
    )
    parser.add_argument(
        '--no-keep-foreground', action='store_true',
        help='Do not automatically restore the camera app if another app takes focus',
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if shutil.which('adb') is None:
        raise RuntimeError('adb.exe was not found. Install Android Platform Tools and add it to PATH.')
    if shutil.which('ffmpeg') is None:
        raise RuntimeError('ffmpeg was not found. Install FFmpeg and add it to PATH.')
    if not 1 <= args.port <= 65535:
        raise ValueError('port must be in 1..65535')
    serial = args.serial or detect_serial()
    with suppress_subprocess():
        subprocess.run(['adb', 'start-server'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)

    frames = PhoneFrames(
        serial, args.size, args.bitrate, args.fps, args.width,
        args.launch_package, not args.no_keep_foreground,
    )
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(frames))
    print(f'Phone {serial} camera preview -> http://127.0.0.1:{args.port}/video', flush=True)
    print(f'Use this source in YemenVision: adb://{args.port}/video', flush=True)
    print('Keep the camera app in the foreground. Press Ctrl+C to stop.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        frames.close()
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        raise SystemExit(1) from exc
