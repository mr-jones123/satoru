#!/usr/bin/env python3
"""Transparent PTY wrapper around `agy` for VHS demo recording.

Runs the real `agy` CLI unmodified while masking any personal email address or
local workspace path in the startup banner to identical display width so ANSI
TUI alignment is preserved and no PII leaks into repository GIFs.
"""

import fcntl
import os
import pty
import re
import select
import shutil
import signal
import sys
import termios
import tty

TOKEN_RE = re.compile(
    rb"(\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\))"
    rb"|([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"
    rb"|((?:~|/Users/[^/\r\n\x1b]+)/[^\r\n\x1b]*/satoru)"
)


def _pad(orig: bytes, replacement: bytes) -> bytes:
    if len(replacement) >= len(orig):
        return replacement[: len(orig)]
    return replacement + b" " * (len(orig) - len(replacement))


def _redact(chunk: bytes) -> bytes:
    def _sub(match: re.Match[bytes]) -> bytes:
        if match.group(1) is not None:
            return match.group(1)
        if match.group(2) is not None:
            return _pad(match.group(2), b"dev@satoru.local")
        return _pad(match.group(3), b"~/projects/satoru")

    return TOKEN_RE.sub(_sub, chunk)


def _copy_winsize(src_fd: int, dst_fd: int) -> None:
    try:
        size = fcntl.ioctl(src_fd, termios.TIOCGWINSZ, b"\x00" * 8)
        fcntl.ioctl(dst_fd, termios.TIOCSWINSZ, size)
    except OSError:
        pass


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def main() -> int:
    agy_bin = shutil.which("agy")
    if not agy_bin:
        print("agy not found in PATH", file=sys.stderr)
        return 127

    stdin_fd = sys.stdin.fileno()
    stdout_fd = sys.stdout.fileno()
    is_tty = os.isatty(stdin_fd)
    old_tty = termios.tcgetattr(stdin_fd) if is_tty else None

    master_fd, slave_fd = pty.openpty()
    if is_tty:
        _copy_winsize(stdin_fd, slave_fd)

    pid = os.fork()
    if pid == 0:
        os.setsid()
        fcntl.ioctl(slave_fd, termios.TIOCSCTTY, 0)
        os.dup2(slave_fd, 0)
        os.dup2(slave_fd, 1)
        os.dup2(slave_fd, 2)
        os.close(master_fd)
        if slave_fd > 2:
            os.close(slave_fd)
        os.execv(agy_bin, ["agy", *sys.argv[1:]])

    os.close(slave_fd)

    if is_tty:
        tty.setraw(stdin_fd)

        def _on_winch(_signum, _frame):
            _copy_winsize(stdin_fd, master_fd)
            try:
                os.kill(pid, signal.SIGWINCH)
            except OSError:
                pass

        signal.signal(signal.SIGWINCH, _on_winch)

    try:
        while True:
            rlist = [master_fd]
            if is_tty:
                rlist.append(stdin_fd)
            try:
                ready, _, _ = select.select(rlist, [], [], 0.1)
            except InterruptedError:
                continue
            if master_fd in ready:
                try:
                    data = os.read(master_fd, 65536)
                except OSError:
                    break
                if not data:
                    break
                _write_all(stdout_fd, _redact(data))
            if stdin_fd in ready:
                try:
                    user_in = os.read(stdin_fd, 4096)
                except OSError:
                    break
                if not user_in:
                    break
                _write_all(master_fd, user_in)
    finally:
        if old_tty is not None:
            termios.tcsetattr(stdin_fd, termios.TCSADRAIN, old_tty)
        os.close(master_fd)

    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


if __name__ == "__main__":
    sys.exit(main())
