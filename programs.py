"""Run a program of somebody's, and end it with everything it started.

subprocess.run's own time limit ends only the program it started. Where that
one had started another (a web server's reloader, a script that starts a
server), the other holds the pipe the output is read from, and on Windows
run() then waits for it with no limit: the turn, and every message after it,
waited until somebody found that program and ended it.
"""
from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import signal
import subprocess
import threading
import time

logger = logging.getLogger(__name__)

_WINDOWS = os.name == "nt"
# CREATE_SUSPENDED, for which subprocess has no name.
_NOT_YET = 0x00000004

# How often one that runs is looked at, for its time or a stop.
_LOOK_S = 0.2
# How long the pipes of one that was ended may take to close.
_CLOSE_S = 5.0


class Stopped(Exception):
    """It was ended as it was no longer wanted."""


class _Family:
    """A program and all that it starts, to be ended as one."""

    def __init__(self, program: subprocess.Popen) -> None:
        self._program, self._job = program, None

    def begin(self) -> None:
        """On Windows it was started without running yet: what it began before
        it was in the job wouldn't be in it, and this can take a while where
        other threads are busy. Elsewhere it has a session of its own."""
        if not _WINDOWS:
            return
        self._hold()
        resume = ctypes.WinDLL("ntdll").NtResumeProcess
        resume.argtypes = [ctypes.c_void_p]
        if (status := resume(int(self._program._handle))) != 0:
            raise OSError(f"it couldn't be set going (0x{status & 0xFFFFFFFF:08X})")

    def _hold(self) -> None:
        # A job: whatever a program in one starts is in it too, and stays in
        # it when that program has gone.
        kernel = self._kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.restype = ctypes.c_void_p
        kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        kernel.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        kernel.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        self._job = kernel.CreateJobObjectW(None, None)
        if not self._job or not kernel.AssignProcessToJobObject(self._job, int(self._program._handle)):
            logger.warning("What a command starts can't be kept track of (error %d): only the command itself is "
                           "stopped in time.", ctypes.get_last_error())
            self.let_go()

    def end(self) -> None:
        if self._job:
            self._kernel.TerminateJobObject(self._job, 1)
        elif not _WINDOWS:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self._program.pid, signal.SIGKILL)
        with contextlib.suppress(OSError):
            self._program.kill()        # nothing, where it has gone

    def let_go(self) -> None:
        """One that ended by itself may have left something running, as before."""
        if self._job:
            self._kernel.CloseHandle(self._job)
            self._job = None


def run(argv: list[str] | str, *, within: float, stopped: threading.Event | None = None, **how) -> subprocess.CompletedProcess:
    """subprocess.run with its output captured and nothing to read, ended with
    everything it started after `within` seconds (subprocess.TimeoutExpired)
    or as soon as `stopped` is set (Stopped). `how` is Popen's."""
    if _WINDOWS:
        how["creationflags"] = how.get("creationflags", 0) | _NOT_YET
    else:
        how["start_new_session"] = True
    until = time.monotonic() + within
    program = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **how)
    family = _Family(program)
    try:
        family.begin()
        while True:
            try:
                out, err = program.communicate(timeout=min(_LOOK_S, max(until - time.monotonic(), 0)))
                return subprocess.CompletedProcess(argv, program.returncode, out, err)
            except subprocess.TimeoutExpired:
                pass
            if stopped is not None and stopped.is_set():
                raise Stopped
            if time.monotonic() >= until:
                raise subprocess.TimeoutExpired(argv, within)
    except BaseException:
        family.end()
        # Not without a limit, whatever still holds them.
        with contextlib.suppress(subprocess.TimeoutExpired, ValueError, OSError):
            program.communicate(timeout=_CLOSE_S)
        raise
    finally:
        family.let_go()
