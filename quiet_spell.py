"""After a quiet spell, what he holds for one job is let go (plan 26, E5).

His voice (kokoro_voice.py) and his hearing (stt.py) are slow to load and
heavy to hold, so each is kept from its first use on, for the next line or
clip. But he may be asked for one of either in a day, and held some 400 MB
for them until he stopped.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable

QUIET_S = 600.0


class QuietSpell:
    """Calls `let_go` once `QUIET_S` seconds have gone by since the last
    `used`. It holds `lock` as it does, which whoever uses the thing holds
    too: so it is never let go in the middle of a line, and one that comes
    meanwhile waits, and loads it again."""

    def __init__(self, lock: threading.Lock, let_go: Callable[[], None], quiet_s: float | None = None):
        self._lock, self._let_go = lock, let_go
        self._quiet_s = QUIET_S if quiet_s is None else quiet_s
        self._last = 0.0
        self._timer: threading.Timer | None = None     # one at most, however often it is used

    def used(self) -> None:
        """It has just been used. Called with the lock held."""
        self._last = time.monotonic()
        if self._timer is None:
            self._look_in(self._quiet_s)

    def _look_in(self, seconds: float) -> None:
        self._timer = threading.Timer(seconds, self._look)
        self._timer.daemon = True           # it keeps nobody from stopping
        self._timer.start()

    def _look(self) -> None:
        with self._lock:
            left = self._last + self._quiet_s - time.monotonic()
            if left > 0:
                self._look_in(left)
                return
            self._timer = None
            self._let_go()
