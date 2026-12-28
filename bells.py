"""What his reminders card on the desk has beyond the reminders kept (plan 28,
F14): the last one that came, for somebody who was away from the PC then, and
who is to be told when any of it changes.

The last one is in memory only. It goes when it is answered on Discord, when
its reminders are forgotten, and with the brain; the desk itself stops showing
it after a while. The scheduler says when a reminder is set, cancelled or has
come; companion_api hears it, and sends the card anew.
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime
from typing import NamedTuple

logger = logging.getLogger(__name__)


class Bell(NamedTuple):
    at: datetime
    words: str
    again: bool = False         # a schedule's, which comes time after time


_LAST: dict[str, Bell] = {}
_LOCK = threading.Lock()
_WATCHERS: list = []


def watch(callback) -> None:
    """`callback(identity)` whenever what an identity is to be reminded of, or
    was, changes: from any thread."""
    _WATCHERS.append(callback)


def changed(identity: str) -> None:
    for callback in list(_WATCHERS):
        try:
            callback(identity)
        except Exception:
            logger.exception("bells: a watcher failed")


def rang(identity: str, bell: Bell) -> None:
    """It has come, wherever it went."""
    with _LOCK:
        _LAST[identity] = bell
    changed(identity)


def answered(identity: str, words: str) -> None:
    """They pressed a button beneath one: they have seen it. Another that came
    since stays."""
    with _LOCK:
        last = _LAST.get(identity)
        if last is None or last.words.split() != words.split():
            return
        del _LAST[identity]
    changed(identity)


def last(identity: str) -> Bell | None:
    return _LAST.get(identity)


def forget(identity: str) -> None:
    """All of an identity's are forgotten."""
    with _LOCK:
        _LAST.pop(identity, None)
    changed(identity)
