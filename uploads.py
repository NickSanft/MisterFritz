"""
The pictures people send him in the web chat, on the disk only for as long as
the turn that looks at them, as Discord's are (main_discord).

One is uploaded as it is attached, into a folder of its person's own (nobody
else is shown it: admin_panel.chat_asset), and waits there until a message
goes with it. Some never go: one taken off the page again, one whose page was
closed. Those are swept up once they are a day old.
"""
import contextlib
import hashlib
import logging
import os
import threading
import time

from fritz_utils import safe_user_token

logger = logging.getLogger(__name__)

_FOLDER = "temp_images"
# Swept: Discord's pictures and recordings are here too, and one stays when he
# is ended in the middle of its turn.
_SWEPT = (_FOLDER, "temp_audio")
_KEPT_S = 24 * 60 * 60

# Whose picture waits for a message, by identity. In memory: a page that was
# open when he was started again is told that its picture is gone.
_waiting: dict[str, list[str]] = {}
_lock = threading.Lock()
# One changes the folders at a time: Windows refuses a file that another is
# deleting, and an empty folder is deleted as well.
_deleting = threading.Lock()


def folder(identity: str) -> str:
    """Nobody else's, whatever they are called: web-alice and web-Alice are two
    people, and one name to Windows."""
    own = hashlib.sha256(identity.encode()).hexdigest()[:16]
    return os.path.abspath(os.path.join(_FOLDER, f"{safe_user_token(identity)}-{own}"))


def save(identity: str, name: str, picture: bytes) -> str:
    """Keep it for this person's next message. Its path."""
    path = os.path.join(folder(identity), name)
    with _deleting:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(picture)
    wait(identity, path)
    return path


def wait(identity: str, path: str) -> None:
    with _lock:
        _waiting.setdefault(identity, []).append(path)


def take(identity: str, shown: set[str] | None = None) -> list[str]:
    """The pictures that go with this person's message, which wait no more:
    those the page shows beside it, by file name, or every one when it didn't
    say. One taken off the page stays on the disk until it is swept, and goes
    nowhere."""
    with _lock:
        waiting = _waiting.pop(identity, [])
        if shown is None:
            return waiting
        if rest := [path for path in waiting if os.path.basename(path) not in shown]:
            _waiting[identity] = rest
        return [path for path in waiting if os.path.basename(path) in shown]


def drop(paths: list[str]) -> None:
    """Delete them: their turn is over. One that can't be is left to sweep()."""
    with _deleting:
        for path in paths:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError as e:
                logger.warning("A picture couldn't be deleted yet: %s", e)


def forget(identity: str) -> int:
    """Delete every picture of this person's there still is. How many. Raises
    OSError when one can't be."""
    with _lock:
        _waiting.pop(identity, None)
    theirs = folder(identity)
    with _deleting:
        try:
            names = os.listdir(theirs)
        except FileNotFoundError:
            return 0
        for name in names:
            os.remove(os.path.join(theirs, name))
        os.rmdir(theirs)            # it has their name
    return len(names)


def sweep() -> None:
    """Delete what no turn has come for in a day."""
    before = time.time() - _KEPT_S
    old = []
    for top in _SWEPT:
        for where, _folders, files in os.walk(top):
            for path in (os.path.abspath(os.path.join(where, name)) for name in files):
                try:
                    if os.path.getmtime(path) < before:
                        old.append(path)
                except OSError:
                    pass            # gone meanwhile
    if old:
        with _lock:
            for identity, waiting in list(_waiting.items()):
                _waiting[identity] = [path for path in waiting if path not in old]
        drop(old)
        logger.info("Swept up %d pictures and recordings no turn came for", len(old))
    # An empty folder is somebody's name.
    with _deleting:
        for top in _SWEPT:
            for where, _folders, _files in os.walk(top, topdown=False):
                if where != top:
                    with contextlib.suppress(OSError):          # it isn't empty
                        os.rmdir(where)
