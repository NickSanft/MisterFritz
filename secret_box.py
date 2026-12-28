"""The secret that seals Guild Wars 2 keys at rest (plans/15-guild-wars-2.md),
and Fritz's sign-in to Plex (plex_keys).

Keys are kept as Fernet tokens, under one secret:
- GW2_KEY_SECRET, from the environment, when it is set (containers);
- otherwise, on Windows, 32 random bytes in a file of this Windows user's,
  DPAPI-protected, outside the repository and every workspace (SECRET_PATH);
- otherwise none, and Guild Wars 2 stays off.

What this protects: copies of the database (a backup, a synced folder,
read_file on fritz.db), which hold only sealed keys. What it does not: code
running as this Windows user, which can read the file and ask DPAPI as easily
as Fritz can (the plan's threat model). Guild Wars 2 keys are read-only, so a
stolen one shows an account but cannot move its items or gold. The sign-in to
Plex is no such thing: it is the owner's own at their server.

A secret that loads is kept for the life of the process; one that does not is
looked for again on every call, so a secret the host command makes is seen by
the running brain on its next turn.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import sys
import threading
from typing import Callable

from cryptography.fernet import Fernet, InvalidToken

import fritz_utils

logger = logging.getLogger(__name__)

_WINDOWS = sys.platform == "win32"


def default_path() -> str:
    """%LOCALAPPDATA%\\com.divora.fritz\\gw2-secret.bin: beside the desktop
    app's own files, in Local rather than Roaming, and outside the synced
    repository. The OS's per-user folder, not a setting."""
    local = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    return os.path.join(local, "com.divora.fritz", "gw2-secret.bin")


# Where the secret is kept on Windows. tests/conftest.py points it into the
# test sandbox.
SECRET_PATH = default_path()

# Mixed into DPAPI's protection: another program of this user's that asks
# DPAPI to open the file without it is refused.
_ENTROPY = b"MisterFritz gw2-secret v1"
_SECRET_BYTES = 32
# Fernet's key and the id kept beside each sealed key come from the secret by
# hashes kept apart, so the id in the database says nothing about the key.
_KEY_LABEL = b"MisterFritz gw2 fernet key\x00"
_ID_LABEL = b"MisterFritz gw2 secret id\x00"


class NoSecret(RuntimeError):
    """No secret loads, and none can be made here."""


class Box:
    """Seals and opens keys under one secret. Never holds or shows the key it
    seals, and its id is all it says about its secret."""

    __slots__ = ("id", "_fernet")

    def __init__(self, secret: bytes):
        self.id = hashlib.sha256(_ID_LABEL + secret).hexdigest()[:8]
        self._fernet = Fernet(base64.urlsafe_b64encode(hashlib.sha256(_KEY_LABEL + secret).digest()))

    def __repr__(self) -> str:
        return f"<secret_box.Box {self.id}>"

    def seal(self, owner: str, key: str) -> str:
        """`key`, sealed for `owner`: a token only this secret opens, and
        only for that owner."""
        return self._fernet.encrypt(json.dumps({"owner": owner, "key": key}).encode("utf-8")).decode("ascii")

    def open(self, token: str, owner: str) -> str | None:
        """The key `token` holds, or None: another secret sealed it, it was
        sealed for someone else, or it is not a token at all."""
        try:
            sealed = json.loads(self._fernet.decrypt(token.encode("ascii")))
        except (InvalidToken, ValueError, TypeError, AttributeError):
            return None
        if not isinstance(sealed, dict) or sealed.get("owner") != owner or not isinstance(sealed.get("key"), str):
            return None
        return sealed["key"]


_LOCK = threading.Lock()
_BOX: Box | None = None


def _dpapi(data: bytes, protect: bool) -> bytes | None:
    """CryptProtectData or CryptUnprotectData on `data`, for this Windows
    user, with no prompt. None when Windows refuses."""
    import ctypes
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    def blob(raw: bytes):
        buffer = ctypes.create_string_buffer(raw, len(raw))
        return Blob(len(raw), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char))), buffer

    # Their own handles, so the argtypes set here are set on no one else's.
    crypt32 = ctypes.WinDLL("crypt32")
    kernel32 = ctypes.WinDLL("kernel32")
    call = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    call.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.POINTER(Blob), ctypes.c_void_p,
                     ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
    call.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    source, _source = blob(data)
    entropy, _entropy = blob(_ENTROPY)
    out = Blob()
    cryptprotect_ui_forbidden = 0x1
    if not call(ctypes.byref(source), None, ctypes.byref(entropy), None, None,
                cryptprotect_ui_forbidden, ctypes.byref(out)):
        return None
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        kernel32.LocalFree(ctypes.cast(out.pbData, ctypes.c_void_p))


def _protect(raw: bytes) -> bytes | None:
    return _dpapi(raw, True)


def _unprotect(blob: bytes) -> bytes | None:
    return _dpapi(blob, False)


def _from_file() -> Box | None:
    """The box the file's secret makes, or None: no file, or one DPAPI will
    not open for this user (another Windows profile's, say)."""
    try:
        with open(SECRET_PATH, "rb") as f:
            blob = f.read()
    except FileNotFoundError:
        return None
    except OSError as e:
        logger.warning("The Guild Wars 2 secret could not be read: %s", type(e).__name__)
        return None
    raw = _unprotect(blob)
    if raw is None or len(raw) != _SECRET_BYTES:
        logger.warning("The Guild Wars 2 secret is there but does not open for this Windows user.")
        return None
    return Box(raw)


def _load() -> Box | None:
    if fritz_utils.GW2_KEY_SECRET:
        return Box(fritz_utils.GW2_KEY_SECRET.encode("utf-8"))
    if not _WINDOWS:
        return None
    return _from_file()


def current(*, fresh: bool = False) -> Box | None:
    """The box keys are sealed with, or None when no secret loads.

    `fresh`, for a write about to seal under it: a box read from the file
    is read from it again, as another process may have taken it back
    (unmint) since. GW2_KEY_SECRET's is never re-read: it cannot change."""
    global _BOX
    if fresh and not fritz_utils.GW2_KEY_SECRET:
        with _LOCK:
            _BOX = _load()
            return _BOX
    box = _BOX
    if box is not None:
        return box
    with _LOCK:
        if _BOX is None:
            _BOX = _load()
        return _BOX


def can_keep() -> bool:
    """Whether a key could be sealed now: a secret loads, or this is Windows,
    where mint() can make one. Asked before ArenaNet is, so a key that could
    not be kept is not sent anywhere first."""
    return current() is not None or _WINDOWS


def current_id() -> str | None:
    """The id of the secret in use (what a row's secret_id must match), or
    None when no secret loads."""
    box = current()
    return box.id if box is not None else None


def unmint(box_id: str) -> None:
    """Take back the secret mint() made as `box_id`, for a store whose
    transaction rolled back after it: no row is sealed under it, and the rows
    `before` marked are unmarked by that rollback, so with it kept they would
    stay "active" for good, sealed under a secret gone. Without it, the next
    registration makes one again and marks them. Leaves any other secret."""
    global _BOX
    with _LOCK:
        if _BOX is None or _BOX.id != box_id:
            return
        found = _from_file()
        if found is not None and found.id == box_id:
            os.remove(SECRET_PATH)
        _BOX = None
        logger.warning("The Guild Wars 2 secret just made (%s) was taken back: what it was "
                       "made for was not kept.", box_id)


def _write(blob: bytes) -> None:
    """The protected secret, to a SECRET_PATH that holds none: created with
    O_EXCL, so two processes can never both make one. One there that does not
    open is moved aside first, to the first free .unreadable name, never over
    an earlier one: each may open again where its profile comes back."""
    os.makedirs(os.path.dirname(SECRET_PATH), exist_ok=True)
    if os.path.exists(SECRET_PATH):
        if _from_file() is not None:
            raise FileExistsError("another process made the Guild Wars 2 secret just now")
        aside, n = SECRET_PATH + ".unreadable", 1
        while os.path.exists(aside):
            aside, n = f"{SECRET_PATH}.unreadable.{n}", n + 1
        os.replace(SECRET_PATH, aside)
    fd = os.open(SECRET_PATH, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    try:
        if os.write(fd, blob) != len(blob):
            raise OSError("the Guild Wars 2 secret was not written whole")
        # On disk before the caller commits rows sealed under it: a crash
        # must never leave the database relying on a secret the disk lost.
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        os.remove(SECRET_PATH)
        raise
    os.close(fd)


def mint(before: Callable[[str], None]) -> Box:
    """The secret, made now if none loads: for a registration (plan 15, G4).

    `before(new_id)` runs first. The store marks every row sealed under
    another secret rejected, and bumps their rev, in its open write
    transaction, so a new secret is never made without that: if it raises,
    nothing is made. Call this inside that transaction (BEGIN IMMEDIATE),
    which serialises it with a registration in any other process; one that
    makes a secret here first anyway is refused (FileExistsError), and the
    caller's transaction rolls back.

    A secret that loads is returned as it is, and `before` is not called.
    """
    global _BOX
    with _LOCK:
        box = _BOX or _load()
        if box is not None:
            _BOX = box
            return box
        if not _WINDOWS:
            raise NoSecret("No secret for Guild Wars 2 keys: set GW2_KEY_SECRET.")
        raw = os.urandom(_SECRET_BYTES)
        box = Box(raw)
        blob = _protect(raw)
        if blob is None:
            raise NoSecret("Windows would not protect a new secret for Guild Wars 2 keys.")
        before(box.id)
        _write(blob)
        logger.warning("A new Guild Wars 2 secret was made (%s); keys sealed under any other "
                       "secret are marked rejected.", box.id)
        _BOX = box
        return box
