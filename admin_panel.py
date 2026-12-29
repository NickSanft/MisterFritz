"""Read-only HTML admin panel for Mister Fritz (Phase 9a).

Mounted on its own port (default 8001), bound to 127.0.0.1 only — admins
port-forward over SSH if they want remote access. Shared-password HTTP Basic
auth gates everything; if ADMIN_PANEL_PASSWORD is unset the panel doesn't
start at all.

Built on Starlette (already a transitive dep via the LLM stack) so we don't
need to add FastAPI.

The same app serves the web chat (/chat, its own cookie sign-in) and, when
COMPANION_ENABLED, the desktop companion's WebSocket (/companion, see
companion_api), which only its token guards.
"""
from __future__ import annotations

import asyncio
import base64
import functools
import contextlib
import itertools
import json
import logging
import math
import os
import re
import secrets
import threading
import time
import unicodedata
from pathlib import Path
from typing import Optional
from urllib.parse import quote, urlencode

import queue
import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import (HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse,
                                 Response, StreamingResponse)
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.templating import Jinja2Templates

import io

import markdown as md_lib
import nh3
from starlette.responses import FileResponse

try:
    from PIL import Image as _PILImage
except ImportError:  # pragma: no cover — Pillow ships with the image extra
    _PILImage = None

from bot_adapters import fritz_error, why_not

import chat_auth
import fritz_utils
import privacy
import traces
import uploads
import workspace_store
from fritz_utils import (
    ADMIN_PANEL_PASSWORD,
    ADMIN_PANEL_PORT,
    CHAT_ALLOWED_IMAGE_FORMATS,
    CHAT_ALLOWED_IMAGE_TYPES,
    CHAT_ALLOWED_USERS,
    CHAT_CODE_HIGHLIGHT,
    CHAT_COOKIE_SECRET,
    CHAT_COOKIE_SECURE,
    CHAT_DOC_UPLOAD_MAX_BYTES,
    CHAT_IMAGE_UPLOAD_MAX_BYTES,
    CHAT_PASSWORD,
    DOC_FOLDER,
    DOC_MAX_FILE_MB,
    MessageSource,
    __version__,
    canonical_user_id,
    resolve_identity,
    split_user_id,
    thread_id_for,
)
import identity_store
from observability import audit_log, get_health_snapshot
import prewarm
from scheduler import as_kept as _schedule_as_kept, zone_of as _schedule_zone

logger = logging.getLogger(__name__)

_TEMPLATES_DIR = Path(__file__).parent / "admin_templates"
_STATIC_DIR = Path(__file__).parent / "admin_static"
templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))


# ── Auth ────────────────────────────────────────────────────────────────────

class _SameOriginMiddleware(BaseHTTPMiddleware):
    """Refuse a state-changing request that another site initiated.

    Nothing stopped one. The destructive routes — forget a user, disable a
    workspace, cancel a schedule, reindex, upload — are plain POSTs with no
    token, and the admin surface authenticates with HTTP **Basic**, which has no
    SameSite attribute to lean on. Once a browser has cached the credentials
    for http://127.0.0.1:8001 it replays them on any request to that origin,
    including one a page on some other port or site caused. A form on a page
    the operator happened to be reading could delete somebody's data.

    The check is Fetch metadata, which a page cannot forge: browsers set
    Sec-Fetch-Site themselves and script has no way to change it.

      same-origin  the panel's own forms, and the chat UI's POSTs. Allowed.
      none         the operator typed it or used a bookmark. Allowed.
      same-site    a DIFFERENT origin on the same site — on localhost that
                   means another port, which is exactly the local attack this
                   is for. Refused.
      cross-site   refused.

    A request with no Sec-Fetch-Site at all is allowed, and that is deliberate
    rather than a gap: no browser omits it on a POST, so the header-less case
    is curl, a script, or the test client — the operator themselves, already
    holding the password. Where an Origin IS present without Fetch metadata it
    is compared to the Host, so an older browser is still covered.
    """

    SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
    ALLOWED_SITES = frozenset({"same-origin", "none"})

    async def dispatch(self, request: Request, call_next):
        if request.method in self.SAFE_METHODS:
            return await call_next(request)

        site = request.headers.get("sec-fetch-site")
        if site is not None:
            if site.lower() not in self.ALLOWED_SITES:
                return self._refuse(request, f"Sec-Fetch-Site: {site}")
            return await call_next(request)

        origin = request.headers.get("origin")
        if origin:
            host = request.headers.get("host", "")
            expected = {f"http://{host}", f"https://{host}"}
            if origin not in expected:
                return self._refuse(request, f"Origin: {origin}")
        return await call_next(request)

    @staticmethod
    def _refuse(request: Request, why: str) -> Response:
        audit_log("admin_cross_origin_refused", path=request.url.path,
                  method=request.method, detail=why)
        logger.warning("Refused a cross-origin %s to %s (%s)",
                       request.method, request.url.path, why)
        return PlainTextResponse(
            "This request did not come from the panel itself, so it was not "
            "carried out.", status_code=403)


def _is_the_password(typed: str, password: str) -> bool:
    """In constant time, and as bytes: compare_digest raises on a str with a
    letter outside ASCII, so a password with one let nobody in, and one typed
    by mistake was answered with an error of the server's."""
    return secrets.compare_digest(typed.encode("utf-8", "surrogatepass"), password.encode("utf-8", "surrogatepass"))


class _BasicAuthMiddleware(BaseHTTPMiddleware):
    """HTTP Basic auth keyed by ADMIN_PANEL_PASSWORD.

    Username is ignored; only the password matters. Constant-time compare
    so timing attacks can't fingerprint a partial match.
    """

    def __init__(self, app, password: str):
        super().__init__(app)
        self._password = password

    async def dispatch(self, request: Request, call_next):
        # The chat surface has its own cookie-based identity model and must
        # NOT require the admin password. /static is public — fonts and CSS,
        # and gating them would render /chat/login unstyled behind the admin
        # password prompt. Everything else needs Basic auth.
        path = request.url.path
        if path == "/chat" or path.startswith("/chat/") or path.startswith("/static/"):
            return await call_next(request)

        auth = request.headers.get("authorization", "")
        if not auth.lower().startswith("basic "):
            return _unauthorized()
        try:
            decoded = base64.b64decode(auth[6:]).decode("utf-8", errors="replace")
        except Exception:
            return _unauthorized()
        if ":" not in decoded:
            return _unauthorized()
        username, _, password = decoded.partition(":")
        if not _is_the_password(password, self._password):
            return _unauthorized()
        # Stash the supplied username for audit log attribution. Shared password
        # means anyone could enter any name; we still record what they typed so
        # admins can distinguish each other in practice.
        request.state.admin_username = username or "(unset)"
        return await call_next(request)


class _SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """CSP nonce plus baseline hardening headers on every response.

    script-src is nonce-only, which kills both an injected <script> tag and an
    inline `onerror=` handler if anything ever slips past the nh3 sanitiser in
    _render_markdown. Defence in depth: the sanitiser is the primary control.

    style-src deliberately keeps 'unsafe-inline'. The templates are full of
    <style> blocks and style="…" attributes, and inline CSS is not the
    injection vector here — script is. NEVER write
    `style-src 'nonce-x' 'unsafe-inline'`: a nonce makes 'unsafe-inline' be
    ignored outright, and every style attribute on the page dies.

    font-src 'self' is required or every @font-face is blocked, self-hosted or
    not. Handlers that set their own stricter CSP (chat_asset) are left alone —
    setdefault, not assignment.
    """

    async def dispatch(self, request: Request, call_next):
        nonce = secrets.token_urlsafe(16)
        request.state.csp_nonce = nonce
        response = await call_next(request)
        response.headers.setdefault("Content-Security-Policy", "; ".join([
            "default-src 'none'",
            f"script-src 'nonce-{nonce}'",
            "style-src 'self' 'unsafe-inline'",
            "font-src 'self'",
            "img-src 'self' data:",
            "connect-src 'self'",
            "form-action 'self'",
            "base-uri 'none'",
            "frame-ancestors 'none'",
            "object-src 'none'",
        ]))
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response


def _csp_nonce(request: Request) -> str:
    """Nonce for this response's inline <script>. Exposed to templates as a
    Jinja global. The lazy fallback keeps templates renderable if a handler is
    exercised without the middleware stack (as some tests do)."""
    nonce = getattr(request.state, "csp_nonce", None)
    if nonce is None:
        nonce = secrets.token_urlsafe(16)
        request.state.csp_nonce = nonce
    return nonce


templates.env.globals["csp_nonce"] = _csp_nonce
# A cron's zone, as the bot's /schedule list says it (plan 14 PR 14).
templates.env.filters["cron_zone"] = _schedule_zone
# A reminder set at the desk, whose row holds a moment in UTC.
templates.env.filters["as_kept"] = _schedule_as_kept


def _unauthorized() -> Response:
    return Response(
        status_code=401,
        content="Authentication required.",
        # The charset is how a browser is told to send a letter outside ASCII.
        headers={"WWW-Authenticate": 'Basic realm="MisterFritz admin", charset="UTF-8"'},
    )


# ── Page handlers ───────────────────────────────────────────────────────────

def _collect_users(schedule_manager) -> tuple[list[str], list[str]]:
    """Union of every user_id we have data on (schedules + workspaces + aliases),
    and which of those three couldn't be read: whoever is in that one alone is
    missing.

    Chroma namespaces aren't easily enumerated; users with memories but no
    schedule, workspace or recorded alias won't appear in the listing.
    Acceptable for v1. user_aliases is the widest of the three — it gets a row
    on the first message — so most people now show up here even before they
    create anything.

    Whoever IDENTITY_LINKS treats a listed identity as is listed too: a linked
    identity's memories are counted on that one's row (see _linked_to), which
    may have no row of its own otherwise (a desk's owner, on a brain Discord
    has never written a name to).
    """
    seen: set[str] = set()
    unread = []
    stores = [("schedules", schedule_manager.list_all_schedules)] if schedule_manager is not None else []
    stores += [("workspaces", workspace_store.list_all), ("names", identity_store.list_all)]
    for what, read in stores:
        try:
            seen |= {row["user_id"] for row in read()}
        except Exception as e:
            logger.warning("users list: the %s could not be read: %s", what, e)
            unread.append(what)
    seen |= {resolve_identity(user_id) for user_id in seen}
    return sorted(seen), unread


def _linked_to(user_id: str) -> str | None:
    """Who IDENTITY_LINKS treats `user_id` as, if not as itself.

    Every privacy function follows the link before it reads or deletes (a
    forget acts on the id as given as well: privacy._reached_by), so
    whatever is asked for a linked identity is answered for the other one. A
    desk has a row of its own here (its handshake records the PC's name), and
    linked to its owner that row was the owner's memories and schedules under
    the PC's name, with a Forget button that forgot the owner. So a linked
    identity is shown as what it is, a name for somebody else: nothing on its
    page is read or forgotten through the link, and its memories and
    conversations are on the other one's page. What is kept under its own id
    is shown as its own (see _kept_under_its_own_id).
    """
    primary = resolve_identity(user_id)
    return primary if primary != user_id else None


def _linked_from(user_id: str) -> list[str]:
    """The identities IDENTITY_LINKS treats as `user_id`."""
    return sorted(alias for alias, primary in fritz_utils.IDENTITY_LINKS.items()
                  if primary == user_id and alias != user_id)


def _recorded_name(user_id: str) -> str:
    """The name recorded for `user_id`, or "" if it says nothing the id does not.

    identity_store.display_name never returns "" for an id: with no name it
    falls back to the id's bare part, which, beside the id, is noise.
    """
    name = identity_store.display_name(user_id, default="")
    return "" if name in (user_id, split_user_id(user_id)[1]) else name


def _kept_under_its_own_id(user_id: str, schedule_manager) -> tuple[list[dict] | None, str | None]:
    """The schedules and workspace stored under `user_id` itself, never followed.

    Discord's /schedule add and /workspace enable store under the id that ran
    them, and privacy reads through the link, so for an identity that is
    linked these are on no other page. Read only. Schedules that cannot be
    read are None, not [], as a cell that cannot be counted says "?".
    """
    schedules: list[dict] | None = []
    workspace = None
    if schedule_manager is not None:
        try:
            schedules = schedule_manager.list_schedules(user_id)
        except Exception as e:
            logger.warning("schedules kept under %r could not be read: %s", user_id, e)
            schedules = None
    try:
        workspace = workspace_store.get(user_id)
    except Exception as e:
        logger.warning("the workspace kept under %r could not be read: %s", user_id, e)
    return schedules, workspace


def _has_a_page(user_id: str) -> bool:
    """Whether a page here shows and forgets what is kept under `user_id`:
    not if it is linked on (its page reads through the link), nor if it has a
    "/" in it (the detail route takes one path segment; no identity has one)."""
    return _linked_to(user_id) is None and "/" not in user_id


def _linked_context(user_id: str, linked_to: str, schedule_manager) -> dict:
    """What a linked identity's row and page say about where its data is.

    Links are not chained: what this one stores is kept under linked_to, so
    if that is linked on, its page reads one hop further and no page holds
    it. Except a web name's memories: the web chat resolves its identity
    before ask_stuff resolves it again, so they go one link further than its
    conversation. Walked to the end, the links either stop (a chain) or come
    round again (a loop, which has no end to link anything to).
    """
    schedules, workspace = _kept_under_its_own_id(user_id, schedule_manager)
    path, onward = [user_id], linked_to
    while onward is not None and onward not in path:
        path.append(onward)
        onward = _linked_to(onward)
    linked_on = _linked_to(linked_to)
    memory_home = linked_on if split_user_id(user_id)[0] == "web" and linked_on is not None else linked_to
    return {
        "linked_to": linked_to,
        "linked_on": linked_on,
        "ring": path[path.index(onward):] + [onward] if onward is not None else None,
        "chain_end": path[-1],
        "memory_home": memory_home,
        "memory_home_page": _has_a_page(memory_home),
        # Not _has_a_page: a linked one has a page here, a linked one's. Only
        # an id with "/" in it has none.
        "linked_to_page": "/" not in linked_to,
        "own_schedules": schedules,
        "own_workspace": workspace,
        # Discord is the one surface with a /forget of its own, and a
        # /forget reaches what the account keeps under its own id as well
        # as what the link reaches (privacy._reached_by).
        "forgets_itself": split_user_id(user_id)[0] == "discord",
    }


def _schedule_manager_from_request(request: Request):
    """The schedule manager is attached to app.state at startup."""
    return getattr(request.app.state, "schedule_manager", None)


async def overview(request: Request) -> HTMLResponse:
    snap = get_health_snapshot()
    return templates.TemplateResponse(request, "overview.html", {
        "version": __version__,
        "uptime_sec": int(snap["uptime_sec"]),
        "counters": snap["counters"],
        "errors": snap["errors"],
        "latencies": snap["latencies"],
        "last_error": snap["last_error"],
        "small": sorted(prewarm.small.items()),
        "counts_on": fritz_utils.MODEL_CONTEXT,
    })


async def users_list(request: Request) -> HTMLResponse:
    schedule_manager = _schedule_manager_from_request(request)
    user_ids, unread = _collect_users(schedule_manager)
    rows = []
    for uid in user_ids:
        linked_to = _linked_to(uid)
        if linked_to is not None:
            # Its memories are counted on the row of the identity it is
            # treated as: counted here as well, one person's would be listed
            # twice, the second time under a PC's name. Its schedules and
            # workspace, read as they are stored, are its own.
            linked = _linked_context(uid, linked_to, schedule_manager)
            rows.append({
                "user_id": uid,
                "display_name": identity_store.display_name(uid, default=""),
                "platform": split_user_id(uid)[0] or "legacy",
                **linked,
                "schedule_count": "?" if linked["own_schedules"] is None else len(linked["own_schedules"]),
                "workspace": linked["own_workspace"],
            })
            continue

        # These raise now when a store refuses, rather than returning an empty
        # list that reads as "this person has nothing". One unreadable store
        # must not take down the whole listing, and a cell that cannot be
        # counted says so: "?" is not 0.
        def _count(read) -> object:
            try:
                return len(read())
            except privacy.PrivacyOperationFailed as e:
                logger.warning("users list: %s for %s", e, uid)
                return "?"

        memory_count = _count(lambda: privacy.export_memories(uid))
        schedule_count = _count(lambda: privacy.export_schedules(uid, schedule_manager))
        try:
            workspace = privacy.get_workspace_for_export(uid)
        except privacy.PrivacyOperationFailed as e:
            logger.warning("users list: %s for %s", e, uid)
            workspace = "?"
        platform, _bare = split_user_id(uid)
        rows.append({
            "user_id": uid,
            # The id is opaque now, so the list needs a name to be usable.
            "display_name": identity_store.display_name(uid, default=""),
            "platform": platform or "legacy",
            "memory_count": memory_count,
            "schedule_count": schedule_count,
            "workspace": workspace,
            "linked_to": None,
        })
    return templates.TemplateResponse(request, "users.html", {"users": rows, "unread": unread})


# What a forget that a store refused has left (privacy.forget_all's `failed`),
# as their page says it.
_KEPT = {
    "forget_memories": "their memories", "forget_conversation": "their conversation", "forget_schedules": "their schedules",
    "forget_workspace": "their workspace", "forget_alias": "their name", "forget_relay": "their relayed messages",
    "forget_pictures": "their pictures", "forget_games": "their games", "forget_films": "their place on the lists for films",
    "forget_gw2": "their Guild Wars 2 key",
}
# And what of theirs couldn't be read (privacy.export_user_data's `failed`).
_UNREAD = {
    "export_memories": "their memories", "count_conversation_checkpoints": "their conversation", "export_schedules": "their schedules",
    "get_workspace_for_export": "their workspace", "export_relay": "their relayed messages", "export_games": "their games",
    "export_films": "their place on the lists for films", "export_gw2": "their Guild Wars 2 key",
}


async def user_detail(request: Request) -> HTMLResponse:
    user_id = request.path_params["user_id"]
    schedule_manager = _schedule_manager_from_request(request)
    linked_from = [{"user_id": alias, "display_name": _recorded_name(alias)}
                   for alias in _linked_from(user_id)]
    linked_to = _linked_to(user_id)
    if linked_to is not None:
        # Not export_user_data: it follows the link, and would lay the other
        # identity's memories out under this one's name.
        return templates.TemplateResponse(request, "user_detail.html", {
            "data": None,
            "user_id": user_id,
            "display_name": identity_store.display_name(user_id, default=""),
            "linked_from": linked_from,
            **_linked_context(user_id, linked_to, schedule_manager),
        })
    data = privacy.export_user_data(user_id, schedule_manager)
    return templates.TemplateResponse(request, "user_detail.html", {
        "data": data,
        "user_id": user_id,
        "display_name": identity_store.display_name(user_id, default=""),
        "linked_to": None,
        "linked_from": linked_from,
        # Only what is in the table: the address is whatever was typed.
        "copies": traces.copies(), "copies_days": traces.COPIES_DAYS,
        "kept": [_KEPT[what] for what in request.query_params.get("kept", "").split(",") if what in _KEPT],
        "unread": [_UNREAD.get(what, what) for what in data.get("failed", ())],
        "afresh": request.query_params.get("afresh"),
    })


async def schedules_list(request: Request) -> HTMLResponse:
    schedule_manager = _schedule_manager_from_request(request)
    schedules = []
    unread = False
    if schedule_manager is not None:
        try:
            schedules = schedule_manager.list_all_schedules()
        except Exception as e:
            logger.warning("list_all_schedules failed: %s", e)
            unread = True
    return templates.TemplateResponse(request, "schedules.html", {"schedules": schedules, "unread": unread})


# How he stands with each document (document_engine.how_it_stands), as the
# page says it.
_STANDS = {
    "read": "Read",
    "no text": "Nothing in it he can read: a scan, a picture or an empty file",
    "too large": f"Not read: it is larger than {DOC_MAX_FILE_MB} MB (DOC_MAX_FILE_MB)",
    "kind": "Not read: not a kind he reads",
    "failed": "Couldn't be read: damaged, locked with a password or open in another program",
    "owed": "Couldn't be read yet, and he tries again: open in another program, locked with a password, damaged, or Ollama is away",
    "waiting": "Not read yet: he is at it, or it waits for its turn",
    "new": "Not read yet: he does once somebody next asks him about the documents",
}


def _how_each_stands(paths: list[str]) -> dict[str, str]:
    """By path, in _STANDS' words."""
    try:
        import document_engine
        stands = document_engine.how_it_stands(paths)
        return {path: _STANDS[stands[path]] for path in paths}
    except Exception as e:
        logger.warning("How he stands with the documents can't be told: %s", e)
        return {path: "Can't be told: his log says why" for path in paths}


async def documents_list(request: Request) -> HTMLResponse:
    docs = []
    try:
        for root, _, files in os.walk(DOC_FOLDER):
            for f in files:
                if f.startswith("~$"):
                    continue
                path = Path(root) / f
                stat = path.stat()
                docs.append({
                    "path": os.path.join(root, f),          # as document_engine names it
                    "name": str(path.relative_to(DOC_FOLDER)),
                    "size_bytes": stat.st_size,
                    "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
                })
    except (FileNotFoundError, NotADirectoryError):
        docs = []
    docs.sort(key=lambda d: d["mtime"], reverse=True)
    stands = await asyncio.get_running_loop().run_in_executor(None, _how_each_stands, [d["path"] for d in docs])
    # A name is said only of a document that is there: the address is
    # whatever was typed.
    names = {d["name"] for d in docs}
    added, beside = (name if name in names else None for name in map(request.query_params.get, ("added", "beside")))
    return templates.TemplateResponse(request, "documents.html", {
        "doc_folder": DOC_FOLDER,
        "shared": fritz_utils.DOCUMENTS_SHARED,
        "docs": [{**d, "stands": stands[d["path"]]} for d in docs],
        "refused": _REFUSED_UPLOADS.get(request.query_params.get("refused", "")),
        "added": added,
        "beside": beside,
    })


async def health_json(request: Request) -> JSONResponse:
    """JSON snapshot, same shape as :8000/health but exposed here for
    admins who don't want to remember a second port."""
    return JSONResponse(get_health_snapshot())


# ── Mutating actions (Phase 9b) ──────────────────────────────────────────────
# These are POST-only so a stray GET (link prefetch, browser preview, etc.)
# can't trigger destructive actions. Every action writes an entry to the
# audit log with the admin's Basic-auth username and the target resource.

def _admin(request: Request) -> str:
    return getattr(request.state, "admin_username", "(unknown)")


def _refused_as_linked(request: Request, event: str, user_id: str, linked_to: str) -> Response:
    """An action on a linked identity does nothing, and the audit log says so.

    Its page offers none. This is for a page loaded before the link was made,
    and for a request made by hand: either would have reached what is kept
    under the identity it is linked to, by a name that is not that one's.
    """
    logger.warning("%s refused for %r: it is linked to %r, whose data it would have reached",
                   event, user_id, linked_to)
    audit_log(event, admin=_admin(request), target_user=user_id, refused="linked", linked_to=linked_to)
    return RedirectResponse(url=f"/users/{quote(user_id, safe='')}", status_code=303)


async def forget_user_action(request: Request) -> Response:
    user_id = request.path_params["user_id"]
    linked_to = _linked_to(user_id)
    if linked_to is not None:
        return _refused_as_linked(request, "admin_forget_all", user_id, linked_to)
    schedule_manager = _schedule_manager_from_request(request)
    # Off the event loop. It always blocked (SQLite and Chroma deletes), and
    # now forget_conversation also waits for a turn in flight to commit: on the
    # loop, that would stall every other request on the panel, web chat
    # streams included, for as long as the turn ran.
    result = await asyncio.get_running_loop().run_in_executor(
        None, functools.partial(privacy.forget_all, user_id, schedule_manager))
    audit_log(
        "admin_forget_all", admin=_admin(request),
        target_user=user_id, result=result,
    )
    if kept := result.get("failed"):
        # Back to their page, which says what is still there.
        return RedirectResponse(url=f"/users/{quote(user_id, safe='')}?kept={','.join(kept)}", status_code=303)
    return RedirectResponse(url="/users", status_code=303)


async def forget_conversation_action(request: Request) -> Response:
    """Start a new conversation with them, on every surface: /forget
    conversation from Discord, for whoever has no Discord. Nothing else of
    theirs goes."""
    user_id = request.path_params["user_id"]
    linked_to = _linked_to(user_id)
    if linked_to is not None:
        return _refused_as_linked(request, "admin_forget_conversation", user_id, linked_to)
    try:
        # Off the event loop: it waits for a turn in flight.
        removed = await asyncio.get_running_loop().run_in_executor(None, privacy.forget_conversation, user_id)
        audit_log("admin_forget_conversation", admin=_admin(request), target_user=user_id, removed=removed)
        said = "yes"
    except privacy.PrivacyOperationFailed as e:
        logger.error("admin forget conversation failed for %s: %s", user_id, e)
        audit_log("admin_forget_conversation", admin=_admin(request), target_user=user_id, error=str(e))
        said = "no"
    return RedirectResponse(url=f"/users/{quote(user_id, safe='')}?afresh={said}", status_code=303)


async def disable_workspace_action(request: Request) -> Response:
    user_id = request.path_params["user_id"]
    linked_to = _linked_to(user_id)
    if linked_to is not None:
        return _refused_as_linked(request, "admin_disable_workspace", user_id, linked_to)
    try:
        removed = privacy.forget_workspace(user_id)
    except privacy.PrivacyOperationFailed as e:
        # The audit line is the record an operator goes back to, so a refusal
        # belongs in it. Reporting removed=False would claim there was nothing
        # to remove.
        logger.error("admin disable workspace failed for %s: %s", user_id, e)
        audit_log(
            "admin_disable_workspace", admin=_admin(request),
            target_user=user_id, error=str(e),
        )
        return RedirectResponse(url=f"/users/{user_id}", status_code=303)
    audit_log(
        "admin_disable_workspace", admin=_admin(request),
        target_user=user_id, removed=removed,
    )
    return RedirectResponse(url=f"/users/{user_id}", status_code=303)


async def cancel_schedule_action(request: Request) -> Response:
    schedule_id = request.path_params["schedule_id"]
    schedule_manager = _schedule_manager_from_request(request)
    removed = False
    target_user = None
    if schedule_manager is not None:
        # Find the owner so we can delete via the normal API (which goes through
        # APScheduler too, not just the DB row).
        for s in schedule_manager.list_all_schedules():
            if s["id"] == schedule_id:
                target_user = s["user_id"]
                break
        if target_user is not None:
            try:
                removed = schedule_manager.remove_schedule(schedule_id, target_user)
            except Exception as e:
                logger.warning("admin cancel_schedule(%s) failed: %s", schedule_id, e)
    audit_log(
        "admin_cancel_schedule", admin=_admin(request),
        schedule_id=schedule_id, target_user=target_user, removed=removed,
    )
    return RedirectResponse(url="/schedules", status_code=303)


async def reindex_document_action(request: Request) -> Response:
    """Re-enqueue a document so the watchdog worker re-ingests it.

    Imports document_engine lazily so admin_panel can be imported in tests
    without dragging in the entire LLM stack.
    """
    form = await request.form()
    doc_name = (form.get("name") or "").strip()
    if not doc_name:
        audit_log("admin_reindex_document", admin=_admin(request), error="missing-name")
        return RedirectResponse(url="/documents", status_code=303)
    full_path = os.path.abspath(os.path.join(DOC_FOLDER, doc_name))
    # Defence-in-depth: the path must stay inside DOC_FOLDER.
    doc_folder_abs = os.path.abspath(DOC_FOLDER)
    if not full_path.startswith(doc_folder_abs + os.sep) and full_path != doc_folder_abs:
        audit_log(
            "admin_reindex_document", admin=_admin(request),
            error="path-escape", attempted=doc_name,
        )
        return RedirectResponse(url="/documents", status_code=303)
    enqueued = False
    if os.path.isfile(full_path):
        try:
            import document_engine
            # Named as the folder's walk and the watcher name it, or what is
            # stored of it isn't found, and a second copy is put beside it.
            named = os.path.join(DOC_FOLDER, os.path.relpath(full_path, doc_folder_abs))
            document_engine.INGESTION_QUEUE.put(("reindex", named))
            enqueued = True
        except Exception as e:
            logger.warning("admin reindex(%s) failed: %s", full_path, e)
    audit_log(
        "admin_reindex_document", admin=_admin(request),
        document=doc_name, enqueued=enqueued,
    )
    return RedirectResponse(url="/documents", status_code=303)


# ── /chat — local chat UI (Phase web-chat-1) ────────────────────────────────
# A separate identity model from the admin panel, but no longer an unguarded
# one: /chat/login requires CHAT_PASSWORD (deliberately NOT falling back to
# ADMIN_PANEL_PASSWORD, so chat access never hands out the panel's secret).
#
# The distinction that matters: the cookie proves the perimeter was cleared,
# not WHICH person cleared it. The username still decides whose memories,
# schedules and thread you get, and anyone past the password can type someone
# else's name — narrow that with CHAT_ALLOWED_USERS. Threat model is "me and
# my friends"; per-user separation needs the invite tokens costed in
# DECISIONS.md #2, not this.

# The longest message he takes here, as at the desk (companion_protocol).
CHAT_MESSAGE_MAX_CHARS = 8000


def _chat_user(request: Request) -> str | None:
    """Return the verified chat *display name* from the cookie, or None.

    Kept as-is because the cookie stores what the human typed. Anything that
    reaches a store must go through _chat_identity instead.

    What let them in is looked at on every request, not only as they signed
    in: the password as it is now (chat_auth.signing_key), whether there is
    one at all, and CHAT_ALLOWED_USERS.
    """
    password = getattr(request.app.state, "chat_password", None)
    if not password:
        return None
    name = chat_auth.verify_cookie(request.cookies.get(chat_auth.COOKIE_NAME),
                                   chat_auth.signing_key(CHAT_COOKIE_SECRET, password))
    if name and CHAT_ALLOWED_USERS and name not in CHAT_ALLOWED_USERS:
        return None
    return name


def _chat_identity(request: Request) -> tuple[str | None, str | None]:
    """(canonical id, display name) from the signed cookie, or (None, None).

    The web namespace is what stops a self-asserted cookie name from reaching
    a Discord user's data: `web-alice` and `discord-1234` are different keys no
    matter what someone types at the login form. IDENTITY_LINKS is the explicit
    opt-in that used to be implicit — see resolve_identity.
    """
    name = _chat_user(request)
    if not name:
        return None, None
    return resolve_identity(canonical_user_id("web", name)), name


def _sanitise_chat_username(username: str) -> str:
    """The stored form of a self-asserted chat username, or "" if unusable.

    Derived by round-tripping through canonical_user_id so the cookie's name
    and the identity minted from it CANNOT disagree. It used to be an inline
    copy of the same charset, which is the drift this whole change exists to
    remove: if the two ever diverged, the cookie would say `alice.` while every
    store said `web-alice`.
    """
    try:
        _platform, safe = split_user_id(canonical_user_id("web", username))
    except ValueError:
        return ""
    return safe


def _chat_thread_id(user_id: str) -> str:
    """LangGraph thread id for a web-chat identity.

    Now a thin pass-through to `thread_id_for`. The `web-` namespace lives in
    the identity itself, so the CHAT_THREAD_PREFIX doubling is gone along with
    the third of four divergent regexes, and CHAT_SHARE_DISCORD_THREAD is
    retired in favour of IDENTITY_LINKS — which links the whole identity
    (memories, schedules, workspace) rather than only the thread, and so can
    actually deliver the "one conversation across surfaces" the flag promised.
    """
    if not user_id:
        return ""
    # "web" is the channel key, so the web surface branches like any other
    # channel when THREADS_PER_CHANNEL is enabled. Passing nothing was
    # identical while the flag was off — and would have silently made the web
    # the ONE surface that kept a single global thread the moment it was
    # turned on, which is exactly the sort of divergence that only shows up
    # after someone flips a flag and cannot reproduce the report.
    return thread_id_for(user_id, "web")


# Markdown extensions enabled for Fritz's replies. fenced_code handles ```py
# blocks; tables / nl2br polish the natural prose he tends to emit.
#
# codehilite adds Pygments syntax highlighting, gated by CHAT_CODE_HIGHLIGHT so
# it can be switched off without a deploy if it ever misbehaves. guess_lang is
# off deliberately: with it on, Pygments guesses a language for every unlabelled
# fence and cheerfully colours prose, shell transcripts and log dumps as if they
# were code.
_MARKDOWN_EXTENSIONS = ["fenced_code", "tables", "nl2br"]
_MARKDOWN_CONFIGS: dict = {}
if CHAT_CODE_HIGHLIGHT:
    _MARKDOWN_EXTENSIONS = ["fenced_code", "codehilite", "tables", "nl2br"]
    _MARKDOWN_CONFIGS = {"codehilite": {"guess_lang": False}}

# Fence languages, in document order: ```python -> "python".
_FENCE_LANG_RE = re.compile(r"^[ \t]*(?:```|~~~)[ \t]*([A-Za-z0-9_+#.-]+)", re.M)
# Fence OPENER with an optional language: group(1) is the marker, so the
# matching close can be recognised; group(2) is the language or "".
_FENCE_OPEN_RE = re.compile(r"(```+|~~~+)[ 	]*([A-Za-z0-9_+#.-]*)")
_CODEHILITE_DIV_RE = re.compile(r'<div class="codehilite">')


def _label_code_languages(html: str, source: str) -> str:
    """Re-attach each fence's language to its rendered block as `data-lang`.

    codehilite REMOVES the `class="language-python"` that fenced_code emits on
    its own (verified), so by the time the HTML exists the language is gone —
    and a fence carries no filename either. Rather than a custom treeprocessor,
    read the languages back off the markdown source and zip them onto the
    rendered blocks, which appear in the same order.

    Unlabelled fences produce no data-lang and the client falls back to a plain
    "code" chip, so a mismatch degrades to the design's zero-cost fallback
    rather than mislabelling anything.
    """
    langs = _fence_languages(source)
    blocks = _CODEHILITE_DIV_RE.findall(html)
    # Zipping by position is only safe if the two lists describe the SAME
    # blocks. They diverged in two ways, and both shifted every label one block
    # along rather than failing:
    #   - an UNLABELLED fence renders a block but contributed no entry, so a
    #     later ```python landed on the earlier block;
    #   - an INDENTED code block renders a block with no fence at all.
    # A wrong language is worse than none, so a mismatch labels nothing and the
    # client falls back to its plain "code" chip — which is what this
    # function's docstring always claimed happened.
    if not langs or len(blocks) != len(langs):
        return html
    counter = {"i": 0}

    def _sub(match):
        i = counter["i"]
        counter["i"] += 1
        lang = langs[i] if i < len(langs) else None
        if not lang:
            return match.group(0)
        return f'<div class="codehilite" data-lang="{lang}">'

    return _CODEHILITE_DIV_RE.sub(_sub, html)


def _fence_languages(source: str) -> list:
    """Every fence OPENER in document order, as a language or None.

    Tracks open/close state so a closing fence is never counted as another
    block, and records unlabelled fences as None so the list stays aligned with
    what actually renders.
    """
    langs = []
    in_fence = False
    marker = ""
    for line in (source or "").splitlines():
        stripped = line.lstrip()
        if not in_fence:
            m = _FENCE_OPEN_RE.match(stripped)
            if m:
                in_fence = True
                marker = m.group(1)[:3]
                langs.append((m.group(2) or "").lower() or None)
        elif stripped.startswith(marker):
            in_fence = False
    return langs

# Attribute allowlist for _sanitise_html.
#
# Two things about this that are easy to get wrong:
#   1. nh3's `attributes=` REPLACES the default map wholesale rather than
#      extending it, so it must be built from a dict() copy of the defaults —
#      passing a bare {"span": {"class"}} would also strip href from <a> and
#      src/alt from <img>.
#   2. The default map has NO entry at all for div/pre/code/span, so a plain
#      nh3.clean() removes every class attribute. That silently reduces
#      syntax-highlighted code blocks to inert markup: Pygments still runs,
#      the spans are still emitted, and every styling hook is gone. Nothing
#      errors and no naive test catches it, because <pre> and the code text
#      both survive.
_NH3_ATTRIBUTES = dict(nh3.ALLOWED_ATTRIBUTES)
for _tag in ("div", "pre", "code", "span", "table"):
    _NH3_ATTRIBUTES[_tag] = (_NH3_ATTRIBUTES.get(_tag) or set()) | {"class"}
# data-lang carries the fence's language to the code block's title chip. Values
# are constrained to [A-Za-z0-9_+#.-] by _FENCE_LANG_RE before they get here.
_NH3_ATTRIBUTES["div"] = _NH3_ATTRIBUTES["div"] | {"data-lang"}


def _sanitise_html(html: str) -> str:
    """Strip scripting from rendered markdown, keeping styling classes.

    python-markdown passes raw HTML through verbatim, and the chat template
    renders replies with `| safe` into innerHTML — so anything the model can be
    talked into emitting reaches the DOM. Everything Fritz says goes through
    here before it is rendered.
    """
    if not html:
        return ""
    return nh3.clean(html, attributes=_NH3_ATTRIBUTES)


def _render_markdown(text: str) -> str:
    """Render markdown to sanitised HTML. Used for Fritz's replies in the chat
    history and for the final state of a streamed message."""
    if not text:
        return ""
    html = md_lib.markdown(
        text, extensions=_MARKDOWN_EXTENSIONS,
        extension_configs=_MARKDOWN_CONFIGS,
    )
    html = _label_code_languages(html, text)
    return _sanitise_html(html)


def _doc_to_message(checkpoint_msg) -> dict | None:
    """Convert a LangGraph checkpoint message into a chat-view dict.
    Returns None for messages we shouldn't render (system, empty, tool calls)."""
    # langchain messages have .type ("human" | "ai" | "system" | "tool") and .content
    msg_type = getattr(checkpoint_msg, "type", None)
    content = getattr(checkpoint_msg, "content", None)
    if not content or not isinstance(content, str):
        return None
    content = content.strip()
    if not content:
        return None
    # Stamped by mister_fritz at message creation (checkpoints carry no time of
    # their own). Absent for anything written before that landed — the template
    # omits the <time> element rather than inventing one, because a wrong time
    # reads worse than no time.
    ts = (getattr(checkpoint_msg, "additional_kwargs", None) or {}).get("ts")
    if msg_type == "human":
        return {"role": "user", "content": content, "html": None, "ts": ts}
    if msg_type == "ai":
        return {"role": "fritz", "content": content,
                "html": _render_markdown(content), "ts": ts}
    return None


def _load_chat_history(user_id: str, limit: int = 40) -> list[dict]:
    """The last `limit` messages of their conversation, as the page shows them
    ({role, content, html} dicts), those he is himself shown no more among
    them (mister_fritz.said_so_far): a refresh lost all but the last few just
    after a trim. Best-effort — returns [] on any failure."""
    if not user_id:
        return []
    try:
        # Lazy import — same reasoning as in chat_send.
        import gw2_tools
        from mister_fritz import GATE_CLOSED_MARKS, _without_gw2, said_so_far
        thread_id = _chat_thread_id(user_id)
        if not thread_id:
            return []
        messages = said_so_far(thread_id, limit)
        # A thread linked to another surface's (IDENTITY_LINKS) may hold
        # Guild Wars 2 answers given there. The web chat's name is typed, not
        # proven: unless GW2_WEB_ENABLED, its page shows none of them, as its
        # turns are shown none (plans/15-guild-wars-2.md, G5).
        if not gw2_tools.gate("web", True):
            messages = _without_gw2(messages, marks=GATE_CLOSED_MARKS)
    except Exception as e:
        logger.warning("Could not load chat history for %s: %s", user_id, e)
        return []

    out: list[dict] = []
    for m in messages:
        converted = _doc_to_message(m)
        if converted is not None:
            out.append(converted)
    return out


def _set_chat_cookie(request: Request, response: Response, username: str) -> None:
    token = chat_auth.make_cookie(username, chat_auth.signing_key(CHAT_COOKIE_SECRET, request.app.state.chat_password))
    response.set_cookie(
        chat_auth.COOKIE_NAME, token,
        max_age=chat_auth.COOKIE_MAX_AGE_SECONDS,
        httponly=True, samesite="lax", secure=CHAT_COOKIE_SECURE,
    )


async def chat_page(request: Request) -> HTMLResponse:
    identity, display = _chat_identity(request)
    if not identity:
        # Without a password there is nothing to sign in to, and it says so.
        off = not getattr(request.app.state, "chat_password", None)
        return templates.TemplateResponse(request, "chat_login.html", {"off": off})
    # Refresh the cookie on every page view so active users don't get logged
    # out on day 31.
    # Phase 3: hydrate the page with the last 40 messages from the LangGraph
    # checkpoint so a refresh doesn't lose context.
    history = await asyncio.get_running_loop().run_in_executor(
        None, _load_chat_history, identity, 40,
    )
    response = templates.TemplateResponse(request, "chat.html", {
        "username": display,
        "messages": history,
        "message_max": CHAT_MESSAGE_MAX_CHARS,
        "picture_max": CHAT_IMAGE_UPLOAD_MAX_BYTES,
        "picture_too_large": _PICTURE_TOO_LARGE,
        "picture_kinds": _PICTURE_KINDS,
    })
    _set_chat_cookie(request, response, display)
    return response


async def chat_login(request: Request) -> Response:
    """Exchange the shared chat password + a username for an identity cookie.

    The password is the perimeter ("may you be here at all"); the username is
    only namespacing ("whose memories, schedules and thread"). Anyone holding
    the password can still claim any name and read that person's conversation
    — set CHAT_ALLOWED_USERS to narrow it, or wait for per-user invite tokens.

    Note the route is unthrottled. compare_digest closes the timing channel but
    nothing rate-limits guessing; that is acceptable while the panel is bound
    to 127.0.0.1 and reached over an SSH tunnel, and not otherwise.
    """
    chat_password = getattr(request.app.state, "chat_password", None)
    form = await request.form()
    username = (form.get("username") or "").strip()
    password = form.get("password") or ""

    # Fail closed. Without a configured secret the old behaviour was to mint an
    # identity for anyone who could reach the port, which is the hole this
    # closes — so refuse rather than fall back to something weaker.
    if not chat_password:
        audit_log("chat_login", result="disabled")
        return templates.TemplateResponse(request, "chat_login.html", {"off": True}, status_code=503)

    if not isinstance(password, str) or not _is_the_password(password, chat_password):
        audit_log("chat_login", result="bad_password",
                  attempted_user=_sanitise_chat_username(username) or "(unusable)",
                  client=request.client.host if request.client else None)
        return templates.TemplateResponse(request, "chat_login.html", {
            "error": "Wrong password.",
        }, status_code=401)

    safe = _sanitise_chat_username(username)
    if not safe:
        # Re-render with an error.
        return templates.TemplateResponse(request, "chat_login.html", {
            "error": "Pick a username with at least one letter or number.",
        })
    if CHAT_ALLOWED_USERS and safe not in CHAT_ALLOWED_USERS:
        audit_log("chat_login", result="not_allowlisted", user_id=safe)
        return templates.TemplateResponse(request, "chat_login.html", {
            "error": "That username is not on the allowlist for this instance.",
        }, status_code=403)

    response = RedirectResponse(url="/chat", status_code=303)
    _set_chat_cookie(request, response, safe)
    # The cookie still carries the human-readable name; the canonical id is
    # derived from it on every request. Recording the alias here means the
    # admin panel can show a name for a web user who has never sent a message.
    identity = canonical_user_id("web", safe)
    identity_store.record(identity, safe, "web")
    audit_log("chat_login", user_id=identity, result="ok")
    return response


async def chat_logout(request: Request) -> Response:
    identity, _display = _chat_identity(request)
    response = RedirectResponse(url="/chat", status_code=303)
    response.delete_cookie(chat_auth.COOKIE_NAME)
    if identity:
        audit_log("chat_logout", user_id=identity)
    return response


# The synchronous no-JS fallback (POST /chat/send) was deleted per DECISIONS.md
# #3. It was a second, diverging copy of the ask_stuff + _render_markdown wiring
# that every chat change — sanitisation, identity, thread ids — had to be made
# in twice and kept in sync, and it had already drifted: it rendered raw
# exception text back to the user and omitted `is_admin`, so the page lost
# controls after any error. Nothing proved a real no-JS browser worked through
# it. /chat/stream is the only send path now.


# Sentinel pushed onto the streaming queue when the agent finishes.
_CHAT_STREAM_DONE = object()


async def chat_stream(request: Request) -> Response:
    """Server-Sent Events endpoint. Runs ask_stuff in a worker thread; the
    streaming_callback puts events on a queue.Queue that the SSE generator
    drains. Emits:
      - event=reset    data=              (clear the bubble; new answer segment)
      - event=token    data=<delta text>  (APPEND — not the accumulated text)
      - event=progress data=<tool notice>
      - event=done     data=<JSON {text, html, images}>   (exactly one)
      - event=error    data=<message>     (instead of done on failure)

    A client that goes away stops the turn: see _CancelOnEndStreamingResponse.
    That is the "Enough" button, which aborts the fetch, but also a reload, a
    closed tab or a dropped connection. The server cannot tell them apart.
    """
    identity, user = _chat_identity(request)
    if not identity:
        return Response(status_code=401, content="Not signed in.")

    form = await request.form()
    # A form's line ends are two characters each, whatever was typed.
    message = (form.get("message") or "").replace("\r\n", "\n").strip()
    if not message:
        return Response(status_code=400, content="Empty message.")
    if len(message) > CHAT_MESSAGE_MAX_CHARS:
        # The page doesn't send one (chat.html).
        return Response(status_code=413, content=f"Message longer than {CHAT_MESSAGE_MAX_CHARS} characters.")

    schedule_manager = _schedule_manager_from_request(request)
    # What the page shows beside the message goes with it, and nothing else:
    # one taken off again was still sent. A page from before it said so: all.
    shown = {name for name in form.getlist("picture") if name} if "picture" in form else None
    pending_images = uploads.take(identity, shown)
    if shown and len(pending_images) < len(shown):
        uploads.drop(pending_images)
        return Response(status_code=409, content="That picture is no longer here. Please attach it again.")
    source = MessageSource.DISCORD_TEXT_AND_IMAGE if pending_images else MessageSource.LOCAL
    event_queue: queue.Queue = queue.Queue()
    cancel_event = threading.Event()

    def _streaming_callback(delta: str, accumulated: str, restart: bool = False) -> None:
        # ask_stuff invokes this from a worker thread; queue.Queue is thread-safe.
        #
        # `token` carries ONLY the new text and the client appends, so a long
        # reply costs O(n) bytes on the wire instead of O(n^2) — previously
        # every frame re-sent the whole reply so far.
        #
        # `reset` means the model started a fresh answer segment — it narrated
        # before calling a tool and then began again. Without it the client
        # would concatenate the preamble onto the real answer.
        if restart:
            event_queue.put(("reset", ""))
        event_queue.put(("token", delta))

    def _progress_callback(progress_text: str) -> None:
        # Tool progress messages: "Searching the web...", etc. Surfaced to the
        # client as a separate event so the UI can render them as ephemeral
        # italic lines instead of replacing the streaming bubble's content.
        event_queue.put(("progress", progress_text))

    def _invoke_agent() -> None:
        from mister_fritz import ask_stuff
        try:
            response_data = ask_stuff(
                message,
                source,
                identity,
                progress_callback=_progress_callback,
                streaming_callback=_streaming_callback,
                user_image_paths=pending_images or None,
                schedule_manager=schedule_manager,
                thread_id=_chat_thread_id(identity),
                display_name=user,
                cancel_event=cancel_event,
                # A session of its own, but a name only typed: Guild Wars 2
                # only with GW2_WEB_ENABLED (gw2_tools.gate).
                surface="web", private=True,
            )
            reply = response_data.get("text") if isinstance(response_data, dict) else str(response_data)
            image_paths = response_data.get("image_paths", []) if isinstance(response_data, dict) else []
            interrupted = isinstance(response_data, dict) and response_data.get("interrupted", False)
            audit_log("chat_message", user_id=identity, chars=len(message),
                      attached_images=len(pending_images),
                      result="interrupted" if interrupted else "ok",
                      reply_chars=len(reply or ""), streamed=True)
            # The 'done' frame carries both the raw text and the rendered HTML
            # so the client doesn't have to ship a markdown parser. Image paths
            # are encoded as a JSON-ish pipe-separated list to avoid newline
            # issues in the SSE data field.
            done_payload = {
                "text": reply or "",
                "html": _render_markdown(reply or ""),
                "images": [_chat_asset_url(p) for p in image_paths],
            }
            event_queue.put(("done", json.dumps(done_payload)))
        except Exception as e:
            logger.exception("Chat stream failed for %s", identity)
            audit_log("chat_message", user_id=identity, chars=len(message),
                      result="error", error=str(e), streamed=True)
            # Butler copy plus a log ref, not the raw exception. The web surface
            # had the same leak the Discord one did — a WinError or a stack
            # frame in the chat bubble is both poor and needlessly revealing.
            # The real exception is already in the log and the audit entry.
            event_queue.put(("error", fritz_error("chat_stream", e, note=why_not(e))))
        finally:
            uploads.drop(pending_images)
            event_queue.put(_CHAT_STREAM_DONE)

    # Use a plain daemon thread (not run_in_executor) so the worker is
    # independent of whatever event loop is driving the response. This matters
    # under TestClient, which uses per-request loops; an executor task on the
    # request loop can be torn down before the generator runs.
    threading.Thread(target=_invoke_agent, name="chat-stream-worker", daemon=True).start()

    async def _event_generator():
        # Hand-format SSE frames so we avoid sse-starlette's internal
        # asyncio.Event (used for keep-alive), which gets bound to the request
        # loop and explodes under TestClient's per-request loops.
        while True:
            try:
                item = event_queue.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.05)
                continue
            if item is _CHAT_STREAM_DONE:
                return
            event, data = item
            # SSE wire format: an optional `event: <name>` line, one or more
            # `data: <value>` lines (one per logical line in the payload),
            # then a blank line as the frame terminator.
            data_lines = "".join(f"data: {chunk}\n" for chunk in str(data).split("\n"))
            yield f"event: {event}\n{data_lines}\n".encode("utf-8")

    return _CancelOnEndStreamingResponse(_event_generator(), cancel_event,
                                         media_type="text/event-stream")


class _CancelOnEndStreamingResponse(StreamingResponse):
    """A StreamingResponse that sets `cancel_event` however it ends.

    This is how a client that has gone stops its turn. After a normal finish
    the turn is already over and setting the event does nothing.

    Two simpler places were measured first, through this app's middleware
    stack, and neither is reliable. request.is_disconnected() never returned
    True: the generator polling it was cancelled first. A `finally` inside the
    generator usually ran, but not when the hang-up landed while Starlette was
    in `await send(...)`. Then its task is cancelled with the generator parked
    at `yield`, and the finally waits until a cyclic garbage collection
    finalises it. With gc disabled it never ran, and in a review's measurements
    the model went on for 40-50 more tokens at 200 tokens/s. __call__ always
    unwinds.
    """

    def __init__(self, content, cancel_event: threading.Event, **kwargs):
        super().__init__(content, **kwargs)
        self._cancel_event = cancel_event

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._cancel_event.set()


# Roots that /chat/assets/<path> is allowed to serve from. Anything outside
# these dirs is a path-escape attempt.
def _chat_asset_roots() -> list[str]:
    return [
        os.path.abspath("output"),
        os.path.abspath("temp_images"),
    ]


def _chat_asset_url(path: str) -> str | None:
    """Translate an absolute filesystem path (as returned by Fritz's image
    tools) into a /chat/assets URL the browser can fetch. Returns None for
    paths outside the allowed roots."""
    if not path:
        return None
    abs_path = os.path.abspath(path)
    for root in _chat_asset_roots():
        if abs_path == root or abs_path.startswith(root + os.sep):
            rel = os.path.relpath(abs_path, os.path.dirname(root))
            # Use forward slashes for URL even on Windows.
            return "/chat/assets/" + rel.replace(os.sep, "/")
    return None


# Extension → Content-Type allowlist for /chat/assets. Deriving the type here
# rather than letting Starlette guess is the point: a file that somehow lands
# in a root with an executable extension becomes a 404, not a same-origin HTML
# document served next to the chat session's cookie.
_CHAT_ASSET_CONTENT_TYPES = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".gif": "image/gif", ".webp": "image/webp",
}
# Deliberately NOT Content-Disposition: attachment — thumbnails and generated
# images have to render inline. An allowlisted image type plus nosniff plus a
# sandboxing CSP gets the same safety without breaking them.
_CHAT_ASSET_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; sandbox; frame-ancestors 'none'",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "private, max-age=60",
}


async def chat_asset(request: Request) -> Response:
    """Serve a file from one of the chat-asset roots (./output, ./temp_images).
    Requires an authed chat user; rejects paths that escape the roots."""
    identity, _display = _chat_identity(request)
    if not identity:
        return Response(status_code=401, content="Not signed in.")
    rel = request.path_params["path"]
    if not rel:
        return Response(status_code=404)
    media_type = _CHAT_ASSET_CONTENT_TYPES.get(os.path.splitext(rel)[1].lower())
    if media_type is None:
        return Response(status_code=404)
    for root in _chat_asset_roots():
        root_parent = os.path.dirname(root)
        full = os.path.abspath(os.path.join(root_parent, rel))
        if full == root or full.startswith(root + os.sep):
            if not os.path.isfile(full):
                continue
            # temp_images holds uploads, each in its person's own folder
            # (uploads.folder), so only the uploader may fetch their own.
            # Compared as an exact directory match: the previous filename-prefix
            # form was unsafe because '_' is a legal identity character, so
            # "web-alice_" also prefixed web-alice_2's uploads.
            # ./output holds images Fritz generated; those are named
            # generated_image-<ts>.png with no owner recorded anywhere, so they
            # stay readable by any signed-in chat user until there is a registry.
            if os.path.basename(root) == "temp_images" and \
                    os.path.dirname(full) != uploads.folder(identity):
                audit_log("chat_asset_denied", user_id=identity, path=rel)
                return Response(status_code=404)
            return FileResponse(full, media_type=media_type,
                                headers=dict(_CHAT_ASSET_HEADERS))
    return Response(status_code=404)


async def chat_history(request: Request) -> JSONResponse:
    """Return the recent message history for the cookie's user as JSON.
    Used by clients that want to refresh without a full page reload."""
    identity, user = _chat_identity(request)
    if not identity:
        return JSONResponse({"error": "not signed in"}, status_code=401)
    history = await asyncio.get_running_loop().run_in_executor(
        None, _load_chat_history, identity, 40,
    )
    return JSONResponse({"username": user, "messages": history})


async def chat_forget(request: Request) -> Response:
    """Clear the LangGraph checkpoint for the current user — the next message
    starts a fresh conversation. Doesn't touch memories or schedules.

    Back to /chat once it is gone, and only then: the page follows that with
    its fetch and says it has been burned, which it used to say of a refusal
    and of a sign-in that had run out, both sent back the same way."""
    identity, _display = _chat_identity(request)
    if not identity:
        return Response(status_code=401, content="You are not signed in, so nothing was deleted.")
    try:
        # "Burn the correspondence" aborts the reply in flight and posts here
        # at once. forget_conversation waits for that turn to commit before it
        # deletes, which is why this runs off the event loop.
        removed = await asyncio.get_running_loop().run_in_executor(
            None, functools.partial(privacy.forget_conversation, identity,
                                    thread_id=_chat_thread_id(identity)),
        )
    except privacy.PrivacyOperationFailed as e:
        logger.error("chat forget conversation failed for %s: %s", identity, e)
        audit_log("chat_forget_conversation", user_id=identity, error=str(e))
        return Response(status_code=500, content="The conversation could not be deleted: it is all still there.")
    audit_log("chat_forget_conversation", user_id=identity, removed=removed)
    return RedirectResponse(url="/chat", status_code=303)


# ── Phase web-chat-4: file uploads ───────────────────────────────────────────

# What no file may be called on Windows, whatever comes after its first dot.
_RESERVED_NAMES = re.compile(r"(con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³]) *(\.|$)", re.IGNORECASE)


def _unseen(c: str) -> bool:
    """A control character, a line's end or a mark that turns the text round.
    Not the joiners a word in Persian or Hindi has in it."""
    return c not in "\u200c\u200d" and (unicodedata.category(c)[0] == "C" or unicodedata.category(c) in ("Zl", "Zp"))


def _safe_filename(name: str) -> str:
    """The name a document sent to the panel is kept under: its own, in
    whatever script, with "_" for what a name can't have in it: a path's
    parts, what Windows refuses, and characters nobody sees. Every letter
    outside ASCII was one, and two names in Cyrillic or Chinese became the
    same."""
    base = unicodedata.normalize("NFC", re.split(r"[/\\]", name or "")[-1])
    base = "".join("_" if c in '<>:"|?*' or _unseen(c) else c for c in base)
    stem, dot, ext = base.rpartition(".")
    # Neither begins nor ends in what one system hides, or another drops. And
    # Linux counts its length in bytes.
    stem = (stem if dot else base).strip(" .")[:80].encode()[:200].decode(errors="ignore").rstrip(" .") or "document"
    if _RESERVED_NAMES.match(stem) or stem.startswith("~$"):        # "~$": Office's own note (_is_document)
        stem = f"_{stem}"
    ext = re.sub(r"[^a-zA-Z0-9]", "", ext)[:8] if dot else ""
    return f"{stem}.{ext}" if ext else stem


def _called(folder: str, name: str) -> str:
    """`name` as it stands in `folder`: on Windows "Notes.md" is "notes.md"."""
    there = os.listdir(folder)
    return name if name in there else next((n for n in there if n.lower() == name.lower()), name)


def _put_down(folder: str, name: str, raw: bytes, replace: bool) -> tuple[str, str | None]:
    """Keep `raw` in `folder` as `name`, and say what it is called there, and
    beside which: another document of that name stays, unless it is to be
    replaced, and this one has a number after its own. All of it or nothing:
    it is written under a name of its own first, one the folder's watcher
    passes over, so a full disk costs nobody the document that was there."""
    part = os.path.join(folder, f"~${secrets.token_hex(8)}.part")
    try:
        with open(part, "xb") as f:
            f.write(raw)
        if replace:
            name = _called(folder, name)
            os.replace(part, os.path.join(folder, name))
            return name, None
        stem, ext = os.path.splitext(name)
        for number in itertools.count(1):
            called = f"{stem} ({number}){ext}" if number > 1 else name
            path = os.path.join(folder, called)
            beside = _called(folder, name) if number > 1 else None
            try:
                if os.name == "nt":
                    os.rename(part, path)       # refused where there is one
                else:
                    open(path, "xb").close()    # elsewhere that takes its place
                    os.replace(part, path)
                return called, beside
            except FileExistsError:
                with open(path, "rb") as f:
                    if f.read(len(raw) + 1) == raw:
                        return _called(folder, called), beside      # sent before
    finally:
        with contextlib.suppress(OSError):      # it has its own name by now
            os.unlink(part)


def _safe_stem(name: str) -> str:
    """Sanitised basename with any client-supplied extension discarded.

    The caller appends a canonical extension derived from the sniffed content —
    never from the upload's filename or its declared Content-Type. _safe_filename
    keeps whatever extension the client sent, and "html" and "svg" survive its
    character filter intact, which is how an uploaded file could end up served
    back as a same-origin document.
    """
    base = os.path.basename(name or "upload")
    stem, dot, _ext = base.rpartition(".")
    stem = stem if dot else base
    return re.sub(r"[^a-zA-Z0-9._-]", "_", stem)[:80] or "upload"


def _sniff_image_format(raw: bytes) -> str | None:
    """Return the Pillow format name if `raw` really is an allowed image, else None.

    The declared Content-Type is not evidence — any script can send
    `image/png` with an HTML or SVG body. Verified against Pillow 12: open()
    raises UnidentifiedImageError on an HTML document, on an SVG document, and
    even on PNG magic bytes followed by HTML. verify() checks structure without
    decoding pixels, so a decompression bomb is not materialised here; the size
    cap applied before this call is the other half of that guarantee.
    """
    sniffed = _sniff_image(raw)
    return sniffed[0] if sniffed else None


def _sniff_image(raw: bytes) -> tuple[str, int, int] | None:
    """As _sniff_image_format, but also returns (width, height).

    The dimensions come free — Pillow has already parsed the header to
    determine the format — and the chat's image card captions uploads with
    "<w>×<h> · <FORMAT>". Reading them here is what makes that caption possible
    without opening the file a second time.
    """
    if not raw or _PILImage is None:
        return None
    try:
        with _PILImage.open(io.BytesIO(raw)) as img:
            fmt, size = img.format, img.size
            img.verify()
    except Exception:
        return None
    if fmt not in CHAT_ALLOWED_IMAGE_FORMATS:
        return None
    return fmt, int(size[0]), int(size[1])


def _size(most: int) -> str:
    """A limit in bytes, as a person says it."""
    return f"{most / 1024 / 1024:g} MB" if most % (1024 * 1024) == 0 else f"{most:,} bytes"


# Why a picture isn't taken, as the page says it.
_PICTURE_TOO_LARGE = f"That picture is too large: I take one of up to {_size(CHAT_IMAGE_UPLOAD_MAX_BYTES)}."
_PICTURE_KINDS = f"That is no picture I can look at. I take {', '.join(sorted(CHAT_ALLOWED_IMAGE_FORMATS)[:-1])} and {max(CHAT_ALLOWED_IMAGE_FORMATS)}."

# Why a document isn't, by what the page's address says of it.
_REFUSED_UPLOADS = {
    "none": "No file came with that.",
    "kind": "That isn't a kind he reads. He takes Word (.docx), PDF, Excel (.xlsx), CSV and plain text (.txt, .md).",
    "size": f"That is too large: the most he takes here is {_size(CHAT_DOC_UPLOAD_MAX_BYTES)}. "
            f"Put into the folder itself, he reads one of up to {DOC_MAX_FILE_MB} MB.",
    "name": "It couldn't be put in his folder: the disk is full, one of that name is open in another program, or the name is one "
            "this PC won't have. His log says which. Nothing that was there is changed.",
}


async def chat_upload_image(request: Request) -> Response:
    """Accept a multipart-form image and save it to ./temp_images/, where it
    waits for the message it goes with: /chat/stream passes it to ask_stuff
    as user_image_paths, and deletes it once that is over (uploads)."""
    user, _display = _chat_identity(request)
    if not user:
        return JSONResponse({"error": "not signed in"}, status_code=401)

    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "missing file field"}, status_code=400)

    # Order matters: cheap header check, then the size cap, then the decode.
    # Keeping the cap before the sniff bounds what Pillow is asked to parse.
    content_type = (getattr(upload, "content_type", "") or "").lower().split(";")[0].strip()
    if content_type not in CHAT_ALLOWED_IMAGE_TYPES:
        audit_log("chat_upload_image", user_id=user, result="rejected_type",
                  content_type=content_type)
        return JSONResponse({"error": _PICTURE_KINDS}, status_code=415)

    raw = await upload.read()
    if len(raw) > CHAT_IMAGE_UPLOAD_MAX_BYTES:
        audit_log("chat_upload_image", user_id=user, result="rejected_size",
                  bytes=len(raw), cap=CHAT_IMAGE_UPLOAD_MAX_BYTES)
        return JSONResponse({"error": _PICTURE_TOO_LARGE}, status_code=413)

    sniffed = _sniff_image(raw)
    if sniffed is None:
        audit_log("chat_upload_image", user_id=user, result="rejected_content",
                  declared_type=content_type, bytes=len(raw))
        return JSONResponse({"error": _PICTURE_KINDS}, status_code=415)
    fmt, width, height = sniffed
    canonical_ext, _canonical_mime = CHAT_ALLOWED_IMAGE_FORMATS[fmt]

    ts = int(time.time())
    # Extension comes from what the bytes actually are, never from the client.
    safe_name = f"{_safe_stem(getattr(upload, 'filename', 'upload'))}.{canonical_ext}"
    # Ownership lives in a DIRECTORY, not a filename prefix. The prefix form
    # ("<safe_user>_<ts>_<name>") could not be checked safely: '_' is a legal
    # identity character, so a startswith("web-alice_") test also matched
    # web-alice_2's uploads and let one user read another's files. A directory
    # component can be compared with ==, which has no such ambiguity. It is
    # named after the identity, so chat_asset's check matches even after a
    # rename — and never contains a character Windows rejects in a path.
    target = uploads.save(user, f"{ts}_{safe_name}", raw)
    # Not its name: this line stays when the picture has gone.
    audit_log("chat_upload_image", user_id=user, result="ok", bytes=len(raw))
    # width/height/format feed the chat's image card caption ("1440×900 · PNG").
    # They come from the sniffed bytes, not from anything the client asserted.
    return JSONResponse({
        "ok": True,
        "url": _chat_asset_url(target),
        "name": safe_name,
        "width": width,
        "height": height,
        "format": fmt,
    })


async def upload_document_action(request: Request) -> Response:
    """Accept a document and drop it into DOC_FOLDER for the watchdog.

    Lives on the admin surface rather than /chat, because DOC_FOLDER is shared
    knowledge that every user's RAG queries read from. The chat cookie carries
    a self-asserted name, not a credential — gating on is_admin(cookie_name)
    meant anyone who knew the chat password could type the owner's username and
    inject documents into the shared corpus. _BasicAuthMiddleware has already
    required ADMIN_PANEL_PASSWORD by the time this runs.
    """
    def refused(why: str) -> Response:
        return RedirectResponse(url=f"/documents?refused={why}", status_code=303)

    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read") or not upload.filename:
        return refused("none")

    safe_name = _safe_filename(getattr(upload, "filename", "upload"))
    # Defer to document_engine's supported extensions list.
    try:
        from document_engine import SUPPORTED_EXTENSIONS
    except Exception:
        SUPPORTED_EXTENSIONS = (".docx", ".pdf", ".xlsx", ".csv", ".txt", ".md")
    _, dot, ext = safe_name.rpartition(".")
    if not dot or f".{ext.lower()}" not in SUPPORTED_EXTENSIONS:
        audit_log("admin_upload_document", admin=_admin(request),
                  result="bad_ext", filename=safe_name)
        return refused("kind")

    raw = await upload.read()
    if len(raw) > CHAT_DOC_UPLOAD_MAX_BYTES:
        audit_log("admin_upload_document", admin=_admin(request),
                  result="rejected_size", bytes=len(raw), cap=CHAT_DOC_UPLOAD_MAX_BYTES)
        return refused("size")

    os.makedirs(DOC_FOLDER, exist_ok=True)
    target = os.path.abspath(os.path.join(DOC_FOLDER, safe_name))
    # Guard against path-escape via filename (extra belt to _safe_filename).
    doc_root = os.path.abspath(DOC_FOLDER)
    if not (target == doc_root or target.startswith(doc_root + os.sep)):
        audit_log("admin_upload_document", admin=_admin(request),
                  result="path_escape", filename=safe_name)
        return refused("name")

    try:
        name, beside = _put_down(doc_root, safe_name, raw, replace=form.get("replace") == "on")
    except OSError as e:
        logger.warning("A document couldn't be kept as %s: %s", target, e)
        audit_log("admin_upload_document", admin=_admin(request),
                  result="not_kept", filename=safe_name, error=str(e))
        return refused("name")

    audit_log("admin_upload_document", admin=_admin(request),
              result="ok", path=os.path.join(doc_root, name), bytes=len(raw))
    said = {"added": name, "beside": beside} if beside else {"added": name}
    return RedirectResponse(url=f"/documents?{urlencode(said)}", status_code=303)


# ── App factory + server boot ───────────────────────────────────────────────

# Distinguishes "caller said nothing about chat_password" (use the configured
# value) from "caller explicitly passed None" (chat disabled). Both are
# legitimate and they must not collapse into each other.
_UNSET = object()

def create_app(password: str, schedule_manager=None, chat_password: str | None = _UNSET) -> Starlette:
    """Build the Starlette app with the passwords baked in. Exposed as a
    factory so tests can construct it without spinning up uvicorn.

    `password` gates the admin panel via HTTP Basic; `chat_password` gates
    /chat/login. They are separate secrets on purpose — chat access must not
    confer admin access. Omitting `chat_password` takes the configured
    fritz_utils.CHAT_PASSWORD; passing None explicitly disables chat, which is
    a different thing and has to stay distinguishable.
    """
    routes = [
        Route("/", overview, name="overview"),
        Route("/users", users_list, name="users"),
        Route("/users/{user_id}", user_detail, name="user_detail"),
        Route("/schedules", schedules_list, name="schedules"),
        Route("/documents", documents_list, name="documents"),
        Route("/health", health_json, name="health"),
        # Mutating actions (POST only).
        Route("/users/{user_id}/forget", forget_user_action,
              methods=["POST"], name="forget_user"),
        Route("/users/{user_id}/conversation/forget", forget_conversation_action,
              methods=["POST"], name="forget_conversation"),
        Route("/users/{user_id}/workspace/disable", disable_workspace_action,
              methods=["POST"], name="disable_workspace"),
        Route("/schedules/{schedule_id}/cancel", cancel_schedule_action,
              methods=["POST"], name="cancel_schedule"),
        Route("/documents/reindex", reindex_document_action,
              methods=["POST"], name="reindex_document"),
        Route("/documents/upload", upload_document_action,
              methods=["POST"], name="upload_document"),
        # Chat surface (cookie auth; no admin password required).
        Route("/chat", chat_page, name="chat"),
        Route("/chat/login", chat_login, methods=["POST"], name="chat_login"),
        Route("/chat/logout", chat_logout, methods=["POST"], name="chat_logout"),
        Route("/chat/stream", chat_stream, methods=["POST"], name="chat_stream"),
        Route("/chat/forget", chat_forget, methods=["POST"], name="chat_forget"),
        Route("/chat/history", chat_history, name="chat_history"),
        Route("/chat/assets/{path:path}", chat_asset, name="chat_asset"),
        Route("/chat/upload/image", chat_upload_image,
              methods=["POST"], name="chat_upload_image"),
        # Public static assets (self-hosted fonts + CSS). Exempt from Basic
        # auth in _BasicAuthMiddleware so /chat/login can style itself.
        Mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static"),
    ]
    # The desktop companion, only when it is switched on AND has its token,
    # which is all that guards it: the middleware below is HTTP-only. Read
    # from fritz_utils when the app is built, so tests can patch it, and
    # imported only then, so the panel never loads it otherwise.
    if fritz_utils.COMPANION_ENABLED and fritz_utils.COMPANION_TOKEN:
        import companion_api
        routes += companion_api.routes()
    app = Starlette(
        routes=routes,
        middleware=[
            # Outermost: the nonce must exist before a handler renders a
            # template, and the headers apply to auth failures too.
            Middleware(_SecurityHeadersMiddleware),
            Middleware(_BasicAuthMiddleware, password=password),
            # INSIDE the auth check, deliberately. A refusal here is a
            # statement about an authenticated request, and running it first
            # would answer 403 to requests that have not proved who they are.
            Middleware(_SameOriginMiddleware),
        ],
    )
    app.state.schedule_manager = schedule_manager
    app.state.chat_password = CHAT_PASSWORD if chat_password is _UNSET else chat_password
    return app


_PANEL_THREAD: Optional[threading.Thread] = None


def panel_is_serving() -> bool:
    """True while the panel's server thread is alive.

    A failed bind (the port already taken) does not raise to the caller:
    uvicorn logs it and exits its own thread, after start_admin_panel has
    already returned the port. main_local polls this so it can exit instead of
    standing there serving nothing.
    """
    return _PANEL_THREAD is not None and _PANEL_THREAD.is_alive()


def start_admin_panel(schedule_manager=None) -> Optional[int]:
    """Spin up the admin panel in a background thread.

    Returns the port if started (or already serving), or None if disabled (no
    password set). Bound to 127.0.0.1 only — port-forward over SSH for remote access.
    """
    if not ADMIN_PANEL_PASSWORD:
        logger.info("ADMIN_PANEL_PASSWORD not set — admin panel disabled.")
        return None

    global _PANEL_THREAD
    if _PANEL_THREAD is not None and _PANEL_THREAD.is_alive():
        # Called again in the same process. on_ready fires on every gateway
        # reconnect, and the port is not something two servers can share: the
        # second bind loses and leaves a dead thread behind, while the app it
        # built holds a different schedule_manager than the live one. Report
        # the port that IS serving.
        logger.debug("Admin panel already serving on :%d", ADMIN_PANEL_PORT)
        return ADMIN_PANEL_PORT

    if not CHAT_PASSWORD:
        logger.warning(
            "CHAT_PASSWORD not set — the web chat at :%d/chat is DISABLED and will "
            "refuse every login. Set CHAT_PASSWORD in .env to enable it. It is "
            "deliberately separate from ADMIN_PANEL_PASSWORD so that giving "
            "someone chat access does not give them the admin panel.",
            ADMIN_PANEL_PORT,
        )

    app = create_app(ADMIN_PANEL_PASSWORD, schedule_manager=schedule_manager)
    server = Server(server_config(app, ADMIN_PANEL_PORT))
    import companion_bind
    remote = companion_bind.address()

    def _run() -> None:
        asyncio.run(_serve_panel(server, remote, schedule_manager))

    t = threading.Thread(target=_run, name="admin-panel", daemon=True)
    t.start()
    _PANEL_THREAD = t
    logger.info(
        "Admin panel started at http://127.0.0.1:%d/ — HTTP Basic, any username + ADMIN_PANEL_PASSWORD",
        ADMIN_PANEL_PORT,
    )
    if fritz_utils.COMPANION_ENABLED and fritz_utils.COMPANION_TOKEN:
        also = (f" and {companion_bind.url(remote, ADMIN_PANEL_PORT)} (COMPANION_BIND, "
                "while that address is on this PC)") if remote else ""
        logger.info(
            "Desktop companion at ws://127.0.0.1:%d/companion%s — COMPANION_TOKEN only, "
            "up to %d clients", ADMIN_PANEL_PORT, also, fritz_utils.COMPANION_MAX_CLIENTS,
        )
    return ADMIN_PANEL_PORT


async def _serve_panel(server: uvicorn.Server, remote: Optional[str], schedule_manager=None) -> None:
    """The panel's server and, with COMPANION_BIND, /companion's second
    listener beside it, on this one loop (companion_bind says why one).

    The panel's server is awaited here as it always was, so a failed bind
    still ends this thread (panel_is_serving), and its end ends the second
    listener with it. That one catches everything of its own, so nothing it
    does can end the panel.
    """
    if remote is None:
        await server.serve()
        return
    import companion_bind
    second = asyncio.ensure_future(companion_bind.supervise(remote, ADMIN_PANEL_PORT, schedule_manager))
    try:
        await server.serve()
    finally:
        second.cancel()


class Server(uvicorn.Server):
    """uvicorn's, but it listens again when its listener is closed under it.

    Windows' event loop closes a listening socket for good when an accept
    fails: a few connections broken off before they were let in are enough.
    uvicorn then serves whoever is connected, and nobody new. Any program on
    this PC could leave the panel, the chat and the desk's line so until Fritz
    was started again. Whoever is connected notices nothing of it here.
    """

    _said = -math.inf

    async def on_tick(self, counter: int) -> bool:
        # Ten times a second, by uvicorn's own clock.
        for i, listener in enumerate(self.servers):
            if any(s.fileno() == -1 for s in listener.sockets):
                await self._listen_again(i)
        return await super().on_tick(counter)

    async def _listen_again(self, i: int) -> None:
        config = self.config

        # As uvicorn's startup() makes them.
        def protocol() -> asyncio.Protocol:
            return config.http_protocol_class(config=config, server_state=self.server_state, app_state=self.lifespan.state)

        try:
            self.servers[i] = await asyncio.get_running_loop().create_server(
                protocol, host=config.host, port=config.port, backlog=config.backlog)
            how = "listening there again"
        except OSError as e:
            how = f"can't listen there again just now ({e}), and trying on"
        if time.monotonic() - self._said >= 60:
            self._said = time.monotonic()
            logger.warning("The listener on %s:%d was closed under the server; %s.", config.host, config.port, how)


def server_config(app, port: int, host: str = "127.0.0.1") -> uvicorn.Config:
    """The panel's uvicorn settings: here so a test can serve exactly these.

    The panel is bound to 127.0.0.1, whatever else is configured: widening it
    would widen the panel and the chat. COMPANION_BIND puts /companion alone on
    a second address, with these same settings on that `host`
    (companion_bind).

    `ws`: uvicorn's "auto" picks its websockets.legacy protocol, which the
    websockets package has deprecated since 14.0; the sans-I/O one is its
    maintained path. It sends no keepalive pings of its own, so /companion's
    heartbeat is companion_api's.

    `ws_max_size`: uvicorn's default is 16 MiB, and a frame is read whole
    before the token has been seen. 1 MiB holds a 30-second push-to-talk clip
    (16 kHz mono PCM16, plan 14 PR 9) in one binary frame; anything larger is
    closed with 1009. Text frames are capped far lower in companion_api.

    `ws_per_message_deflate`: off. Over loopback it saves nothing, and it let
    16 KiB on the wire become 16 MiB to parse.
    """
    return uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
        ws="websockets-sansio",
        ws_max_size=WS_MAX_FRAME_BYTES,
        ws_per_message_deflate=False,
    )


WS_MAX_FRAME_BYTES = 1024 * 1024
