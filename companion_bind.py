"""/companion on a second address of this PC (plans/17-desktop-phase-5.md, PR 20).

With COMPANION_BIND set to one address of this PC (its Tailscale address, say)
and the companion on, the brain listens there too, on ADMIN_PANEL_PORT, for
/companion and nothing else: no panel, no chat, no assets, so anything else
asked there is a 404. Loopback is unchanged: the panel serves /companion there
as it always has.

The listener runs on the panel's own event loop, beside the panel's server
(admin_panel._serve_panel), never on a thread of its own: companion_api's
sessions keep the loop they run on, and the weather's shared fetch starts over
whenever it is asked from another loop. So a desk on each address shares one
COMPANION_MAX_CLIENTS count and one weather.

A Tailscale address is on this PC only while Tailscale is connected and signed
in: it may be missing at start, and it may go and come back. supervise() binds
it whenever it is there, tries again every RETRY_S while it isn't, and stops
serving there when a probe finds it gone. Nothing it does can end the loop, and
the panel and the chat with it: it catches everything, uvicorn's SystemExit
included.
"""
from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket

import uvicorn
from starlette.applications import Starlette

import fritz_utils

logger = logging.getLogger(__name__)

# Between binds while the address isn't here, and after the listener fails.
RETRY_S = 30.0
# Between checks that a bound address is still on this PC.
PROBE_EVERY_S = 30.0
# uvicorn's graceful shutdown once the address has gone: a desk on the far
# side of a link that vanished never answers the close, and uvicorn would
# otherwise wait for it for ever.
SHUTDOWN_S = 5.0

_LOOPBACK = ipaddress.ip_address("127.0.0.1")


def address() -> str | None:
    """Where the second listener goes, or None for none: the companion off
    (create_app serves it only with its token), COMPANION_BIND left at
    127.0.0.1, where the panel serves it already, or anything but one plain
    IP address of one machine. validate_config refuses those at start; this
    holds without it, since this binds the address itself."""
    if not (fritz_utils.COMPANION_ENABLED and fritz_utils.COMPANION_TOKEN):
        return None
    host = fritz_utils.COMPANION_BIND
    ip = fritz_utils.plain_ip_address(host)
    if ip is None or ip.is_unspecified or ip == _LOOPBACK:
        return None
    return host


def url(host: str, port: int) -> str:
    """The desk's Settings › Brain address for `host`."""
    return f"ws://{f'[{host}]' if ':' in host else host}:{port}/companion"


def app(schedule_manager=None) -> Starlette:
    """/companion and nothing else. Imported here, as create_app imports it,
    so loading this module never loads the companion.

    With the panel's own `schedule_manager` on its state, where companion_api
    looks for it: without, a desk here could set no reminder, and one it had
    shown came back at each of its starts."""
    import companion_api
    alone = Starlette(routes=companion_api.routes())
    alone.state.schedule_manager = schedule_manager
    return alone


def _family(host: str) -> socket.AddressFamily:
    return socket.AF_INET6 if ":" in host else socket.AF_INET


def _bind(host: str, port: int) -> socket.socket:
    """A listening socket on `host`, or OSError: the address isn't on this PC
    (WSAEADDRNOTAVAIL on Windows), or something else has the port there.
    create_server reuses an address on POSIX only: on Windows, SO_REUSEADDR
    would let another program bind the same port beside it."""
    return socket.create_server((host, port), family=_family(host))


def _here(host: str) -> bool:
    """Whether `host` is an address of this PC just now: a bind to it, on a
    port of the system's choosing."""
    try:
        with socket.socket(_family(host), socket.SOCK_STREAM) as probe:
            probe.bind((host, 0))
    except OSError:
        return False
    return True


def _config(host: str, port: int, schedule_manager=None) -> uvicorn.Config:
    """The panel's own settings (its WebSocket protocol, frame cap and no
    deflate), on `host`. Nothing proxies to this address, so a peer is who
    its own address says, never an X-Forwarded-For it sent. The app has no
    lifespan to run, and a lifespan task left waiting when the panel's loop
    ends is logged as an error."""
    import admin_panel
    config = admin_panel.server_config(app(schedule_manager), port, host=host)
    config.proxy_headers = False
    config.lifespan = "off"
    config.timeout_graceful_shutdown = SHUTDOWN_S
    return config


async def supervise(host: str, port: int, schedule_manager=None) -> None:
    """Serve /companion alone on `host` for as long as the loop runs."""
    away = False        # said that it can't listen there, until it has
    while True:
        try:
            try:
                sock = _bind(host, port)
            except OSError as e:
                if not away:
                    logger.warning(
                        "companion: can't listen on %s just now (%s), so /companion is on "
                        "127.0.0.1 alone until it can. Tried again every %ds: a Tailscale "
                        "address is there only while Tailscale is connected and signed in.",
                        url(host, port), e, RETRY_S,
                    )
                    away = True
                await asyncio.sleep(RETRY_S)
                continue
            away = False
            await _serve(sock, host, port, schedule_manager)
        except (Exception, SystemExit):
            logger.exception("companion: the listener on %s failed; trying again in %ds",
                             url(host, port), RETRY_S)
        await asyncio.sleep(RETRY_S)


async def _serve(sock: socket.socket, host: str, port: int, schedule_manager=None) -> None:
    """Serve the bound socket until the address goes from this PC, or the
    socket is closed under it. Owns `sock` from here: it is closed on the way
    out however that is, so a later bind finds the port free."""
    server: uvicorn.Server | None = None
    watch: asyncio.Future | None = None
    try:
        server = uvicorn.Server(_config(host, port, schedule_manager))
        watch = asyncio.ensure_future(_watch(server, sock, host))
        logger.info("Desktop companion also at %s (COMPANION_BIND)", url(host, port))
        await server.serve(sockets=[sock])
    finally:
        if watch is not None:
            watch.cancel()
        # Cancelled mid-serve (the panel's loop ending), uvicorn never shuts
        # down: close its listener here, so a panel started again can bind.
        for listener in getattr(server, "servers", ()):
            listener.close()
        sock.close()


async def _watch(server: uvicorn.Server, sock: socket.socket, host: str) -> None:
    while True:
        await asyncio.sleep(PROBE_EVERY_S)
        if sock.fileno() == -1:
            # Windows' event loop closes a listening socket for good when an
            # accept fails (a connection reset before it was taken, say), and
            # uvicorn serves on with nothing to accept from.
            logger.warning("companion: the listener on %s stopped accepting; listening there again",
                           url(host, server.config.port))
            server.should_exit = True
            return
        if not _here(host):
            logger.warning(
                "companion: %s has gone from this PC (Tailscale disconnected or signed "
                "out?): /companion stops there, and is served again once it's back.", host,
            )
            server.should_exit = True
            return
