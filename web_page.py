"""A page of the public web, as text (agent_tools.scrape_web).

Anybody who talks to Fritz can give him an address, and so can any page he
reads, so an address is a stranger's:

- Nothing on this PC or the home network is read, for anybody: not a router's
  page, nor what another program serves here (Ollama's, his own admin panel's).
  Where a name leads is looked up once, every address it gives must be public,
  and the connection is made to one of those, so a name that leads elsewhere a
  moment later gains nothing. Each redirect is a connection of its own, and is
  looked at the same way. He goes straight there, not through a proxy set on
  this PC, which would look the name up itself.
- A page is given FETCH_SECONDS in all, not for each piece of it as httpx has
  it: one that never ends would hold up the person's conversation for good. The
  looking up of a name can't be stopped, so the last one may run past it.
- No more than MAX_BYTES of it is kept, unpacked. Of a page cut short by either,
  what came is read. What comes with a redirect isn't read at all.
- And READ_SECONDS to be read in. Python's HTML parser goes over some broken
  markup again and again: 200 KB of "<![" kept it busy for minutes.
"""
from __future__ import annotations

import codecs
import contextlib
import ipaddress
import re
import socket
import ssl
import threading
import time
import zlib
from html.parser import HTMLParser

import httpcore
import httpx

MAX_BYTES = 2_000_000
FETCH_SECONDS = 20.0
READ_SECONDS = 5.0
CONNECT_SECONDS = 5.0
MAX_REDIRECTS = 10

NOT_PUBLIC = ("I only read pages on the public web: not one on this PC or a home network, and no address with a "
              "password in it. Nothing was read.")
NOT_A_PAGE = "That address holds no page of text (a picture, a sound, a PDF or another file), so I can't read it."
TOO_SLOW = "That page was too slow to come, so I stopped waiting for it."


class Refused(Exception):
    """A page he doesn't read, in words of his own that hold nothing of its
    address."""


# ── Where a name leads ───────────────────────────────────────────────────────

_PUBLIC_V6 = ipaddress.ip_network("2000::/3")
# IPv4 inside IPv6, for networks that have only the latter: the gateway goes to
# the IPv4 address in its last 32 bits.
_NAT64 = ipaddress.ip_network("64:ff9b::/96")


def is_public(address: str) -> bool:
    """Whether `address` is one of the internet's: not this PC's own, a home
    network's, a provider's shared one (100.64.0.0/10), nor for many at once."""
    ip = ipaddress.ip_address(address)
    if ip.version == 6:
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif ip in _NAT64:
            ip = ipaddress.ip_address(int(ip) & 0xFFFFFFFF)
        elif ip not in _PUBLIC_V6:
            return False
    return ip.is_global and not ip.is_multicast


def _at_home(address: str, port: int) -> bool:
    """Whether a public address is this PC's own, or, with IPv6, on its own
    network, where every device has one: what this PC would call from is then
    the same address, or shares its first 64 bits. Nothing is sent."""
    ip = ipaddress.ip_address(address)
    try:
        with socket.socket(socket.AF_INET6 if ip.version == 6 else socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect((address, port))
            own = ipaddress.ip_address(probe.getsockname()[0])
    except OSError:
        return False    # no way there at all: connecting fails too
    return own == ip or (ip.version == own.version == 6 and int(own) >> 64 == int(ip) >> 64)


def addresses(host: str, port: int) -> list[str]:
    """Every address `host` has, in the order to try them. Refused unless all
    of them are public."""
    try:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as e:
        raise httpcore.ConnectError("no address was found for it") from e
    out = list(dict.fromkeys(str(entry[4][0]) for entry in found))
    if not out or any(not is_public(a) or _at_home(a, port) for a in out):
        raise Refused(NOT_PUBLIC)
    return out


# ── Fetching it ──────────────────────────────────────────────────────────────

class _Stream(httpcore.NetworkStream):
    """A connection whose every wait ends when the page's time does."""

    def __init__(self, inner: httpcore.NetworkStream, until: float) -> None:
        self._inner, self._until = inner, until

    def _left(self, timeout: float | None) -> float:
        left = self._until - time.monotonic()
        if left <= 0:
            raise httpcore.ReadTimeout("the page's time is up")
        return left if timeout is None else min(timeout, left)

    def read(self, max_bytes, timeout=None):
        return self._inner.read(max_bytes, self._left(timeout))

    def write(self, buffer, timeout=None):
        self._inner.write(buffer, self._left(timeout))

    def close(self):
        self._inner.close()

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        return _Stream(self._inner.start_tls(ssl_context, server_hostname, self._left(timeout)), self._until)

    def get_extra_info(self, info):
        return self._inner.get_extra_info(info)


class _PublicOnly(httpcore.NetworkBackend):
    """Connects to the addresses it has itself looked at, and no others."""

    def __init__(self, until: float) -> None:
        self._until = until
        self._sockets = httpcore.SyncBackend()

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        failed: Exception | None = None
        for address in addresses(host, port):
            left = self._until - time.monotonic()
            if left <= 0:
                raise httpcore.ConnectTimeout("the page's time is up")
            try:
                return _Stream(self._sockets.connect_tcp(address, port, min(CONNECT_SECONDS, left), local_address,
                                                         socket_options), self._until)
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as e:
                failed = e    # its next: IPv6 is often there and leads nowhere
        raise failed or httpcore.ConnectError("no address was found for it")


class _Body(httpx.SyncByteStream):
    def __init__(self, stream) -> None:
        self._stream = stream

    def __iter__(self):
        yield from self._stream

    def close(self) -> None:
        self._stream.close()


class _Transport(httpx.BaseTransport):
    """httpx's own offers no way to say how a connection is made."""

    def __init__(self, until: float) -> None:
        # None is kept for another request: it would be found again by the
        # site's name, without a look at where that leads now.
        self._pool = httpcore.ConnectionPool(ssl_context=_ssl_context(), network_backend=_PublicOnly(until),
                                             max_keepalive_connections=0)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        url = request.url
        answer = self._pool.handle_request(httpcore.Request(
            method=request.method,
            url=httpcore.URL(scheme=url.raw_scheme, host=url.raw_host, port=url.port, target=url.raw_path),
            headers=request.headers.raw, content=request.stream, extensions=request.extensions))
        return httpx.Response(answer.status, headers=answer.headers, stream=_Body(answer.stream),
                              extensions=answer.extensions)

    def close(self) -> None:
        self._pool.close()


_SSL: ssl.SSLContext | None = None
_SSL_LOCK = threading.Lock()


def _ssl_context() -> ssl.SSLContext:
    """Made once, as reading the certificates takes a while."""
    global _SSL
    with _SSL_LOCK:
        if _SSL is None:
            _SSL = httpx.create_ssl_context()
        return _SSL


def _looked_at(request: httpx.Request) -> None:
    """Each request, a redirect's too, before it is made."""
    # One with no scheme at all is told so by httpcore.
    if request.url.scheme not in ("", "http", "https") or request.url.userinfo:
        raise Refused(NOT_PUBLIC)


@contextlib.contextmanager
def _answer(client: httpx.Client, url: str):
    """The page's answer, its body still to come, once every redirect has been
    followed. Not by httpx, which reads what comes with each one whole, and
    unpacks it: a redirect of a few KB took hundreds of MB."""
    request = client.build_request(method="GET", url=url)
    for _ in range(MAX_REDIRECTS + 1):
        response = client.send(request, stream=True)
        try:
            if response.next_request is None:
                yield response
                return
            request = response.next_request
        finally:
            response.close()
    raise httpx.TooManyRedirects("It sent me on too many times.", request=request)


# The ways a page may be packed. Any other word there ("none", "utf-8") is a
# mistake of the site's, and says nothing.
_PACKED = frozenset({"gzip", "x-gzip", "deflate", "br", "zstd", "compress", "x-compress"})


def _unpacked(response: httpx.Response):
    """The body, unpacked piece by piece and never a great deal at once: a few
    thousand bytes can hold gigabytes."""
    packed = [way for way in re.split(r"[\s,]+", response.headers.get("content-encoding", "").lower()) if way in _PACKED]
    if not packed:
        yield from response.iter_raw()
        return
    if packed not in (["gzip"], ["x-gzip"], ["deflate"]):
        raise Refused(NOT_A_PAGE)    # he asks for no other
    unpacker = zlib.decompressobj(zlib.MAX_WBITS | 32)
    for piece in response.iter_raw():
        while piece and not unpacker.eof:
            yield unpacker.decompress(piece, 65536)
            piece = unpacker.unconsumed_tail
    yield unpacker.flush()


# What a page of text calls itself, and what surely is none. Anything else, one
# that says nothing too, is looked at.
_TEXT_TYPE = re.compile(r"text/|html\b|application/(?:[\w.+-]*\+)?(?:json|xml|javascript)\b", re.I)
_OTHER_TYPE = re.compile(r"(?:image|audio|video|font|model|multipart)/|application/(?:pdf|zip|ogg)\b", re.I)
# Python's names for what no page is written in, and which take it very long.
_NOT_A_PAGES = frozenset({"idna", "punycode"})
_DECLARED = re.compile(rb"""<(?:meta|\?xml)[^>]{0,200}?(?:charset|encoding)\s*=\s*["']?\s*([A-Za-z0-9_:.-]{1,40})""", re.I)


def fetch(url: str) -> tuple[str, str]:
    """The page at `url`: what it calls itself (its content type), and its
    text, markup and all, as far as MAX_BYTES of it."""
    until = time.monotonic() + FETCH_SECONDS
    body = bytearray()
    kind, charset = "", None
    try:
        with httpx.Client(transport=_Transport(until), follow_redirects=False,
                          timeout=httpx.Timeout(10.0, connect=CONNECT_SECONDS),
                          event_hooks={"request": [_looked_at]},
                          headers={"User-Agent": "MisterFritz/1.0 (+scrape_web)",
                                   "Accept-Encoding": "gzip"}) as client:
            with _answer(client, url) as response:
                response.raise_for_status()
                kind = response.headers.get("content-type", "").strip()
                if _OTHER_TYPE.match(kind):
                    raise Refused(NOT_A_PAGE)
                charset = response.charset_encoding
                for piece in _unpacked(response):
                    body += piece
                    if len(body) >= MAX_BYTES:
                        del body[MAX_BYTES:]
                        break
    except httpcore.TimeoutException as e:
        if not body:
            raise Refused(TOO_SLOW) from e
    if not _TEXT_TYPE.match(kind) and (b"\0" in body[:4096] or body.startswith(b"%PDF")):
        raise Refused(NOT_A_PAGE)
    if charset is None and (declared := _DECLARED.search(body[:4096])):
        charset = declared.group(1).decode("ascii")
        if charset.lower().startswith(("utf-16", "utf-32", "utf16", "utf32")):
            charset = "utf-8"    # it couldn't have been read in either: browsers do the same
    try:
        name = codecs.lookup(charset or "utf-8").name
        text = body.decode("utf-8" if name in _NOT_A_PAGES else name, "replace")
    except (LookupError, ValueError):    # a charset there is none of
        text = body.decode("utf-8", "replace")
    return kind, text.removeprefix("\ufeff")


# ── Reading it ───────────────────────────────────────────────────────────────

class _Enough(Exception):
    """There is as much of it as is wanted, or no time for more."""


class _Text(HTMLParser):
    """What a page shows, without its title, scripts and styles."""

    UNSEEN = frozenset({"title", "script", "style"})
    # Newer Pythons read a title to its end as mere text, markup and all: one
    # never closed took the page with it. As the older ones do.
    RCDATA_CONTENT_ELEMENTS = ()

    def __init__(self, enough: int, until: float, feed: bool) -> None:
        super().__init__(convert_charrefs=True)
        self.said: list[str] = []
        self._enough, self._until, self._feed = enough, until, feed
        self._length = 0
        self._within = ""    # the unseen part it is in

    def _looked(self) -> None:
        if time.monotonic() > self._until:
            raise _Enough

    def handle_starttag(self, tag, attrs):
        self._looked()
        if tag == "body" and self._within == "title":
            self._within = ""    # never closed
        # A feed's titles are what it is read for.
        elif not self._within and tag in self.UNSEEN and not (self._feed and tag == "title"):
            self._within = tag
        self.said.append(" ")

    def handle_startendtag(self, tag, attrs):
        self._looked()
        self.said.append(" ")

    def handle_endtag(self, tag):
        self._looked()
        if tag == self._within or (tag == "head" and self._within == "title"):
            self._within = ""
        self.said.append(" ")

    def handle_data(self, data):
        self._looked()
        if self._within:
            return
        self.said.append(data)
        self._length += len(" ".join(data.split()))
        if self._length > self._enough:
            raise _Enough

    def handle_comment(self, data):
        self._looked()
        self.said.append(" ")

    def handle_decl(self, decl):
        self._looked()

    def handle_pi(self, data):
        self._looked()

    def unknown_decl(self, data):
        self._looked()
        if data.startswith("CDATA["):
            self.handle_data(f" {data[6:]} ")


def readable(kind: str, text: str, enough: int) -> str:
    """The words of a page, at most `enough` characters, every run of white
    space as one. `kind` is what it calls itself: plain text and JSON are as
    they are."""
    kind = kind.partition(";")[0].strip().lower()
    if not kind or "html" in kind or "xml" in kind:
        feed = "xml" in kind and "html" not in kind
        parser = _Text(enough, time.monotonic() + READ_SECONDS, feed)
        try:
            parser.feed(text)
            parser.close()
        except (_Enough, AssertionError, ValueError):    # what is there until markup the parser gives up on
            pass
        text = "".join(parser.said)
    return " ".join(text.split())[:enough]


def read(url: str, enough: int) -> str:
    """The text of the page at `url`, at most `enough` characters. Refused for
    one he doesn't read; anything else that goes wrong is raised as it is."""
    return readable(*fetch(url), enough)
