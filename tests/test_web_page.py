"""web_page: a page of the public web, as text. A real little server on this PC
stands in for the web, so `is_public` and `_at_home` are told to let it be."""
import gzip
import http.server
import os
import socket
import sys
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import httpcore  # noqa: E402

import web_page  # noqa: E402


class _Site(http.server.BaseHTTPRequestHandler):
    """Answers with what the test put in `pages`: path -> (status, headers, body or a function of the handler)."""

    pages: dict = {}
    asked: list = []

    def do_GET(self):
        type(self).asked.append((self.path, dict(self.headers)))
        status, headers, body = self.pages[self.path]
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        try:
            body(self) if callable(body) else self.wfile.write(body)
        except OSError:
            pass    # he stopped reading

    def log_message(self, *args):
        pass


class _Served(unittest.TestCase):
    def setUp(self):
        _Site.pages, _Site.asked = {}, []
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Site)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.found = {}    # name -> the addresses it leads to; any other is this server's
        real = socket.getaddrinfo

        def look_up(host, port, *args, **kwargs):
            if host not in self.found and (host[0].isdigit() or host == "localhost"):
                return real(host, port, *args, **kwargs)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port)) for a in self.found.get(host, ["127.0.0.1"])]

        for stub in (patch.object(web_page.socket, "getaddrinfo", side_effect=look_up),
                     patch.object(web_page, "_at_home", return_value=False)):
            stub.start()
            self.addCleanup(stub.stop)

    def let_it_be(self):
        """This server counts as the web."""
        stub = patch.object(web_page, "is_public", side_effect=lambda a: a == "127.0.0.1")
        stub.start()
        self.addCleanup(stub.stop)

    def page(self, body, path="/", status=200, **headers):
        given = {name.replace("_", "-"): value for name, value in headers.items()}
        given.setdefault("Content-Type", "text/html")
        _Site.pages[path] = (status, {k: v for k, v in given.items() if v is not None}, body)
        return f"http://site.example:{self.port}{path}"


class TestWhereItGoes(_Served):
    def test_what_is_public(self):
        for address in ("93.184.216.34", "8.8.8.8", "2606:4700::1111", "::ffff:8.8.8.8", "64:ff9b::808:808"):
            self.assertTrue(web_page.is_public(address), address)
        for address in ("127.0.0.1", "127.9.9.9", "10.0.0.1", "192.168.1.1", "172.16.0.1", "169.254.169.254", "100.64.0.1",
                        "0.0.0.0", "255.255.255.255", "224.0.0.1", "239.1.1.1", "198.18.0.1", "240.0.0.1",
                        "::1", "::", "fe80::1", "fe80::1%4", "fc00::1", "fd12::1", "fec0::1", "ff02::1", "::ffff:192.168.1.1",
                        "::ffff:127.0.0.1", "::7f00:1", "64:ff9b::c0a8:1", "64:ff9b::7f00:1", "2002:c0a8:101::1", "2001:db8::1"):
            self.assertFalse(web_page.is_public(address), address)

    def test_nothing_on_this_pc_or_the_home_network_is_read(self):
        self.page(b"the router's own page")
        self.found = {"router.example": ["127.0.0.1"], "mixed.example": ["93.184.216.34", "127.0.0.1"]}
        for host in ("127.0.0.1", "localhost", "router.example", "mixed.example", "[::1]"):
            with self.subTest(host=host):
                with self.assertRaises(web_page.Refused) as said:
                    web_page.read(f"http://{host}:{self.port}/", 8000)
                self.assertEqual(str(said.exception), web_page.NOT_PUBLIC)
        # 127.0.0.1 as one number, which only some systems take for an address.
        self.found = {"0x7f.1": ["127.0.0.1"], "2130706433": ["127.0.0.1"]}
        for host in self.found:
            with self.subTest(host=host), self.assertRaises(web_page.Refused):
                web_page.read(f"http://{host}:{self.port}/", 8000)
        self.assertEqual(_Site.asked, [], "not so much as asked for")

    def test_nor_what_a_page_sends_him_on_to(self):
        self.let_it_be()
        self.found = {"inside.example": ["192.168.1.1"]}
        self.page(b"", status=302, Location=f"http://inside.example:{self.port}/secret")
        self.page(b"the router's own page", path="/secret")
        with self.assertRaises(web_page.Refused) as said:
            web_page.read(f"http://site.example:{self.port}/", 8000)
        self.assertEqual(str(said.exception), web_page.NOT_PUBLIC)
        self.assertEqual([path for path, _ in _Site.asked], ["/"])

    def test_he_goes_to_the_address_he_looked_at(self):
        """A name may lead elsewhere a moment later (DNS rebinding): it is
        looked up once for each connection, and what was found is where he goes."""
        self.page(b"<p>hello</p>")
        looked, went = [], []
        answers = iter([["8.8.8.8"], ["127.0.0.1"]])

        def look_up(host, port, *args, **kwargs):
            looked.append(host)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port)) for a in next(answers)]

        def connect(self, address, port, *args):
            went.append(address)
            raise httpcore.ConnectError("nothing there")

        with patch.object(web_page.socket, "getaddrinfo", side_effect=look_up), \
                patch.object(httpcore.SyncBackend, "connect_tcp", connect), self.assertRaises(httpcore.ConnectError):
            web_page.read("http://turncoat.example/", 8000)
        self.assertEqual((looked, went), (["turncoat.example"], ["8.8.8.8"]))

    def test_an_address_that_leads_nowhere_is_followed_by_its_next(self):
        self.page(b"<p>hello</p>")
        self.found = {"site.example": ["93.184.216.34", "127.0.0.1"]}
        real = httpcore.SyncBackend.connect_tcp

        def connect(backend, address, *args):
            if address != "127.0.0.1":
                raise httpcore.ConnectTimeout("nobody home")
            return real(backend, address, *args)

        with patch.object(web_page, "is_public", return_value=True), patch.object(httpcore.SyncBackend, "connect_tcp", connect):
            self.assertEqual(web_page.read(f"http://site.example:{self.port}/", 8000), "hello")

    def test_a_password_or_another_kind_of_address_is_refused(self):
        self.let_it_be()
        self.page(b"hello")
        self.page(b"", path="/on", status=302, Location=f"http://me:secret@site.example:{self.port}/")
        self.page(b"", path="/file", status=302, Location="file:///C:/Windows/win.ini")
        for url in (f"http://me:secret@site.example:{self.port}/", f"http://site.example:{self.port}/on",
                    f"http://site.example:{self.port}/file", "file://site.example/win.ini", "ftp://site.example/"):
            with self.subTest(url=url), self.assertRaises(web_page.Refused):
                web_page.read(url, 8000)
        self.assertEqual({path for path, _ in _Site.asked}, {"/on", "/file"})
        with self.assertRaisesRegex(Exception, "http"):    # told what is missing, so he can ask again
            web_page.read("site.example", 8000)

    def test_the_certificate_is_still_the_sites(self):
        """Connected to an address, he still wants the certificate of the name."""
        names = []

        class Line(httpcore.NetworkStream):
            def start_tls(self, ssl_context, server_hostname=None, timeout=None):
                names.append((server_hostname, ssl_context.check_hostname))
                raise httpcore.ConnectError("enough")

            def close(self):
                pass

        self.found = {"site.example": ["8.8.8.8"]}
        with patch.object(httpcore.SyncBackend, "connect_tcp", lambda *args: Line()), self.assertRaises(httpcore.ConnectError):
            web_page.read("https://site.example/", 8000)
        self.assertEqual(names, [("site.example", True)])

    def test_the_site_is_asked_by_its_name_and_told_no_more(self):
        self.let_it_be()
        self.page(b"<p>one</p>", Set_Cookie="who=me; Path=/")
        for _ in range(2):
            web_page.read(f"http://site.example:{self.port}/", 8000)
        for _, headers in _Site.asked:
            self.assertEqual(headers["Host"], f"site.example:{self.port}")
            self.assertNotIn("Cookie", headers)    # one person's page is not another's


class TestAtHome(unittest.TestCase):
    def test_this_pcs_own_address_and_its_network_are_home(self):
        """A home's IPv6 addresses are the internet's too: the first 64 bits tell them."""
        for own, there, home in (("203.0.113.9", "203.0.113.9", True), ("192.168.1.5", "8.8.8.8", False),
                                 ("2600:1:2:3::5", "2600:1:2:3::1", True), ("2600:1:2:3::5", "2600:1:2:4::1", False)):
            with self.subTest(own=own, there=there), patch.object(web_page.socket, "socket") as made:
                made.return_value.__enter__.return_value.getsockname.return_value = (own, 5)
                self.assertIs(web_page._at_home(there, 80), home)

    def test_no_way_there_is_not_home(self):
        with patch.object(web_page.socket, "socket") as made:
            made.return_value.__enter__.return_value.connect.side_effect = OSError("no route")
            self.assertFalse(web_page._at_home("2600::1", 80))


class TestHowMuch(_Served):
    def setUp(self):
        super().setUp()
        self.let_it_be()

    def test_a_page_without_an_end_is_read_as_far_as_it_came(self):
        def endless(site):
            site.wfile.write(b"<p>the beginning</p>")
            while True:
                site.wfile.write(b"<p></p>")
                site.wfile.flush()
                time.sleep(0.02)

        url = self.page(endless)
        began = time.monotonic()
        with patch.object(web_page, "FETCH_SECONDS", 2):
            self.assertEqual(web_page.read(url, 8000), "the beginning")
        self.assertLess(time.monotonic() - began, 10)

    def test_one_that_never_begins_is_given_up_on(self):
        """Its headers a line at a time: no single wait of his is long."""
        def dribble(site):
            while True:
                site.wfile.write(b"X-More: 1\r\n")
                site.wfile.flush()
                time.sleep(0.02)

        self.page(b"")
        with patch.object(_Site, "do_GET", lambda site: (site.wfile.write(b"HTTP/1.1 200 OK\r\n"), dribble(site))), \
                patch.object(_Site, "handle", lambda site: _quietly(http.server.BaseHTTPRequestHandler.handle, site)), \
                patch.object(web_page, "FETCH_SECONDS", 0.6), self.assertRaises(web_page.Refused) as said:
            web_page.read(f"http://site.example:{self.port}/", 8000)
        self.assertEqual(str(said.exception), web_page.TOO_SLOW)

    def test_no_more_is_kept_than_there_is_room_for(self):
        sent = []

        def huge(site):
            for _ in range(2000):    # 200 MB
                site.wfile.write(b"word " * 20_000)
                sent.append(1)

        for body, headers in ((huge, {}), (gzip.compress(b"word " * 8_000_000), {"Content_Encoding": "gzip"})):
            with self.subTest(headers=headers), patch.object(web_page, "MAX_BYTES", 100_000):
                kind, text = web_page.fetch(self.page(body, **headers))
                self.assertEqual(len(text), 100_000)
        self.assertLess(len(sent), 400)

    def test_what_comes_with_a_redirect_isnt_read(self):
        """httpx read it whole, and unpacked it, to follow it: a few KB there
        were hundreds of MB here, ten times over."""
        sent = []

        def huge(site):
            for _ in range(2000):    # 200 MB
                site.wfile.write(b"word " * 20_000)
                sent.append(1)

        self.page(b"<p>hello</p>", path="/there")
        packed = gzip.compress(gzip.compress(b"\0" * 20_000_000))
        for body, headers in ((huge, {}), (packed, {"Content_Encoding": "gzip, gzip"})):
            with self.subTest(headers=headers), \
                    patch.object(web_page.httpx.Response, "read", side_effect=AssertionError("read whole")):
                self.assertEqual(web_page.read(self.page(body, status=302, Location="/there", **headers), 8000), "hello")
        self.assertLess(len(sent), 400)

    def test_one_that_sends_him_round_and_round(self):
        url = self.page(b"", status=302, Location="/")
        with self.assertRaisesRegex(Exception, "too many times"):
            web_page.read(url, 8000)
        self.assertEqual(len(_Site.asked), web_page.MAX_REDIRECTS + 1)
        for on in range(web_page.MAX_REDIRECTS):    # as many as there may be
            self.page(b"", path=f"/{on}", status=302, Location=f"/{on + 1}")
        self.page(b"<p>hello</p>", path=f"/{web_page.MAX_REDIRECTS}")
        self.assertEqual(web_page.read(f"http://site.example:{self.port}/0", 8000), "hello")

    def test_a_packed_page_is_unpacked(self):
        page = b"<p>" + b"hello there, " * 20_000 + b"goodbye</p>"
        self.assertEqual(web_page.fetch(self.page(gzip.compress(page), Content_Encoding="gzip"))[1].encode(), page)
        self.assertEqual(_Site.asked[0][1]["Accept-Encoding"], "gzip")
        for packed in ("br", "zstd", "gzip, gzip"):    # kinds he didn't ask for
            with self.subTest(packed=packed), self.assertRaises(web_page.Refused):
                web_page.fetch(self.page(b"\x1b\x03", Content_Encoding=packed))
        for word in ("none", "utf-8", "identity", ""):    # not packed, whatever the site calls it
            with self.subTest(word=word):
                self.assertEqual(web_page.read(self.page(b"<p>hello</p>", Content_Encoding=word), 8000), "hello")

    def test_only_pages_of_text_are_read(self):
        for kind in ("audio/mpeg", "image/png", "application/pdf", "video/mp4", "application/zip", "application/octet-stream",
                     "application/x-made-up", None):
            with self.subTest(kind=kind), self.assertRaises(web_page.Refused) as said:
                web_page.read(self.page(b"%PDF-1.7\n\0\1\2", Content_Type=kind), 8000)
            self.assertEqual(str(said.exception), web_page.NOT_A_PAGE)
        for kind in ("text/html; charset=utf-8", "text/plain", "application/json", "application/xhtml+xml", "application/rss+xml",
                     "application/ld+json", "application/octet-stream", "application/yaml", "application/x-ndjson",
                     "application/x-javascript", "html", None):
            with self.subTest(kind=kind):
                self.assertEqual(web_page.read(self.page(b"hello", Content_Type=kind), 8000), "hello")

    def test_an_error_page_is_an_error(self):
        with self.assertRaisesRegex(Exception, "404"):
            web_page.read(self.page(b"not here", status=404), 8000)

    def test_a_page_is_read_in_its_own_letters(self):
        for body, kind in (("caf\u00e9".encode("latin-1"), "text/html; charset=latin-1"),
                           (b'<meta charset="windows-1252">' + "caf\u00e9".encode("cp1252"), "text/html"),
                           # A page can't say in letters of one byte that its own have two: made by a tool, sent as UTF-8.
                           (b'<meta content="text/html; charset=UTF-16">' + "caf\u00e9".encode(), "text/html"),
                           (b'<?xml version="1.0" encoding="utf-16"?>' + "<p>caf\u00e9</p>".encode(), "text/html"),
                           ("caf\u00e9".encode("utf-16"), "text/html; charset=utf-16"),
                           ("\ufeffcaf\u00e9".encode(), "text/html"), ("caf\u00e9".encode(), "text/html; charset=no-such"),
                           ("caf\u00e9".encode(), "text/html; charset=punycode"), ("caf\u00e9".encode(), "text/html; charset=hex")):
            with self.subTest(kind=kind, body=body):
                self.assertEqual(web_page.read(self.page(body, Content_Type=kind), 8000), "caf\u00e9")


def _quietly(handle, site):
    try:
        handle(site)
    except (OSError, ValueError):
        pass


class TestReadable(unittest.TestCase):
    def said(self, text, kind="text/html", enough=8000):
        return web_page.readable(kind, text, enough)

    def test_what_a_page_shows(self):
        self.assertEqual(self.said("<html><head><title>T</title><style>b{}</style><meta name=a></head><body><h1>Hello</h1>"
                                   "<script>if (a<b) alert('no')</script><p>Sam &amp; <b>Pat</b>&nbsp;1 < 2<br/>end<!-- unseen --></p>"),
                         "Hello Sam & Pat 1 < 2 end")

    def test_a_title_or_head_never_closed_doesnt_hide_the_page(self):
        self.assertEqual(self.said("<head><title>T<body><p>Hello"), "Hello")
        self.assertEqual(self.said("<head><title>T</title><p>Hello"), "Hello")

    def test_a_feeds_titles_are_read(self):
        self.assertEqual(self.said("<rss><item><title>News</title><description><![CDATA[Rain & wind]]></description></item></rss>",
                                   "application/rss+xml"), "News Rain & wind")
        self.assertEqual(self.said("<rss><title><![CDATA[News]]></title></rss>", "application/rss+xml"), "News")

    def test_plain_text_and_json_are_as_they_are(self):
        self.assertEqual(self.said("a <b> c\n\n  d", "text/plain"), "a <b> c d")
        self.assertEqual(self.said('{"a": "<script>x"}', "application/json; charset=utf-8"), '{"a": "<script>x"}')

    def test_no_more_than_enough(self):
        for kind in ("text/html", "text/plain"):
            said = self.said("<p>" + "word " * 20_000, kind, 100)
            self.assertEqual(len(said), 100)

    def test_a_page_written_to_keep_him_busy_doesnt(self):
        """Each of these took the parser minutes or more, at a tenth of the size he reads."""
        for markup in ("<![", "<!--", "<a", "<a a='", "</a", "<?", "<b>"):
            with self.subTest(markup=markup), patch.object(web_page, "READ_SECONDS", 0.3):
                began = time.monotonic()
                self.said("<p>first</p>" + markup * (400_000 // len(markup)))
                self.assertLess(time.monotonic() - began, 6)

    def test_what_came_before_markup_he_cant_read_is_kept(self):
        self.assertEqual(self.said("<p>first</p>&#" + "1" * 5000), "first")


if __name__ == "__main__":
    unittest.main()
