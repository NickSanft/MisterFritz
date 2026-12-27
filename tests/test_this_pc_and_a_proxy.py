"""A proxy set for the internet doesn't get between him and this PC's own
programs: Ollama above all, which he asks through httpx."""
import http.server
import os
import sys
import threading
import unittest
import urllib.request
from unittest.mock import patch

import httpx

import fritz_utils

PROXY_NAMES = ("http_proxy", "https_proxy", "all_proxy", "no_proxy")


class _Answers(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(self.server.says)

    def log_message(self, *args):
        pass


def _serve(test, says: bytes) -> str:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Answers)
    server.says = says
    threading.Thread(target=server.serve_forever, daemon=True).start()
    test.addCleanup(server.server_close)
    test.addCleanup(server.shutdown)
    return f"http://127.0.0.1:{server.server_port}"


class TestAProxyAndThisPc(unittest.TestCase):
    def setUp(self):
        environ = patch.dict(os.environ)
        environ.start()
        self.addCleanup(environ.stop)
        for name in PROXY_NAMES:
            os.environ.pop(name, None)
            os.environ.pop(name.upper(), None)
        self.ollama = _serve(self, b"ollama")
        self.proxy = _serve(self, b"the proxy")

    def ask(self, url: str) -> str:
        return httpx.get(url, timeout=10).text

    def check_both(self):
        fritz_utils._reach_this_pc_directly()
        self.assertEqual(self.ask(self.ollama), "ollama")
        # The internet still goes where the owner's network needs it to.
        self.assertEqual(self.ask("http://elsewhere.invalid/"), "the proxy")

    def test_a_proxy_in_the_environment(self):
        os.environ["HTTP_PROXY"] = self.proxy
        self.assertEqual(self.ask(self.ollama), "the proxy", "what this is for")
        self.check_both()
        self.assertEqual(self.ask(self.ollama.replace("127.0.0.1", "localhost")), "ollama")

    def test_the_exceptions_already_there_are_kept(self):
        for name in ("NO_PROXY", "no_proxy"):
            with self.subTest(name), patch.dict(os.environ, {"HTTP_PROXY": self.proxy, name: "nas.invalid, 127.0.0.1"}):
                self.check_both()
                self.assertEqual(urllib.request.getproxies()["no"], "nas.invalid,127.0.0.1,localhost,::1")

    def test_this_pc_as_his_container_has_it(self):
        with patch.dict(os.environ, {"HTTP_PROXY": self.proxy, "FRITZ_DOCKER_HOST": "host.docker.internal"}):
            fritz_utils._reach_this_pc_directly()
            self.assertEqual(urllib.request.getproxies()["no"], "localhost,127.0.0.1,::1,host.docker.internal")

    def test_everything_direct_stays_so(self):
        os.environ.update(HTTP_PROXY=self.proxy, NO_PROXY="*")
        fritz_utils._reach_this_pc_directly()
        self.assertEqual(os.environ["NO_PROXY"], "*")

    def test_with_no_proxy_nothing_is_set(self):
        with patch.object(urllib.request, "getproxies", return_value={}):
            fritz_utils._reach_this_pc_directly()
        self.assertFalse([n for n in os.environ if n.lower() in PROXY_NAMES])

    @unittest.skipUnless(sys.platform == "win32", "Windows' own settings")
    def test_a_proxy_in_windows_settings(self):
        with patch.object(urllib.request, "getproxies_registry", return_value={"http": self.proxy, "https": self.proxy}):
            self.assertEqual(self.ask(self.ollama), "the proxy", "what this is for")
            self.check_both()
        self.assertEqual(os.environ["HTTPS_PROXY"], self.proxy)


if __name__ == "__main__":
    unittest.main()
