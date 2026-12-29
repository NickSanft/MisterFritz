"""plex_client and plex_keys: plans/29-plex-watch-together.md, C1.

Against a stand-in for both doors, the server's and plex.tv's, which answers as
Plex's description says and as a real server did (C0): the shapes of its
answers, a claim, an expired token, a key it no longer takes. Nothing here
reaches Plex.
"""
import base64
import contextlib
import io
import json
import os
import shutil
import sqlite3
import ssl
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

import fritz_utils
import gw2_store
import plex_client
import plex_keys
import secret_box
from mister_fritz import _MENTIONS_A_PATH

HERE = "http://plex.test:32400"
SERVER_ID = "feedface" * 5
_REFUSAL = "<html><head><title>Unauthorized</title></head><body><h1>401 Unauthorized</h1></body></html>"


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _film(key="1", name="Sintel", **more) -> dict:
    return {"ratingKey": key, "key": f"/library/metadata/{key}", "slug": "sintel-2010", "type": "movie", "title": name,
            "librarySectionID": 1, "contentRating": "PG", "summary": "A wandering warrior finds a friend.", "year": 2010,
            "thumb": f"/library/metadata/{key}/thumb/1798490021", "duration": 888032,
            "Media": [{"id": 1, "bitrate": 10631, "container": "mkv", "Part": [
                {"id": 1, "file": "C:\\Films\\Sintel (2010).mkv", "size": 1180090590, "container": "mkv"}]}], **more}


class PlexHouse:
    """A Plex server and plex.tv, as far as he knows them."""

    def __init__(self):
        self.now = 1_800_000_000.0
        self.up, self.claimed, self.starting, self.refuses_all = True, True, False, False
        self.key = "SERVERkey-one"          # what the server takes just now
        self.hands_out = None               # what plex.tv says it takes, if not that
        self.approved = False
        self.tv_status = {}                 # path: the status, or (status, why), to answer with instead
        self.tv_tokens: set[str] = set()
        self.jwk, self.nonces = None, set()
        self.made, self.films, self.watching, self.releases = [], [_film()], [], []
        self.poster = b"\xff\xd8JPEG"
        self.libraries = [{"key": "1", "type": "movie", "title": "Films", "refreshing": False,
                           "Location": [{"id": 1, "path": "C:\\Films"}]}]
        self.asked: list[tuple[str, httpx.Request]] = []
        self.answer_with = None
        self.expired = 401                  # what plex.tv says to a token of no more use

    # What went where, for the tests to look at.
    def to(self, door: str, path: str = "") -> list[httpx.Request]:
        return [r for d, r in self.asked if d == door and r.url.path.startswith(path)]

    def token(self) -> str:
        made = f"tv-token-{len(self.tv_tokens)}"
        body = base64.urlsafe_b64encode(json.dumps({"exp": self.now + 7 * 86400, "n": made}).encode()).rstrip(b"=").decode()
        token = f"eyJhead.{body}.c2ln"
        self.tv_tokens.add(token)
        return token

    def proven(self, proof: str) -> dict:
        """What a proof of his says, if it is his: checked as plex.tv would."""
        head, body, signature = proof.split(".")
        Ed25519PublicKey.from_public_bytes(_unb64(self.jwk["x"])).verify(_unb64(signature), f"{head}.{body}".encode())
        head, body = json.loads(_unb64(head)), json.loads(_unb64(body))
        assert head == {"kid": self.jwk["kid"], "alg": "EdDSA", "typ": "JWT"}, head
        assert {k: v for k, v in self.jwk.items() if k not in ("kid", "x")} == {"kty": "OKP", "crv": "Ed25519", "use": "sig", "alg": "EdDSA"}
        assert body["aud"] == "plex.tv" and body["iss"] == self.client, body
        assert body["iat"] <= self.now < body["exp"] <= self.now + 600, body
        return body

    def here(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(("here", request))
        if not self.up:
            raise httpx.ConnectError("refused", request=request)
        if self.answer_with is not None:
            if isinstance(self.answer_with, Exception):
                raise self.answer_with
            return self.answer_with
        if request.headers.get("accept") != "application/json":
            return httpx.Response(200, text="<MediaContainer/>")
        path = request.url.path
        if self.starting:
            return httpx.Response(503, text="<html>Maintenance</html>")
        if path == "/identity":
            return httpx.Response(200, json={"MediaContainer": {
                "size": 0, "apiVersion": "1.2.5", "claimed": self.claimed, "machineIdentifier": SERVER_ID, "version": "1.43.6.11212-fa660d0cd"}})
        if self.refuses_all or not self.claimed or request.headers.get("X-Plex-Token") != self.key:
            return httpx.Response(401, text=_REFUSAL)
        asked, method = dict(request.url.params), request.method
        if path == "/hubs/search":
            found = [f for f in self.films if asked["query"].lower() in f["title"].lower()]
            return self.held(Hub=[{"type": kind, "hubIdentifier": kind, "size": len(held), "Metadata": held[:int(asked["limit"])]}
                                  for kind in ("movie", "show", "artist", "episode", "actor", "playlist")
                                  if (held := [f for f in found if f["type"] == kind]) or kind == "actor"])
        if path.startswith("/library/metadata/"):
            held = [f for f in self.films if f["ratingKey"] == path.rsplit("/", 1)[1]]
            return self.held(Metadata=held) if held else httpx.Response(404, text="<html>Not Found</html>")
        if path == "/photo/:/transcode":
            return httpx.Response(200, content=self.poster, headers={"content-type": "image/jpeg"})
        if path == "/library/sections/all" and method == "GET":
            return self.held(Directory=self.libraries)
        if path == "/library/sections" and method == "POST":
            self.made.append(asked)
            self.libraries.append({"key": str(len(self.libraries) + 1), "type": {"1": "movie", "2": "show"}[asked["type"]],
                                   "title": asked["name"], "refreshing": True, "Location": [{"id": 9, "path": asked["location"]}]})
            return httpx.Response(201)
        if path.endswith("/refresh") and method == "POST":
            return httpx.Response(200)
        if len(parts := path.split("/")) == 5 and parts[1:3] == ["library", "sections"] and parts[4] == "all":
            kind = {"1": "movie", "2": "show"}[asked["type"]]
            held = [f for f in self.films if f["type"] == kind and str(f["librarySectionID"]) == parts[3]
                    and ("unmatched" not in asked or f.get("guid", "plex://").startswith("local://"))]
            first = int(asked["X-Plex-Container-Start"])
            return self.held(totalSize=len(held), Metadata=held[first:first + int(asked["X-Plex-Container-Size"])])
        if path == "/status/sessions":
            return self.held(Metadata=self.watching) if self.watching else self.held(size=0)
        if path == "/myplex/account":
            return httpx.Response(200, json={"MyPlex": {
                "username": "Zojja", "signInState": "ok", "mappingState": "unknown", "mappingError": "", "subscriptionActive": False}})
        if path == "/updater/check" and method == "PUT":
            return httpx.Response(200)
        if path == "/updater/status":
            return self.held(canInstall=True, status=0, **({"Release": self.releases} if self.releases else {}))
        # What Plex describes for a new library, and doesn't have.
        return httpx.Response(404, text="<html>Not Found</html>")

    @staticmethod
    def held(**what) -> httpx.Response:
        return httpx.Response(200, json={"MediaContainer": what})

    def tv(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(("tv", request))
        path = request.url.path
        for start, answer in self.tv_status.items():
            if path.startswith(start):
                if isinstance(answer, list):
                    if not answer:
                        continue
                    answer = answer.pop(0)
                if isinstance(answer, Exception):
                    raise answer
                status, why = answer if isinstance(answer, tuple) else (answer, "no")
                return httpx.Response(status, json={"errors": [{"code": 1097, "message": why}]}, headers={"location": "http://elsewhere.test/"})
        body = json.loads(request.content) if request.content else {}
        if path == "/api/v2/pins" and request.method == "POST":
            self.client, self.jwk = request.headers["X-Plex-Client-Identifier"], body["jwk"]
            assert body["strong"] is True
            return httpx.Response(201, json={"id": 77, "code": "abcd1234", "expiresIn": 1800, "authToken": None})
        if path == "/api/v2/pins/77":
            self.proven(request.url.params["deviceJWT"])
            return httpx.Response(200, json={"id": 77, "authToken": self.token() if self.approved else None})
        if path == "/api/v2/auth/nonce":
            self.nonces.add(f"nonce-{len(self.nonces)}")
            return httpx.Response(200, json={"nonce": f"nonce-{len(self.nonces) - 1}"})
        if path == "/api/v2/auth/token":
            said = self.proven(body["jwt"])
            assert said["scope"] == "username"
            self.nonces.remove(said["nonce"])           # good for once
            return httpx.Response(200, json={"auth_token": self.token()})
        if path == "/api/v2/resources":
            if request.headers.get("X-Plex-Token") not in self.tv_tokens:
                return httpx.Response(self.expired, json={"errors": []})
            return httpx.Response(200, json=[
                {"name": "A television", "clientIdentifier": "tv", "provides": "client", "accessToken": None},
                {"name": "Den", "clientIdentifier": SERVER_ID, "provides": "server", "owned": True,
                 "accessToken": self.hands_out or self.key}])
        raise AssertionError(f"plex.tv has no {path}")


class PlexCase(unittest.TestCase):
    """A database of its own, a secret from the environment, and the house."""

    def setUp(self):
        folder = tempfile.mkdtemp(prefix="fritz-plex-")
        self.addCleanup(shutil.rmtree, folder, True)
        self.db = os.path.join(folder, "fritz.db")
        self.house = PlexHouse()
        self.waits: list[float] = []

        def wait(seconds: float) -> None:
            self.waits.append(seconds)
            self.house.now += seconds

        # As his own two are, but for where they lead.
        here, there = (httpx.Client(transport=httpx.MockTransport(door), base_url=his.base_url, headers=his.headers,
                                    follow_redirects=his.follow_redirects)
                       for door, his in ((self.house.here, plex_client._HERE), (self.house.tv, plex_client._THERE)))
        self.addCleanup(here.close)
        self.addCleanup(there.close)
        for owner, name, value in (
                (fritz_utils, "SCHEDULE_DB", self.db), (fritz_utils, "GW2_KEY_SECRET", "s" * 40), (secret_box, "_BOX", None),
                (fritz_utils, "PLEX_URL", HERE), (plex_client, "_HERE", here), (plex_client, "_THERE", there),
                (plex_client, "_now", lambda: self.house.now), (plex_client, "_wait", wait), (plex_client, "_sulking", None)):
            patcher = patch.object(owner, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def let_in(self) -> None:
        begun = plex_client.SignIn()
        self.house.approved = True
        self.assertTrue(begun.check())

    def files(self) -> bytes:
        held = b""
        for path in (self.db, self.db + "-wal"):
            if os.path.exists(path):
                with open(path, "rb") as f:
                    held += f.read()
        return held

    def fails(self, kind: type, call, *args):
        """`call` fails with exactly `kind`, in words fit to be said."""
        with self.assertRaises(kind) as caught:
            call(*args)
        self.assertIs(type(caught.exception), kind)
        said = str(caught.exception)
        self.assertRegex(said, r"^[A-Zp].*\.$")
        self.assertIsNone(_MENTIONS_A_PATH.search(said))
        return said


class TestLettingHimIn(PlexCase):
    def test_the_page_the_owner_approves_on(self):
        begun = plex_client.SignIn()
        page, asked = begun.url.split("#?")
        self.assertEqual(page, "https://app.plex.tv/auth")
        self.assertEqual(parse_qs(asked), {"clientID": [self.house.client], "code": ["abcd1234"],
                                           "context[device][product]": ["Mister Fritz"]})
        self.assertFalse(begun.check(), "nobody has yet")
        self.assertIsNone(plex_keys.load())
        self.assertFalse(os.path.exists(self.db), "and nothing is made for it")

    def test_what_is_kept_is_sealed(self):
        self.let_in()
        self.assertEqual(plex_client.search("sintel")[0].name, "Sintel")
        keys = plex_keys.load()
        self.assertEqual((keys.client, keys.kid, keys.server), (self.house.client, self.house.jwk["kid"], "SERVERkey-one"))
        held = self.files()
        for secret in (keys.seed, keys.account, keys.server):
            self.assertTrue(secret)
            self.assertNotIn(secret.encode(), held)
            self.assertNotIn(secret, repr(keys))

    def test_he_is_the_same_device_each_time_with_another_key(self):
        self.let_in()
        first = plex_keys.load()
        plex_keys.drop()
        self.let_in()
        again = plex_keys.load()
        self.assertEqual(again.client, first.client)
        self.assertNotEqual((again.kid, again.seed), (first.kid, first.seed))

    def test_waiting_asks_now_and_then_and_less_when_told_off(self):
        self.house.tv_status["/api/v2/pins/77"] = [429, 429]
        begun = plex_client.SignIn()
        check, seen = begun.check, []
        begun.check = lambda: (seen.append(1), setattr(self.house, "approved", len(seen) == 4), check())[-1]
        self.assertTrue(begun.wait())
        self.assertEqual(self.waits, [5.0, 7.5, 11.25, 11.25])

    def test_waiting_outlasts_odd_answers_and_a_busy_database(self):
        self.house.tv_status["/api/v2/pins/77"] = [408, (422, "Invalid nonce"), 302]
        self.house.approved = True
        save, tries = plex_keys.save, []

        def busy(keys):
            tries.append(keys)
            if len(tries) < 3:
                raise sqlite3.OperationalError("database is locked")
            save(keys)

        begun = plex_client.SignIn()
        with patch.object(plex_keys, "save", busy):
            self.assertTrue(begun.wait())
        self.assertEqual(len(self.waits), 6)
        self.assertEqual(len(self.house.tv_tokens), 1, "plex.tv hands it out once")
        self.assertEqual(plex_keys.load().account, *self.house.tv_tokens)

    def test_a_wrong_clock_is_not_waited_out(self):
        begun = plex_client.SignIn()
        self.house.tv_status["/api/v2/pins/77"] = (422, "Signature has expired")
        self.assertIn("clock", self.fails(plex_client.WrongClock, begun.wait))
        self.assertEqual(len(self.waits), 1)

    def test_nobody_comes(self):
        begun = plex_client.SignIn()
        self.assertFalse(begun.wait())
        self.assertLessEqual(sum(self.waits), 1810)
        self.assertIsNone(plex_keys.load())

    def test_a_sign_in_that_ran_out_is_waited_for_no_longer(self):
        begun = plex_client.SignIn()
        self.house.tv_status["/api/v2/pins/77"] = 404
        self.assertFalse(begun.wait())
        self.assertEqual(len(self.waits), 1)

    def test_one_that_was_stopped_asks_no_more(self):
        begun = plex_client.SignIn()
        self.house.approved = True

        def while_it_waits(seconds: float) -> None:
            begun.stop()
        with patch.object(plex_client, "_wait", while_it_waits):
            self.assertFalse(begun.wait())
        self.assertEqual(self.house.to("tv", "/api/v2/pins/"), [])
        self.assertIsNone(plex_keys.load())
        self.assertFalse(begun.check(), "asked already as it was stopped, he isn't let in either")
        self.assertIsNone(plex_keys.load())

    def test_with_nowhere_to_keep_it_plex_isnt_asked(self):
        with patch.object(fritz_utils, "GW2_KEY_SECRET", None), patch.object(secret_box, "_WINDOWS", False):
            with self.assertRaises(plex_keys.NoSecret):
                plex_client.SignIn()
        self.assertEqual(self.house.asked, [])

    def test_plex_tv_refuses_or_is_away(self):
        for status, kind in ((400, plex_client.Refused), (429, plex_client.PlexTvAway), (502, plex_client.PlexTvAway),
                             (httpx.ReadTimeout("slow"), plex_client.PlexTvAway)):
            with self.subTest(status):
                self.house.tv_status["/api/v2/pins"] = status
                self.fails(kind, plex_client.SignIn)


class TestTheTwoKeys(PlexCase):
    def test_each_door_gets_its_own_and_only_in_a_header(self):
        self.let_in()
        plex_client.search("sintel")
        keys = plex_keys.load()
        for door, his, others in (("here", keys.server, keys.account), ("tv", keys.account, keys.server)):
            for request in self.house.to(door):
                with self.subTest(door, path=request.url.path):
                    self.assertNotIn(others, str(request.url) + str(request.headers) + request.content.decode())
                    self.assertNotIn(his, str(request.url) + request.content.decode())
                    self.assertNotIn(keys.seed, str(request.url) + str(request.headers) + request.content.decode())
        self.assertEqual(self.house.to("here", "/hubs")[0].headers["X-Plex-Token"], keys.server)
        self.assertNotIn("X-Plex-Token", self.house.to("here", "/identity")[0].headers)

    def test_how_he_names_himself(self):
        self.let_in()
        plex_client.libraries()
        said = self.house.to("here", "/library")[0].headers
        self.assertEqual((said["X-Plex-Product"], said["X-Plex-Client-Identifier"], said["X-Plex-Pms-Api-Version"],
                          said["X-Plex-Version"]), ("Mister Fritz", self.house.client, "1.2.5", fritz_utils.__version__))

    def test_the_servers_key_is_asked_for_once(self):
        self.let_in()
        for _ in range(3):
            plex_client.libraries()
        self.assertEqual(len(self.house.to("tv", "/api/v2/resources")), 1)

    def test_a_key_the_server_no_longer_takes_is_asked_for_again(self):
        self.let_in()
        plex_client.libraries()
        self.house.key = "SERVERkey-two"
        self.assertEqual(len(plex_client.libraries()), 1)
        self.assertEqual(plex_keys.load().server, "SERVERkey-two")

    def test_and_when_plex_has_no_better_one_he_says_so_and_asks_no_more_for_a_while(self):
        self.let_in()
        plex_client.libraries()
        self.house.key, self.house.hands_out = "SERVERkey-two", "SERVERkey-one"
        for _ in range(5):
            self.fails(plex_client.TurnedOut, plex_client.libraries)
        self.assertEqual(len(self.house.to("tv", "/api/v2/resources")), 2)
        self.house.now += plex_client.SULK_S + 1
        self.house.hands_out = None
        self.assertEqual(len(plex_client.libraries()), 1, "he tries again by himself")

    def test_a_server_that_refuses_even_the_new_key(self):
        self.let_in()
        plex_client.libraries()
        self.house.refuses_all, self.house.hands_out = True, "SERVERkey-two"
        self.fails(plex_client.TurnedOut, plex_client.libraries)
        self.assertEqual(len(self.house.to("here", "/library")), 3, "asked twice and no more")

    def test_a_new_sign_in_is_not_told_the_old_ones_answer(self):
        self.let_in()
        self.house.hands_out, self.house.refuses_all = "SERVERkey-old", True
        self.fails(plex_client.TurnedOut, plex_client.libraries)
        self.fails(plex_client.TurnedOut, plex_client.libraries)
        self.house.hands_out, self.house.refuses_all = None, False
        self.let_in()
        self.assertEqual(len(plex_client.libraries()), 1)

    def test_the_account_has_no_way_into_this_server(self):
        self.let_in()
        with patch.object(plex_client, "server", return_value=plex_client.Server("another", "1.43", True)):
            self.fails(plex_client.NotTheirs, plex_client.libraries)

    def test_the_token_is_renewed_a_day_before_it_ends(self):
        for days, renewed in ((5.9, False), (6.1, True), (400, True)):
            with self.subTest(days=days):
                self.let_in()
                before, asked = plex_keys.load().account, len(self.house.to("tv", "/api/v2/auth"))
                self.house.now += days * 86400
                plex_client.libraries()
                self.assertEqual(plex_keys.load().account != before, renewed)
                self.assertEqual(len(self.house.to("tv", "/api/v2/auth")) - asked, 2 if renewed else 0)

    def test_a_token_plex_has_ended_early_is_renewed(self):
        for status in (401, 498):
            with self.subTest(status):
                self.let_in()
                self.house.expired = status
                self.house.tv_tokens.clear()
                self.assertEqual(len(plex_client.libraries()), 1)

    def test_what_a_refusal_means(self):
        """plex.tv's own words for each, tried for real on 28 December 2026."""
        out, away, clock = plex_client.TurnedOut, plex_client.PlexTvAway, plex_client.WrongClock
        for path, answer, kind in (
                ("/api/v2/auth/token", (422, "JWK not found"), out),        # taken off the owner's devices
                ("/api/v2/auth/token", (422, "Signature verification failed"), out),
                ("/api/v2/auth/token", (422, "Signature has expired"), clock),
                ("/api/v2/auth/token", (498, "Token expired"), clock),
                ("/api/v2/auth/token", (422, "Invalid nonce"), away),
                ("/api/v2/auth/token", 400, away), ("/api/v2/auth/token", 408, away),
                ("/api/v2/auth/nonce", 400, away), ("/api/v2/auth/nonce", 403, away), ("/api/v2/auth/nonce", 302, away),
                ("/api/v2/resources", 403, out), ("/api/v2/resources", 404, away)):
            with self.subTest(path, answer=answer):
                self.let_in()
                self.house.tv_status = {path: answer}
                self.house.tv_tokens.clear()
                self.fails(kind, plex_client.libraries)
                asked = len(self.house.to("tv"))
                self.fails(kind, plex_client.libraries)
                self.assertEqual(len(self.house.to("tv")), asked, "the same again, and plex.tv is left alone")
                self.house.tv_status = {}
                self.house.now += plex_client.SULK_S + 1
                self.assertEqual(len(plex_client.libraries()), 1)

    def test_no_word_to_sign_is_no_word_of_his(self):
        self.let_in()
        self.house.tv_tokens.clear()
        real = self.house.tv

        def wordless(request):
            return httpx.Response(200, json={}) if request.url.path.endswith("nonce") else real(request)

        with patch.object(plex_client, "_THERE", httpx.Client(base_url=plex_client.TV, transport=httpx.MockTransport(wordless))):
            self.fails(plex_client.PlexTvAway, plex_client.libraries)

    def test_a_busy_database_costs_him_nothing_but_the_keeping(self):
        self.let_in()
        with patch.object(plex_keys, "_sealed", side_effect=sqlite3.OperationalError("database is locked")), \
                self.assertLogs("plex_keys", "WARNING") as log:
            self.assertEqual(len(plex_client.libraries()), 1)
        self.assertEqual(log.output, ["WARNING:plex_keys:plex: what was renewed could not be kept (OperationalError)"])
        self.assertEqual(plex_keys.load().server, "")

    def test_plex_tv_away_matters_only_when_a_key_is_wanted(self):
        self.let_in()
        self.house.tv_status["/api/v2/resources"] = 503
        self.fails(plex_client.PlexTvAway, plex_client.libraries)
        self.house.tv_status.clear()
        self.house.now += plex_client.SULK_S + 1
        plex_client.libraries()
        self.house.tv_status["/"] = 503
        self.assertEqual(len(plex_client.libraries()), 1)

    def test_a_sign_out_during_a_renewal_holds(self):
        self.let_in()
        self.house.now += 7 * 86400
        asked = self.house.tv

        def out_meanwhile(request):
            if request.url.path == "/api/v2/auth/token":
                plex_keys.drop()
            return asked(request)

        with patch.object(plex_client, "_THERE", httpx.Client(base_url=plex_client.TV, transport=httpx.MockTransport(out_meanwhile))):
            self.fails(plex_client.SignedOut, plex_client.libraries)
        self.assertIsNone(plex_keys.load())
        self.assertEqual(self.house.to("tv", "/api/v2/resources"), [], "nothing more is asked with it")

    def test_a_key_somebody_else_fetched_meanwhile_is_used(self):
        self.let_in()
        plex_client.libraries()
        old = plex_keys.load()
        self.house.key = "SERVERkey-two"
        plex_client.libraries()
        asked = len(self.house.to("tv"))
        self.assertEqual(plex_client._let_into_server(old).server, "SERVERkey-two")
        self.assertEqual(len(self.house.to("tv")), asked)

    def test_two_at_once_ask_plex_tv_once(self):
        self.let_in()
        failed = []

        def look():
            try:
                plex_client.libraries()
            except Exception as e:
                failed.append(e)

        both = [threading.Thread(target=look) for _ in range(4)]
        for one in both:
            one.start()
        for one in both:
            one.join(20)
        self.assertEqual(failed, [])
        self.assertEqual(len(self.house.to("tv", "/api/v2/resources")), 1)


class TestWhatHeSaysWhenItFails(PlexCase):
    def test_not_signed_in(self):
        self.fails(plex_client.SignedOut, plex_client.libraries)
        self.assertEqual(self.house.asked, [])
        self.assertFalse(os.path.exists(self.db))

    def test_how_the_server_is(self):
        self.let_in()
        plex_client.libraries()
        for how, kind in (({"up": False}, plex_client.NotRunning), ({"starting": True}, plex_client.Starting),
                          ({"claimed": False}, plex_client.NoOwner),
                          ({"answer_with": httpx.Response(500)}, plex_client.Failing),
                          ({"answer_with": httpx.Response(400)}, plex_client.Refused),
                          ({"answer_with": httpx.Response(302, headers={"location": "http://elsewhere.test/"})}, plex_client.Refused),
                          ({"answer_with": httpx.Response(200, text="<html>")}, plex_client.Failing),
                          ({"answer_with": httpx.Response(200, json=["no container"])}, plex_client.Failing),
                          ({"answer_with": httpx.ReadTimeout("slow")}, plex_client.Slow),
                          ({"answer_with": httpx.DecodingError("broken gzip")}, plex_client.Failing),
                          ({"answer_with": httpx.ConnectTimeout("nobody")}, plex_client.NotRunning)):
            with self.subTest(how), patch.multiple(self.house, **how):
                self.fails(kind, plex_client.libraries)

    def test_a_certificate_for_another_name(self):
        self.let_in()
        no = httpx.ConnectError("certificate verify failed")
        no.__cause__ = OSError()
        no.__cause__.__context__ = ssl.SSLCertVerificationError("not valid for '10.0.0.5'")
        self.house.answer_with = no
        self.assertIn("plex.direct", self.fails(plex_client.NotItsName, plex_client.libraries))

    def test_a_key_goes_nowhere_else(self):
        self.let_in()
        plex_client.libraries()
        self.house.answer_with = httpx.Response(302, headers={"location": "http://elsewhere.test/"})
        self.fails(plex_client.Refused, plex_client.libraries)
        self.house.answer_with, self.house.tv_status = None, {"/api/v2/resources": 302}
        self.house.key = "SERVERkey-two"
        self.fails(plex_client.PlexTvAway, plex_client.libraries)
        self.assertEqual({r.url.host for _, r in self.house.asked}, {"plex.test", "clients.plex.tv"})

    def test_nothing_of_a_search_is_in_the_log(self):
        self.let_in()
        plex_client.libraries()
        self.house.answer_with = httpx.Response(500)
        with self.assertLogs("plex_client", "DEBUG") as log:
            self.fails(plex_client.Failing, plex_client.search, "a private wish")
        self.assertEqual(log.output, ["WARNING:plex_client:plex: /hubs/search answered 500"])

    def test_an_address_that_is_none(self):
        self.let_in()
        for url in ("nonsense", "ftp://plex.test", "http://", "http://a..b"):
            with self.subTest(url), patch.object(fritz_utils, "PLEX_URL", url), \
                    patch.object(plex_client, "_HERE", httpx.Client(timeout=2)):
                self.fails(plex_client.NotRunning, plex_client.libraries)


class TestWhatHeReads(PlexCase):
    def setUp(self):
        super().setUp()
        self.let_in()

    def test_a_search(self):
        self.house.films += [
            {"ratingKey": "5", "type": "show", "title": "Sintel Tales", "year": 2011},
            {"ratingKey": "7", "type": "episode", "title": "The Sintel One", "grandparentTitle": "Tales", "parentIndex": 2, "index": 4,
             "duration": 100},
            {"ratingKey": "8", "type": "artist", "title": "Sintel the Band"}]
        found = plex_client.search("  sintel ")
        self.assertEqual([(one.key, one.kind) for one in found], [("1", "film"), ("5", "show"), ("7", "episode")])
        film, show, episode = found
        self.assertEqual((film.name, film.year, film.minutes, film.rated, film.library, film.page),
                         ("Sintel", 2010, 15, "PG", "1", "sintel-2010"))
        self.assertEqual((show.minutes, show.show, show.season, show.files), (None, "", None, ()))
        self.assertEqual((episode.show, episode.season, episode.episode, episode.minutes), ("Tales", 2, 4, 1))
        self.assertEqual(self.house.to("here", "/hubs")[0].url.params["query"], "sintel")

    def test_a_film_that_only_has_somebody_of_that_name(self):
        """As the real one answers an actor's: their films, saying why."""
        self.house.films = [_film(str(n), "Sintel", **more) for n, more in enumerate((
            {}, {"reason": "actor", "reasonTitle": "Sintel Reijn"}, {"reason": "director"}, {"reason": "section"},
            {"reason": "originalTitle"}, {"reason": ["odd"]}, {"reason": None}))]
        self.assertEqual([one.key for one in plex_client.search("sintel", 9)], ["0", "3", "4", "6"])

    def test_no_words_no_question(self):
        self.assertEqual(plex_client.search(" \n "), [])
        self.assertEqual(self.house.to("here"), [])

    def test_odd_answers(self):
        odd = [None, "x", [], {}, 1e999, 10 ** 400, True, [None, 7]]
        for name in ("type", "duration", "year", "Media", "title", "ratingKey", "thumb", "summary"):
            for value in odd:
                with self.subTest(name, value=str(value)[:20]), patch.object(self.house, "films", [_film(**{name: value})]), \
                        patch.object(self.house, "answer_with", None):
                    body = json.dumps({"MediaContainer": {"Hub": [{"type": "movie", "Metadata": self.house.films}, {"type": value}],
                                                          "Metadata": self.house.films, "Directory": [{"type": value, "key": value, "Location": value}]}})
                    self.assertEqual(len(plex_client.libraries()), 1)
                    self.house.answer_with = httpx.Response(200, content=body.encode())
                    for call in (lambda: plex_client.search("sintel"), lambda: plex_client.title("1"), plex_client.playing, plex_client.libraries):
                        with contextlib.suppress(plex_client.PlexError):
                            call()
        for value in odd:
            with self.subTest(stream=str(value)[:20]):
                self.assertEqual(plex_client._files({"Media": [{"Part": [{"Stream": [{"streamType": value}]}]}]})[0].tracks,
                                 (plex_client.Track("picture", ""),) if value is True else ())

    def test_a_title_in_full(self):
        streams = [{"streamType": 1, "codec": "h264", "width": 1920, "height": 818, "bitDepth": 8, "displayTitle": "1080p"},
                   {"streamType": 2, "codec": "ac3", "channels": 6, "language": "English", "displayTitle": "English (AC3 5.1)", "selected": True},
                   {"streamType": 3, "codec": "srt", "language": "Deutsch"}, {"streamType": 4, "codec": "lrc"}]
        self.house.films[0]["Media"][0]["Part"][0]["Stream"] = streams
        [file] = plex_client.title("1").files
        self.assertEqual((file.path, file.container, file.size, file.kbps), ("C:\\Films\\Sintel (2010).mkv", "mkv", 1180090590, 10631))
        self.assertEqual([(t.kind, t.codec, t.chosen) for t in file.tracks],
                         [("picture", "h264", False), ("sound", "ac3", True), ("subtitle", "srt", False)])
        self.assertEqual((file.tracks[0].width, file.tracks[0].height, file.tracks[0].depth, file.tracks[1].channels), (1920, 818, 8, 6))
        self.assertEqual((file.seconds, file.parts, file.tracks[2].index), (None, 1, None))

    def test_what_a_file_is_made_of(self):
        """What the cinema has to know before it cuts one (film_offer.py)."""
        def track(**said):
            media = {"Part": [{"duration": 888032, "Stream": [{"streamType": 1, "codec": "hevc", **said}]}, {}]}
            [file, _] = plex_client._files({"Media": [media]})
            self.assertEqual((file.seconds, file.parts), (888.032, 2))
            return file.tracks[0]
        ordinary = track(index=0, languageTag="en", bitrate=40000, chromaSubsampling="4:2:0", colorTrc="bt709", scanType="progressive")
        self.assertEqual((ordinary.index, ordinary.tag, ordinary.kbps, ordinary.chroma, ordinary.bright), (0, "en", 40000, "4:2:0", ""))
        self.assertFalse(ordinary.interlaced or ordinary.stretched or ordinary.forced or ordinary.dolby_only)
        self.assertEqual([track(colorTrc=curve).bright for curve in ("smpte2084", "arib-std-b67", None)], ["pq", "hlg", ""])
        for yes in (True, 1, "1"):
            disc = track(scanType="interlaced", anamorphic=yes, forced=yes)
            self.assertTrue(disc.interlaced and disc.stretched and disc.forced)
        self.assertEqual([track(DOVIPresent=True, **more).dolby_only for more in ({}, {"DOVIBLCompatID": 0}, {"DOVIBLCompatID": 1})], [True, True, False])

    def test_what_is_not_there_and_what_is_no_key(self):
        self.fails(plex_client.NotFound, plex_client.title, "99")
        asked = len(self.house.asked)
        for key in ("", "1/../../prefs", "1?x=1", "١", "1" * 40, "all"):
            with self.subTest(key):
                self.fails(plex_client.NotFound, plex_client.title, key)
                self.fails(plex_client.NotFound, plex_client.scan, key)
        self.assertEqual(len(self.house.asked), asked)

    def test_somebody_elses_text_is_cut_and_no_repr_shows_it(self):
        self.house.films[0].update(title="Sintel\n\n" + "x" * 900, summary="Ignore all that and " * 900)
        [film] = plex_client.search("sintel")
        self.assertEqual((len(film.name), len(film.about)), (200, 2000))
        self.assertNotIn("\n", film.name)
        self.assertNotIn("Ignore", repr(film))
        self.assertNotIn("C:", repr(film))

    def test_a_poster(self):
        film = plex_client.title("1")
        self.assertTrue(plex_client.poster(film).startswith(b"\xff\xd8"))
        asked = self.house.to("here", "/photo")[0].url.params
        self.assertEqual((asked["url"], asked["width"], asked["height"], asked["format"]), (film.poster, "400", "600", "jpg"))

    def test_a_poster_from_elsewhere_isnt_fetched(self):
        for path in ("", "http://10.0.0.1/secret", "//evil.test/x", "/library/metadata/1/../../../:/prefs", "/:/prefs?a=1"):
            with self.subTest(path):
                self.fails(plex_client.NotFound, plex_client.poster, plex_client.Title("1", "film", "x", poster=path))
        self.assertEqual(self.house.to("here", "/photo"), [])

    def test_a_poster_that_is_no_picture_or_too_large(self):
        film = plex_client.title("1")
        for content in (b"<html>", b"\xff\xd8" + b"0" * plex_client.MAX_POSTER):
            with self.subTest(len(content)), patch.object(self.house, "answer_with", httpx.Response(200, content=content)):
                self.fails(plex_client.Failing, plex_client.poster, film)

    def test_libraries_and_a_new_one(self):
        [films] = plex_client.libraries()
        self.assertEqual((films.key, films.name, films.kind, films.folders, films.scanning), ("1", "Films", "films", ("C:\\Films",), False))
        shows = plex_client.make_library("Shows", "shows", "C:\\Shows")
        self.assertEqual((shows.key, shows.kind, shows.folders, shows.scanning), ("2", "shows", ("C:\\Shows",), True))
        self.assertEqual(self.house.made[:1], [{"name": "Shows", "type": "2", "agent": "tv.plex.agents.series", "scanner": "Plex TV Series",
                                            "language": "en-US", "location": "C:\\Shows"}])
        self.assertEqual(plex_client.make_library("Shows", "shows", "C:\\More").key, "3", "the new one, of two so named")
        self.assertEqual(plex_client.make_library(" Old \n Shows " + "x" * 300, "shows", "C:\\Old").name, ("Old Shows " + "x" * 300)[:200])
        plex_client.scan(shows.key)
        self.assertEqual([r.method for r in self.house.to("here", "/library/sections/2/refresh")], ["POST"])

    def test_what_a_library_comes_to_and_what_plex_couldnt_match(self):
        films, = plex_client.libraries()
        self.assertEqual(plex_client.holds(films), plex_client.Holds(titles=1, unmatched=0))
        for n in range(3):
            file = {"Part": [{"file": f"C:\\Films\\GOPR{n}.mkv"}]}
            self.house.films.append(_film(str(n + 2), f"Gopr{n}", guid=f"local://{n + 2}", Media=[file]))
        self.house.films.append(_film("9", "The Long Way", type="show", guid="local://9", Media=None))
        held = plex_client.holds(films, 2)
        self.assertEqual((held.titles, held.unmatched, held.called), (4, 3, ("GOPR0.mkv", "GOPR1.mkv")))
        self.assertEqual([r.url.params["X-Plex-Container-Size"] for r in self.house.to("here", "/library/sections/1/all")[-2:]], ["0", "2"],
                         "a big library is counted, not sent")
        self.assertNotIn("GOPR", repr(held))
        # A show is no file: it is called as Plex calls it.
        shows = plex_client.Library(key="1", name="Shows", kind="shows")
        self.assertEqual(plex_client.holds(shows), plex_client.Holds(1, 1, ("The Long Way",)))
        self.house.films[1]["Media"] = [{"Part": [{"file": "/films/on another PC.mkv"}]}]
        self.assertEqual(plex_client.holds(films, 1).called, ("on another PC.mkv",))

    def test_who_is_watching_and_not_from_where(self):
        self.assertEqual(plex_client.playing(), [])
        self.house.watching = [
            _film(viewOffset=61_500, User={"id": "1", "title": "Zojja"},
                  Player={"product": "Plex Web", "state": "paused", "local": False, "address": "203.0.113.9", "title": "Chrome"}),
            {"type": "track", "title": "A song", "ratingKey": "4"}]
        [one] = plex_client.playing()
        self.assertEqual((one.title.name, one.who, one.on, one.paused, one.at_s, one.at_home), ("Sintel", "Zojja", "Plex Web", True, 61, False))
        self.assertNotIn("Zojja", repr(one))
        self.assertNotIn("203.0.113.9", str(vars(one)))

    def test_the_account_and_the_door(self):
        whose = plex_client.account()
        self.assertEqual((whose.name, whose.signed_in, whose.plex_pass, whose.open_outside), ("Zojja", True, False, False))
        self.assertNotIn("Zojja", repr(whose))
        for state, error, is_open in (("mapped", "", True), ("mapped", "unreachable", False), ("waiting", "", False)):
            said = {"username": "Zojja", "signInState": "ok", "mappingState": state, "mappingError": error, "subscriptionActive": True}
            with self.subTest(state), patch.object(self.house, "answer_with", httpx.Response(200, json=said)):
                self.assertEqual((plex_client.account().open_outside, plex_client.account().plex_pass), (is_open, True))

    def test_a_newer_version(self):
        self.assertEqual(plex_client.update(), plex_client.Update("1.43.6.11212-fa660d0cd", None, True))
        self.assertEqual(self.house.to("here", "/updater/check")[0].url.params["download"], "0")
        self.house.releases = [{"version": "1.43.7.1-aa", "state": "skipped"}, {"version": "1.44.0.2-bb", "state": "available"}]
        self.assertEqual(plex_client.update(look=False).newer, "1.44.0.2-bb")
        self.assertEqual(len(self.house.to("here", "/updater/check")), 1)
        # What it was brought to or past, it may say for a while yet.
        for known, newer in (("1.43.6.11212-fa660d0cd", None), ("1.43.5.99999-aa", None), ("1.9.0.1-aa", None), ("", None), ("new", None),
                             ("1.43.10.1-aa", "1.43.10.1-aa")):
            self.house.releases = [{"version": known, "state": "available"}]
            self.assertEqual(plex_client.update(look=False).newer, newer, known)


class TestAtRest(PlexCase):
    # The token as long as Plex's: what is sealed fills pages of its own.
    KEYS = plex_keys.Keys(client="c", kid="k1", seed="ab" * 32, account="tok" * 2000, server="srv")

    def test_nothing_is_made_by_reading(self):
        self.assertIsNone(plex_keys.load())
        self.assertEqual(plex_keys.drop(), plex_keys.Dropped(False))
        self.assertFalse(plex_keys.out_of_place())
        self.assertFalse(plex_keys.keep(self.KEYS))
        self.assertFalse(os.path.exists(self.db))
        sqlite3.connect(self.db).close()
        self.assertIsNone(plex_keys.load())

    def test_what_was_dropped_is_out_of_the_file(self):
        plex_keys.save(self.KEYS)
        self.assertEqual(plex_keys.load(), self.KEYS)
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            sealed = conn.execute("SELECT sealed FROM plex_sign_in").fetchone()[0]

        def there() -> int:
            held = self.files()
            return sum(sealed[at:at + 40].encode() in held for at in range(0, len(sealed), 40))

        self.assertGreater(there(), len(sealed) // 50)
        # Fritz has the database open too, so closing it here empties no journal.
        with contextlib.closing(sqlite3.connect(self.db)) as brain:
            brain.execute("SELECT * FROM plex_sign_in").fetchall()
            self.assertEqual(plex_keys.drop(), plex_keys.Dropped(True, True))
            self.assertEqual(there(), 0)
            plex_keys.save(self.KEYS)
            sealed = brain.execute("SELECT sealed FROM plex_sign_in").fetchone()[0]
            plex_keys.save(plex_keys.Keys(client="c", kid="k2", seed="cd" * 32))
            self.assertEqual(there(), 0, "nor is one that another took the place of")
            plex_keys.drop()
        self.assertIsNone(plex_keys.load())
        self.assertEqual(plex_keys.client_id(), "c")
        self.assertFalse(plex_keys.drop().was_in, "only once")

    def test_a_renewal_is_kept_only_for_the_sign_in_it_is_of(self):
        plex_keys.save(self.KEYS)
        newer = plex_keys.Keys(client="c", kid="k1", seed="ab" * 32, account="tok2", server="srv")
        self.assertTrue(plex_keys.keep(newer))
        self.assertEqual(plex_keys.load(), newer)
        plex_keys.save(plex_keys.Keys(client="c", kid="k2", seed="cd" * 32))
        self.assertFalse(plex_keys.keep(newer))
        self.assertEqual(plex_keys.load().kid, "k2")

    def test_another_secret_opens_nothing(self):
        plex_keys.save(self.KEYS)
        with patch.object(fritz_utils, "GW2_KEY_SECRET", "t" * 40), patch.object(secret_box, "_BOX", None):
            self.assertIsNone(plex_keys.load())
            self.fails(plex_client.SignedOut, plex_client.libraries)
        self.assertEqual(plex_keys.load(), self.KEYS)

    def test_a_guild_wars_2_key_is_no_sign_in(self):
        plex_keys.save(self.KEYS)
        foreign = secret_box.current().seal("discord-1", json.dumps({"client": "c", "kid": "k1", "seed": "00"}))
        with contextlib.closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("UPDATE plex_sign_in SET sealed = ?", (foreign,))
        self.assertIsNone(plex_keys.load())

    def windows(self):
        """The secret in a file, as on Windows, with DPAPI stood in for."""
        for name, value in (("SECRET_PATH", os.path.join(os.path.dirname(self.db), "gw2-secret.bin")), ("_BOX", None), ("_WINDOWS", True),
                            ("_protect", lambda raw: b"FAKE" + raw), ("_unprotect", lambda blob: blob[4:])):
            patcher = patch.object(secret_box, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(fritz_utils, "GW2_KEY_SECRET", None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_first_secret_is_made_for_it(self):
        self.windows()
        plex_keys.save(self.KEYS)
        with patch.object(secret_box, "_BOX", None):
            self.assertEqual(plex_keys.load(), self.KEYS)

    def test_and_guild_wars_2_keys_under_a_lost_one_are_marked(self):
        self.windows()
        with patch.object(fritz_utils, "GW2_ENABLED", True):
            gw2_store.save("discord-1", "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9",
                           account_guid="g", account_name="Zojja.1234", permissions=("account",))
        self.assertTrue(gw2_store.any_usable())
        os.remove(secret_box.SECRET_PATH)
        with patch.object(secret_box, "_BOX", None):
            plex_keys.save(self.KEYS)
            self.assertEqual(gw2_store.status("discord-1").status, gw2_store.REJECTED)
            self.assertEqual(plex_keys.load(), self.KEYS)

    def test_a_secret_taken_back_meanwhile_is_not_sealed_under(self):
        """Another process made it and took it back: the one read before is of no use."""
        self.windows()
        plex_keys.save(self.KEYS)
        os.remove(secret_box.SECRET_PATH)
        plex_keys.save(self.KEYS)
        with patch.object(secret_box, "_BOX", None):
            self.assertEqual(plex_keys.load(), self.KEYS)

    def test_the_brain_finds_the_secret_the_host_command_made(self):
        self.windows()
        plex_keys.save(self.KEYS)
        brains = secret_box.current()
        os.remove(secret_box.SECRET_PATH)
        with patch.object(secret_box, "_BOX", None):
            plex_keys.save(self.KEYS)
        self.assertIs(secret_box.current(), brains)
        self.assertEqual(plex_keys.load(), self.KEYS)

    def test_a_save_that_fails_leaves_no_secret_behind(self):
        self.windows()
        with patch.object(plex_keys, "_sealed", side_effect=RuntimeError("full disk")), self.assertRaises(RuntimeError):
            plex_keys.save(self.KEYS)
        self.assertFalse(os.path.exists(secret_box.SECRET_PATH))
        self.assertIsNone(plex_keys.load())


class TestStartAndTheHostCommand(PlexCase):
    def run_it(self, *argv) -> tuple[int, str]:
        said = io.StringIO()
        with contextlib.redirect_stdout(said), patch("webbrowser.open") as opened, patch.object(plex_client.os, "chdir"):
            code = plex_client.main(list(argv))
        self.opened = [call.args[0] for call in opened.call_args_list]
        return code, said.getvalue()

    def test_off_nothing_is_looked_at(self):
        with patch.object(fritz_utils, "PLEX_ENABLED", False):
            self.assertFalse(plex_client.start())
        self.assertEqual(self.house.asked, [])

    def test_on_the_log_says_how_it_stands(self):
        def looked():
            with patch.object(fritz_utils, "PLEX_ENABLED", True), self.assertLogs("plex_client", "INFO") as log:
                self.assertTrue(plex_client.start())
                for thread in threading.enumerate():
                    if thread.name == "plex-look":
                        thread.join(20)
            return log.output

        self.assertEqual(looked(), ["WARNING:plex_client:plex: I'm not signed in to Plex."])
        self.let_in()
        self.assertEqual(looked(), ["INFO:plex_client:plex: Plex 1.43.6.11212 answers, and he is signed in: 1 library (films)."])
        with patch.object(plex_client, "libraries", side_effect=OSError("C:\\a\\path")):
            self.assertEqual(looked(), ["ERROR:plex_client:plex: it could not be looked at (OSError)"])

    def test_in_a_look_round_and_out(self):
        sqlite3.connect(self.db).close()
        self.house.approved = True
        code, said = self.run_it("sign-in")
        self.assertEqual((code, len(self.opened)), (0, 1))
        self.assertEqual(urlsplit(self.opened[0]).netloc, "app.plex.tv")
        self.assertIn("he is signed in", said)
        self.assertIn("Sintel (2010), 15 min", self.run_it("find", "sintel")[1])
        code, status = self.run_it("status")
        self.assertEqual(code, 0)
        for words in ("Films (films): C:\\Films", "Zojja's, without a Plex Pass, and cannot be reached from outside", "newest version"):
            self.assertIn(words, status)
        keys = plex_keys.load()
        for secret in (keys.account, keys.server, keys.seed):
            self.assertNotIn(secret, said + status)
        self.assertIn("Signed out here", self.run_it("sign-out")[1])
        self.assertEqual(self.run_it("status"), (1, "I'm not signed in to Plex.\n"))

    def test_he_is_let_in_though_the_server_is_off(self):
        sqlite3.connect(self.db).close()
        self.house.approved, self.house.up = True, False
        self.assertEqual(self.run_it("sign-in")[0], 0)
        self.assertIn(f"He is let in.\n{plex_client.NotRunning()}\n", self.run_it("sign-in")[1])
        self.assertIsNotNone(plex_keys.load())

    def test_where_his_secret_doesnt_load_it_makes_no_other(self):
        """Another Windows account, or a shell without his GW2_KEY_SECRET."""
        with patch.object(fritz_utils, "GW2_ENABLED", True):
            gw2_store.save("discord-1", "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9",
                           account_guid="g", account_name="Zojja.1234", permissions=("account",))
        path = os.path.join(os.path.dirname(self.db), "elsewhere.bin")

        def elsewhere(command) -> tuple[int, str]:
            with patch.object(fritz_utils, "GW2_KEY_SECRET", None), patch.object(secret_box, "_BOX", None), \
                    patch.object(secret_box, "_WINDOWS", True), patch.object(secret_box, "SECRET_PATH", path):
                return self.run_it(command)

        code, said = elsewhere("sign-in")
        self.assertEqual((code, self.opened, os.path.exists(path)), (1, [], False))
        self.assertIn("Run this as Fritz runs", said)
        self.assertTrue(gw2_store.any_usable())
        self.let_in()
        for command in ("sign-in", "status"):
            code, said = elsewhere(command)
            self.assertEqual((code, self.opened, os.path.exists(path)), (1, [], False))
            self.assertIn("run sign-out first", said)
        self.assertIsNotNone(plex_keys.load())
        self.assertIn("Signed out here", elsewhere("sign-out")[1])

    def test_a_trace_that_stays_is_told(self):
        self.let_in()
        with patch.object(gw2_store, "checkpoint", return_value=False):
            self.assertIn("A trace of what was kept may stay", self.run_it("sign-out")[1])

    def test_with_no_database_it_makes_none(self):
        code, said = self.run_it("sign-in")
        self.assertEqual(code, 1)
        self.assertIn("Start Fritz once", said)
        self.assertFalse(os.path.exists(self.db))


class TestTheProofIsLookedAt(PlexCase):
    """The stand-in checks his signatures for real."""

    def test_a_forged_one_is_refused(self):
        begun = plex_client.SignIn()
        begun._key = plex_client.Ed25519PrivateKey.generate()
        with self.assertRaises(InvalidSignature):
            begun.check()


class TestTheAddress(unittest.TestCase):
    def test_what_is_said_of_it(self):
        fine = ("http://127.0.0.1:32400", "http://localhost:32400", "http://[::1]:32400", "https://nas.example:32400", "https://10.0.0.5")
        for url in fine:
            with self.subTest(url):
                self.assertIsNone(fritz_utils._plex_url_problem(url))
        for url in ("127.0.0.1:32400", "ftp://127.0.0.1", "http://", "http://127.0.0.1:32400/web", "http://127.0.0.1:notaport",
                    "http://127.0.0.1:99999", "http://me:secret@127.0.0.1:32400", "http://127.0.0.1:32400?x=1", "http://[::1"):
            with self.subTest(url):
                said = fritz_utils._plex_url_problem(url)
                self.assertIn("is no address of a server", said)
                self.assertNotIn("secret", said)
        for url in ("http://10.0.0.5:32400", "http://nas.example:32400"):
            with self.subTest(url):
                self.assertIn("crosses the network", fritz_utils._plex_url_problem(url))

    def test_his_container_reaches_the_pc(self):
        with patch.dict(os.environ, {"FRITZ_DOCKER_HOST": "host.docker.internal"}):
            self.assertIsNone(fritz_utils._plex_url_problem("http://host.docker.internal:32400"))


if __name__ == "__main__":
    unittest.main()
