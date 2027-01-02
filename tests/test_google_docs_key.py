"""google_docs_key (plan 30, R2): the sign-in to Fritz's own Google account, for
suggestions on the owner's docs. Google's token address is a server on this PC, and the browser a
function that comes back as Google's page does; nothing reaches either.
"""
import base64
import hashlib
import http.server
import json
import os
import socket
import stat
import threading
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch
from urllib.parse import parse_qsl, urlencode, urlparse

import fritz_utils
import google_docs_key
import google_mcp
import setup_steps
from test_google_mcp import ADDRESS, _Loaded

ID, SECRET = "123456-abc.apps.googleusercontent.com", "a-client-secret"
HIS = "Mister.Fritz@example.com"


def id_token(**held):
    """One as Google writes it; its signature isn't looked at."""
    parts = ({"alg": "RS256"}, held)
    return ".".join([*(base64.urlsafe_b64encode(json.dumps(one).encode()).rstrip(b"=").decode() for one in parts), "signed"])


class _Tokens:
    """Google's token address: what was asked of it, and what it answers."""

    def __init__(self, test):
        self.asked = []
        self.elsewhere = self.answer = (200, {"access_token": "an-hour", "refresh_token": "lasting", "expires_in": 3599,
                             "scope": f"openid https://www.googleapis.com/auth/userinfo.email {google_docs_key.SCOPE}",
                             "id_token": id_token(email=HIS, email_verified=True)})
        its = self

        class Answers(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                its.asked.append(dict(parse_qsl(self.rfile.read(int(self.headers["Content-Length"])).decode())))
                self.say(*its.answer)

            def do_GET(self):
                its.asked.append(self.path)
                self.say(*its.elsewhere)

            def say(self, status, said):
                said = said if isinstance(said, bytes) else json.dumps(said).encode()
                self.send_response(status)
                if status in (302, 307):
                    self.send_header("Location", f"{its.at}/elsewhere")
                self.send_header("Content-Length", str(len(said)))
                self.end_headers()
                self.wfile.write(said)

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Answers)
        self.at = f"http://127.0.0.1:{server.server_address[1]}/token"
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        test.addCleanup(server.server_close)
        test.addCleanup(server.shutdown)


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as answer:
            return answer.status, answer.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, ""


class _Allowing(_Loaded):
    def setUp(self):
        super().setUp()
        self.sign_in(refresh_token="reading", client_id=ID)
        self.google, self.said, self.pages = _Tokens(self), [], []
        for name, value in (("GOOGLE_OAUTH_CLIENT_ID", ID), ("GOOGLE_OAUTH_CLIENT_SECRET", SECRET)):
            self.enterContext(patch.object(fritz_utils, name, value))
        self.enterContext(patch.object(google_docs_key, "TOKEN_URL", self.google.at))
        self.comes_back = lambda asked: {"code": "a-code", "state": asked["state"]}
        self.enterContext(patch.object(google_docs_key.webbrowser, "open", self.browser))

    def browser(self, link):
        """The owner at Google's page, and where it sends them."""
        asked = dict(parse_qsl(urlparse(link).query))
        self.pages.append(asked)
        back = self.comes_back(asked)
        if back is not None:
            self.came = get(f"{asked['redirect_uri']}?{urlencode(back)}")
        return True

    def allow(self, wait_s=5.0):
        return google_docs_key.sign_in(say=self.said.append, wait_s=wait_s)


class SigningIn(_Allowing):
    def test_a_sign_in(self):
        self.assertTrue(self.allow())
        self.assertEqual(self.came, (200, google_docs_key.COME_BACK))
        [page], [asked] = self.pages, self.google.asked
        # One permission, and whose; a lasting key, each time.
        self.assertEqual(page["scope"].split(), ["openid", "email", "https://www.googleapis.com/auth/documents"])
        self.assertEqual((page["access_type"], page["client_id"], page["response_type"]), ("offline", ID, "code"))
        # Google's page asks which account, as it would take the one they use.
        self.assertEqual(sorted(page["prompt"].split()), ["consent", "select_account"])
        self.assertNotIn("include_granted_scopes", page)
        # Nobody's address is in a link, nor the client's secret.
        self.assertFalse([value for value in page.values() if "@" in value or SECRET in value])
        # Google is given back what it was told the hash of.
        self.assertEqual(page["code_challenge_method"], "S256")
        self.assertEqual(google_docs_key._unpadded(hashlib.sha256(asked.pop("code_verifier").encode()).digest()), page["code_challenge"])
        self.assertEqual(asked, {"grant_type": "authorization_code", "code": "a-code", "redirect_uri": page["redirect_uri"],
                                 "client_id": ID, "client_secret": SECRET})
        self.assertEqual(google_mcp.docs_key(), {"refresh_token": "lasting", "client_id": ID, "account": HIS, "owner": ADDRESS.lower()})
        self.assertEqual(os.listdir(os.path.dirname(google_mcp.docs_key_file())), ["key.json"])

    def test_the_key_is_none_of_his_other_sign_ins(self):
        """workspace-mcp takes any .json beside its tokens for a user's."""
        before, standing = google_mcp.credentials_file(), google_mcp._standing()
        self.allow()
        self.assertEqual(google_mcp.credentials_file(), before)
        self.assertNotIn("key.json", os.listdir(google_mcp.credentials_dir()))
        self.assertNotIn("lasting", str(google_mcp.server_env()))
        self.assertEqual(google_mcp._standing(), {**standing, "docs_key": True, "to_forget": True})
        self.assertFalse(standing["docs_key"])

    @unittest.skipIf(os.name == "nt", "Windows gives it the folder's own permissions")
    def test_nobody_else_may_read_it(self):
        self.allow()
        path = google_mcp.docs_key_file()
        self.assertEqual([stat.S_IMODE(os.stat(one).st_mode) for one in (path, os.path.dirname(path))], [0o600, 0o700])

    def refused(self, why, **settings):
        """Nothing kept, the key there was still there, and why, and that."""
        self.allow()
        self.said.clear()
        before = google_mcp.docs_key()
        self.google.answer = settings.pop("answer", self.google.answer)
        self.comes_back = settings.pop("comes_back", self.comes_back)
        self.assertFalse(self.allow(**settings))
        self.assertEqual(self.said[-1], f"{google_docs_key.BECAUSE[why]} {google_docs_key.STANDS}")
        self.assertEqual(google_mcp.docs_key(), before)
        self.assertTrue(before)

    def given(self, **changed):
        status, said = self.google.answer
        return status, {**said, **changed}

    def test_the_owners_own_account(self):
        """What he suggests would stand there under their name."""
        self.refused("yours", answer=self.given(refresh_token="theirs", id_token=id_token(email=ADDRESS, email_verified=True)))
        with patch.object(fritz_utils, "GOOGLE_USER_EMAIL", "An.Owner@gmail.com"):
            self.google.answer = self.given(id_token=id_token(email="anowner@gmail.com", email_verified=True))
            self.assertFalse(self.allow())
            self.assertEqual(self.said[-1], google_docs_key.BECAUSE["yours"], "nor is there one of before, to say it stands")
            self.assertEqual(google_mcp.docs_key(), {})

    def test_an_account_that_cant_be_told(self):
        good = self.google.answer
        for token in (None, "x", "a.b.c", "a.!.c", id_token(email=HIS), id_token(email=HIS, email_verified=False), id_token(email_verified=True)):
            with self.subTest(token=token):
                self.refused("untold", answer=self.given(refresh_token="theirs", id_token=token))
                self.google.answer = good

    def test_their_docs_not_allowed(self):
        self.refused("nothing", answer=self.given(refresh_token="of-no-use", scope="openid https://www.googleapis.com/auth/userinfo.email "
                                                                                  "https://www.googleapis.com/auth/documents.readonly"))

    def test_google_gives_no_access(self):
        self.refused("refused", comes_back=lambda asked: {"error": "access_denied", "state": asked["state"]})
        self.assertEqual(self.came, (200, google_docs_key.NOT_GIVEN))

    def test_nobody_comes_back(self):
        self.refused("timeout", comes_back=lambda asked: None, wait_s=0.05)

    def test_google_in_trouble(self):
        answers = [(400, {"error": "invalid_grant"}), (500, b"oh"), (200, b"[]"), (200, b"not json"), (307, {}),
                   (200, {"access_token": "an-hour"})]
        good = self.google.answer
        answers.append((302, {}))       # where it would be given a key
        for answer in answers:
            with self.subTest(answer=answer):
                self.refused("away", answer=answer)
                self.google.answer = good
        self.assertTrue(all(isinstance(one, dict) for one in self.google.asked), "no redirect is followed")

    def test_google_away(self):
        with socket.socket() as taken:
            taken.bind(("127.0.0.1", 0))
            gone = f"http://127.0.0.1:{taken.getsockname()[1]}/token"
        with patch.object(google_docs_key, "TOKEN_URL", gone):
            self.assertFalse(self.allow())
        self.assertEqual(self.said[-1], google_docs_key.BECAUSE["away"])

    def test_only_googles_own_answer_is_one(self):
        """Any page in the browser can ask for the address: nothing but the
        state it was given is taken, nor a second answer."""
        said = []

        def comes_back(asked):
            at, root = asked["redirect_uri"], asked["redirect_uri"].removesuffix(google_docs_key.CALLBACK)
            for url in (at, f"{at}?code=x", f"{at}?code=x&state=another", f"{at}?code=x&state=%C3%A9",
                        f"{root}/?code=x&state={asked['state']}", f"{root}/favicon.ico"):
                said.append(get(url)[0])
            return {"code": "a-code", "state": asked["state"]}

        self.comes_back = comes_back
        self.assertTrue(self.allow())
        self.assertEqual(said, [404] * 6)
        self.assertEqual(self.google.asked[0]["code"], "a-code")

    def test_a_connection_that_says_nothing_holds_nobody_up(self):
        """A browser opens one ahead of time."""
        def comes_back(asked):
            at = urlparse(asked["redirect_uri"])
            self.addCleanup(socket.create_connection((at.hostname, at.port)).close)
            return {"code": "a-code", "state": asked["state"]}

        self.comes_back = comes_back
        self.assertTrue(self.allow())

    def test_a_second_answer_is_none(self):
        """The code is good once: the one that came first is asked with."""
        second = []

        def twice(link):
            self.browser(link)
            page = self.pages[0]
            second.append(get(f"{page['redirect_uri']}?{urlencode({'code': 'another', 'state': page['state']})}")[0])
            return True
        with patch.object(google_docs_key.webbrowser, "open", twice):
            self.assertTrue(self.allow())
        self.assertEqual((second, self.google.asked[0]["code"]), ([404], "a-code"))

    def test_the_address_is_gone_once_it_is_over(self):
        self.allow()
        with self.assertRaises(ConnectionRefusedError):
            socket.create_connection(("127.0.0.1", urlparse(self.pages[0]["redirect_uri"]).port), timeout=5)

    def test_no_browser_to_open(self):
        """The link is there to be opened by hand."""
        def none(link):
            self.browser(link)
            raise google_docs_key.webbrowser.Error("none")
        with patch.object(google_docs_key.webbrowser, "open", none):
            self.assertTrue(self.allow())
        self.assertIn(google_docs_key.PAGE_URL, self.said[0])

    def test_the_settings_it_needs(self):
        for name in ("GOOGLE_USER_EMAIL", "GOOGLE_OAUTH_CLIENT_ID", "GOOGLE_OAUTH_CLIENT_SECRET"):
            with self.subTest(name=name), patch.object(fritz_utils, name, None):
                self.assertFalse(self.allow())
                self.assertEqual(self.said, [google_docs_key.BECAUSE["settings"]])
                self.said.clear()
        self.assertEqual(self.pages, [])

    def test_a_folder_that_cant_be_written_to(self):
        with patch.object(google_docs_key.os, "replace", side_effect=PermissionError):
            self.assertFalse(self.allow())
        self.assertEqual(self.said[-1], google_docs_key.BECAUSE["folder"])
        self.assertEqual(os.listdir(os.path.dirname(google_mcp.docs_key_file())), [], "the key is left nowhere")


class WhoseItIs(_Allowing):
    def test_a_key_for_another_client_or_account_is_none(self):
        self.allow()
        for name, value in (("GOOGLE_OAUTH_CLIENT_ID", "another"), ("GOOGLE_USER_EMAIL", "sam@example.com"), ("GOOGLE_USER_EMAIL", None)):
            with self.subTest(name=name), patch.object(fritz_utils, name, value):
                self.assertEqual(google_mcp.docs_key(), {})
        self.assertTrue(google_mcp.docs_key())

    def test_nor_is_one_of_theirs(self):
        """As it was to be at first, and was never made."""
        os.makedirs(os.path.dirname(google_mcp.docs_key_file()))
        for account in (ADDRESS, ADDRESS.lower(), "", None):
            with open(google_mcp.docs_key_file(), "w") as f:
                json.dump({"refresh_token": "x", "client_id": ID, "account": account, "owner": ADDRESS.lower()}, f)
            self.assertEqual(google_mcp.docs_key(), {})

    def test_one_that_cant_be_read(self):
        os.makedirs(os.path.dirname(google_mcp.docs_key_file()))
        for held in ("", "[]", "{}", '{"refresh_token": "x"}', json.dumps({"client_id": ID, "account": HIS, "owner": ADDRESS.lower()}),
                     json.dumps({"refresh_token": "x", "client_id": ID, "account": HIS})):
            with open(google_mcp.docs_key_file(), "w") as f:
                f.write(held)
            self.assertEqual(google_mcp.docs_key(), {})

    def test_forgotten_here_google_takes_it_back_and_his_reading_stays(self):
        self.assertEqual(google_docs_key.forget(), (False, False))
        reading = google_mcp.credentials_file()
        for google_says in (True, False):
            with self.subTest(google_says):
                self.allow()
                taken = []
                with open(google_docs_key.marks_file(), "w") as f:
                    f.write("{}")
                with patch.object(google_mcp, "_revoke", lambda path: taken.append(google_mcp.tokens_in(path)["refresh_token"]) or google_says):
                    self.assertEqual(google_docs_key.forget(), (True, google_says))
                self.assertEqual(taken, ["lasting"])
                self.assertEqual(google_mcp.docs_key(), {})
                self.assertEqual(os.listdir(os.path.dirname(google_mcp.docs_key_file())), [])
        self.assertEqual(google_mcp.credentials_file(), reading)

    def test_one_to_another_account_of_his_is_given_back(self):
        """And the same one's isn't: Google would take back the new one with it."""
        taken = []
        self.enterContext(patch.object(google_mcp, "taken_back", lambda token: taken.append(token) or True))
        for address, given_back in ((HIS, []), (HIS.upper(), []), ("fritz.the.second@example.com", ["lasting"])):
            with self.subTest(address):
                self.assertTrue(self.allow())
                with open(google_docs_key.marks_file(), "w") as f:
                    f.write("{}")
                self.google.answer = (200, {**self.google.answer[1], "refresh_token": "another", "id_token": id_token(email=address, email_verified=True)})
                self.assertTrue(self.allow())
                self.assertEqual(taken, given_back)
                self.assertEqual(google_mcp.docs_key()["refresh_token"], "another")
                self.assertEqual(os.path.exists(google_docs_key.marks_file()), not given_back)
                google_docs_key.forget()
                self.google.answer = self.google.elsewhere
                taken.clear()

    def test_one_that_cant_be_deleted(self):
        self.assertFalse(google_docs_key.there())
        self.allow()
        with patch.object(google_mcp, "_revoke", lambda path: True), patch.object(google_docs_key.os, "remove", side_effect=PermissionError("in use")):
            self.assertRaises(PermissionError, google_docs_key.forget)
        self.assertTrue(google_docs_key.there())

    def test_all_forgotten_it_goes_with_the_rest(self):
        self.allow()
        taken = []
        with patch.object(google_mcp, "_revoke", lambda path: taken.append(google_mcp.tokens_in(path)["refresh_token"]) or True):
            self.assertEqual(google_mcp._step_forget({}, None), {"forgotten": True, "revoked": True})
        self.assertEqual(taken, ["reading", "lasting"])
        self.assertFalse(os.path.exists(google_mcp.docs_key_file()))
        self.assertEqual(google_mcp._to_forget(), [])

    def test_anothers_in_a_folder_he_shares_is_left(self):
        self.allow()
        with patch.object(fritz_utils, "GOOGLE_USER_EMAIL", "sam@example.com"):
            self.assertNotIn(google_mcp.docs_key_file(), google_mcp._to_forget())
            with patch.object(google_mcp, "_all_his", lambda: True):
                self.assertIn(google_mcp.docs_key_file(), google_mcp._to_forget())


if __name__ == "__main__":
    unittest.main()
