"""gw2_client: plans/15-guild-wars-2.md, G2.

Through httpx.MockTransport, with ArenaNet's own status and body pairs: the key
only ever in a header, every answer mapped to fixed words, and the one bucket
every call takes from.
"""
import json
import logging
import unittest
from unittest.mock import patch

import httpx

import gw2_client
from mister_fritz import _MENTIONS_A_PATH
from observability import METRICS

# Not key-shaped on purpose: the log mask would hide a key-shaped one, and
# these tests are about the client never writing it.
SENTINEL = "SENTINELkey0123456789abcdefSENTINEL"


def _reply(status, body=None, *, headers=None, text=None):
    if text is not None:
        return httpx.Response(status, text=text, headers=headers)
    return httpx.Response(status, json=body if body is not None else {}, headers=headers)


class ClientTestCase(unittest.TestCase):
    def setUp(self):
        self.requests: list[httpx.Request] = []
        self.answers: list = []
        self.waits: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
            if isinstance(answer, Exception):
                raise answer
            return answer(request) if callable(answer) else answer

        client = httpx.Client(base_url=gw2_client.BASE_URL, transport=httpx.MockTransport(handler),
                              follow_redirects=False)
        self.addCleanup(client.close)
        for name, value in (("_CLIENT", client), ("_BUCKET", gw2_client.TokenBucket(10_000, 1000.0)),
                            ("_wait", self.waits.append)):
            patcher = patch.object(gw2_client, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def answer(self, *answers):
        self.answers[:] = list(answers)


class TestTheKeyIsOnlyEverInAHeader(ClientTestCase):

    def test_bearer_on_the_request_and_nowhere_else(self):
        self.answer(_reply(200, {"name": "x"}))
        gw2_client.get("/v2/account", key=SENTINEL)
        [request] = self.requests
        self.assertEqual(request.headers["Authorization"], f"Bearer {SENTINEL}")
        self.assertNotIn(SENTINEL, str(request.url))
        self.assertNotIn("access_token", str(request.url))

    def test_no_key_no_header(self):
        self.answer(_reply(200, []))
        gw2_client.get("/v2/commerce/prices")
        self.assertNotIn("Authorization", self.requests[0].headers)

    def test_a_key_in_the_query_is_refused_before_anything_is_sent(self):
        with self.assertRaises(TypeError):
            gw2_client.get("/v2/account", params={"access_token": SENTINEL})
        self.assertEqual(self.requests, [])

    def test_a_key_that_could_end_a_header_is_not_sent(self):
        for bad in (SENTINEL + "\r\nX-Evil: 1", "has space", "", "ключ"):
            with self.subTest(bad=bad), self.assertRaises(gw2_client.NotAKey):
                gw2_client.get("/v2/account", key=bad)
        self.assertEqual(self.requests, [])

    def test_the_schema_is_pinned_on_every_call(self):
        self.answer(_reply(200, []))
        gw2_client.get("/v2/account", key=SENTINEL)
        gw2_client.get_many("/v2/items", [1, 2])
        gw2_client.page("/v2/items", 3)
        for request in self.requests:
            with self.subTest(url=str(request.url)):
                self.assertEqual(request.url.params["v"], "2025-08-29T01:00:00.000Z")


class TestTheModulesOwnClient(unittest.TestCase):
    """The one made at import, which every other test replaces."""

    def test_holds_no_key_and_follows_nowhere(self):
        client = gw2_client._CLIENT
        self.assertNotIn("authorization", {k.lower() for k in client.headers})
        self.assertFalse(client.follow_redirects)
        self.assertEqual(str(client.base_url), "https://api.guildwars2.com")


class TestBatchesAndPages(ClientTestCase):

    def test_ids_go_two_hundred_at_a_time_once_each(self):
        self.answer(lambda request: _reply(200, [{"id": int(i)} for i in request.url.params["ids"].split(",")]))
        ids = list(range(450)) + [3, 3, 7]
        found = gw2_client.get_many("/v2/items", ids)
        self.assertEqual([len(r.url.params["ids"].split(",")) for r in self.requests], [200, 200, 50])
        self.assertEqual([o["id"] for o in found], list(range(450)))

    def test_unknown_ids_are_left_out(self):
        self.answer(_reply(206, [{"id": 1}]), _reply(404, {"text": "all ids provided are invalid"}))
        found = gw2_client.get_many("/v2/items", list(range(201)))
        self.assertEqual(found, [{"id": 1}])

    def test_a_partial_answer_says_so(self):
        self.answer(_reply(206, [{"id": 1}]))
        self.assertTrue(gw2_client.get("/v2/items", params={"ids": "1,99999999"}).partial)
        self.answer(_reply(200, [{"id": 1}]))
        self.assertFalse(gw2_client.get("/v2/items", params={"ids": "1"}).partial)

    def test_page_size_is_kept_from_one_to_two_hundred(self):
        self.answer(_reply(200, []))
        for asked, sent in ((0, "1"), (1, "1"), (50, "50"), (200, "200"), (500, "200")):
            with self.subTest(asked=asked):
                gw2_client.page("/v2/items", 2, asked)
                self.assertEqual(self.requests[-1].url.params["page_size"], sent)
                self.assertEqual(self.requests[-1].url.params["page"], "2")

    def test_a_collections_total_is_its_header(self):
        self.answer(_reply(200, [1], headers={"X-Result-Total": "10689"}))
        self.assertEqual(gw2_client.total("/v2/skins"), 10689)
        self.assertEqual(self.requests[-1].url.params["page_size"], "1")
        self.answer(_reply(200, [1]))
        self.assertIsNone(gw2_client.total("/v2/skins"))

    def test_a_name_is_one_segment(self):
        self.assertEqual(gw2_client.quote_segment("Zojja the Second/2"), "Zojja%20the%20Second%2F2")


class TestEveryAnswerIsMapped(ClientTestCase):
    """§ HTTP's status mapping, row by row, with the bodies ArenaNet sends."""

    def raised(self, *answers, path="/v2/account"):
        self.answer(*answers)
        with self.assertRaises(gw2_client.GW2Error) as caught:
            gw2_client.get(path, key=SENTINEL)
        return caught.exception

    def test_a_key_arenanet_does_not_know(self):
        error = self.raised(_reply(400, {"text": "invalid key"}))
        self.assertIsInstance(error, gw2_client.KeyNotAccepted)
        self.assertEqual(error.status, 400)

    def test_any_401_whatever_its_body(self):
        for body in ({"text": "Invalid access token"}, {"text": "Unauthorized"}, None):
            with self.subTest(body=body):
                error = self.raised(_reply(401, body) if body else _reply(401, text="<html>no</html>"))
                self.assertIsInstance(error, gw2_client.KeyNotAccepted)
                self.assertEqual(error.status, 401)

    def test_an_account_arenanet_is_failing(self):
        self.assertIsInstance(self.raised(_reply(400, {"text": "ErrBadData"})), gw2_client.AccountFailing)

    def test_a_missing_scope_is_named(self):
        error = self.raised(_reply(403, {"text": "requires scope progression"}))
        self.assertIsInstance(error, gw2_client.ScopeMissing)
        self.assertEqual(error.scopes, ("progression",))
        self.assertIn("progression permission", str(error))
        # Only a scope's own name is ever repeated from the body.
        error = self.raised(_reply(403, {"text": f"requires scope {SENTINEL}"}))
        self.assertEqual(error.scopes, ())
        self.assertNotIn(SENTINEL.lower(), str(error).lower())

    def test_too_few_to_exchange(self):
        for text in ("too few gems", "too few coins"):
            with self.subTest(text=text):
                self.assertIsInstance(self.raised(_reply(400, {"text": text}), path="/v2/commerce/exchange/coins"),
                                      gw2_client.TooFew)

    def test_a_bad_amount_only_where_amounts_are(self):
        self.assertIsInstance(self.raised(_reply(400, {"text": "ErrBadParam"}), path="/v2/commerce/exchange/gems"),
                              gw2_client.BadAmount)
        self.assertIsInstance(self.raised(_reply(400, {"text": "ErrBadParam"}), path="/v2/items"),
                              gw2_client.Refused)

    def test_any_other_refusal_is_fritzs_bug(self):
        for status, body in ((403, {"text": "forbidden"}), (400, {"text": f"no such thing as {SENTINEL}"})):
            with self.subTest(status=status, body=body), self.assertLogs("gw2_client", "WARNING") as logs:
                self.assertIsInstance(self.raised(_reply(status, body)), gw2_client.Refused)
            self.assertNotIn(SENTINEL.lower(), " ".join(logs.output).lower())

    def test_a_page_past_the_end(self):
        """Expected of an empty list's page 0 (plans/21, A5): a refusal,
        but not Fritz's bug, so not logged."""
        with self.assertNoLogs("gw2_client", "WARNING"):
            error = self.raised(_reply(400, {"text": "page out of range. Use page values 0 - -1."}))
        self.assertIsInstance(error, gw2_client.PageOutOfRange)
        self.assertIsInstance(error, gw2_client.Refused)

    def test_nothing_by_that_id(self):
        self.assertIsInstance(self.raised(_reply(404, {"text": "no such id"}), path="/v2/characters/Nobody"),
                              gw2_client.NotFound)

    def test_a_404_that_names_nothing_is_no_answer(self):
        """ArenaNet gives one at random to what it has (gw2-api issue 141):
        asked once more, and never "nothing by that name"."""
        for body in ({"error": "not found"}, None):
            with self.subTest(body=body):
                self.requests.clear()
                self.waits.clear()
                stray = _reply(404, body) if body else _reply(404, text="")
                self.answer(stray, _reply(200, {"id": "x"}))
                self.assertEqual(gw2_client.get("/v2/account", key=SENTINEL).data, {"id": "x"})
                self.assertEqual((len(self.requests), self.waits), (2, [gw2_client.RETRY_AFTER_S]))
                error = self.raised(stray)
                self.assertIsInstance(error, gw2_client.Astray)
                self.assertIsInstance(error, gw2_client.Unavailable)
                self.assertNotIsInstance(error, gw2_client.NotFound)
                self.assertEqual(str(error), str(gw2_client.Unavailable()))

    def test_a_404_in_its_own_words_is_not_asked_again(self):
        self.raised(_reply(404, {"text": "no such id"}))
        self.assertEqual((len(self.requests), self.waits), (1, []))

    def test_a_batch_answered_404_at_random_is_not_left_out(self):
        self.answer(_reply(404, {"error": "not found"}))
        with self.assertRaises(gw2_client.Unavailable):
            gw2_client.get_many("/v2/items", [1, 2])

    def test_an_endpoint_turned_off_is_not_retried(self):
        error = self.raised(_reply(503, {"text": "API not active"}))
        self.assertIsInstance(error, gw2_client.Disabled)
        self.assertEqual((len(self.requests), self.waits), (1, []))

    def test_a_busy_answer_is_tried_once_more(self):
        for status, body in ((429, {"text": "too many requests"}), (502, None), (504, None),
                             (503, {"text": "Service Unavailable"})):
            with self.subTest(status=status):
                self.requests.clear()
                self.waits.clear()
                first = _reply(status, body) if body else _reply(status, text="<html>busy</html>")
                self.answer(first, _reply(200, {"ok": True}))
                self.assertEqual(gw2_client.get("/v2/account", key=SENTINEL).data, {"ok": True})
                self.assertEqual((len(self.requests), self.waits), (2, [gw2_client.RETRY_AFTER_S]))
                self.requests.clear()
                self.waits.clear()
                error = self.raised(first, first)
                self.assertIsInstance(error, gw2_client.Unavailable)
                self.assertEqual(len(self.requests), 2)

    def test_a_server_error_is_unavailable_without_a_retry(self):
        error = self.raised(_reply(500, text="oops"))
        self.assertIsInstance(error, gw2_client.Unavailable)
        self.assertEqual((len(self.requests), self.waits), (1, []))

    def test_a_redirect_is_not_followed(self):
        with self.assertLogs("gw2_client", "WARNING"):
            error = self.raised(httpx.Response(302, headers={"Location": "https://elsewhere.example/"}))
        self.assertIsInstance(error, gw2_client.Unavailable)
        self.assertEqual(len(self.requests), 1)

    def test_an_answer_that_is_not_json(self):
        error = self.raised(_reply(200, text="<html>maintenance</html>"))
        self.assertIsInstance(error, gw2_client.Unavailable)
        self.assertTrue(error.__suppress_context__)

    def test_a_dropped_connection_is_left_for_the_retry_middleware(self):
        for failure in (httpx.ConnectError("refused"), httpx.ReadTimeout("slow")):
            with self.subTest(failure=type(failure).__name__):
                self.requests.clear()
                self.answer(failure, _reply(200, {}))
                with self.assertRaises(type(failure)):
                    gw2_client.get("/v2/account", key=SENTINEL)
                self.assertEqual((len(self.requests), self.waits), (1, []))     # asked once

    def test_the_index_jobs_ask_again_when_slow(self):
        """Nothing tries again for the index jobs, so they do: a slow answer
        or a dropped connection twice, waiting longer each time."""
        for failure in (httpx.ReadTimeout("slow"), httpx.ConnectError("refused"), httpx.ConnectTimeout("slow"),
                        httpx.ReadError("reset"), httpx.RemoteProtocolError("cut")):
            with self.subTest(failure=type(failure).__name__):
                self.requests.clear()
                self.waits.clear()
                self.answer(failure, _reply(200, [1, 2]))
                self.assertEqual(gw2_client.get("/v2/items", background=True).data, [1, 2])
                self.assertEqual((len(self.requests), self.waits), (2, [gw2_client.SLOW_WAIT_S]))
        self.requests.clear()
        self.waits.clear()
        self.answer(httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow"), _reply(200, [3]))
        self.assertEqual(gw2_client.get("/v2/items", background=True).data, [3])
        self.assertEqual(self.waits, [gw2_client.SLOW_WAIT_S, 2 * gw2_client.SLOW_WAIT_S])

    def test_then_the_run_stops(self):
        self.answer(httpx.ReadTimeout("slow"))
        with self.assertLogs("gw2_client", "INFO") as logs, self.assertRaises(httpx.ReadTimeout):
            gw2_client.get("/v2/items", params={"ids": "1,2"}, background=True)
        self.assertEqual(len(self.requests), gw2_client.SLOW_TRIES + 1)
        self.assertEqual(len(self.waits), gw2_client.SLOW_TRIES)
        self.assertEqual(logs.output, ["INFO:gw2_client:gw2: /v2/items gave no answer (ReadTimeout); asking again"]
                         * gw2_client.SLOW_TRIES)

    def test_only_a_request_unanswered_is_asked_again(self):
        for failure in (httpx.UnsupportedProtocol("ftp"), httpx.LocalProtocolError("bad"), ValueError("odd")):
            with self.subTest(failure=type(failure).__name__):
                self.requests.clear()
                self.answer(failure, _reply(200, [1]))
                with self.assertRaises(type(failure)):
                    gw2_client.get("/v2/items", background=True)
                self.assertEqual((len(self.requests), self.waits), (1, []))

    def test_every_error_is_a_sentence_for_the_model(self):
        """ValueErrors, so the model is given their words, and with no path in
        them, which mister_fritz would replace."""
        errors = [gw2_client.NotAKey(), gw2_client.KeyNotAccepted(400), gw2_client.AccountFailing(),
                  gw2_client.ScopeMissing(("builds", "characters")), gw2_client.ScopeMissing(()),
                  gw2_client.TooFew(), gw2_client.BadAmount(), gw2_client.NotFound(), gw2_client.Disabled(),
                  gw2_client.Unavailable(), gw2_client.Refused()]
        for error in errors:
            with self.subTest(error=type(error).__name__):
                self.assertIsInstance(error, ValueError)
                self.assertTrue(str(error).endswith("."))
                self.assertIsNone(_MENTIONS_A_PATH.search(str(error)))


class TestTheKeyIsNeverWritten(ClientTestCase):
    """Not in a log line, at DEBUG, by this module, httpx or httpcore; and not
    in the last error /health and the admin overview show."""

    ANSWERS = (
        _reply(400, {"text": "invalid key"}), _reply(401, {"text": f"Invalid access token {SENTINEL}"}),
        _reply(400, {"text": "ErrBadData"}), _reply(403, {"text": "requires scope wallet"}),
        _reply(400, {"text": f"bad {SENTINEL}"}), _reply(404, {"text": SENTINEL}),
        _reply(503, {"text": "API not active"}), _reply(500, text=SENTINEL),
        _reply(200, text=f"not json {SENTINEL}"), httpx.ConnectError(f"refused {SENTINEL[:4]}"),
    )

    def test_in_no_log_line_and_no_last_error(self):
        loggers = [logging.getLogger(name) for name in ("", "gw2_client", "httpx", "httpcore")]
        levels = [logger.level for logger in loggers]
        for logger in loggers:
            logger.setLevel(logging.DEBUG)
        self.addCleanup(lambda: [logger.setLevel(level) for logger, level in zip(loggers, levels)])
        with self.assertLogs(level="DEBUG") as logs:
            for answer in self.ANSWERS:
                self.answer(answer)
                with self.subTest(answer=getattr(answer, "status_code", answer)):
                    with self.assertRaises(Exception) as caught, METRICS.time_block("gw2_test"):
                        gw2_client.get(f"/v2/characters/{gw2_client.quote_segment('Zojja')}", key=SENTINEL)
                    self.assertNotIn(SENTINEL.lower(), str(caught.exception).lower())
                    self.assertNotIn(SENTINEL.lower(), METRICS.snapshot()["last_error"][2].lower())
        written = "\n".join(logs.output)
        self.assertIn("gw2: /v2/characters answered", written)
        self.assertNotIn(SENTINEL.lower(), written.lower())
        # httpx's own line names the URL (it is held at WARNING); this
        # module's never names a character.
        self.assertNotIn("Zojja", "\n".join(r.getMessage() for r in logs.records if r.name == "gw2_client"))
        for request in self.requests:
            self.assertNotIn(SENTINEL, str(request.url))


class TestTheBucket(unittest.TestCase):

    def test_a_burst_then_the_rate(self):
        now = [100.0]
        slept: list[float] = []

        def sleep(seconds):
            slept.append(seconds)
            now[0] += seconds

        bucket = gw2_client.TokenBucket(3, 2.0, clock=lambda: now[0], sleep=sleep)
        for _ in range(3):
            bucket.take()
        self.assertEqual(slept, [])
        bucket.take()
        self.assertEqual(slept, [0.5])
        now[0] += 10                # a long quiet: refilled, but only to the burst
        for _ in range(3):
            bucket.take()
        self.assertEqual(slept, [0.5])
        bucket.take()
        self.assertEqual(slept, [0.5, 0.5])

    def test_under_arenanets_limit(self):
        self.assertLess(gw2_client.BURST, 300)
        self.assertLess(gw2_client.RATE, 5)
        self.assertEqual((gw2_client._BUCKET.burst, gw2_client._BUCKET.rate), (gw2_client.BURST, gw2_client.RATE))

    def test_every_call_takes_from_it(self):
        taken = []

        class Counting:
            def take(self):
                taken.append(1)

        transport = httpx.MockTransport(lambda request: _reply(503, {"text": "busy"}))
        with patch.object(gw2_client, "_BUCKET", Counting()), \
                patch.object(gw2_client, "_wait", lambda s: None), \
                patch.object(gw2_client, "_CLIENT", httpx.Client(base_url=gw2_client.BASE_URL, transport=transport)):
            with self.assertRaises(gw2_client.Unavailable):
                gw2_client.get("/v2/account")
        self.assertEqual(len(taken), 2)       # the retry too

    def test_the_jobs_take_for_each_ask(self):
        taken = []

        class Counting:
            def take(self, n=1):
                taken.append(n)

        def slow(request):
            raise httpx.ReadTimeout("slow")

        transport = httpx.MockTransport(slow)
        with patch.object(gw2_client, "_BUCKET", Counting()), patch.object(gw2_client, "_JOB_BUCKET", Counting()), \
                patch.object(gw2_client, "_wait", lambda s: None), \
                patch.object(gw2_client, "_CLIENT", httpx.Client(base_url=gw2_client.BASE_URL, transport=transport)):
            with self.assertRaises(httpx.ReadTimeout):
                gw2_client.get("/v2/items", background=True)
        self.assertEqual(taken, [1, gw2_client.JOB_RESERVE] * (gw2_client.SLOW_TRIES + 1))


if __name__ == "__main__":
    unittest.main()
