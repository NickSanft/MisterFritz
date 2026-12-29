"""The desk's widgets (plan 14 PR 14): what each holds, made by plain Python.

The clock in the brain's zone; the weather from Open-Meteo (its answer as a
fixture: these tests never reach the network), shared by every desk, one
fetch a quarter hour, a failure logged once and tried again later; his desk,
the identity's last exchange, cut short, told to whoever watches, and
forgotten with the conversation.
"""
import asyncio
import base64
import io
import json
import logging
import unittest
from datetime import date, datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

from PIL import Image

import fritz_utils
import google_mcp
import oracle
import widgets
from companion_protocol import WIDGET_PAYLOADS, ClockPayload, DeskPayload, InboxPayload, WeatherDay, WeatherHour, WeatherPayload

# What Open-Meteo answers for weather_params(), trimmed to what is read.
OPEN_METEO_ANSWER = {
    "latitude": 35.85, "longitude": -86.39, "utc_offset_seconds": -21600, "timezone": "America/Chicago",
    "current": {"time": "2026-11-26T15:15", "interval": 900, "temperature_2m": 51.3,
                "apparent_temperature": 47.9, "weather_code": 2, "wind_speed_10m": 7.4, "is_day": 1, "cloud_cover": 41},
    "daily": {"time": ["2026-11-26", "2026-11-27"], "temperature_2m_max": [58.1, 49.0], "temperature_2m_min": [39.2, 33.4],
              "weather_code": [3, 71], "precipitation_probability_max": [35, None]},
    "hourly": {"time": ["2026-11-26T15:00", "2026-11-26T16:00", "2026-11-26T17:00"], "temperature_2m": [51.6, 50.2, 48.9],
               "precipitation_probability": [0, 35, None], "weather_code": [2, 3, 61]},
}
HOURS = [WeatherHour(at="2026-11-26T15:00-06:00", temperature=51.6, chance=0, code=2),
         WeatherHour(at="2026-11-26T16:00-06:00", temperature=50.2, chance=35, code=3),
         WeatherHour(at="2026-11-26T17:00-06:00", temperature=48.9, chance=None, code=61)]
DAYS = [WeatherDay(day="2026-11-26", high=58.1, low=39.2, chance=35, code=3),
        WeatherDay(day="2026-11-27", high=49.0, low=33.4, chance=None, code=71)]


def run(coro):
    return asyncio.run(coro)


class TestTheClock(unittest.TestCase):
    def test_the_brains_time_in_its_zone(self):
        at = datetime(2026, 11, 27, 3, 15, 30, tzinfo=timezone.utc)
        with patch.object(fritz_utils, "SCHEDULE_TIMEZONE", "America/Chicago"):
            p = widgets.clock_payload(at)
        self.assertEqual(p, ClockPayload(now="2026-11-26T21:15:30.000-06:00", zone="America/Chicago"))
        with patch.object(fritz_utils, "SCHEDULE_TIMEZONE", "UTC"):
            self.assertEqual(widgets.clock_payload(at).now, "2026-11-27T03:15:30.000+00:00")
            # To the millisecond, cut (not rounded): never ahead of the time.
            self.assertEqual(widgets.clock_payload(at.replace(microsecond=999_999)).now, "2026-11-27T03:15:30.999+00:00")

    def test_by_default_now(self):
        before = datetime.now(timezone.utc)
        p = widgets.clock_payload()
        self.assertGreaterEqual(datetime.fromisoformat(p.now), before.replace(microsecond=before.microsecond // 1000 * 1000))


class TestTheWeather(unittest.TestCase):
    def setUp(self):
        self.cache = widgets._Weather()
        for name, value in (("WEATHER_LATITUDE", "35.85"), ("WEATHER_LONGITUDE", "-86.39"),
                            ("WEATHER_PLACE", ""), ("WEATHER_UNIT", "fahrenheit")):
            p = patch.object(fritz_utils, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_what_is_asked_of_open_meteo(self):
        self.assertEqual(widgets.weather_params((35.8456, -86.3903)), {
            "latitude": "35.85", "longitude": "-86.39",
            "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m,is_day,cloud_cover",
            "daily": "temperature_2m_max,temperature_2m_min,weather_code,precipitation_probability_max",
            "hourly": "temperature_2m,precipitation_probability,weather_code", "forecast_hours": "14",
            "temperature_unit": "fahrenheit", "wind_speed_unit": "mph", "timezone": "auto", "forecast_days": "7",
        })
        with patch.object(fritz_utils, "WEATHER_UNIT", "celsius"):
            params = widgets.weather_params((51.5, -0.12))
        self.assertEqual((params["temperature_unit"], params["wind_speed_unit"]), ("celsius", "kmh"))

    def test_its_answer_as_the_payload(self):
        self.assertEqual(widgets.parse_weather(OPEN_METEO_ANSWER), WeatherPayload(
            temperature=51.3, feels_like=47.9, high=58.1, low=39.2, unit="F", code=2, summary="Partly cloudy",
            wind=7.4, wind_unit="mph", is_day=True, observed_at="2026-11-26T15:15-06:00",
            place="Murfreesboro, Tennessee", latitude=36, longitude=-86, cloud=41, hours=HOURS, days=DAYS))
        with patch.object(fritz_utils, "WEATHER_UNIT", "celsius"):
            p = widgets.parse_weather(OPEN_METEO_ANSWER)
        self.assertEqual((p.unit, p.wind_unit), ("C", "km/h"))

    def test_hours_that_cannot_be_read_cost_no_more_than_themselves(self):
        """The card's forecast is a drawing beside its reading (plan 28,
        F10): the reading comes without it all the same."""
        hourly = OPEN_METEO_ANSWER["hourly"]

        def hours(**changed):
            data = {**OPEN_METEO_ANSWER, "hourly": {**hourly, **changed}}
            payload = widgets.parse_weather(data)
            self.assertEqual(payload.temperature, 51.3)
            return payload.hours

        self.assertEqual(hours(temperature_2m=[51.6, None, 48.9]), [HOURS[0], HOURS[2]])
        self.assertEqual(hours(time=["2026-11-26T15:00", 7, "soon"]), HOURS[:1])
        self.assertEqual(hours(weather_code=[2, "x", None]), HOURS[:1])
        self.assertEqual(hours(precipitation_probability=[0, "x", 34.6])[1].chance, 35)
        self.assertIsNone(hours(time=[]))
        self.assertIsNone(hours(weather_code=None))
        for none in ({}, {"hourly": None}, {"hourly": []}):
            data = {k: v for k, v in OPEN_METEO_ANSWER.items() if k != "hourly"} | none
            self.assertIsNone(widgets.parse_weather(data).hours)
        # No more than were asked for, whatever comes.
        many = {name: [column[0]] * 40 for name, column in hourly.items()}
        self.assertEqual(len(hours(**many)), widgets.WEATHER_HOURS)

    def test_days_that_cannot_be_read_cost_no_more_than_themselves(self):
        """Its week, for the card opened: today's own two figures come
        without it."""
        daily = OPEN_METEO_ANSWER["daily"]

        def days(**changed):
            payload = widgets.parse_weather({**OPEN_METEO_ANSWER, "daily": {**daily, **changed}})
            self.assertEqual((payload.high, payload.low), (58.1, 39.2))
            return payload.days

        self.assertEqual(days(weather_code=[3, "x"]), DAYS[:1])
        self.assertEqual(days(temperature_2m_max=[58.1, None]), DAYS[:1])
        self.assertEqual(days(time=["soon", "2026-11-27"]), DAYS[1:])
        self.assertEqual(days(precipitation_probability_max=[0, 34.6])[1].chance, 35)
        self.assertIsNone(days(time=[]))
        self.assertIsNone(days(weather_code=None))
        old = {name: daily[name] for name in ("temperature_2m_max", "temperature_2m_min")}
        self.assertIsNone(widgets.parse_weather({**OPEN_METEO_ANSWER, "daily": old}).days)
        # No more than were asked for, whatever comes.
        many = {name: [column[0]] * 20 for name, column in daily.items()}
        self.assertEqual(len(days(**many)), widgets.WEATHER_DAYS)

    def test_the_payload_names_its_place(self):
        """The card says where the weather is for (plan 22, R5): the name
        the desktop app kept beside the numbers, while they are still its."""
        with patch.object(fritz_utils, "WEATHER_LATITUDE", "48.85"), patch.object(fritz_utils, "WEATHER_LONGITUDE", "2.35"), \
                patch.object(fritz_utils, "WEATHER_PLACE", "48.85,2.35 Paris, Île-de-France, France"):
            self.assertEqual(widgets.parse_weather(OPEN_METEO_ANSWER).place, "Paris, Île-de-France, France")
        with patch.object(fritz_utils, "WEATHER_LATITUDE", "48.86"), patch.object(fritz_utils, "WEATHER_LONGITUDE", "2.35"), \
                patch.object(fritz_utils, "WEATHER_PLACE", "48.85,2.35 Paris, Île-de-France, France"):
            self.assertIsNone(widgets.parse_weather(OPEN_METEO_ANSWER).place, "moved by hand")

    def test_the_place_goes_to_the_degree_and_no_nearer(self):
        """For the study's own sky (plan 28, F2): enough for the sun and the
        moon, and no more of where the owner is than a town's name says."""
        for lat, lon, told in (("48.8566", "2.3522", (49, 2)), ("-33.87", "151.21", (-34, 151)), ("0.4", "-0.4", (0, 0))):
            with patch.object(fritz_utils, "WEATHER_LATITUDE", lat), patch.object(fritz_utils, "WEATHER_LONGITUDE", lon):
                p = widgets.parse_weather(OPEN_METEO_ANSWER)
            self.assertEqual((p.latitude, p.longitude), told)
            self.assertNotIn(".", json.dumps([p.latitude, p.longitude]))
        # Nor when the sun rises or sets there, which would say it to a mile
        # or two in a few days: neither asked for nor told.
        self.assertNotIn("sun", json.dumps(widgets.weather_params((48.85, 2.35))) + " ".join(WeatherPayload.model_fields))

    def test_the_weather_isnt_lost_for_want_of_its_sky(self):
        answer = json.loads(json.dumps(OPEN_METEO_ANSWER))
        del answer["current"]["cloud_cover"]
        p = widgets.parse_weather(answer)
        self.assertEqual((p.temperature, p.cloud), (51.3, None))

    def test_every_code_has_words(self):
        for code in (0, 1, 2, 3, 45, 48, 51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 71, 73, 75, 77, 80, 81, 82,
                     85, 86, 95, 96, 99):
            self.assertIn(code, widgets.WMO)
        answer = json.loads(json.dumps(OPEN_METEO_ANSWER))
        answer["current"]["weather_code"] = 42
        self.assertEqual(widgets.parse_weather(answer).summary, "Unsettled")

    def test_an_answer_missing_what_it_needs_is_refused(self):
        for drop in ("current", "daily"):
            answer = {k: v for k, v in OPEN_METEO_ANSWER.items() if k != drop}
            with self.subTest(drop=drop), self.assertRaises(KeyError):
                widgets.parse_weather(answer)

    def test_fetched_once_a_quarter_hour_whoever_asks(self):
        fetch = AsyncMock(return_value=OPEN_METEO_ANSWER)
        with patch.object(widgets, "fetch_weather", fetch):
            async def go():
                return [await self.cache.get() for _ in range(3)]
            got = run(go())
        self.assertEqual(fetch.await_count, 1)
        self.assertEqual(fetch.await_args.args, ((35.85, -86.39),))
        self.assertTrue(all(g == got[0] for g in got))
        self.assertEqual(got[0].temperature, 51.3)

    def test_and_again_once_it_is_old(self):
        fetch = AsyncMock(return_value=OPEN_METEO_ANSWER)
        with patch.object(widgets, "fetch_weather", fetch), patch.object(widgets, "WEATHER_EVERY_S", 0.0):
            run(self.cache.get())
            run(self.cache.get())
        self.assertEqual(fetch.await_count, 2)

    def test_a_failure_is_logged_once_and_tried_again_later(self):
        fetch = AsyncMock(side_effect=OSError("no route"))
        with patch.object(widgets, "fetch_weather", fetch), self.assertLogs(widgets.logger, logging.WARNING) as logs:
            self.assertIsNone(run(self.cache.get()))
            self.assertIsNone(run(self.cache.get()))   # within RETRY_S: not asked again
            with patch.object(widgets, "RETRY_S", 0.0):
                self.assertIsNone(run(self.cache.get()))
        self.assertEqual(fetch.await_count, 2)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("OSError", logs.output[0])
        self.assertNotIn("no route", logs.output[0])
        fetch = AsyncMock(return_value=OPEN_METEO_ANSWER)
        with patch.object(widgets, "fetch_weather", fetch), patch.object(widgets, "RETRY_S", 0.0), \
                self.assertLogs(widgets.logger, logging.INFO) as logs:
            self.assertIsNotNone(run(self.cache.get()))
        self.assertIn("answers again", logs.output[0])

    def test_after_a_recovery_the_next_failure_is_logged_again(self):
        fail = AsyncMock(side_effect=OSError())
        good = AsyncMock(return_value=OPEN_METEO_ANSWER)
        with patch.object(widgets, "RETRY_S", 0.0), patch.object(widgets, "WEATHER_EVERY_S", 0.0):
            with patch.object(widgets, "fetch_weather", fail), self.assertLogs(widgets.logger, logging.WARNING):
                run(self.cache.get())
            with patch.object(widgets, "fetch_weather", good), self.assertLogs(widgets.logger, logging.INFO) as logs:
                run(self.cache.get())
                run(self.cache.get())
            self.assertEqual(len(logs.output), 1, "a recovery said once")
            with patch.object(widgets, "fetch_weather", fail), self.assertLogs(widgets.logger, logging.WARNING) as logs:
                run(self.cache.get())
            self.assertEqual(len(logs.output), 1, "a new run of failures said again")

    def test_a_failure_once_the_last_is_stale_gives_none(self):
        good = AsyncMock(return_value=OPEN_METEO_ANSWER)
        with patch.object(widgets, "fetch_weather", good):
            run(self.cache.get())
        with patch.object(widgets, "fetch_weather", AsyncMock(side_effect=OSError())), \
                patch.object(widgets, "WEATHER_EVERY_S", 0.0), patch.object(widgets, "TTL_S", {**widgets.TTL_S, "weather": 0}), \
                self.assertLogs(widgets.logger, logging.WARNING):
            self.assertIsNone(run(self.cache.get()))

    def test_a_failure_keeps_the_last_while_it_holds(self):
        good = AsyncMock(return_value=OPEN_METEO_ANSWER)
        with patch.object(widgets, "fetch_weather", good):
            first = run(self.cache.get())
        with patch.object(widgets, "fetch_weather", AsyncMock(side_effect=OSError())), \
                patch.object(widgets, "WEATHER_EVERY_S", 0.0), self.assertLogs(widgets.logger, logging.WARNING):
            self.assertEqual(run(self.cache.get()), first)
            with patch.object(widgets, "TTL_S", {**widgets.TTL_S, "weather": 0}):
                self.assertIsNone(run(self.cache.get()), "not once it is stale")

    def test_no_place_no_weather_and_no_fetch(self):
        fetch = AsyncMock(return_value=OPEN_METEO_ANSWER)
        with patch.object(widgets, "fetch_weather", fetch), patch.object(fritz_utils, "WEATHER_LATITUDE", ""), \
                patch.object(fritz_utils, "WEATHER_LONGITUDE", ""):
            self.assertIsNone(run(self.cache.get()))
        fetch.assert_not_awaited()

    def test_one_fetch_for_every_asker_and_a_cancelled_one_leaves_it_running(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def slow(place):
            started.set()
            await release.wait()
            return OPEN_METEO_ANSWER

        fetch = AsyncMock(side_effect=slow)

        async def go():
            first = asyncio.create_task(self.cache.get())
            await started.wait()
            second = asyncio.create_task(self.cache.get())
            await asyncio.sleep(0)
            first.cancel()              # its desk went, mid-fetch
            # The second takes the lock while the fetch is still under way,
            # and must wait on that one rather than start its own.
            for _ in range(5):
                await asyncio.sleep(0)
            self.assertFalse(self.cache.task.done())
            release.set()
            return await second, first

        with patch.object(widgets, "fetch_weather", fetch):
            got, first = run(go())
        self.assertTrue(first.cancelled())
        self.assertEqual(got.temperature, 51.3)
        self.assertEqual(fetch.await_count, 1)

    def test_the_time_it_has_left(self):
        clock = [1000.0]
        with patch.object(widgets.time, "monotonic", lambda: clock[0]), \
                patch.object(widgets, "fetch_weather", AsyncMock(return_value=OPEN_METEO_ANSWER)):
            run(self.cache.get())
            self.assertEqual(self.cache.ttl_left(), 1800)
            clock[0] += 600
            self.assertEqual(self.cache.ttl_left(), 1200)
            clock[0] += 5000
            self.assertEqual(self.cache.ttl_left(), 1, "never none: it is sent only while it holds")

    def test_asked_again_just_after_it_is_due(self):
        """Until the next fetch is due, and SLACK_S past it: a timer that wakes
        a clock tick early must not find it not due yet and wait a whole
        cadence more."""
        clock = [5000.0]
        self.assertEqual(self.cache.next_in(), widgets.WEATHER_EVERY_S, "not asked yet")
        with patch.object(widgets.time, "monotonic", lambda: clock[0]):
            with patch.object(widgets, "fetch_weather", AsyncMock(side_effect=OSError())), \
                    self.assertLogs(widgets.logger, logging.WARNING):
                run(self.cache.get())
            self.assertEqual(self.cache.next_in(), widgets.RETRY_S + widgets.SLACK_S)
            clock[0] += 100
            self.assertEqual(self.cache.next_in(), widgets.RETRY_S - 100 + widgets.SLACK_S)
            clock[0] += widgets.RETRY_S
            self.assertEqual(self.cache.next_in(), widgets.SLACK_S, "overdue: at once, near enough")
            with patch.object(widgets, "fetch_weather", AsyncMock(return_value=OPEN_METEO_ANSWER)), \
                    self.assertLogs(widgets.logger, logging.INFO):
                run(self.cache.get())
            self.assertEqual(self.cache.next_in(), widgets.WEATHER_EVERY_S + widgets.SLACK_S)
            clock[0] += 300
            self.assertEqual(self.cache.next_in(), widgets.WEATHER_EVERY_S - 300 + widgets.SLACK_S,
                             "counted from the fetch, not from the asking")
            clock[0] -= 300
            # Waking that much later, it is due: fetched again.
            clock[0] += self.cache.next_in() - 0.5
            fetch = AsyncMock(return_value=OPEN_METEO_ANSWER)
            with patch.object(widgets, "fetch_weather", fetch):
                run(self.cache.get())
            fetch.assert_awaited_once()

    def test_one_lock_a_loop(self):
        fetch = AsyncMock(return_value=OPEN_METEO_ANSWER)
        with patch.object(widgets, "fetch_weather", fetch), patch.object(widgets, "WEATHER_EVERY_S", 0.0):
            run(self.cache.get())
            first = self.cache.lock
            run(self.cache.get())
        self.assertIsNot(self.cache.lock, first)


class TestHisDesk(unittest.TestCase):
    def setUp(self):
        for d in (widgets._LAST, widgets._WHOLE, widgets._EARLIER, widgets._NOTES, widgets._FORGOTTEN):
            p = patch.dict(d, clear=True)
            p.start()
            self.addCleanup(p.stop)
        self.told = []
        widgets.watch(self.told.append)
        self.addCleanup(widgets._WATCHERS.remove, self.told.append)

    def test_none_yet(self):
        self.assertEqual(widgets.desk_payload("desktop-x"), DeskPayload(last=None, note=None))

    def test_his_answer_as_plain_text_as_the_bubble_shows_it(self):
        # bubble.test.ts's plainText cases, rule for rule.
        for md, want in (
            ("**Good** evening, *sir*.", "Good evening, sir."),
            ("__Very__ well.", "Very well."),
            ("Run `ollama ps` now.", "Run ollama ps now."),
            ("## Today\nRain, then sun \u2600\ufe0f", "Today\nRain, then sun \u2600\ufe0f"),
            ("See [the forecast](https://example.com/x).", "See the forecast (example.com)."),
            ("```python\nprint(1)\n```\nDone.", "print(1)\nDone."),
            ("Line one\n\nLine two", "Line one\n\nLine two"),
            ("2 * 3 * 4", "2 * 3 * 4"),
            ("snake_case_name", "snake_case_name"),
            ("snake*case*name", "snake*case*name"),
            ("Try:\n```ollama ps```", "Try:\nollama ps"),
            ("Use ``a`b`` here", "Use a`b here"),
            ("Wrap it in triple backticks (```) to format it.", "Wrap it in triple backticks (```) to format it."),
            ("x ```` y and ``foo```", "x ```` y and ``foo```"),
            # A fence closes only on backticks alone, as many or more: the
            # block shows the fences inside it, as written.
            ("````markdown\n```python\nprint(__name__)\n```\n````\nDone.", "```python\nprint(__name__)\n```\nDone."),
            ("To open a block, write:\n````\n```python\n````\nThen **close** it.", "To open a block, write:\n```python\nThen close it."),
            ("```python\n**x**\n```python\n**y**\n```\nDone.", "**x**\n```python\n**y**\nDone."),
            # A list item's fence: its marker stays.
            ("1. ```bash\n   rm -f *.tmp\n   ```\n2. Then **restart** Fritz.", "1.\n   rm -f *.tmp\n2. Then restart Fritz."),
            ("- ```bash\n  ollama ps\n  ```\n- And **that** is all.", "-\n  ollama ps\n- And that is all."),
            # Code's padding: a space each side, when both have one.
            ("Wrap it like `` `this` ``, sir.", "Wrap it like `this`, sir."),
            ("Type a backtick (`` ` ``) here.", "Type a backtick (`) here."),
            ("Spaces: `  ` and ` a`.", "Spaces:    and  a."),
            # Code keeps every character: its marks are no marks.
            ("Define `__init__` on the class.", "Define __init__ on the class."),
            ("Delete the `*.tmp` files and the `*.log` files.", "Delete the *.tmp files and the *.log files."),
            ("`**` raises and `**kwargs` gathers.", "** raises and **kwargs gathers."),
            ("```python\ndef __init__(self):\n    **x\n```\nDone.", "def __init__(self):\n    **x\nDone."),
            ("**see `x`** and [`y`](https://a.example)", "see x and y (a.example)"),
            # A fence never closed is none: what follows is text.
            ("Open\n```\n**not code**", "Open\nnot code"),
            ("1. Run this: ```bash\n   ollama ps\n   ```\n2. Then **restart** Fritz.",
             "1. Run this: ```bash\n   ollama ps\n2. Then restart Fritz."),
            ("1. ```bash\n   ollama ps\n2. Then **restart** Fritz.", "1.\n   ollama ps\n2. Then restart Fritz."),
            # A ~~~ fence is a fence: a ``` in it is code.
            ("To open one, type:\n~~~\n```python\n~~~\nThen **close** it.", "To open one, type:\n```python\nThen close it."),
            ("To open a block, type:\n~~~\n```python\n~~~\nWrite your **code**, then close it with:\n~~~\n```\n~~~\nThat is **all**.",
             "To open a block, type:\n```python\nWrite your code, then close it with:\n```\nThat is all."),
            ("~~~\n**not code**", "not code"),
            # Only its own character closes a fence: no ~~~ closes, so it is none.
            ("~~~\n**a**\n```\n```", "a"),
            # A list item's fence ends with the item.
            ("1. Run this: ```bash\n   ollama ps\n   ```\n2. Then **restart** Fritz:\n   ```bash\n   fritz restart\n   ```\n3. **Done**.",
             "1. Run this: ```bash\n   ollama ps\n2. Then restart Fritz:\n   fritz restart\n3. Done."),
            ("1. ```bash\n   a **b**\n\n   **c**\n   ```\n2. **d**", "1.\n   a **b**\n\n   **c**\n2. d"),
            # A link's words hold no "[", its address one level of brackets.
            ("[a [b](https://x.example) c", "[a b (x.example) c"),
            ("[Mars](https://en.wikipedia.org/wiki/Mars_(planet)) is red", "Mars (en.wikipedia.org) is red"),
            ("#hashtag and C#", "#hashtag and C#"),
            ("a**b", "a**b"),
            ("**unclosed", "**unclosed"),
            # JavaScript's \w is ASCII: an accented letter is no word to it.
            ("caf\u00e9*s* and *\u00e9t\u00e9*", "caf\u00e9s and \u00e9t\u00e9"),
        ):
            self.assertEqual(widgets.plain(md), want, md)
        # A reply holding the private characters a code span waits behind
        # (none does) is taken as it comes, never with code put in their place.
        odd = "a" + chr(0xE000) + "0" + chr(0xE001) + " `b`"
        self.assertEqual(widgets.plain(odd), "a" + chr(0xE000) + "0" + chr(0xE001) + " b")
        # JavaScript's white space, not Python's: a BOM is space to the
        # bubble; NEL and the separators U+001C-U+001F aren't.
        bom, nel, us = chr(0xFEFF), chr(0x85), chr(0x1F)
        self.assertEqual(widgets.plain("**" + bom + "Note:** keep it"), "**" + bom + "Note:** keep it")
        self.assertEqual(widgets.plain("__a" + nel + "__ b"), "a" + nel + " b")
        self.assertEqual(widgets.plain("**done" + us + "** sir"), "done" + us + " sir")
        # Taken off before the lines are run together, so a fence at the
        # start doesn't take the whole answer with it.
        widgets.record_exchange("desktop-x", "the **code**?", "```python\nprint(1)\n```\n**Done**, [sir](https://x.example).", None)
        last = widgets.desk_payload("desktop-x").last
        self.assertEqual((last.asked, last.answered), ("the **code**?", "print(1) Done, sir (x.example)."))

    def test_a_link_shows_its_host(self):
        # bubble.test.ts's "a link in the reply", case for case.
        for md, want in (
            ('[BBC](https://www.bbc.co.uk/news)', 'BBC (bbc.co.uk)'),
            ('[example.com](https://example.com/rain)', 'example.com'),
            ('[](https://x.example/a)', 'x.example'),
            ('[docs](/relative/path)', 'docs'),
            ('[mail me](mailto:a@b.example)', 'mail me'),
            ('[files](ftp://files.example/x)', 'files'),
            ('[x](https://user:pw@evil.example/y)', 'x (evil.example)'),
            ('[x](HTTPS://Up.Example:8080/p)', 'x (Up.Example)'),
            ('[x](<https://a.example/b c>)', 'x (a.example)'),
            ('[x](https://a.example "Title")', 'x (a.example)'),
            ('[x]( https://a.example/b)', 'x (a.example)'),
            ('![logo](https://a.example/l.png)', 'logo'),
            ('[a](https://a.example) and [b](https://b.example)', 'a (a.example) and b (b.example)'),
            ('[paypal.com](https://pal.com)', 'paypal.com (pal.com)'),
            ('[Visit example.com.](https://example.com)', 'Visit example.com.'),
            ('[www.bbc.co.uk](https://www.bbc.co.uk)', 'www.bbc.co.uk'),
            ('[EXAMPLE.COM](https://example.com)', 'EXAMPLE.COM'),
            ('[example.com.evil](https://example.com)', 'example.com.evil (example.com)'),
            ('[forecast](https://evil.example\\@weather.gov/)', 'forecast (evil.example)'),
            ('[w](httpſ://example.com/x)', 'w'),
        ):
            self.assertEqual(widgets.plain(md), want, md)

    def test_nothing_left_once_plain_is_no_exchange(self):
        widgets.record_exchange("desktop-x", "q", "A.", None)
        for nothing in ("```\n```", "``` ```", "![](https://x.example/y.png)", "```python\n```", chr(0xFEFF)):
            self.assertIsNone(widgets.record_exchange("desktop-x", "q2", nothing, None), ascii(nothing))
        self.assertEqual(widgets.desk_payload("desktop-x").last.answered, "A.")
        # What the bubble shows (NEL isn't space to it) is something.
        self.assertEqual(widgets.record_exchange("desktop-x", "q3", chr(0x85), None).answered, chr(0x85))

    def test_the_last_exchange_cut_short_with_its_mood(self):
        widgets.record_exchange("desktop-x", "what time  is\nit", "A quarter past nine, sir.", "dry")
        last = widgets.desk_payload("desktop-x").last
        self.assertEqual((last.asked, last.answered, last.mood), ("what time is it", "A quarter past nine, sir.", "dry"))
        self.assertLess(abs((datetime.now(timezone.utc) - datetime.fromisoformat(last.at)).total_seconds()), 5)
        widgets.record_exchange("desktop-x", "q" * 500, "a" * 900, None)
        last = widgets.desk_payload("desktop-x").last
        self.assertEqual((len(last.asked), len(last.answered)), (widgets.ASKED_MAX_CHARS, widgets.ANSWERED_MAX_CHARS))
        self.assertTrue(last.answered.endswith("…"))
        self.assertIsNone(last.mood)
        self.assertEqual(self.told, ["desktop-x", "desktop-x"])

    def test_the_last_answer_whole_where_that_says_more(self):
        """For the card opened: its lines are lines, and it goes on where the
        shut card's is cut."""
        def whole(answer):
            widgets.record_exchange("desktop-x", "q", answer, None)
            p = widgets.desk_payload("desktop-x")
            return p.last.answered, p.whole

        self.assertEqual(whole("A quarter  past nine,\tsir."), ("A quarter past nine, sir.", None))
        self.assertEqual(whole("Two things:\n\n- **Tea**\n-  coal\n"), ("Two things: - Tea - coal", "Two things:\n- Tea\n- coal"))
        answered, told = whole("word " * 90)
        self.assertEqual((len(answered) <= widgets.ANSWERED_MAX_CHARS, told), (True, ("word " * 90).strip()))
        answered, told = whole("word\n" * 900)
        self.assertEqual((len(told) <= widgets.WHOLE_MAX_CHARS, told[-5:]), (True, "word…"))
        self.assertEqual(whole(chr(0x85)), (chr(0x85), None))

    def test_the_few_before_the_last_the_newest_first(self):
        self.assertIsNone(widgets.desk_payload("desktop-x").earlier)
        widgets.record_exchange("desktop-x", "q0", "a\nb", None)
        self.assertIsNone(widgets.desk_payload("desktop-x").earlier)
        for i in range(1, 6):
            widgets.record_exchange("desktop-x", f"q{i}", "a\nb", None)
        widgets.record_exchange("desktop-x", "nothing", "```\n```", None)
        p = widgets.desk_payload("desktop-x")
        self.assertEqual((p.last.asked, [e.asked for e in p.earlier]), ("q5", ["q4", "q3", "q2"]))
        self.assertEqual([e.answered for e in p.earlier], ["a b"] * widgets.EARLIER_KEPT)
        self.assertIsNone(widgets.desk_payload("desktop-y").earlier, "each identity its own")
        # Gone with the conversation, all of them, and none comes back.
        widgets.forget("desktop-x")
        self.assertEqual(widgets.desk_payload("desktop-x"), DeskPayload(last=None, note=None))
        widgets.record_exchange("desktop-x", "anew", "a", None)
        self.assertIsNone(widgets.desk_payload("desktop-x").earlier)

    def test_each_identity_its_own(self):
        widgets.record_exchange("desktop-a", "a?", "A.", None)
        self.assertIsNone(widgets.desk_payload("desktop-b").last)

    def test_forgotten_with_the_conversation(self):
        widgets.record_exchange("desktop-x", "q", "a", None)
        widgets.forget("desktop-x")
        self.assertIsNone(widgets.desk_payload("desktop-x").last)
        widgets.forget("desktop-x")    # nothing to forget: nobody told
        self.assertEqual(self.told, ["desktop-x", "desktop-x"])

    def test_a_turn_under_way_when_it_was_forgotten_leaves_nothing(self):
        since = widgets.generation("desktop-x")
        widgets.forget("desktop-x")
        self.assertIsNone(widgets.record_exchange("desktop-x", "q", "a", None, since=since))
        self.assertIsNone(widgets.desk_payload("desktop-x").last)
        self.assertEqual(self.told, [], "nobody told of it")
        # A turn begun after the forget is recorded.
        self.assertIsNotNone(widgets.record_exchange("desktop-x", "q", "a", None,
                                                     since=widgets.generation("desktop-x")))
        # Each identity counts its own.
        self.assertIsNotNone(widgets.record_exchange("desktop-y", "q", "a", None, since=0))

    def test_a_record_and_a_forget_each_hold_the_lock(self):
        """They come from different threads: the check and the store, and the
        count and the pop, are each one step to the other, and the watchers
        are told under it too, so a desk hears them in their order."""
        held, told = [], []
        real = widgets.generation

        def noting(identity):
            held.append(widgets._DESK_LOCK.locked())
            return real(identity)

        def watcher(identity):
            told.append(widgets._DESK_LOCK.locked())

        widgets.watch(watcher)
        self.addCleanup(widgets._WATCHERS.remove, watcher)
        with patch.object(widgets, "generation", noting):
            widgets.record_exchange("desktop-x", "q", "a", None, since=0)
            widgets.forget("desktop-x")
        self.assertEqual(held, [True, True])
        self.assertEqual(told, [True, True])

    def test_a_broken_watcher_breaks_nothing(self):
        def boom(identity):
            raise RuntimeError("watcher exploded")
        widgets.watch(boom)
        self.addCleanup(widgets._WATCHERS.remove, boom)
        with self.assertLogs(widgets.logger, logging.ERROR):
            widgets.record_exchange("desktop-x", "q", "a", None)
        self.assertEqual(widgets.desk_payload("desktop-x").last.asked, "q")


class TestHisNote(unittest.TestCase):
    """PR 13: the note he leaves himself on the identity's desk (the owner's
    desk_note tool), kept as the last exchange is: in memory, told to every
    watcher, gone with the conversation."""

    def setUp(self):
        for d in (widgets._LAST, widgets._WHOLE, widgets._EARLIER, widgets._NOTES, widgets._FORGOTTEN):
            p = patch.dict(d, clear=True)
            p.start()
            self.addCleanup(p.stop)
        self.told = []
        widgets.watch(self.told.append)
        self.addCleanup(widgets._WATCHERS.remove, self.told.append)

    def test_a_note_is_one_short_line_of_plain_text_and_when(self):
        note = widgets.leave_note("desktop-x", "**Mind** the\n  kettle   at *four*.")
        self.assertEqual(note.text, "Mind the kettle at four.")
        self.assertTrue(note.at.endswith("+00:00"), note.at)
        self.assertEqual(widgets.desk_payload("desktop-x").note, note)
        self.assertEqual(widgets.note_of("desktop-x"), note)
        self.assertEqual(self.told, ["desktop-x"])
        long = widgets.leave_note("desktop-x", "word " * 40).text
        self.assertEqual(len(long), widgets.NOTE_MAX_CHARS)
        self.assertTrue(long.endswith("…"))
        self.assertNotIn("\n", widgets.note_line("a\n\nb"))

    def test_a_new_note_replaces_the_old_and_an_empty_one_takes_it_away(self):
        widgets.leave_note("desktop-x", "first")
        widgets.leave_note("desktop-x", "second")
        self.assertEqual(widgets.note_of("desktop-x").text, "second")
        # Nothing left of it as plain text is no note.
        self.assertIsNone(widgets.leave_note("desktop-x", "```\n```\n \t"))
        self.assertIsNone(widgets.desk_payload("desktop-x").note)
        self.assertEqual(self.told, ["desktop-x"] * 3)
        # None there to take away: nobody told.
        self.assertIsNone(widgets.leave_note("desktop-x", ""))
        self.assertEqual(len(self.told), 3)

    def test_each_identity_its_own(self):
        widgets.leave_note("desktop-x", "mine")
        self.assertIsNone(widgets.note_of("desktop-y"))
        self.assertIsNone(widgets.desk_payload("desktop-y").note)

    def test_beside_the_last_exchange_and_forgotten_with_it(self):
        widgets.record_exchange("desktop-x", "q", "a", None)
        widgets.leave_note("desktop-x", "n")
        self.assertEqual(widgets.desk_payload("desktop-x").last.asked, "q")
        del self.told[:]
        widgets.forget("desktop-x")
        self.assertEqual(widgets.desk_payload("desktop-x"), DeskPayload(last=None, note=None))
        self.assertEqual(self.told, ["desktop-x"], "told once")
        # A note alone is forgotten too, and told.
        widgets.leave_note("desktop-x", "n")
        widgets.forget("desktop-x")
        self.assertIsNone(widgets.note_of("desktop-x"))
        self.assertEqual(self.told, ["desktop-x"] * 3)

    def test_a_turn_under_way_when_it_was_forgotten_leaves_no_note(self):
        widgets.leave_note("desktop-x", "kept")
        since = widgets.generation("desktop-x")
        widgets.forget("desktop-x")
        del self.told[:]
        for text in ("new", ""):
            with self.assertRaises(widgets.Forgotten):
                widgets.leave_note("desktop-x", text, since=since)
        self.assertIsNone(widgets.note_of("desktop-x"))
        self.assertEqual(self.told, [], "nobody told of it")
        # A turn begun after the forget leaves one; each identity counts its own.
        self.assertIsNotNone(widgets.leave_note("desktop-x", "n", since=widgets.generation("desktop-x")))
        self.assertIsNotNone(widgets.leave_note("desktop-y", "n", since=0))

    def test_a_note_holds_the_lock_as_a_record_does(self):
        held, told = [], []
        real = widgets.generation

        def noting(identity):
            held.append(widgets._DESK_LOCK.locked())
            return real(identity)

        def watcher(identity):
            told.append(widgets._DESK_LOCK.locked())

        widgets.watch(watcher)
        self.addCleanup(widgets._WATCHERS.remove, watcher)
        with patch.object(widgets, "generation", noting):
            widgets.leave_note("desktop-x", "n", since=0)
            widgets.leave_note("desktop-x", "", since=0)
        self.assertEqual(held, [True, True])
        self.assertEqual(told, [True, True])


class TestWhatEachHolds(unittest.TestCase):
    def test_each_widget_by_name_is_its_payload_model(self):
        weather = widgets.parse_weather(OPEN_METEO_ANSWER)
        with patch.object(widgets.WEATHER, "get", AsyncMock(return_value=weather)), \
                patch.object(widgets.WEATHER, "ttl_left", lambda: 1234):
            for name in widgets.WIDGETS - set(widgets.OWNERS) - {"bells", "omen", "tyria"}:
                payload, ttl = run(widgets.widget(name, "desktop-x"))
                self.assertIsInstance(payload, WIDGET_PAYLOADS[name], name)
                self.assertEqual(ttl, 1234 if name == "weather" else widgets.TTL_S[name])
        with patch.object(widgets.WEATHER, "get", AsyncMock(return_value=None)):
            self.assertIsNone(run(widgets.widget("weather", "desktop-x")))
        self.assertIsNone(run(widgets.widget("nowplaying", "desktop-x")))

    def test_the_brain_feeds_what_the_protocol_lists(self):
        self.assertEqual(widgets.WIDGETS, set(WIDGET_PAYLOADS))
        self.assertEqual(widgets.WIDGETS, {"clock", "weather", "desk", "agenda", "inbox", "bells", "omen", "tyria"})
        self.assertEqual(set(widgets.TTL_S), widgets.WIDGETS - {"omen", "tyria"}, "those hold for their day")
        self.assertLessEqual(set(widgets.TIMED), widgets.WIDGETS)

    def test_when_each_is_offered_again(self):
        with patch.object(widgets, "WEATHER", widgets._Weather()):
            self.assertEqual((widgets.next_in("clock"), widgets.next_in("weather")), (60.0, 900.0))
            with patch.object(widgets.WEATHER, "next_in", lambda: 7.5):
                self.assertEqual(widgets.next_in("weather"), 7.5)
        with patch.object(widgets.gw2_card, "next_in", {"discord-1": 30.0}.get):
            self.assertEqual(widgets.next_in("tyria", "discord-1"), 31.0)


class TestTheDaysCard(unittest.TestCase):
    """What /oracle deals them on Discord, on the desk (plan 28, F14)."""

    DAY = date(2026, 12, 28)

    def setUp(self):
        for p in (patch.object(oracle, "today", lambda: self.DAY),):
            p.start()
            self.addCleanup(p.stop)

    def test_it_is_the_same_card(self):
        payload = widgets.omen_payload("discord-1")
        dealt = oracle.of_the_day("discord-1", self.DAY)
        self.assertEqual((payload.day, payload.number, payload.name, payload.reversed, payload.says),
                         ("2026-12-28", dealt.card.number, dealt.card.name, dealt.reversed, dealt.says))

    def test_with_its_picture_small_and_the_right_way_up(self):
        """Every one of them, well within what the desk keeps of a widget."""
        for card in oracle.CARDS:
            kept = widgets._picture(card.file)
            self.assertLess(len(kept), 32 * 1024)
            with Image.open(io.BytesIO(base64.b64decode(kept))) as picture:
                self.assertEqual((picture.format, picture.size), ("WEBP", (224, 385)))

    def test_it_holds_until_midnight_and_the_next_comes_just_after(self):
        at = oracle.next_at(self.DAY)
        with patch.object(widgets.time, "time", lambda: at - 3600.0):
            self.assertEqual(run(widgets.widget("omen", "discord-1"))[1], 3600)
            self.assertEqual(widgets.next_in("omen"), 3601.0)
        with patch.object(widgets.time, "time", lambda: at + 5.0):
            self.assertEqual(widgets.next_in("omen"), 1.0)


class TestWhoIsFedWhat(unittest.TestCase):
    def test_the_games_card_while_he_may_look_at_it(self):
        for on in (True, False):
            with patch.object(fritz_utils, "GW2_ENABLED", on):
                self.assertEqual(widgets.fed_to("tyria", "discord-1"), on)
        with patch.object(fritz_utils, "GW2_ENABLED", False), patch.object(widgets.gw2_card, "get") as looked:
            self.assertIsNone(run(widgets.widget("tyria", "discord-1")))
        looked.assert_not_called()

    def test_no_reminders_before_there_is_a_scheduler(self):
        self.assertIsNone(run(widgets.widget("bells", "discord-1")))


class TestTheOwnersGlances(unittest.TestCase):
    """PR 17: the agenda and the inbox, google_mcp's glances, fed to the
    owner's desks alone."""

    def setUp(self):
        for name, value in (("GOOGLE_MCP_ENABLED", True), ("ROOT_USER", "discord-1")):
            p = patch.object(fritz_utils, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.inbox = InboxPayload(unread=2, more=False, subjects=["Tea", "Invoice"])
        self.glance = MagicMock()
        self.glance.loaded.return_value = True
        self.glance.get.return_value = self.inbox
        self.glance.ttl_left.return_value = 200
        self.glance.next_in.return_value = 30.0
        p = patch.dict(google_mcp.GLANCES, {"inbox": self.glance, "agenda": self.glance})
        p.start()
        self.addCleanup(p.stop)

    def test_fed_to_the_owners_desks_alone(self):
        self.assertTrue(widgets.fed_to("inbox", "discord-1"))
        self.assertTrue(widgets.fed_to("clock", "desktop-x"))
        for name in widgets.OWNERS:
            self.assertFalse(widgets.fed_to(name, "desktop-x"))
        with patch.object(fritz_utils, "GOOGLE_MCP_ENABLED", False):
            self.assertFalse(widgets.fed_to("agenda", "discord-1"))

    def test_the_weather_is_fed_while_it_is_for_somewhere(self):
        """With no place, a desk is told so (Fed), and puts away the card it
        had of the last one."""
        for at, fed in (("35.85", "-86.39"), True), (("", ""), False):
            with patch.object(fritz_utils, "WEATHER_LATITUDE", at[0]), patch.object(fritz_utils, "WEATHER_LONGITUDE", at[1]):
                self.assertIs(widgets.fed_to("weather", "desktop-x"), fed)

    def test_the_owner_is_given_the_glance_and_what_it_has_left(self):
        self.assertEqual(run(widgets.widget("inbox", "discord-1")), (self.inbox, 200))
        self.glance.get.assert_called_once_with()

    def test_another_desk_is_given_nothing_and_nothing_is_read(self):
        self.assertIsNone(run(widgets.widget("inbox", "desktop-x")))
        self.glance.get.assert_not_called()

    def test_nothing_before_the_tools_load_or_while_none_can_be_had(self):
        self.glance.loaded.return_value = False
        self.assertIsNone(run(widgets.widget("agenda", "discord-1")))
        self.glance.get.assert_not_called()
        self.glance.loaded.return_value = True
        self.glance.get.return_value = None
        self.assertIsNone(run(widgets.widget("agenda", "discord-1")))

    def test_offered_again_just_after_the_next_look_is_due(self):
        self.assertEqual(widgets.next_in("inbox"), 30.0 + widgets.SLACK_S)


if __name__ == "__main__":
    unittest.main()
