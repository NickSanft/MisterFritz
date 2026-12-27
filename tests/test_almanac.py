"""The days that are the same everywhere (almanac.py), against the moments the
US Naval Observatory gives (aa.usno.navy.mil)."""
import unittest
from datetime import datetime, timedelta, timezone

import almanac
from almanac import EQUINOX, FULL_MOON, LASTS, SOLSTICE

FULL_MOONS = ("2026-01-03T10:03", "2026-03-03T11:38", "2026-06-29T23:56", "2026-12-24T01:28", "2027-01-22T12:17",
              "2027-03-22T10:44", "2027-06-19T00:44", "2027-09-15T23:03", "2027-10-15T13:47", "2027-12-13T16:09")
SEASONS = ((EQUINOX, "2026-03-20T14:46"), (SOLSTICE, "2026-06-21T08:24"), (EQUINOX, "2026-09-23T00:05"), (SOLSTICE, "2026-12-21T20:50"),
           (EQUINOX, "2027-03-20T20:25"), (SOLSTICE, "2027-06-21T14:11"), (EQUINOX, "2027-09-23T06:02"), (SOLSTICE, "2027-12-22T02:42"))


def _at(moment: str) -> datetime:
    return datetime.fromisoformat(moment + "+00:00")


class TestTheMoments(unittest.TestCase):
    def test_a_full_moon(self):
        for moment in FULL_MOONS:
            for days in (-13, 0, 13):
                with self.subTest(moment=moment, asked=days):
                    found = almanac.full_moon(_at(moment) + timedelta(days=days))
                    self.assertLess(abs(found - _at(moment)), timedelta(minutes=10))

    def test_the_seasons(self):
        for year in (2026, 2027):
            found = almanac.seasons(year)
            there = [(name, at) for name, at in SEASONS if at.startswith(str(year))]
            self.assertEqual([name for name, _ in found], [name for name, _ in there])
            for (name, mine), (_, theirs) in zip(found, there):
                with self.subTest(name=name, year=year):
                    self.assertLess(abs(mine - _at(theirs)), timedelta(minutes=30))


class TestThePhase(unittest.TestCase):
    PHASES = (("2026-01-18T19:52", 0), ("2026-04-24T02:32", 0.25), ("2026-08-28T04:18", 0.5), ("2026-11-01T20:28", 0.75),
              ("2027-01-07T20:24", 0), ("2027-06-11T10:56", 0.25), ("2027-10-15T13:47", 0.5), ("2027-12-20T09:11", 0.75))

    def test_against_the_observatory(self):
        for moment, phase in self.PHASES:
            with self.subTest(moment=moment):
                off = (almanac.moon(_at(moment)) - phase + 0.5) % 1 - 0.5
                self.assertLess(abs(off) * 29.53 * 24, 1.5)         # hours

    def test_it_only_goes_on(self):
        """Once a month from 0 to 1, however fast it is going."""
        hours = [almanac.moon(_at("2026-01-01T00:00") + timedelta(hours=hour)) for hour in range(365 * 24)]
        steps = [(b - a) % 1 for a, b in zip(hours, hours[1:])]
        self.assertTrue(all(0.001 < step < 0.002 for step in steps))
        self.assertTrue(all(0 <= phase < 1 for phase in hours))


class TestTheDay(unittest.TestCase):
    def test_half_a_day_on_either_side(self):
        moment = almanac.full_moon(_at("2027-01-22T12:17"))
        almost = timedelta(minutes=1)
        for name, now in ((None, moment - LASTS - almost), (FULL_MOON, moment - LASTS), (FULL_MOON, moment), (FULL_MOON, moment + LASTS),
                          (None, moment + LASTS + almost)):
            with self.subTest(now=now):
                self.assertEqual(almanac.occasion(now), name)

    def test_by_no_ones_clock(self):
        """The same moment is the same day of it, whatever zone it is said in."""
        now = _at("2026-12-31T23:30")
        for hours in (-11, 0, 13):
            there = now.astimezone(timezone(timedelta(hours=hours)))
            self.assertEqual(almanac.occasion(there), almanac.occasion(now))
        for name, moment in SEASONS:
            self.assertEqual(almanac.occasion(_at(moment).astimezone(timezone(timedelta(hours=13)))), name)

    def test_how_many_in_a_year(self):
        """A day each, for thirteen moons in 2026 and four seasons."""
        hours = [almanac.occasion(_at("2026-01-01T00:30") + timedelta(hours=hour)) for hour in range(365 * 24)]
        self.assertEqual({name: hours.count(name) // 24 for name in (FULL_MOON, SOLSTICE, EQUINOX)},
                         {FULL_MOON: 13, SOLSTICE: 2, EQUINOX: 2})

    def test_a_season_comes_before_a_full_moon(self):
        """On 22 September 2029 they are an hour apart."""
        _, at = almanac.seasons(2029)[2]
        self.assertLess(abs(almanac.full_moon(at) - at), timedelta(hours=2))
        self.assertEqual(almanac.occasion(at), EQUINOX)
