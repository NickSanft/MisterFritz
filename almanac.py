"""The few days of the year that are the same for everybody on earth: a full
moon, a solstice, an equinox (plan 28, F25 and F6); and how far round the moon
is (F23). Worked out here, with nothing asked of anybody.

Each is a moment, and lasts from half a day before it to half a day after:
by no clock of anybody's, so that nothing which goes by it tells where in the
world he runs.

The sums are Meeus's (Astronomical Algorithms, 2nd edition): chapter 49 with
its largest terms, right to within minutes, chapter 27 without its small
ones, to within half an hour, and chapter 48's shorter way for the moon's
phase, to within an hour. Good for this century.
"""
from datetime import datetime, timedelta, timezone
from math import degrees, radians, sin

FULL_MOON, SOLSTICE, EQUINOX = "full moon", "solstice", "equinox"

LASTS = timedelta(hours=12)         # before its moment, and after

_2000 = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)       # Julian day 2451545
_MONTH = 29.530588861               # days, from one full moon to the next, on average
_FIRST = 5.09766                    # days from _2000 to the new moon they are counted from

# The moment in the year 2000, in days from _2000; and what it moves by, by
# the thousands of years since.
_SEASONS = (
    (EQUINOX, (78.80984, 365242.37404, 0.05169, -0.00411, -0.00057)),       # March
    (SOLSTICE, (171.56767, 365241.62603, 0.00325, 0.00888, -0.00030)),      # June
    (EQUINOX, (265.21715, 365242.01767, -0.11575, 0.00337, 0.00078)),       # September
    (SOLSTICE, (355.05952, 365242.74049, -0.06223, -0.00823, 0.00032)),     # December
)


def full_moon(near: datetime) -> datetime:
    """The full moon nearest to that moment, to within a day of halfway
    between two."""
    k = round((near - _2000) / timedelta(days=_MONTH) - _FIRST / _MONTH - 0.5) + 0.5
    sun, moon, node = (radians(at + by * k) for at, by in (
        (2.5534, 29.10535670), (201.5643, 385.81693528), (160.7108, 390.67050284)))
    late = (-0.40614 * sin(moon) + 0.17302 * sin(sun) + 0.01614 * sin(2 * moon) + 0.01043 * sin(2 * node)
            + 0.00734 * sin(moon - sun) - 0.00515 * sin(moon + sun) + 0.00209 * sin(2 * sun) - 0.00111 * sin(moon - 2 * node))
    return _2000 + timedelta(days=_FIRST + _MONTH * k + late)


def moon(now: datetime) -> float:
    """How far round the moon is, from 0 at the new moon through a half when
    it is full to 1."""
    since = (now - _2000) / timedelta(days=36525)
    sun, moon, apart = (radians(at + by * since) for at, by in (
        (357.52911, 35999.05029), (134.96340, 477198.86751), (297.85019, 445267.11140)))
    ahead = (6.289 * sin(moon) - 2.100 * sin(sun) + 1.274 * sin(2 * apart - moon) + 0.658 * sin(2 * apart)
             + 0.214 * sin(2 * moon) + 0.110 * sin(apart))
    return (degrees(apart) + ahead) / 360 % 1


def seasons(year: int) -> list[tuple[str, datetime]]:
    """That year's equinoxes and solstices, as they come."""
    since = (year - 2000) / 1000
    return [(name, _2000 + timedelta(days=sum(part * since ** power for power, part in enumerate(moves))))
            for name, moves in _SEASONS]


def occasion(now: datetime) -> str | None:
    """Which of them it is, if any. A full moon gives way to the rarer ones."""
    for name, at in (*seasons(now.astimezone(timezone.utc).year), (FULL_MOON, full_moon(now))):
        if abs(now - at) <= LASTS:
            return name
    return None
