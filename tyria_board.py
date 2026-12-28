"""Tonight in Tyria, for anybody in a server, with a key of the game's or
without one (plan 28, F34; discord_almanac): the day's fractals, bounties and
dailies, which ArenaNet lists for all to read, and when the world bosses come.

It is of the day that began at 00:00 UTC, when the game's own begins: early
evening in America, so there it is the night's. Each time is written as Discord
shows it to every reader in their own.

It reaches nothing that reaches the agent.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone

import httpx

import gw2_client
import gw2_tools

logger = logging.getLogger(__name__)

NOT_LISTED = "ArenaNet couldn't list the day's fractals, bounties and dailies just now."
# By the wiki's timetable (World boss), as it was on 28 December 2026. The
# three that need many hands have hours of their own; each of the others comes
# again every so many hours.
_BIG = (
    ("Tequatl the Sunless", ("00:00", "03:00", "07:00", "11:30", "16:00", "19:00")),
    ("Triple Trouble", ("01:00", "04:00", "08:00", "12:30", "17:00", "20:00")),
    ("Karka Queen", ("02:00", "06:00", "10:30", "15:00", "18:00", "23:00")),
)
_OTHERS = (
    ("Admiral Taidha Covington", "00:00", 3), ("Svanir Shaman Chief", "00:15", 2), ("Megadestroyer", "00:30", 3),
    ("Fire Elemental", "00:45", 2), ("The Shatterer", "01:00", 3), ("Great Jungle Wurm", "01:15", 2), ("Modniir Ulgoth", "01:30", 3),
    ("Shadow Behemoth", "01:45", 2), ("Golem Mark II", "02:00", 3), ("Claw of Jormag", "02:30", 3),
)


def day_of(now: datetime) -> datetime:
    return now.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)


def _at(day: datetime, clock: str) -> str:
    hour, minute = map(int, clock.split(":"))
    return f"<t:{int((day + timedelta(hours=hour, minutes=minute)).timestamp())}:t>"


def bosses(day: datetime) -> str:
    big = [f"**{name}** " + " · ".join(_at(day, clock) for clock in hours) for name, hours in _BIG]
    lines = [", ".join(f"{name} {_at(day, first)}" for name, first, every in _OTHERS if every == hours) for hours in (2, 3)]
    return "\n".join([*big, *(f"Every {many} hours from: {line}" for many, line in zip(("two", "three"), lines))])


def dailies() -> str:
    """The day's, by what each is called: ArenaNet's lists change their names.
    Not for the event loop."""
    try:
        listed = [name for line in gw2_tools._category_dailies() if ", today: " in line
                  for name in line.partition(", today: ")[2].split("; ")]
    except (gw2_client.GW2Error, httpx.HTTPError) as e:
        logger.info("No dailies for the board: %s", type(e).__name__)
        return NOT_LISTED
    fractals, scales, raids, others = [], [], [], []
    for name in listed:
        if tier := re.fullmatch(r"Daily Tier \d (.+)", name):
            fractals.append(tier[1])
        elif scale := re.fullmatch(r"Daily Recommended Fractal\W+Scale (\d+)", name):
            scales.append(int(scale[1]))
        elif raid := re.fullmatch(r"Raid Bounty: (.+)", name):
            raids.append(raid[1])
        else:
            others.append(name.removeprefix("Daily "))
    lines = [f"**Fractals** {' · '.join(dict.fromkeys(fractals))}" if fractals else "",
             f"**Recommended fractals** scales {', '.join(map(str, sorted(scales)))}" if scales else "",
             f"**Raid bounties** {' · '.join(raids)}" if raids else "", f"**Dailies** {' · '.join(others)}" if others else ""]
    return "\n".join(filter(None, lines)) or NOT_LISTED
