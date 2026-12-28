"""
Build gw2_data/zones.json: Guild Wars 2's open zones, and the named places in
each, for the game *Where in Tyria?* (plan 28, F36; tyria_map.py).

    python scripts/build_gw2_zones.py

Read from ArenaNet's public API, which needs no key: once here, as the list of
one floor is 8 MB and its answers are slow at times. Run it again when the game
has a new zone. Fritz never runs this; he reads the file.

A zone is in it with its name, its region, its levels, and each landmark on the
surface (floor 1): the painted map shows that, and nothing of a cave beneath it. One
that is a copy of another, or has too few such places, is left out.
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "gw2_data" / "zones.json"
API = "https://api.guildwars2.com/v2"
# Where the continent's zones are listed: all but the desert's in the first.
FLOORS = (1, 49)
FEWEST = 5              # places in a zone
# Zones that stand where another does, or that nobody walks about in; and
# those that the surface's painting leaves bare, seen on 28 December 2026.
NOT_THESE = {"Celestial Challenge", "Claw Island", "Convergence: Nexus of Eternity", "Eye of the North", "Lion's Arch Aerodrome",
             "Memory of Old Lion's Arch", "Noble's Folly", "Spirit Vale", "The Crown Pavilion", "Thousand Seas Pavilion",
             "Bava Nisos", "Eternity's Garden", "Leyspring Hollows"}


def ask(path: str):
    with urllib.request.urlopen(f"{API}{path}", timeout=90) as answer:
        return json.load(answer)


def zones(maps: list[dict], floors: dict[int, dict]) -> list[dict]:
    """The zones, by name. `maps` is /maps?ids=all, `floors` each floor's
    /continents/1/floors/."""
    open_ones = {one["id"]: one for one in maps if one.get("type") == "Public" and one.get("continent_id") == 1
                 and one["name"] and "(" not in one["name"] and one["name"] not in NOT_THESE}
    found: dict[str, dict] = {}
    for floor, its in floors.items():
        for region in its["regions"].values():
            for number, there in region["maps"].items():
                zone = open_ones.get(int(number))
                if zone is None:
                    continue
                places = sorted([mark["name"], *map(round, mark["coord"])] for mark in there["points_of_interest"].values()
                                if mark["type"] == "landmark" and mark.get("name") and mark["floor"] == 1)
                known = found.get(zone["name"])
                if len(places) >= FEWEST and (known is None or len(known["places"]) < len(places)):
                    found[zone["name"]] = {"name": zone["name"], "region": region["name"],
                                           "levels": [zone["min_level"], zone["max_level"]], "places": places}
    return [found[name] for name in sorted(found)]


def written(its: list[dict]) -> str:
    """One zone to a line, so that a change of one can be read."""
    lines = ",\n".join("  " + json.dumps(one, ensure_ascii=False, separators=(",", ":")) for one in its)
    return ('{\n "from": "ArenaNet\'s public API, by scripts/build_gw2_zones.py. The names are ArenaNet\'s.",\n "zones": [\n'
            f'{lines}\n ]\n}}\n')


def main() -> int:
    maps = ask("/maps?ids=all")
    its = zones(maps, {floor: ask(f"/continents/1/floors/{floor}") for floor in FLOORS})
    if len(its) < 60:
        print(f"only {len(its)} zones: ArenaNet's answer isn't whole, and nothing was written")
        return 1
    OUT.write_text(written(its), encoding="utf-8", newline="\n")
    print(f"{len(its)} zones, {sum(len(one['places']) for one in its)} places, {OUT.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
