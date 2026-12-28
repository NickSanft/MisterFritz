"""Tests for the pieces of the painted map (plan 28, F36): tyria_map.py, the
zones it knows, and the script that builds their list."""
import importlib.util
import io
import re
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from PIL import Image

import tyria_map

_spec = importlib.util.spec_from_file_location("build_gw2_zones", Path(__file__).resolve().parent.parent / "scripts" / "build_gw2_zones.py")
build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build)


def _jpeg(picture: Image.Image) -> bytes:
    out = io.BytesIO()
    picture.save(out, "JPEG", quality=95)
    return out.getvalue()


_HIS_OWN = tyria_map._client
# One that has something to see, and one that has not.
_BUSY = Image.new("RGB", (256, 256))
_BUSY.putdata([(230, 210, 160) if (n // 16 + n // 256 // 16) % 2 else (30, 60, 50) for n in range(256 * 256)])
_BARE = Image.new("RGB", (256, 256), (40, 90, 60))


class TestAPieceOfTheMap(unittest.TestCase):
    def setUp(self):
        self.asked, self.answer = [], lambda _: httpx.Response(200, content=_jpeg(_BUSY))

        def answers(request):
            self.asked.append(request)
            return self.answer(request)
        patched = patch.object(tyria_map, "_client", httpx.Client(transport=httpx.MockTransport(answers)))
        patched.start()
        self.addCleanup(patched.stop)

    def test_a_piece(self):
        with Image.open(io.BytesIO(tyria_map.piece(51200, 38400))) as piece:
            self.assertEqual((piece.format, piece.size), ("JPEG", tyria_map.SIZE))
            red, green, blue = piece.convert("RGB").getpixel((360 + tyria_map.RING, 202))
        self.assertGreater(red - blue, 90, "the ring is gold")
        across = {tuple(map(int, re.fullmatch(r"https://tiles\.guildwars2\.com/1/1/6/(\d+)/(\d+)\.jpg", str(one.url)).groups())) for one in self.asked}
        # 51200 / 2 / 256 = 100, and 38400 / 2 / 256 = 75: the corner of four.
        self.assertEqual(across, {(x, y) for x in range(98, 102) for y in (74, 75)})

    def test_nothing_of_who_asks_is_sent(self):
        tyria_map.piece(51200, 38400)
        for request in self.asked:
            self.assertEqual(set(request.headers), {"host", "accept", "accept-encoding", "connection", "user-agent"})
            self.assertRegex(request.headers["user-agent"], r"^python-httpx/")

    def test_it_is_asked_of_arenanet_and_nobody_else(self):
        self.assertFalse(_HIS_OWN.follow_redirects)

    def test_a_piece_of_nowhere(self):
        self.answer = lambda request: httpx.Response(403 if "/75." in str(request.url) else 200, content=_jpeg(_BUSY))
        with self.assertRaises(tyria_map.NoMap):
            tyria_map.piece(51200, 38400)

    def test_a_little_of_nowhere_is_the_edge_of_the_world(self):
        self.answer = lambda request: httpx.Response(404 if "/98/" in str(request.url) else 200, content=_jpeg(_BUSY))
        self.assertTrue(tyria_map.piece(51200, 38400))

    def test_a_bare_piece(self):
        self.answer = lambda _: httpx.Response(200, content=_jpeg(_BARE))
        with self.assertRaises(tyria_map.NoMap):
            tyria_map.piece(51200, 38400)

    def test_somewhere(self):
        for _ in range(20):
            it = tyria_map.somewhere()
            self.assertEqual((len(set(it.among)), list(it.among)), (tyria_map.AMONG, sorted(it.among)))
            self.assertIn(it.zone.name, it.among)
            self.assertIn(it.place, [place[0] for place in it.zone.places])

    def test_it_looks_elsewhere_for_what_can_be_seen(self):
        with patch.object(tyria_map, "piece", side_effect=[tyria_map.NoMap(), tyria_map.NoMap(), b"it"]):
            self.assertEqual(tyria_map.somewhere().picture, b"it")
        with patch.object(tyria_map, "piece", side_effect=tyria_map.NoMap()) as asked, self.assertRaises(tyria_map.NoMap):
            tyria_map.somewhere()
        self.assertEqual(asked.call_count, 5)

    def test_arenanet_doesn_t_answer(self):
        def slow(_):
            raise httpx.ReadTimeout("x")
        for answer in (slow, lambda _: httpx.Response(503), lambda _: httpx.Response(200, content=b"<html>"),
                       lambda _: httpx.Response(302, headers={"location": "https://elsewhere.example/"})):
            self.answer = answer
            self.asked.clear()
            with self.assertLogs("tyria_map", "WARNING"), self.assertRaises(tyria_map.NoMap):
                tyria_map.somewhere()
            self.assertLessEqual(len(self.asked), 12, "it isn't asked five times over")
            self.assertEqual({one.url.host for one in self.asked}, {"tiles.guildwars2.com"})


class TestTheZones(unittest.TestCase):
    def test_the_list(self):
        zones = tyria_map.zones()
        self.assertEqual(len({zone.name for zone in zones}), len(zones))
        self.assertGreaterEqual(len(zones), 60)
        for zone in zones:
            self.assertGreaterEqual(len(zone.places), build.FEWEST, zone.name)
            self.assertLessEqual(len(zone.name), 80, "it is written on a button")
            self.assertTrue(all(0 < x < 81920 and 0 < y < 114688 for _, x, y in zone.places), zone.name)

    def test_the_others_are_of_the_zones_near_by(self):
        queensdale = next(zone for zone in tyria_map.zones() if zone.name == "Queensdale")
        found = {name for _ in range(200) for name in tyria_map._others(queensdale)}
        self.assertEqual(len(found), 7)
        self.assertIn("Kessex Hills", found)
        self.assertNotIn("Queensdale", found)

    def test_it_is_built_as_it_is_written(self):
        maps = [{"id": n, "name": name, "type": kind, "continent_id": 1, "min_level": 1, "max_level": 15}
                for n, name, kind in ((1, "Queensdale", "Public"), (2, "Queensdale", "Public"), (3, "Spirit Vale", "Public"),
                                      (4, "Ascalonian Catacombs", "Instance"), (5, "Queensdale (night)", "Public"), (6, "Bare", "Public"))]

        def its(many, floor=1, kind="landmark"):
            return {str(n): {"name": f"Place {n}", "type": kind, "floor": floor, "coord": [n + 0.4, 9]} for n in range(many)}
        there = {"1": {"points_of_interest": its(5)},
                 "2": {"points_of_interest": {**its(6), "90": {"type": "landmark", "floor": 1, "coord": [1, 1]},
                                              "91": {"name": "A cave", "type": "landmark", "floor": 0, "coord": [1, 1]},
                                              "92": {"name": "A vista", "type": "vista", "floor": 1, "coord": [1, 1]}}},
                 **{str(n): {"points_of_interest": its(9)} for n in (3, 4, 5)}, "6": {"points_of_interest": its(4)}}
        [zone] = build.zones(maps, {1: {"regions": {"4": {"name": "Kryta", "maps": there}}}, 49: {"regions": {}}})
        self.assertEqual(zone, {"name": "Queensdale", "region": "Kryta", "levels": [1, 15], "places": [[f"Place {n}", n, 9] for n in range(6)]})
        kept = build.json.loads(tyria_map.ZONES.read_text(encoding="utf-8"))
        self.assertEqual(build.written(kept["zones"]), tyria_map.ZONES.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
