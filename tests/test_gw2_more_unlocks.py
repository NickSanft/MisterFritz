"""More of the account (plans/21-gw2-achievements.md, A4): luck in the
summary, each character's crafting and hero points spent, one character's
Super Adventure Box, and seven more collections.

ArenaNet's answers are recorded ones (test_gw2_tools.GW2Case): no request
leaves the test.
"""
import httpx

import gw2_client
import gw2_tools

from test_gw2_tools import _ALL, AccountCase, _character, _ok, _refused  # noqa: E402

SAB = {"zones": [{"id": 1, "mode": "normal", "world": 1, "zone": 1}, {"id": 2, "mode": "normal", "world": 1, "zone": 2},
                 {"id": 3, "mode": "normal", "world": 1, "zone": 3}, {"id": 4, "mode": "tribulation", "world": 1,
                                                                      "zone": 1},
                 {"id": 7, "mode": "infantile", "world": 2, "zone": 1}, {"mode": "hard", "world": 1, "zone": 4},
                 {"mode": "normal", "world": 0, "zone": 1}, {"mode": "normal", "world": 3, "zone": True}, "junk"],
       "unlocks": [{"id": 1, "name": "bauble_purse"}, {"id": 2, "name": "glove_of_wisdom"}, {"id": 3}, "junk"],
       "songs": [{"id": 1, "name": "secret_song"}]}
CRAFTS = [{"discipline": "Chef", "rating": 400, "active": False},
          {"discipline": "Artificer", "rating": 500, "active": True},
          {"discipline": "Huntsman", "rating": 0, "active": True},
          {"discipline": "Leatherworker", "rating": 350, "active": True},
          {"discipline": "<b>", "rating": 9, "active": True}, {"discipline": "Tailor", "rating": 75, "active": "yes"},
          "junk"]
TRAINING = [{"id": 1, "spent": 250, "done": True}, {"id": 2, "spent": 148, "done": False}, {"id": 3, "spent": True},
            "junk"]


class TestLuck(AccountCase):

    def luck(self, answer) -> str:
        self.save(permissions=_ALL)
        self.answer("/v2/account/luck", answer)
        return [line for line in self.ask("summary").splitlines() if "luck" in line.casefold()][-1]

    def test_as_far_as_the_cap(self):
        for value, said in (
                (1, "Luck: 1 consumed, of the 4,295,450 for the most magic find luck gives (300%): 4,295,449 to go."),
                (4_295_449, "Luck: 4,295,449 consumed, of the 4,295,450 for the most magic find luck gives (300%): "
                            "1 to go."),
                (4_295_450, "Luck: 4,295,450 consumed, enough for the most magic find luck gives (300%)."),
                (9_000_000, "Luck: 9,000,000 consumed, enough for the most magic find luck gives (300%)."),
                (0, "Luck: none consumed yet.")):
            with self.subTest(value=value):
                self.assertEqual(self.luck(_ok([{"id": "luck", "value": value}])), said)

    def test_none_and_odd_answers(self):
        for answer, said in ((_ok([]), "Luck: none consumed yet."),
                             (_ok([{"id": "other", "value": 5}, {"id": "luck", "value": True}, "junk"]),
                              "Luck: none consumed yet."),
                             (_ok([{"id": "luck", "value": "5"}, {"id": "luck", "value": 7}]),
                              "Luck: 7 consumed, of the 4,295,450 for the most magic find luck gives (300%): "
                              "4,295,443 to go."),
                             (_ok({"luck": 5}), "ArenaNet couldn't show your luck just now."),
                             (httpx.Response(503, json={"text": "busy"}), "ArenaNet couldn't show your luck just now."),
                             (httpx.ReadTimeout("slow"), "ArenaNet couldn't show your luck just now."),
                             (_refused(403, "requires scope unlocks"), "ArenaNet couldn't show your luck just now.")):
            with self.subTest(answer=answer):
                self.assertEqual(self.luck(answer), said)

    def test_it_needs_unlocks_too(self):
        self.save(permissions=tuple(p for p in _ALL if p != "unlocks"))
        said = self.ask("summary")
        self.assertIn("\nLuck needs the unlocks permission as well, which your key lacks.", said)
        self.assertEqual(self.sent_to("/v2/account/luck"), [])
        self.assertTrue(said.startswith("Account: Zojja.1234"))


class TestTheCharacters(AccountCase):

    def setUp(self):
        super().setUp()
        self.answer("/v2/characters", _ok([_character("Ana", 10, crafting=[]),
                                           _character("Zojja Two", 900, 80, "Human", "Necromancer", crafting=CRAFTS,
                                                      training=TRAINING),
                                           _character("New One", 1, 2, crafting="junk", training="junk")]))
        self.answer("/v2/characters/Zojja Two/sab", _ok(SAB))

    def test_each_one_s_crafting_and_hero_points(self):
        self.save(permissions=_ALL)
        self.assertEqual(self.ask("characters"), "\n".join([
            "Your 3 characters, most played first:",
            "- Zojja Two: level 80 Human Necromancer, 900 hours played; 398 hero points spent; crafts Artificer 500, "
            "Leatherworker 350, Chef 400 (inactive), Tailor 75 (inactive)",
            "- Ana: level 80 Asura Engineer, 10 hours played",
            "- New One: level 2 Asura Engineer, 1 hour played"]))
        self.assertEqual(self.sent_to("/v2/characters/Zojja Two/sab"), [])
        self.assertEqual(len(self.keys_sent()), 1)

    def test_hero_points_need_builds(self):
        self.save(permissions=tuple(p for p in _ALL if p != "builds"))
        said = self.ask("characters")
        self.assertTrue(said.endswith("\nHero points spent need the builds permission, which your key lacks."), said)

    def test_one_of_them_with_its_super_adventure_box(self):
        self.save(permissions=_ALL)
        for asked in ("Zojja Two", "zojja", " ZOJJA TWO "):
            with self.subTest(asked=asked):
                self.assertEqual(self.ask("characters", character=asked), "\n".join([
                    "Zojja Two: level 80 Human Necromancer, 900 hours played.",
                    "Crafting: Artificer 500, Leatherworker 350, Chef 400 (inactive), Tailor 75 (inactive).",
                    "Hero points spent: 398.",
                    "Super Adventure Box, zones done: World 1: 1, 2 and 3 on normal, 1 on tribulation; World 2: 1 on "
                    "infantile.",
                    "Unlocked there: Bauble Purse, Glove of Wisdom.",
                    "Songs: Secret Song."]))
        sab = self.sent_to("/v2/characters/Zojja Two/sab")
        self.assertEqual(len(sab), 3)
        self.assertIn(b"/v2/characters/Zojja%20Two/sab", sab[0].url.raw_path)
        self.assertEqual(sab[0].headers["Authorization"], self.keys_sent()[0])

    def test_one_with_nothing_there(self):
        self.save(permissions=_ALL)
        self.answer("/v2/characters/Ana/sab", _ok({"zones": [], "unlocks": [], "songs": []}))
        self.assertEqual(self.ask("characters", character="Ana"), "\n".join([
            "Ana: level 80 Asura Engineer, 10 hours played.", "Crafting: none learned.",
            "Super Adventure Box: nothing done yet."]))
        self.answer("/v2/characters/New One/sab", _ok({"zones": "junk", "songs": [{"id": 1, "name": "x_y"}]}))
        self.assertEqual(self.ask("characters", character="new"), "\n".join([
            "New One: level 2 Asura Engineer, 1 hour played.", "Super Adventure Box, zones done: none.",
            "Songs: X Y."]))

    def test_zones_in_order_whatever_order_they_come_in(self):
        self.save(permissions=_ALL)
        self.answer("/v2/characters/Ana/sab", _ok({"zones": [
            {"mode": "tribulation", "world": 3, "zone": 2}, {"mode": "infantile", "world": 3, "zone": 8},
            {"mode": "infantile", "world": 3, "zone": 1}, {"mode": "hard", "world": 5, "zone": 1},
            {"mode": "normal", "world": 2, "zone": 1}]}))
        self.assertEqual(self.ask("characters", character="Ana").splitlines()[-1],
                         "Super Adventure Box, zones done: World 2: 1 on normal; World 3: 1 and 8 on infantile, 2 on "
                         "tribulation.")

    def test_its_super_adventure_box_can_t_be_shown(self):
        self.save(permissions=_ALL)
        for answer in (httpx.Response(503, json={"text": "busy"}), httpx.ReadTimeout("slow"), _ok("junk")):
            with self.subTest(answer=answer):
                self.answer("/v2/characters/Ana/sab", answer)
                said = self.ask("characters", character="Ana").splitlines()
                self.assertEqual(said[-1], "ArenaNet couldn't show its Super Adventure Box progress just now."
                                 if not isinstance(answer, httpx.Response) or answer.status_code != 200
                                 else "Super Adventure Box: nothing done yet.")

    def test_super_adventure_box_needs_progression(self):
        self.save(permissions=tuple(p for p in _ALL if p != "progression"))
        said = self.ask("characters", character="Zojja Two").splitlines()
        self.assertEqual(said[-1], "Super Adventure Box progress needs the progression permission, which your key "
                                   "lacks.")
        self.assertEqual(self.sent_to("/v2/characters/Zojja Two/sab"), [])

    def test_one_it_can_t_tell(self):
        self.save(permissions=_ALL)
        self.assertEqual(self.ask("characters", character="Zed"),
                         "You have no character called 'Zed'. Yours are: Zojja Two, Ana, New One.")
        self.assertEqual(self.ask("characters", character="n"), "Which of these? Ana, New One.")
        self.assertFalse(any("/sab" in r.url.path for r in self.requests))

    def test_shared_a_name_it_can_t_tell_is_for_the_person_alone(self):
        """/gw2 characters character:Zed share:True: the list of names goes
        to the person, not the channel, as equip's does."""
        self.save(permissions=_ALL)
        for asked, said in (("Zed", "You have no character called 'Zed'. Yours are: Zojja Two, Ana, New One."),
                            ("n", "Which of these? Ana, New One.")):
            with self.subTest(asked=asked), self.assertRaises(gw2_tools.PrivateAnswer) as caught:
                gw2_tools.account("discord-1", None, "characters", asked, shared=True)
            self.assertEqual(str(caught.exception), said)
        said = gw2_tools.account("discord-1", None, "characters", "Ana", shared=True)
        self.assertTrue(said.startswith("Ana: level 80"), said)


class TestMoreCollections(AccountCase):

    def setUp(self):
        super().setUp()
        self.save(permissions=_ALL)
        for path, data, total in (("mounts/skins", [1, 2, 3], 450), ("mounts/types", ["raptor", "roller_beetle",
                                                                                         "siege_turtle", "raptor", 5], 10),
                                  ("jadebots", [1, 2], 30), ("skiffs", [4], 25), ("novelties", [1, 2, 3, 4], 90),
                                  ("emotes", ["beckon", "step"], 60),
                                  ("homestead/decorations", [{"id": 1, "count": 12}, {"id": 2, "count": 3},
                                                             {"id": 3, "count": -4}, {"id": 4}], 1500),
                                  ("homestead/glyphs", ["leatherworker_a", "chef_b"], 40)):
            self.answer(f"/v2/account/{path}", _ok(data))
            self.answer(f"/v2/{path}", _ok([0], **{"X-Result-Total": str(total)}))

    def test_each(self):
        for kind, said in (
                ("mounts", "Mounts: 3 of 10: Raptor, Roller Beetle, Siege Turtle\nMount skins: 3 of 450"),
                ("jadebots", "Jade bot skins: 2 of 30"), ("skiffs", "Skiff skins: 1 of 25"),
                ("novelties", "Novelties: 4 of 90"), ("emotes", "Emotes: 2 of 60"),
                ("decorations", "Homestead decorations: 4 of 1,500 kinds, 15 in all"),
                ("glyphs", "Homestead glyphs: 2 of 40")):
            with self.subTest(kind=kind):
                self.assertEqual(self.ask("unlocks", kind=kind), said)

    def test_by_other_words(self):
        for said, kind in (("mount skins", "mounts"), ("Mount", "mounts"), ("jade bot", "jadebots"),
                           ("jade bot skins", "jadebots"), ("skiff skins", "skiffs"), ("novelty", "novelties"),
                           ("Emote", "emotes"), ("homestead decorations", "decorations"),
                           ("Homestead Glyph", "glyphs"), ("glider skins", "gliders"), ("skin", "skins"),
                           ("home cats", "cats"), ("Home Nodes", "nodes"), ("mail carrier", "mailcarriers")):
            with self.subTest(said=said):
                self.assertEqual(gw2_tools._kind_asked(said), kind)
        for said in ("home", "homestead", "hats", "hat skins"):
            with self.subTest(said=said), self.assertRaises(ValueError):
                gw2_tools._kind_asked(said)

    def test_one_arenanet_has_no_list_of(self):
        self.answer("/v2/account/homestead/glyphs", _refused(404, "not found"))
        self.assertEqual(self.ask("unlocks", kind="glyphs"), "ArenaNet doesn't show your homestead glyphs just now.")
        # One of its 404s at random, twice running: said of the one list, and the rest stands.
        self.answer("/v2/account/homestead/glyphs", httpx.Response(404, json={"error": "not found"}))
        self.assertEqual(self.ask("unlocks", kind="glyphs"), "ArenaNet doesn't show your homestead glyphs just now.")
        self.answer("/v2/account/mounts/types", _refused(503, "API not active"))
        self.assertEqual(self.ask("unlocks", kind="mounts"),
                         "ArenaNet doesn't show your mounts just now.\nMount skins: 3 of 450")
        # Refused for a reason that is neither the key nor a permission (an
        # expansion the account lacks, say): the rest stand.
        self.answer("/v2/account/skiffs", _refused(403, "account does not have access"))
        self.assertIn("ArenaNet doesn't show your skiff skins just now.", self.ask("unlocks").splitlines())
        said = self.ask("unlocks").splitlines()
        self.assertIn("ArenaNet doesn't show your homestead glyphs just now.", said)
        self.assertIn("Homestead decorations: 4 of 1,500 kinds, 15 in all", said)

    def test_any_other_error_is_the_answer(self):
        self.answer("/v2/account/jadebots", httpx.Response(503, json={"text": "busy"}))
        with self.assertRaises(gw2_client.Unavailable):
            self.ask("unlocks", kind="jadebots")
        for refusal in (_refused(400, "invalid key"), _refused(403, "requires scope unlocks")):
            with self.subTest(refusal=refusal):
                self.answer("/v2/account/jadebots", refusal)
                said = self.ask("unlocks", kind="jadebots")
                self.assertNotIn("doesn't show", said)

    def test_the_command_offers_them(self):
        import bot_commands  # noqa: F401 - the choices are built from UNLOCKS
        for kind in ("mounts", "jadebots", "skiffs", "novelties", "emotes", "decorations", "glyphs"):
            self.assertIn(kind, gw2_tools.UNLOCKS)
        self.assertLessEqual(len(gw2_tools.UNLOCKS), 25)       # Discord's most choices
