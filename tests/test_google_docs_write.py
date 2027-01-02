"""google_docs_write (plan 30, R3): points of a review on the doc itself.

Google is a server on this PC that holds a doc and takes suggestions as the
real one did (google_doc_stand_in); his model is a script. Nothing reaches
either.
"""
import ast
import json
import os
import re
import threading
import time
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs

import fritz_utils
import google_docs
import google_docs_key
import google_docs_write
import google_mcp
import mister_fritz
import privacy
from google_doc_stand_in import StandIn, para, table
from langchain_core.messages import AIMessage
from test_google_docs import DOC_ID, LINK, Reviewing, asks_for, change, wrong
from test_google_mcp import OWNER

WRITES = "client-id", "client-secret"
HOURS = "The hours was cut in 2011."


class _Writing(Reviewing):
    """The owner has let him write on their docs, and Google holds one."""

    def setUp(self):
        super().setUp()
        for name, value in (("GOOGLE_DOCS_SUGGEST", True), ("GOOGLE_OAUTH_CLIENT_ID", WRITES[0]), ("GOOGLE_OAUTH_CLIENT_SECRET", WRITES[1])):
            self.enterContext(patch.object(fritz_utils, name, value))
        self.enterContext(patch.object(google_docs_write, "_HOUR", None))
        self.let_him()
        self.keys = []
        self.google.token = self.key_for
        self.google.files = lambda path: (200, {"shared": False}) if DOC_ID in path else (200, {"files": []})
        self.doc = self.holds(para(HOURS), para("The roof was mended in 2022, at a cost of £2,600."))

    def let_him(self):
        path = google_mcp.docs_key_file()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"refresh_token": "writes", "client_id": WRITES[0], "account": google_mcp._mailbox(fritz_utils.GOOGLE_USER_EMAIL)}, f)
        self.key = path

    def key_for(self, body):
        asked = {name: one[0] for name, one in parse_qs(body).items()}
        self.keys.append(asked)
        return 200, {"access_token": "a-write-key" if asked["refresh_token"] == "writes" else "a-key", "expires_in": 3599}

    def holds(self, *blocks, **more):
        self.doc = StandIn(DOC_ID, *blocks, **more)
        self.google.given = self.doc
        return self.doc

    def finds(self, *changes, problems=()):
        """What his model finds in it."""
        self.model.answers["changes"] = {"changes": list(changes)}
        if problems:
            self.model.answers["purpose"] = {"purpose": "To ask for evening hours.", "works": [], "problems": list(problems)}

    def asked_for(self, words="Suggest it on my doc " + LINK, *, flags=None, **more):
        """A review, with what it finds put on the doc."""
        flags = flags or self.turn()
        flags.their_words = words
        self.flags = flags
        return self.review(flags=flags, on_the_doc=True, **more)

    def told_a_review(self, **more):
        """One told in an earlier turn of this conversation."""
        flags = self.turn()
        flags.their_words = f"Review {LINK}"
        said = self.review(flags=flags, **more)
        self.beneath = "\n".join(flags.beneath or ())
        return said

    def mark(self, words="Yes, put them on the doc", *, flags=None, private=True, surface="discord", thread="a-thread", cancel=None, **more):
        self.flags = flags or self.turn()
        self.flags.their_words = words
        config = {"metadata": {"turn_flags": self.flags, "private": private, "surface": surface, "thread_id": thread, "cancel_event": cancel}}
        return google_docs_write.make_tool().invoke(more, config=config)

    def wont(self, *args, **kwargs):
        with self.assertRaises(ValueError) as said:
            self.mark(*args, **kwargs)
        return str(said.exception)

    def reasons(self):
        return [[one["content"] for one in thread["replies"]] for thread in self.doc.suggestions.values()]

    def margin(self):
        return [thread["headPost"]["content"] for thread in self.doc.comments.values()]

    def marks(self):
        with open(google_docs_key.marks_file(), encoding="utf-8") as f:
            return json.load(f)

    def tearDown(self):
        # Whatever a test does, and whatever goes wrong in it.
        self.assertEqual(self.doc.edits, [], "he sent Google an edit")
        super().tearDown()


CUT = change(1, "hours was", "hours were", why="“Hours” is plural.")


class OnTheDoc(_Writing):
    def test_a_change_goes_on_it_as_a_suggestion_with_its_reason(self):
        self.finds(CUT)
        before = self.doc.text()
        said = self.asked_for()
        first, second = self.doc.writes
        self.assertEqual(first, {"writeControl": {"writeMode": "SUGGEST", "requiredRevisionId": "r1"}, "requests": [
            {"insertText": {"location": {"index": 14, "tabId": "t.0"}, "text": "were"}},
            {"deleteContentRange": {"range": {"startIndex": 11, "endIndex": 14, "tabId": "t.0"}}}]})
        self.assertEqual(second["writeControl"], {"writeMode": "SUGGEST", "requiredRevisionId": "r2"})
        self.assertEqual(self.doc.text(), before)
        self.assertEqual(self.doc.text(accepted=True), before.replace("was cut", "were cut"))
        self.assertEqual(self.reasons(), [["Fritz: “Hours” is plural."]])
        self.assertIn("ON THE DOC NOW: (1) as a suggestion, with its reason beneath, and nothing else.", said)
        self.assertIn("The doc itself is as it was", said)
        self.assertIn(f"On “Evening hours” now: (1) as a suggestion, with its reason beneath. Nothing of the doc itself changes until you accept one."
                      f"\nhttps://docs.google.com/document/d/{DOC_ID}/edit", self.flags.beneath[0])
        self.assertEqual(self.flags.did, ["put 1 suggestion on “Evening hours”"])
        self.assertEqual(self.marks(), {DOC_ID: {"suggestions": ["suggestion.1"], "comments": []}})

    def test_it_is_written_with_the_key_for_that_and_read_with_the_other(self):
        self.finds(CUT)
        self.asked_for()
        self.assertEqual([one["refresh_token"] for one in self.keys], ["a-refresh", "writes"])
        self.assertEqual(self.keys[1], {"grant_type": "refresh_token", "refresh_token": "writes", "client_id": WRITES[0], "client_secret": WRITES[1]})
        self.assertEqual({one[2] for one in self.google.asked if one[0] == "POST" and one[1] != "/token"}, {"Bearer a-write-key"})

    def test_it_is_told_apart_where_the_words_stand(self):
        """A pair of two (an emoji) before it, a bold run, a cell, a footnote,
        another tab: each where Google counts it."""
        self.holds(tabs={
            "t.0": [para("😀 The hours was cut.", bold="hours"), table(["Item", "Cost"], ["Staff", "It cost to much."]), para("The end.")],
            "t.1": [para("They was glad.")]}, notes={"kix.1": [para("A note on the the roof.")]})
        self.doc.segments["t.0", ""][2]["characters"][-1:-1] = [_ref("kix.1")]
        # The name of each tab is a paragraph of his (1 and 7).
        self.finds(change(2, "hours was", "hours were"), change(4, "cost to much", "cost too much"), change(6, "the the", "the"),
                   change(8, "They was", "They were"))
        before = self.doc.text()
        self.asked_for()
        self.assertEqual(self.doc.text(), before)
        self.assertEqual(self.doc.text(accepted=True), before.replace("hours was", "hours were").replace("cost to ", "cost too ")
                         .replace("the the", "the").replace("They was", "They were"))
        self.assertEqual(len(self.doc.suggestions), 4)

    def test_an_emoji_before_it_in_the_same_run(self):
        self.holds(para("Well 😀😀 the hours was cut 😀 and they was late."))
        self.finds(change(1, "hours was", "hours were"), change(1, "they was", "they were"))
        self.asked_for()
        self.assertEqual(self.doc.text(accepted=True), "Well 😀😀 the hours were cut 😀 and they were late.\n")

    def test_something_unseen_within_the_words(self):
        """Google's sign for what isn't text, which he isn't shown."""
        self.holds(para("The hours \ue907was cut. They was late."))
        self.a_review([(0, 13, "The hours was", "The hours were", "No."), (19, 27, "They was", "They were", "No.")])
        made = google_docs_write._put(google_docs._KEPT[DOC_ID], [1, 2], None)
        self.assertEqual(made.left, {1: google_docs_write.NOT_WORDS})
        self.assertEqual(self.doc.text(accepted=True), "The hours \ue907was cut. They were late.\n")

    def test_many_in_a_paragraph_dont_move_one_another(self):
        self.holds(para("Their is a hour to much, and they was late agian on 3 May."))
        self.finds(change(1, "Their is", "There is"), change(1, "a hour", "an hour"), change(1, "to much", "too much"), change(1, "they was", "they were"),
                   change(1, "agian", "again"))
        self.asked_for()
        self.assertEqual(self.doc.text(accepted=True), "There is an hour too much, and they were late again on 3 May.\n")
        self.assertEqual(len(self.doc.suggestions), 5)
        self.assertEqual([len(one) for one in self.reasons()], [1] * 5)

    def test_two_that_touch_are_one_with_both_reasons(self):
        self.holds(para("We went their yesterday evening."))
        review = self.a_review([(8, 14, "their ", "there ", "A place."), (14, 23, "yesterday", "on Monday", "It was Monday.")])
        made = google_docs_write._put(review, [1, 2], None)
        self.assertEqual(self.doc.text(accepted=True), "We went there on Monday evening.\n")
        self.assertEqual(self.reasons(), [["Fritz: A place. It was Monday."]])
        self.assertEqual([one.numbers for one in made.put], [[1, 2]])
        self.assertEqual(google_docs_write._what(made), "(1) and (2) as a suggestion, with its reason beneath")

    def a_review(self, changes, **more):
        """One of the doc as it is, of these changes alone."""
        doc = google_docs.laid_out(self.doc._read({}))
        points = [google_docs.Point([1], reason, start, end, instead) for start, end, _, instead, reason in changes]
        for point, (start, end, old, *_) in zip(points, changes):
            assert doc.paragraphs[0].even[start:end] == old and point.change
        review = google_docs.Review(doc, "", [], points, 0, 0, 0, 0.0, **more)
        google_docs._keep(DOC_ID, review)
        return review

    def test_the_docs_own_quotes_and_dashes_and_spaces_stay(self):
        self.holds(para("“It’s a pity,” she said – it was\u00a0to late…"), para("‘Quite,’ said Ann."))
        self.finds(change(1, "\"It's a pity,\" she said - it was to late", "\"It's a great pity,\" she said - it was too late"),
                   change(2, "'Quite,' said", "'Quite so,' said"))
        self.asked_for()
        self.assertEqual(self.doc.text(accepted=True), "“It’s a great pity,” she said – it was\u00a0too late…\n‘Quite so,’ said Ann.\n")

    def test_new_quotes_are_as_the_doc_has_them(self):
        for had, new, comes in (("It’s late. He said no.", "He said, \"It isn't no.\"", "He said, “It isn’t no.”"),
                                ("It's late. He said no.", "He said, \"It isn't no.\"", "He said, \"It isn't no.\"")):
            with self.subTest(had):
                self.holds(para(had))
                self.finds(change(1, "He said no.", new))
                self.asked_for()
                self.assertTrue(self.doc.text(accepted=True).endswith(f" {comes}\n"), self.doc.text(accepted=True))

    def test_what_isnt_text_in_the_middle_isnt_written_over(self):
        self.holds(para(["We was told by ", {"person": {"personProperties": {"name": "Sam"}}}, " that it are so."]), para("They was here."))
        review = google_docs.Review(google_docs.laid_out(self.doc._read({})), "", [], [], 0, 0, 0, 0.0)
        p = review.doc.paragraphs[0]
        review.points = [google_docs.Point([1], "No.", 0, len(p.even), "We were told so."), google_docs.Point([2], "No.", 0, 8, "They were")]
        google_docs._keep(DOC_ID, review)
        made = google_docs_write._put(review, [1, 2], None)
        self.assertEqual(made.left, {1: google_docs_write.NOT_WORDS})
        self.assertEqual([one.numbers for one in made.put], [[2]])

    def test_somebodys_suggestion_is_let_be(self):
        """Their words and his would be one suggestion, under both names."""
        self.holds(para("The hours was cut in 2011. They was short."))
        self.finds(change(1, "hours was", "hours were"), change(1, "They was", "They were"))
        self.told_a_review()
        its = self.doc.suggested_by_somebody("was cut")
        said = self.mark()
        self.assertIn(f"Not (1): {google_docs_write.THEIRS}.", said)
        self.assertEqual(self.doc.suggestions[its]["replies"], [])
        self.assertEqual(len(self.doc.suggestions), 2)

    def test_and_so_is_one_right_beside_it(self):
        for theirs in (" cut in", "The "):
            with self.subTest(theirs):
                google_docs._KEPT.clear()
                self.holds(para("The hours was cut in 2011."))
                self.a_review([(4, 13, "hours was", "opening hours were", "No.")])
                self.doc.suggested_by_somebody(theirs)
                made = google_docs_write._put(google_docs._KEPT[DOC_ID], [1], None)
                self.assertEqual((made.put, made.left), ([], {1: google_docs_write.THEIRS}))

    def test_two_lines_of_a_cell_are_no_one_stretch(self):
        self.holds(table([[para("They was"), para("late.")]]))
        p = google_docs.laid_out(self.doc._read({})).paragraphs[0]
        self.assertIsNone(google_docs_write._range(p, 0, len(p.text)))
        self.a_review([(0, 8, "They was", "They were", "No.")])
        google_docs_write._put(google_docs._KEPT[DOC_ID], [1], None)
        self.assertEqual(self.doc.text(accepted=True), "They were\nlate.\n")

    def test_a_suggestion_on_a_paragraphs_end_is_let_be_too(self):
        """Nothing of it is in the paragraph's words, and his would go into
        it."""
        for theirs, mine, n in (("2011.\n", (18, 26, "in 2011.", "in 2012."), 1), ("The hours was cut in 2011.\n", (0, 8, "The roof", "Our roof"), 2)):
            with self.subTest(theirs):
                google_docs._KEPT.clear()
                self.holds(para(HOURS), para("The roof was mended."))
                doc = google_docs.laid_out(self.doc._read({}))
                review = google_docs.Review(doc, "", [], [google_docs.Point([n], "No.", mine[0], mine[1], mine[3])], 0, 0, 0, 0.0)
                google_docs._keep(DOC_ID, review)
                self.doc.suggested_by_somebody(theirs if n == 2 else "\n")
                made = google_docs_write._put(review, [1], None)
                self.assertEqual(made.put, [])
                self.assertIn(made.left[1], (google_docs_write.THEIRS, google_docs_write.CHANGED))
                self.assertEqual(self.doc.writes, [])

    def test_nor_are_words_that_somebody_would_add_among_them(self):
        self.finds(CUT)                 # "was", as "were"
        self.told_a_review()
        self.doc.put_in_by_somebody("hours wa", "x")
        self.assertIn(f"Not (1): {google_docs_write.THEIRS}", self.mark())

    def test_but_beside_them_they_are_let_be(self):
        self.finds(CUT)
        self.told_a_review()
        self.doc.put_in_by_somebody("hours", " here")
        self.assertIn("ON THE DOC NOW: (1)", self.mark())
        self.assertEqual(self.doc.text(accepted=True).splitlines()[0], "The hours here were cut in 2011.")

    def test_what_still_waits_for_an_answer(self):
        given = {"suggestions": [{"suggestionId": "a", "status": "OPEN"}, {"suggestionId": "b", "status": "REJECTED"}, {"suggestionId": "c"}],
                 "comments": [{"commentId": "d", "status": "RESOLVED", "headPost": {"content": "Gone."}}, {"commentId": "e", "headPost": {"content": "Here."}}]}
        self.assertEqual(google_docs_write._his_open(given), ({"a", "c", "e"}, {"Here."}))

    def test_where_suggestions_wait(self):
        self.holds(table(["Item", "Cost"]), para("The end."), notes={"kix.1": [para("A note.")]})
        self.doc.suggested_by_somebody("Cost")
        self.doc.suggested_by_somebody("note.\n")
        self.assertEqual(google_docs_write._waiting(self.doc._read({})), {("t.0", ""): [(10, 14)], ("t.0", "kix.1"): [(2, 8)]})

    def test_a_line_break_in_the_words(self):
        """It is " / " as he has them, and would be written so, or lost."""
        self.holds(para("We met in\vMay. They was late."))
        self.a_review([(7, 15, "in / May", "in May", "No."), (17, 25, "They was", "They were", "No.")])
        made = google_docs_write._put(google_docs._KEPT[DOC_ID], [1, 2], None)
        self.assertEqual(made.left, {1: google_docs_write.NOT_WORDS})
        self.assertEqual(self.doc.text(accepted=True), "We met in\vMay. They were late.\n")

    def test_a_dash_or_an_ellipsis_within_a_word_he_changes(self):
        for had, new, comes in (("He was tired—to tired to go.", "He was tired-too tired to go.", "He was tired—too tired to go."),
                                ("She waited—agian.", "She waited-again.", "She waited—again."), ("The hours…was cut.", "The hours...were cut.", "The hours…were cut."),
                                ("Wait… what?", "Wait.. what?", "Wait.. what?"), ("Wait.… what?", "Wait... what?", "Wait... what?")):
            with self.subTest(had):
                self.holds(para(had))
                p = google_docs.laid_out(self.doc._read({})).paragraphs[0]
                self.assertEqual(google_docs_write._as_written(p, 0, len(p.even), new, False), comes)

    def test_the_same_words_in_another_tab(self):
        same = [para("They was late."), para("It rained.")]
        self.holds(tabs={"t.0": same, "t.1": [para("They was late."), para("It rained.")]})
        doc = google_docs.laid_out(self.doc._read({}))
        alone = google_docs.Doc(doc.title, [p for p in doc.paragraphs if p.tab == "t.1"], "Tab t.1")
        review = google_docs.Review(alone, "", [], [google_docs.Point([2], "No.", 0, 8, "They were")], 0, 0, 0, 0.0)
        google_docs._keep(DOC_ID, review)
        for p in self.doc.segments["t.1", ""][:1]:
            p["characters"][0].c = "W"
        self.doc.revision += 1
        made = google_docs_write._put(review, [1], None)
        self.assertEqual((made.put, made.left), ([], {1: google_docs_write.CHANGED}))

    def test_one_they_refused_may_go_on_again(self):
        self.finds(CUT, change(2, "mended", "repaired"))
        self.asked_for()
        self.doc.refuse("suggestion.1" if "suggestion.1" in self.doc.suggestions else next(iter(self.doc.suggestions)))
        n = next(n for n, its in google_docs._KEPT[DOC_ID].on_it.items() if its not in self.doc.suggestions)
        self.assertIn(f"ON THE DOC NOW: ({n})", self.mark(f"Put {n} back on the doc", numbers=[n]))
        self.assertEqual(len(self.doc.suggestions), 2)

    def test_a_remark_isnt_put_there_twice_after_a_second_review(self):
        self.finds(problems=[wrong("It never says what it costs.", 2)])
        self.told_a_review()
        self.mark("Add 1", numbers=[1])
        self.told_a_review()
        self.assertIn(f"Not (1): {google_docs_write.ALREADY}.", self.mark("Add 1", numbers=[1]))
        self.assertEqual(len(self.doc.comments), 1)

    def test_a_range_is_of_the_docs_own_words_from_end_to_end(self):
        self.holds(para("It was late."))
        self.doc.segments["t.0", ""][0]["characters"][-1:-1] = [_ref("kix.1")]
        p = google_docs.laid_out(self.doc._read({})).paragraphs[0]
        self.assertEqual(p.text, "It was late.⟦note 1⟧")
        self.assertEqual(google_docs_write._range(p, 7, 12), {"startIndex": 8, "endIndex": 13, "tabId": "t.0"})
        self.assertIsNone(google_docs_write._range(p, 7, 14))
        self.assertIsNone(google_docs_write._range(p, 12, 14))

    def test_a_paragraph_that_has_changed_since_is_left_and_the_rest_is_found_where_it_is_now(self):
        self.finds(CUT, change(2, "mended", "repaired"))
        self.told_a_review()
        self.doc.type("The hours was", "A new beginning, and the hours was")
        said = self.mark()
        self.assertIn("ON THE DOC NOW: (2)", said)
        self.assertIn(f"Not (1): {google_docs_write.CHANGED}.", said)
        self.assertIn("was repaired in 2022", self.doc.text(accepted=True))

    def test_it_is_worked_out_anew_where_somebody_types_meanwhile(self):
        self.finds(change(2, "mended", "repaired"))
        self.doc.before_write = lambda: self.doc.type("The hours was", "As we all know, the hours was")
        said = self.asked_for()
        self.assertIn("ON THE DOC NOW: (1)", said)
        self.assertIn("The doc itself is as it was", said)
        self.assertEqual(self.doc.text(accepted=True), "As we all know, the hours was cut in 2011.\nThe roof was repaired in 2022, at a cost of £2,600.\n")
        self.assertEqual(len([one for one in self.doc.writes if "insertText" in one["requests"][0]]), 2)

    def test_and_he_gives_up_where_they_go_on(self):
        self.finds(CUT)
        self.told_a_review()
        typing = iter(range(99))

        def types():
            self.doc.type("The roof", "The roof" if next(typing) % 2 else "The  roof".replace("  ", " "))
            self.doc.before_write = types
        self.doc.before_write = types
        self.assertEqual(self.wont(), google_docs_write.BUSY)
        self.assertEqual(len(self.doc.writes), google_docs_write.TRIES)
        self.assertEqual(self.doc.suggestions, {})

    def test_typing_between_his_two_looks_at_it(self):
        """The doc as it is, and as it would be with all refused, are to be of
        one revision."""
        self.finds(CUT)
        self.told_a_review()
        read, n = self.doc._read, iter(range(99))

        def reads(asked):
            found = read(asked)
            if next(n) == 0:
                self.doc.type("The roof", "Our roof")
            return found
        with patch.object(self.doc, "_read", reads):
            said = self.mark()
        self.assertIn("The doc itself is as it was", said)
        self.assertEqual([one["writeControl"]["requiredRevisionId"] for one in self.doc.writes], ["r2", "r3"])

    def test_remarks_go_on_only_by_their_numbers_and_as_comments(self):
        self.finds(CUT, problems=[wrong("It never says what it costs.", 2, advice="Name a figure.")])
        self.asked_for()
        self.assertEqual((len(self.doc.suggestions), self.doc.comments), (1, {}))
        number = next(n for n, point in enumerate(google_docs._KEPT[DOC_ID].points, 1) if not point.change)
        said = self.mark(f"Add {number} as well", numbers=[number, number])
        self.assertIn(f"ON THE DOC NOW: ({number}) as a comment, and nothing else.", said)
        self.assertEqual(self.margin(), ["Fritz: It never says what it costs. Name a figure."])
        self.assertEqual(next(iter(self.doc.comments.values()))["plainTextQuote"], "The roof was mended in 2022, at a cost of £2,600.")
        self.assertEqual(len(self.doc.writes), 3, "a comment has no reason beneath it")
        self.assertEqual(self.flags.did, ["put 1 comment on “Evening hours”"])

    def test_a_change_without_words_is_a_comment_on_its_words(self):
        review = self.a_review([(4, 9, "hours", None, "Which hours?")])
        said = google_docs_write._put(review, [1], None)
        self.assertEqual([one.instead for one in said.put], [None])
        self.assertEqual(next(iter(self.doc.comments.values()))["plainTextQuote"], "hours")

    def test_words_to_be_taken_out(self):
        self.holds(para("It was was late."))
        self.a_review([(6, 10, " was", "", "Twice.")])
        google_docs_write._put(google_docs._KEPT[DOC_ID], [1], None)
        self.assertEqual([list(one) for one in self.doc.writes[0]["requests"]], [["deleteContentRange"]])
        self.assertEqual(self.doc.text(accepted=True), "It was late.\n")

    def test_what_is_there_isnt_put_there_twice(self):
        self.finds(CUT, change(2, "mended", "repaired"))
        self.asked_for()
        said = self.mark("Put 1 on the doc", numbers=[1])
        self.assertIn(f"Not (1): {google_docs_write.ALREADY}. {google_docs_write.TELL_NOT}", said)
        self.assertEqual(len(self.doc.suggestions), 2)
        self.assertEqual(self.flags.did, [])


def _ref(note):
    return StandInCharacter("\ue907", thing={"footnoteReference": {"footnoteId": note, "footnoteNumber": "1"}})


from google_doc_stand_in import _Character as StandInCharacter  # noqa: E402


class HisWordsThere(unittest.TestCase):
    def test_they_say_whose_they_are_and_notify_nobody(self):
        for said, comes in (
                ("Ask +sam@example.com or @Sam.", "Fritz: Ask [an address] or (at)Sam."),
                ("It is *not* `so`, nor ~that~.", "Fritz: It is not so, nor that."),
                ("3 * 4 = 12, and 3*4 too", "Fritz: 3 × 4 = 12, and 3 × 4 too"),
                ("_Dune_ and a_name and __x__", "Fritz: Dune and a_name and x"),
                ("Two\nlines\t here", "Fritz: Two lines here")):
            with self.subTest(said):
                self.assertEqual(google_docs_write._from_him(said), comes)

    def test_they_fit(self):
        for said in ("word " * 900, "вода " * 900, "вода " * 300, "x" * 5000):
            made = google_docs_write._from_him(said)
            self.assertLessEqual(len(made.encode()), 2000)
            self.assertTrue(made.endswith("…"))


class Afterwards(_Writing):
    """What he tells of it is what Google shows."""

    def test_its_own_words_changed(self):
        """As Google says can happen: a suggestion that is none."""
        self.finds(CUT)
        self.doc.lands = True
        with self.assertLogs("google_docs_write", "ERROR"):
            said = self.asked_for()
        self.assertTrue(said.find("FIRST OF ALL tell them this: words of the doc's own have changed") >= 0)
        self.assertIn("The hours were cut in 2011.", said)
        self.assertNotIn("The doc itself is as it was", said)
        self.assertEqual(self.flags.doc_changed, google_docs_write.CHANGED_TOLD.format(at=" at “The hours were cut in 2011.”"))
        self.assertEqual(self.flags.did, ["put 1 suggestion on “Evening hours”, and words of its own changed, which they shouldn't have, at "
                                          "“The hours were cut in 2011.”"])
        self.assertNotIn("Nothing of the doc itself changes", self.flags.beneath[0])
        self.assertEqual(len(self.doc.writes), 2, "and nothing is mended")

    def test_somebody_typed_since(self):
        self.finds(CUT)
        self.doc.after_write = lambda: self.doc.type("The roof", "Our roof")
        said = self.asked_for()
        self.assertIn("couldn't be seen, as somebody has typed in it since", said)
        self.assertNotIn("FIRST OF ALL", said)
        self.assertEqual(self.reasons(), [["Fritz: “Hours” is plural."]], "the reasons don't depend on where anything is")

    def test_google_saves_not_all(self):
        self.finds(CUT)
        self.doc.saves = "SOME_FAILED"
        said = self.asked_for()
        self.assertIn("Google couldn't save all that you put there", said)
        self.assertIn("Google couldn't save all of it.", self.flags.beneath[0])

    def test_the_reasons_are_refused(self):
        self.finds(CUT)
        with patch.object(self.doc, "_addCommentReply", side_effect=AssertionErrorAsRefusal):
            said = self.asked_for()
        self.assertIn("ON THE DOC NOW: (1) as a suggestion, and nothing else. ", said)
        self.assertIn("The reasons couldn't be put beneath the suggestions", said)
        self.assertEqual(len(self.doc.suggestions), 1)

    def test_an_answer_that_was_lost(self):
        """It was written: he looks, tells how many, and can take them back.
        Not one that was there, nor somebody else's."""
        self.holds(para(HOURS), para("The roof was mended in 2022, at a cost of £2,600."), para("An older one is here."), para("And one of Sam's."))
        self.doc._insertText({"location": {"index": 75}, "text": "x"})
        self.finds(CUT, change(2, "mended", "repaired"))
        answers, older = self.google.given, list(self.doc.suggestions)

        def lost(method, path, body):
            status, said = answers(method, path, body)
            if method == "POST":
                older.append(self.doc.suggested_by_somebody("Sam's"))
            return (502, {}) if method == "POST" else (status, said)
        self.google.given = lost
        said = self.asked_for()
        self.assertIn("Google's answer was lost on its way, but the doc shows 2 new ones of yours.", said)
        self.assertIn("On “Evening hours” now: 2 new ones of mine.", self.flags.beneath[0])
        self.assertEqual(len(self.doc.writes), 1, "and isn't sent again")
        self.assertEqual(len(older), 2)
        self.assertEqual(self.marks()[DOC_ID]["suggestions"], [one for one in self.doc.suggestions if one not in older])

    def lost(self, typed=None):
        """Google does what he sends, and its answer never comes."""
        answers = self.google.given

        def given(method, path, body):
            status, said = answers(method, path, body)
            if method == "POST" and typed:
                typed()
            return (502, {}) if method == "POST" else (status, said)
        self.google.given = given

    def test_lost_where_others_read(self):
        self.finds(CUT)
        self.lost()
        said = self.asked_for(private=False)
        self.assertIn("the doc shows 1 new one of yours", said)
        self.assertNotIn("Nothing was written on the doc", said)
        self.assertEqual(self.flags.did, ["put 1 of my suggestions and comments on the doc"])

    def test_lost_and_its_own_words_changed(self):
        self.finds(CUT)
        self.doc.lands = True
        self.lost()
        self.assertIn("Whether the doc's own words are all as they were couldn't be seen", self.asked_for())

    def test_lost_with_none_there_and_somebody_typing(self):
        self.finds(CUT)
        answers = self.google.given

        def given(method, path, body):
            if method == "POST":
                self.doc.type("The roof", "Our roof")
                return 502, {}
            return answers(method, path, body)
        self.google.given = given
        said = self.asked_for()
        self.assertIn(google_docs_write.UNSURE, said)
        self.assertNotIn(google_docs_write.TELL_NOT, said)
        self.assertTrue(self.flags.marked)

    def test_lost_and_a_comment_of_their_own_made_meanwhile(self):
        self.finds(CUT)
        self.lost(lambda: self.doc._insertComment({"range": {"startIndex": 1, "endIndex": 4}, "content": "My own."}))
        self.asked_for()
        self.assertEqual(self.marks()[DOC_ID]["comments"], [])

    def test_lost_and_a_suggestion_of_their_own_made_meanwhile(self):
        """Which is his can't be told, and theirs isn't for him to take
        off."""
        def theirs():
            self.doc.suggestions[self.doc.suggested_by_somebody("The roof")]["headPost"]["author"]["me"] = True
        self.finds(CUT)
        self.lost(theirs)
        self.assertIn("the doc shows 1 new one of yours", self.asked_for())
        self.assertEqual(google_docs_write._marks(), {})

    def test_its_own_words_arent_told_where_others_read(self):
        self.finds(CUT)
        self.doc.lands = True
        said = self.asked_for(private=False)
        self.assertEqual(self.flags.doc_changed, google_docs_write.CHANGED_TOLD.format(at=""))
        for one in (said, *self.flags.did):
            self.assertIn("words of", one)
            self.assertNotIn("hours were", one)

    def test_or_it_never_was(self):
        self.finds(CUT)
        answers = self.google.given
        self.google.given = lambda method, path, body: (503, {}) if method == "POST" else answers(method, path, body)
        said = self.asked_for()
        self.assertIn(google_docs_write._NONE_OF_IT, said)
        self.assertNotIn("ON THE DOC NOW", said)
        self.assertNotIn("On “", self.flags.beneath[0].split("\n\n")[-1])

    def test_nor_can_it_be_told(self):
        self.finds(CUT)
        self.told_a_review()
        answers, gone = self.google.given, []

        def lost(method, path, body):
            if method == "POST" or gone:
                gone.append(True)
                return 503, {}
            return answers(method, path, body)
        self.google.given = lost
        self.assertEqual(self.wont(), google_docs_write.UNSURE)
        self.assertTrue(self.flags.marked, "it may be there")

    def test_google_refuses_it(self):
        self.finds(CUT)
        self.told_a_review()
        with patch.object(self.doc, "_insertText", side_effect=AssertionErrorAsRefusal):
            self.assertEqual(self.wont(), google_docs_write.TROUBLE.format(status=400))
        self.assertEqual(self.doc.suggestions, {})
        self.assertFalse(os.path.exists(google_docs_key.marks_file()))

    def test_a_doc_they_may_only_read(self):
        self.finds(CUT)
        self.doc.editable = False
        answers = self.google.given

        # Their reading sign-in is given the doc as it is, without suggestions.
        def reads(method, path, body):
            return answers(method, path, body) if "suggestionsViewMode" in path or method == "POST" else answers(
                method, "/v1/x?suggestionsViewMode=PREVIEW_WITHOUT_SUGGESTIONS", body)
        self.google.given = reads
        said = self.asked_for()
        self.assertIn(google_docs_write.NOT_THEIRS_TO_EDIT, said)
        self.assertEqual(self.doc.writes, [])
        self.assertIn("Nothing of it is on the doc.", self.flags.beneath[0])


from google_doc_stand_in import Refused  # noqa: E402

AssertionErrorAsRefusal = Refused("no")


class WhenHeMay(_Writing):
    def nothing_written(self):
        self.assertEqual(self.doc.writes, [])

    def test_only_what_they_ask_goes_on_a_doc_just_gone_through(self):
        self.finds(CUT)
        for words in (f"Review {LINK}", f"What do you make of {LINK}?", "Suggest it on my doc", f"Suggest it on {LINK.replace('1Ab', '2Ab')}",
                      "What do you think of Evening hours?"):
            with self.subTest(words):
                google_docs._KEPT.clear()
                said = self.asked_for(words)
                self.nothing_written()
                self.assertIn("Nothing was written on the doc. You can put your changes of wording on it", said)
                self.assertNotIn("ON THE DOC NOW", said)

    def test_nor_where_his_model_didnt_say_so(self):
        self.finds(CUT)
        flags = self.turn()
        flags.their_words = f"Suggest it on {LINK}"
        self.assertIn("You can put your changes of wording on it", self.review(flags=flags))
        self.nothing_written()

    def test_named_by_its_whole_title(self):
        self.finds(CUT)
        self.google.has_alone("Evening hours")
        found = self.google.files
        self.google.files = lambda path: (200, {"shared": False}) if "shared" in path else found(path)
        self.google.given = lambda *asked: self.doc(*asked)
        said = self.asked_for("Put your suggestions on “Evening Hours”, please", document="Evening Hours")
        self.assertIn("ON THE DOC NOW", said)

    def test_what_a_link_or_a_title_says_is_no_asking(self):
        for words, title, asks in ((f"Review {LINK}", "", False), (f"Edit {LINK}", "", True), ("Review “My marks: on the edge”", "My marks - on the edge", False),
                                   ("Mark up “My marks: on the edge”", "My marks - on the edge", True), (f"docs.google.com/document/d/{DOC_ID}/edit", "", False)):
            with self.subTest(words):
                self.assertIs(google_docs_write._asks_for(words, title), asks)
        self.assertFalse(google_docs_write._asks_for(LINK, of_a_list=True))

    def test_part_of_a_title_wont_do(self):
        self.assertTrue(google_docs_write._names("put them on evening hours", DOC_ID, "Evening hours"))
        self.assertFalse(google_docs_write._names("put them on the hours one", DOC_ID, "Evening hours"))
        self.assertFalse(google_docs_write._names("put them on it", DOC_ID, ""))

    def test_where_others_see_it_he_asks_first(self):
        self.finds(CUT)
        for answer in ((200, {"shared": True}), (200, {}), (404, {}), (500, {})):
            with self.subTest(answer):
                google_docs._KEPT.clear()
                self.google.files = answer
                said = self.asked_for()
                self.nothing_written()
                self.assertIn(google_docs_write.ASK_FIRST, said)
                self.assertIn(google_docs_write.TO_OTHERS, self.flags.beneath[0])
        self.assertIn("ON THE DOC NOW", self.mark("Yes, do"))

    def test_where_others_were_let_in_since_he_asks_too(self):
        self.finds(CUT)
        self.told_a_review()
        self.google.files = (200, {"shared": True})
        self.assertEqual(self.mark(), google_docs_write.ASK_FIRST)
        self.assertEqual(self.flags.beneath, [google_docs_write.TO_OTHERS])
        self.assertEqual(self.wont(flags=self.flags), google_docs_write.NOT_TOLD_YET, "nor at a second go")
        self.nothing_written()
        self.assertIn("ON THE DOC NOW", self.mark())

    def test_a_list_told_elsewhere_shown_here_and_put_on_in_one_turn(self):
        self.finds(CUT)
        self.told_a_review(private=False, thread="a-channel")
        flags = self.turn()
        flags.their_words = "Put your suggestions on the doc"
        self.review(google_docs.LAST_ONE, flags=flags, show_again=True)
        self.assertEqual(self.wont("Put your suggestions on the doc", flags=flags), google_docs_write.NOT_TOLD_YET)
        self.nothing_written()
        self.assertIn("ON THE DOC NOW", self.mark())

    def another(self, doc_id, title, thread, *changes):
        """A review of another doc, told in that conversation."""
        doc = google_docs.Doc(title, [google_docs.Paragraph("They was late.")], "")
        review = google_docs.Review(doc, "", [], [google_docs.Point([1], "No.", 0, 8, "They were")], 0, 0, 0, google_docs.time.monotonic())
        review.told_in.add(thread)
        google_docs._keep(doc_id, review)
        return review

    def test_which_doc_they_mean(self):
        ann, bob = self.another("a" * 30, "Letter to Ann", "a-thread"), self.another("b" * 30, "Letter to Bob", "a-thread")
        cv, desk = self.another("c" * 30, "My CV", "a-thread"), self.another("d" * 30, "Budget", "the-desk")
        bob.on_it = {1: "x"}
        desk.on_it = {1: "y"}
        meant = google_docs_write._meant
        for said, review in (("Letter to Ann", ann), ("letter to bob", bob), ("My CV", cv), ("Letter", None), ("the budget", desk), ("d" * 30, desk), ("Nothing such", None),
                             (google_docs.LAST_ONE, cv)):
            with self.subTest(said):
                self.assertIs(meant(said, "a-thread"), review)
        self.assertIs(meant(google_docs.LAST_ONE, "a-thread", there=True), bob)
        self.assertIs(meant(google_docs.LAST_ONE, "the-desk"), desk)
        self.assertIsNone(meant(google_docs.LAST_ONE, "another"))

    def test_or_of_titles_alike(self):
        here, ann = self.another("a" * 30, "Notes", "a-thread"), self.another("b" * 30, "Letter to Ann", "a-thread")
        self.another("c" * 30, "Notes", "the-desk")
        smith = self.another("d" * 30, "Letter to Ann Smith", "the-desk")
        for said, review in (("notes", here), ("Letter to Ann", ann), ("Letter to Ann Smith", smith)):
            with self.subTest(said):
                self.assertIs(google_docs_write._meant(said, "a-thread"), review)

    def test_a_number_of_the_last_list_isnt_one_of_this(self):
        """"Put only 1 on it", with a link: a new review has numbers of its
        own."""
        self.finds(CUT, change(2, "mended", "repaired"))
        self.told_a_review()
        said = self.asked_for(f"Put only 1 on {LINK}")
        self.nothing_written()
        self.assertIn("You can put your changes of wording on it", said)

    def test_but_of_a_list_told_elsewhere_it_is_none(self):
        self.finds(CUT)
        self.told_a_review(thread="the-desk")
        self.assertIn("ON THE DOC NOW", self.asked_for(f"Put your first thoughts on {LINK}"))

    def test_numbers_they_named_and_he_left_out(self):
        self.finds(CUT, change(2, "mended", "repaired"))
        self.told_a_review()
        for words in ("Put 1 on the doc", "All but 2, please", "Yes, except the second"):
            with self.subTest(words):
                self.assertIn(google_docs_write.WHICH_ONE.split("\n")[0], self.mark(words))
        self.nothing_written()

    def test_what_he_did_stands_where_a_second_call_fails(self):
        self.finds(CUT)
        self.told_a_review()
        with patch.object(google_docs_write, "_put", side_effect=self.marked_then_busy):
            self.assertEqual(self.wont(), google_docs_write.BUSY)
        self.assertTrue(self.flags.marked)

    def marked_then_busy(self, *args):
        self.flags.marked = True        # the other call of the same step
        raise ValueError(google_docs_write.BUSY)

    def test_asked_for_and_taken_as_for_here_alone_they_are_told_so(self):
        self.finds(CUT)
        for words, private, told in ((f"Suggest edits on {LINK}", True, True), (f"Suggest edits on {LINK}", False, False), (f"Review {LINK}", True, False)):
            with self.subTest(words, private=private):
                flags = self.turn()
                flags.their_words = words
                self.review(flags=flags, private=private)
                self.assertIs(google_docs_write.NOT_YET in "\n".join(flags.beneath or ()), told)
        self.nothing_written()

    def test_a_message_of_his_marks(self):
        """What he says to it waits until it is seen to be so."""
        here = {"private": True, "thread_id": "a-thread"}
        of = google_docs_write.of_his_marks
        self.assertFalse(of(here, "Put them on please"), "of none that he told")
        self.finds(CUT)
        self.told_a_review()
        google_docs_write._remember(DOC_ID, ["x"], [])
        for words, is_one in (("Yes please", True), ("Did you put it on the doc?", True), ("Is it on there?", True), ("Take them off", True),
                              ("Which one matters most?", False), ("What is 12 times 14?", False), ("What do you think of it?", False)):
            with self.subTest(words):
                self.assertIs(of(here, words), is_one)
                self.assertFalse(of({**here, "private": False}, words))
                with patch.object(fritz_utils, "GOOGLE_DOCS_SUGGEST", False):
                    self.assertFalse(of(here, words))

    def test_by_their_yes_in_the_next_turn(self):
        self.finds(CUT)
        said = self.told_a_review()
        self.nothing_written()
        self.assertIn(google_docs_write.OFFER.format(what=google_docs_write.OFFER_CHANGES), said)
        self.assertIn("ON THE DOC NOW", self.mark("yes please"))
        self.assertIn("On “Evening hours” now", self.flags.beneath[0])

    def test_not_in_the_turn_of_the_review(self):
        self.finds(CUT)
        self.told_a_review()
        flags = self.turn()
        flags.their_words = f"Review {LINK}, please"
        google_docs._KEPT.clear()
        self.review(flags=flags)
        self.assertEqual(self.wont("Review it and put your edits on it", flags=flags), google_docs_write.NOT_TOLD_YET)
        self.nothing_written()

    def test_not_what_they_didnt_ask_for(self):
        self.finds(CUT)
        self.told_a_review()
        for words in ("Thanks, that helps", "What is the capital of Peru?", "Why?", ""):
            with self.subTest(words):
                self.assertEqual(self.wont(words), google_docs_write.NOT_ASKED)
        self.assertEqual(self.wont("Put them on the doc", take_back=True), google_docs_write.NOT_ASKED)
        self.nothing_written()

    def test_nor_on_a_reminder_nor_after_the_web(self):
        self.finds(CUT)
        self.told_a_review()
        self.assertEqual(self.wont(surface="scheduler"), google_docs_write.NOT_BY_A_REMINDER)
        flags = self.turn()
        flags.read_the_web = flags.looked_up = True
        self.wont(flags=flags)
        self.nothing_written()

    def test_nor_from_a_list_told_elsewhere(self):
        self.finds(CUT)
        self.told_a_review()
        self.assertEqual(self.wont(thread="another"), google_docs_write.NOT_TOLD_HERE)
        google_docs._KEPT.clear()
        self.told_a_review(private=False, thread="a-channel")
        self.assertEqual(self.wont(thread="a-channel", private=False), google_docs_write.NOT_TOLD_HERE)
        self.nothing_written()

    def test_one_that_they_describe_isnt_every_change(self):
        self.finds(CUT, change(2, "mended", "repaired"))
        self.told_a_review()
        self.assertRegex(self.mark("Put the one about the roof on the doc"), r"\n\(2\) “.*mended")
        self.nothing_written()
        self.assertIn("ON THE DOC NOW: (2)", self.mark("Put the one about the roof on the doc", flags=self.flags, numbers=[2]))
        self.assertIn("ON THE DOC NOW: (1)", self.mark("Put the other one on too"), "there is but one left")

    def test_once_in_a_message(self):
        self.finds(CUT, change(2, "mended", "repaired"))
        self.told_a_review()
        self.mark("Put 1 on it", numbers=[1])
        self.assertEqual(self.wont("Put 1 on it", flags=self.flags, numbers=[2]), google_docs_write.ONCE_A_TURN)
        self.assertEqual(len(self.doc.suggestions), 1)

    def test_no_such_review_nor_point(self):
        self.assertEqual(self.wont(), google_docs_write.NONE_KEPT)
        self.finds(CUT)
        self.told_a_review()
        self.assertEqual(self.wont(document="The Lighthouse"), google_docs_write.NONE_KEPT)
        for number in (0, 2, -1):
            self.assertIn(f"there is no point {number}", self.wont(numbers=[number]))
        self.nothing_written()

    def test_remarks_alone_arent_put_there_unnamed(self):
        self.finds(problems=[wrong("It never says what it costs.", 2)])
        said = self.told_a_review()
        self.assertIn(google_docs_write.OFFER.format(what=google_docs_write.OFFER_REMARKS), said)
        self.assertEqual(self.wont(), google_docs_write.NO_WORDS_FOR_IT)
        self.nothing_written()

    def test_he_hasnt_been_let(self):
        self.finds(CUT)
        google_docs_key.forget()
        self.assertIn(google_docs_write.NO_KEY, self.asked_for())
        self.assertEqual(self.wont(), google_docs_write.NO_KEY)
        self.nothing_written()

    def test_or_google_has_done_with_it(self):
        self.finds(CUT)
        self.google.token = lambda body: (400, {"error": "invalid_grant"}) if "writes" in body else self.key_for(body)
        self.assertIn(google_docs_write.NO_KEY, self.asked_for())
        self.assertTrue(google_mcp.signed_in(), "his reading goes on")

    def test_a_key_taken_back_within_its_hour(self):
        self.finds(CUT)
        self.told_a_review()
        answers, refused = self.google.given, []

        def once(method, path, body):
            if not refused:
                refused.append(path)
                return 401, {"error": {"code": 401, "status": "UNAUTHENTICATED", "message": "no"}}
            return answers(method, path, body)
        self.google.given = once
        self.assertIn("ON THE DOC NOW", self.mark())
        self.assertEqual([one["refresh_token"] for one in self.keys].count("writes"), 2)

    def test_stopped(self):
        self.finds(CUT)
        self.told_a_review()
        stop = threading.Event()
        stop.set()
        self.assertEqual(self.wont(cancel=stop), google_docs_write.STOPPED)
        self.nothing_written()

    def test_in_public_nothing_is_offered(self):
        self.finds(CUT)
        said = self.told_a_review(private=False)
        self.assertNotIn(google_docs_write.TOOL, said)
        self.assertIn("Nothing was written on the doc.", said)
        google_docs._KEPT.clear()
        self.assertIn("ON THE DOC NOW: (1)", self.asked_for(private=False))

    def test_without_the_setting_there_is_no_such_thing(self):
        self.assertIn("on_the_doc", google_docs.make_tool().args)
        self.load()
        self.assertIn(google_docs_write.TOOL, google_mcp.tools())
        with patch.object(fritz_utils, "GOOGLE_DOCS_SUGGEST", False):
            self.load()
            self.assertNotIn(google_docs_write.TOOL, google_mcp.tools())
            self.assertNotIn("on_the_doc", google_docs.make_tool().args)
            self.assertIn(google_docs.NOT_ON_IT, self.told_a_review())


class TakingBack(_Writing):
    def both_kinds(self):
        self.finds(CUT, problems=[wrong("It never says what it costs.", 2)])
        self.told_a_review()
        self.mark("Put 1 and 2 on it", numbers=[1, 2])
        self.assertEqual((len(self.doc.suggestions), len(self.doc.comments)), (1, 1))

    def test_all_of_his_and_nobody_elses(self):
        self.both_kinds()
        theirs, before = self.doc.suggested_by_somebody("mended"), self.doc.text()
        said = self.mark("Take them off again", take_back=True)
        self.assertEqual((list(self.doc.suggestions), self.doc.comments), ([theirs], {}))
        self.assertEqual(self.doc.text(), before)
        self.assertIn("TAKEN OFF THE DOC: (1) and (2), 2 of your suggestions and comments, and nothing else.", said)
        self.assertEqual(self.flags.beneath, ["Taken off the doc: (1) and (2)."])
        self.assertEqual(self.flags.did, ["taken 2 of my suggestions and comments off the doc"])
        self.assertIn("ON THE DOC NOW: (1)", self.mark("Put 1 back on", numbers=[1]), "and they can go on once more")

    def test_one_of_them_by_its_number(self):
        self.both_kinds()
        self.assertEqual(self.wont("Take 3 off", take_back=True, numbers=[3]), google_docs_write.NOT_THERE_YET.format(points="(3)"))
        self.mark("Take the second off", take_back=True, numbers=[2])
        self.assertEqual((len(self.doc.suggestions), len(self.doc.comments)), (0, 1))
        self.assertEqual(self.flags.beneath, ["Taken off the doc: (2)."])
        self.assertIn("ON THE DOC NOW: (2) as a suggestion", self.mark("Put 2 back", numbers=[2]))
        self.assertEqual(list(google_docs._KEPT[DOC_ID].on_it), [1, 2])

    def test_one_that_they_describe_isnt_all_of_them(self):
        """He took six off, asked to take off one that wasn't there."""
        self.both_kinds()
        said = self.mark("Take the one about the hours off", take_back=True)
        self.assertTrue(said.startswith(google_docs_write.WHICH_ONE.split("\n")[0]))
        self.assertRegex(said, r"\n\(2\) “.*hours was")
        self.assertEqual((len(self.doc.suggestions), len(self.doc.comments)), (1, 1))
        self.assertIn("(2)", self.mark("Take the one about the hours off", flags=self.flags, take_back=True, numbers=[2]))
        self.assertEqual((len(self.doc.suggestions), len(self.doc.comments)), (0, 1))
        # And once he can't tell them apart.
        google_docs._KEPT.clear()
        self.assertEqual(self.wont("Take 2 off", take_back=True, numbers=[2], document=LINK), google_docs_write.CANT_TELL)

    def test_one_by_what_it_is_about_is_that_one(self):
        """Asked for the one about the strap, his model took another off, and
        said that the strap's was gone."""
        self.finds(CUT, change(2, "mended", "repaired", why="A plainer word."))
        self.asked_for()
        self.assertEqual(len(self.doc.suggestions), 2)
        for words in ("Take the one about the strap off", "Take the strap one off please", "Remove the comment on the strap"):
            for numbers in ([2], [1, 2]):
                with self.subTest(words, numbers=numbers):
                    said = self.mark(words, take_back=True, numbers=numbers)
                    self.assertIn(f"They mean the one about “strap”, and {google_docs_write._listed(numbers)} says nothing of that.", said)
                    self.assertIn("(1) “", said)
        self.assertEqual(len(self.doc.suggestions), 2)
        self.assertIn("TAKEN OFF THE DOC: (2)", self.mark("Take the one about mending it off", take_back=True, numbers=[2]))
        # And where there is but one left, that isn't it either.
        self.assertIn("says nothing of that", self.mark("Take the one about the strap off", take_back=True))
        # His reason counts as what it is about.
        self.assertIn("TAKEN OFF THE DOC: (1)", self.mark("Take the plural one off", take_back=True))

    def test_what_one_is_about(self):
        for words, what in (("the one about the strap", ["strap"]), ("the strap one, please", ["strap"]), ("put the comment about Sam's money on", ["sam", "money"]),
                            ("Take the second one off", []), ("the last one as well", []), ("take the comment on the doc off", []), ("number 3, the one about the strap", []),
                            ("Take them off", []), ("put the ones about grammar on", []), ("just the first suggestion", [])):
            with self.subTest(words):
                self.assertEqual(google_docs_write._subject(words), what)

    def test_one_they_refused_is_told_apart_from_the_rest(self):
        self.both_kinds()
        self.doc.refuse(next(iter(self.doc.suggestions)))
        self.assertEqual(self.wont("Take 2 off", take_back=True, numbers=[2]), google_docs_write.NOT_THERE_YET.format(points="(2)"))
        self.assertEqual(len(self.doc.comments), 1)

    def test_google_does_it_and_its_answer_is_lost(self):
        self.both_kinds()
        answers = self.google.given

        def lost(method, path, body):
            status, said = answers(method, path, body)
            return (502, {}) if method == "POST" else (status, said)
        self.google.given = lost
        self.assertIn("TAKEN OFF THE DOC: (1) and (2)", self.mark("Take them off again", take_back=True))
        self.assertEqual(google_docs._KEPT[DOC_ID].on_it, {})
        self.google.given = answers
        self.assertIn("ON THE DOC NOW: (1)", self.mark("Put 1 back", numbers=[1]))
        self.google.given = lambda method, path, body: (502, {}) if method == "POST" else answers(method, path, body)
        self.assertEqual(self.wont("Take them off again", take_back=True), google_docs_write.UNSURE_BACK)
        self.assertTrue(self.flags.marked)

    def test_the_last_one_is_the_one_of_this_conversation(self):
        self.both_kinds()
        google_docs_write._remember("b" * 30, ["x"], [])        # put there from the desk since
        self.mark("Take them off again", take_back=True)
        self.assertEqual((self.doc.suggestions, self.doc.comments), ({}, {}))

    def test_after_a_restart_by_the_docs_link_or_the_last_one(self):
        for more in ({}, {"document": LINK}):
            with self.subTest(more):
                self.both_kinds()
                google_docs._KEPT.clear()
                self.mark("Remove your suggestions", take_back=True, **more)
                self.assertEqual((self.doc.suggestions, self.doc.comments), ({}, {}))

    def test_one_that_somebody_answered_stays(self):
        self.both_kinds()
        self.doc.answer("comments", next(iter(self.doc.comments)), "I know, Fritz.", me=True)
        said = self.mark("Take them off again", take_back=True)
        self.assertEqual((len(self.doc.suggestions), len(self.doc.comments)), (0, 1))
        self.assertIn("1 of yours stays there, as somebody has answered it", said)

    def test_one_they_accepted_is_let_be(self):
        """Google would take the thread, and leave the words."""
        self.both_kinds()
        next(iter(self.doc.suggestions.values()))["status"] = "ACCEPTED"
        self.mark("Take them off again", take_back=True)
        self.assertEqual((len(self.doc.suggestions), len(self.doc.comments)), (1, 0))

    def test_nothing_there(self):
        self.assertEqual(self.wont("Take them off", take_back=True), google_docs_write.NOTHING_BACK)
        self.both_kinds()
        self.mark("Take them off", take_back=True)
        self.assertEqual(self.wont("Take them off", take_back=True), google_docs_write.NOTHING_BACK)
        self.assertEqual(self.wont("Take them off", take_back=True, document=LINK), google_docs_write.NOTHING_BACK)

    def test_what_is_his_is_forgotten_with_his_leave(self):
        self.both_kinds()
        self.assertNotIn("hours", open(google_docs_key.marks_file(), encoding="utf-8").read().lower())
        google_docs_key.forget()
        self.assertFalse(os.path.exists(google_docs_key.marks_file()))

    def test_and_with_all_that_he_remembers(self):
        self.both_kinds()
        google_docs.forget(OWNER, "a-thread")
        self.assertTrue(os.path.exists(google_docs_key.marks_file()), "one conversation's end isn't the doc's")
        google_docs.forget(OWNER)
        self.assertFalse(os.path.exists(google_docs_key.marks_file()))


class OnlySuggestions(_Writing):
    """That key would allow any edit (google_docs_key)."""

    def test_one_place_writes_and_says_so(self):
        with open(google_docs_write.__file__, encoding="utf-8") as f:
            source = f.read()
        calls = {}
        for made in ast.walk(ast.parse(source)):
            if isinstance(made, ast.FunctionDef):
                calls[made.name] = [one for one in ast.walk(made) if isinstance(one, ast.Call) and getattr(one.func, "id", "") == "_call"
                                    and len(one.args) + len(one.keywords) > 1]
        self.assertEqual({name for name, found in calls.items() if found}, {"_suggest"})
        self.assertEqual(re.findall(r'"writeMode": (\S+?)[,}]', source), ['"SUGGEST"'])
        self.assertEqual(source.count(":batchUpdate"), 1)
        for name in ("google_docs", "google_mcp", "google_docs_key", "mister_fritz"):
            with open(os.path.join(os.path.dirname(google_docs_write.__file__), f"{name}.py"), encoding="utf-8") as f:
                self.assertNotIn("batchUpdate\"", f.read(), name)

    def test_no_other_kind_of_request_and_none_without_a_revision(self):
        fine = {"deleteComment": {"commentId": "x"}}
        for requests, revision in (([{"replaceAllText": {}}], "r1"), ([fine, {"acceptSuggestion": {"suggestionId": "x"}}], "r1"), ([], "r1"),
                                   ([fine], ""), ([{**fine, "updateTextStyle": {}}], "r1"), ([{}], "r1")):
            with self.subTest(requests=requests, revision=revision), self.assertRaises(AssertionError):
                google_docs_write._suggest(DOC_ID, requests, revision)
        self.assertEqual(self.google.asked, [])


class InHisTurns(_Writing):
    def test_a_whole_turn_that_writes(self):
        self.finds(CUT)
        said = self.a_turn(f"Put your suggestions on my doc {LINK}", asks_for(on_the_doc=True), AIMessage(content="One suggestion is there, sir."))
        self.assertEqual(len(self.doc.suggestions), 1)
        self.assertTrue(said["text"].startswith("One suggestion is there, sir."))
        self.assertIn("On “Evening hours” now: (1) as a suggestion", said["text"])

    def test_a_review_and_then_their_yes(self):
        self.finds(CUT)
        self.a_turn(f"Review {LINK}", asks_for(), AIMessage(content="One slip, sir. Shall I put it on the doc?"))
        self.assertEqual(self.doc.writes, [])
        notices = []
        said = self.a_turn("Yes please", asks_for(name=google_docs_write.TOOL), AIMessage(content="It is there, sir."), notices=notices)
        self.assertEqual(len(self.doc.suggestions), 1)
        self.assertIn("On “Evening hours” now: (1) as a suggestion", said["text"])
        self.assertEqual(notices, ["🖋️ Pencilling it on your doc."])
        self.assertIn("says yes to your offer of it, call mark_up_google_doc", str(self.shown[0]))

    def reviewed(self):
        self.finds(CUT)
        self.a_turn(f"Review {LINK}", asks_for(), AIMessage(content="One slip, sir. Shall I put it on the doc?"))

    def test_he_says_so_without_doing_it_and_is_sent_to(self):
        self.reviewed()
        written = []
        said = self.a_turn("ok do the first one then", AIMessage(content="I have applied the first correction to the document."),
                           asks_for(name=google_docs_write.TOOL, numbers=[1]), AIMessage(content="It is there now, sir."), written=written)
        self.assertEqual(len(self.doc.suggestions), 1)
        self.assertTrue(said["text"].startswith("It is there now, sir."))
        self.assertNotIn("I have applied", "".join(written), "the first was never shown")
        self.assertNotIn("I have applied", str(self.shown[1]), "nor is he shown it")
        self.assertIn("You called no tool: nothing was. They wrote: “ok do the first one then”".lower(), str(self.shown[1]).lower())

    def test_sent_once_and_not_into_another_review(self):
        self.reviewed()
        asked = len(self.model.asked)
        says = AIMessage(content="I have placed them on the document.")
        for words in ("Put them on please", "Did you put it on the doc?", "Take them off the doc"):
            with self.subTest(words):
                self.assertEqual(self.a_turn(words, says, says)["text"], f"{says.content}\n\n{google_docs_write.NOT_SO}")
        self.assertEqual((len(self.model.asked), self.doc.writes), (asked, []))

    def test_what_he_said_stands_where_asking_again_fails(self):
        self.reviewed()
        says, written = "I have placed them on the document.", []
        said = self.a_turn("Put them on please", AIMessage(content=says), AIMessage(content=""), written=written)
        self.assertEqual(said["text"], f"{says}\n\n{google_docs_write.NOT_SO}")
        self.assertTrue(written[-1].startswith(says) and written[-1].endswith(google_docs_write.NOT_SO))

    def test_stopped_before_he_has_done_it_his_claim_isnt_kept(self):
        self.reviewed()
        # Long enough that some of it would have been shown by then.
        says, again = ("I have placed them on the document. " * 8).strip(), ("They are on your document, sir. " * 8).strip()
        for words, first, second in (("Put them on please", says, None), ("Yes please", says, None), ("Yes please", says, again)):
            with self.subTest(words, second=second):
                stop, written, ends_on = threading.Event(), [], second or first
                replies = [AIMessage(content=one) for one in (first, second) if one]

                def stops(said):
                    if said == ends_on:
                        time.sleep(0.3)         # his words have come by then
                        stop.set()
                said = self.a_turn(words, *replies, at_the_end=stops, written=written, cancel_event=stop)
                self.assertNotIn("document", said["text"] + "".join(written))
                self.assertIn(mister_fritz.INTERRUPTED_MARK.strip(), said["text"])

    def test_stopped_as_he_tells_of_it_the_rest_is(self):
        self.reviewed()
        stop = threading.Event()

        class Until(list):
            def append(self, whole):
                super().append(whole)
                if "One" in whole:
                    stop.set()
        said = self.a_turn("Put them on please", AIMessage(content="I have placed them on the document."), asks_for(name=google_docs_write.TOOL),
                           AIMessage(content="One " + "is there, sir. " * 40), written=Until(), cancel_event=stop)
        self.assertIn("One", said["text"])
        self.assertNotIn("I have placed", said["text"])
        self.assertIn("put 1 suggestion on", said["text"])

    def test_a_reply_that_claims_nothing_isnt_sent_back(self):
        self.reviewed()
        for words, says in (("Put them on please", "Might I ask which ones, sir?"), ("Did you put it on the doc?", "No, sir: nothing has been put there."),
                            ("No, don't put them on the doc", "Very good, sir.")):
            with self.subTest(words):
                self.assertEqual(self.a_turn(words, AIMessage(content=says))["text"], says)

    def test_he_says_so_and_it_isnt(self):
        self.finds(CUT)
        self.a_turn(f"Review {LINK}", asks_for(), AIMessage(content="One slip, sir. Shall I put it on the doc?"))
        written = []
        says = AIMessage(content="I have placed it on the document, sir.")
        said = self.a_turn("Yes please", says, says, written=written)
        self.assertEqual(said["text"], f"I have placed it on the document, sir.\n\n{google_docs_write.NOT_SO}")
        self.assertTrue(written[-1].endswith(google_docs_write.NOT_SO))
        # And so after a tool that refused.
        google_docs_key.forget()
        said = self.a_turn("Yes please", asks_for(name=google_docs_write.TOOL), AIMessage(content="I have placed it on the document, sir."))
        self.assertTrue(said["text"].endswith(google_docs_write.NOT_SO))
        self.assertEqual(len(self.shown), 2, "he had called it, and isn't asked again")
        self.assertEqual(self.doc.writes, [])

    def test_without_the_setting_nothing_is_added(self):
        self.finds(CUT)
        says = "I have placed my notes on the document in the list below."
        with patch.object(fritz_utils, "GOOGLE_DOCS_SUGGEST", False):
            self.assertEqual(self.a_turn(f"Review {LINK}", asks_for(), AIMessage(content=says))["own_words"], says)

    def test_of_what_he_did_before_he_may_tell(self):
        self.finds(CUT)
        self.a_turn(f"Put your suggestions on {LINK}", asks_for(on_the_doc=True), AIMessage(content="One is there, sir."))
        says = "I have placed one on the document, sir."
        self.assertEqual(self.a_turn("Did you put it on the doc?", AIMessage(content=says))["text"], says)
        self.assertTrue(self.a_turn("Put it on the doc again", *[AIMessage(content=says)] * 2)["text"].endswith(google_docs_write.NOT_SO))

    def test_words_of_the_docs_own_that_changed_are_told_whatever_he_says(self):
        self.finds(CUT)
        self.doc.lands = True
        said = self.a_turn(f"Put your suggestions on {LINK}", asks_for(on_the_doc=True), AIMessage(content="All is well, sir."))
        self.assertIn(google_docs_write.CHANGED_TOLD.format(at=" at “The hours were cut in 2011.”"), said["text"])

    def test_taking_back_is_no_review_to_be_made_up(self):
        """Their message has the doc's link, and nothing opened it: he isn't
        sent to."""
        self.finds(CUT)
        self.a_turn(f"Put your suggestions on {LINK}", asks_for(on_the_doc=True), AIMessage(content="One is there, sir."))
        google_docs._KEPT.clear()
        asked = len(self.model.asked)
        for says in ("They are off the document, sir.", "There is nothing of mine on it, sir."):
            call = AIMessage(content="", tool_calls=[{"name": google_docs_write.TOOL, "args": {"document": LINK, "take_back": True}, "id": "back"}])
            self.assertEqual(self.a_turn(f"Take your suggestions off {LINK}", call, AIMessage(content=says))["own_words"], says)
        self.assertEqual(self.doc.suggestions, {})
        self.assertEqual(len(self.model.asked), asked)


class WhatHeClaims(unittest.TestCase):
    def test_that_something_is_on_the_doc(self):
        for said in (
                "I have placed my suggested revisions and comments on the document as promised.", "I've put them on the doc.",
                "I have applied several corrections to your document regarding grammar.", "I have removed the suggestions and comments from the document as requested.",
                "The suggestions are now on your document, sir.", "Your document now carries my remarks.", "I have marked up The Lighthouse for you.",
                "Very well. I added the first point to the doc as a comment.", "The corrections have been placed directly in the margin.",
                "I left three notes in the margins of your essay.", "They are on the doc."):
            with self.subTest(said):
                self.assertTrue(google_docs_write.claims(said, True))

    def test_and_in_fewer_words_where_they_asked_for_it(self):
        for said in ("It is done, sir.", "As you wish: I have added them.", "Done.", "I have added them, sir.", "The suggestions are in place.", "I have made the changes.", "I have removed them.",
                     "They are on the doc.", "I've taken all of them off."):
            with self.subTest(said):
                self.assertTrue(google_docs_write.claims(said, True))
                self.assertFalse(google_docs_write.claims(said))

    def test_nor_is_a_review_one(self):
        for said in (
                "I have noted six slips in your document.", "A comma has been left out of the text.", "There is a claim made in the document that isn't borne out.",
                "Your document has been gone through.", "I have made several observations on the document.", "I have marked six points in the document as weak.",
                "It is in the document that the dates disagree.", "The corrections are mostly small.", "I have read the document and set out what I found."):
            with self.subTest(said):
                self.assertFalse(google_docs_write.claims(said), said)

    def test_or_isnt(self):
        for said in (
                "I am happy to place my suggested corrections onto the document for you.", "I have not yet placed these on the document itself.",
                "Shall I put them on the doc?", "I can add number 3 to the document as a comment.", "I cannot place these directly into the document.",
                "If you wish, I will mark it up.", "The document contradicts itself on the date of the strap.", "I found six slips in your document.",
                "There is nothing of mine on that doc.", "You will need to run the command first.", "I have read the document with care.",
                "Nothing was put on the document.", "Once they are on the doc, you may accept each."):
            with self.subTest(said):
                self.assertFalse(google_docs_write.claims(said, True))


class WhatTheyAsk(unittest.TestCase):
    def test_for_it_of_a_list(self):
        for words in ("Yes please", "yes, go ahead", "Put them on the doc", "ok do the first one then", "1 and 4", "All of them, please", "the second one please",
                      "Add number 3 as a comment", "Why not put them on?", "I can't do it myself, so put them on please", "Sure!", "Could you put 2 on my doc?",
                      "Take the first one and put it on the doc", "No problem, add them", "Just put them on the doc yourself", "great, and the last one as well",
                      "What do you think of it? Put your edits on it."):
            with self.subTest(words):
                self.assertTrue(google_docs_write._asks_for(words, of_a_list=True))

    def test_or_not(self):
        for words in ("No, don't put them on the doc", "No thanks, please leave my doc alone", "Take your suggestions off the doc", "Please explain number 1",
                      "Never write on my doc", "I'll add them myself", "Did you put it on the doc?", "What did you suggest?", "Which one matters most?", "Thanks, that's all",
                      "Remove the comments", "Keep off my doc", "Tell me what number 2 means", "Yes, but explain number 1 first", "", "Hm.", "Good, thanks", "great"):
            with self.subTest(words):
                self.assertFalse(google_docs_write._asks_for(words, of_a_list=True))

    def test_for_it_on_a_doc_they_give(self):
        for words, asks in (
                (f"Put your suggestions on {LINK}", True), (f"Mark up {LINK}", True), (f"Could you suggest edits on {LINK}?", True), (f"Review {LINK} and add your comments", True),
                (f"Review {LINK} but don't write anything on it", False), (f"Review {LINK}, no comments on the doc please", False), (f"Take your suggestions off {LINK}", False),
                (f"Yes, {LINK}", False), (f"Review {LINK}, please", False)):
            with self.subTest(words):
                self.assertIs(google_docs_write._asks_for(words), asks)

    def test_to_take_it_back(self):
        for words, asks in (("take them off again", True), ("No, remove them", True), ("Take the second off", True), ("undo that", True), ("Remove your suggestions", True),
                            ("Don't take them off", False), ("put them back on", False), ("Put 1 back", False), ("Yes please", False)):
            with self.subTest(words):
                self.assertIs(google_docs_write._asks_back(words), asks)

    def test_some_of_them(self):
        for words, some in (("Put 1 on the doc", True), ("Add 3 and 1", True), ("All but 2, please", True), ("Yes, except the second", True), ("Take (2) off", True),
                            ("the one about the roof", True), ("Yes please", False), ("Put them on the doc", False), ("Put them on my 2027 budget", False),
                            (f"Put them on {LINK}", False), ("all of them", False)):
            with self.subTest(words):
                self.assertIs(google_docs_write._means_some(words), some)


class WhatHeIsToldBefore(_Writing):
    def rule(self, words, to_open=False, **more):
        return google_docs_write.rule({"private": True, "thread_id": "a-thread", **more}, words, to_open)

    def test_it(self):
        self.assertEqual(self.rule("Yes please"), "")
        self.assertEqual(self.rule("Suggest it on the doc", True), google_docs_write.OPEN_AND_MARK)
        self.assertEqual(self.rule("Review the doc", True), "")
        self.finds(CUT)
        self.told_a_review()
        self.assertEqual(self.rule("Yes please"), google_docs_write.HAS_A_LIST)
        self.assertEqual(self.rule("Hm, why?"), "")
        self.assertEqual(self.rule("Yes please", thread_id="another"), "")
        self.assertEqual(self.rule("Yes please", private=False), "")
        self.assertEqual(self.rule("Take them off it again"), "")
        self.mark()
        self.assertIn(google_docs_write.HAS_BACK, self.rule("Take them off it again"))


if __name__ == "__main__":
    unittest.main()
