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
# A Google account of his own.
HIS = "Mister.Fritz@example.com"
HOURS = "The hours was cut in 2011."


class _Writing(Reviewing):
    """He is signed in to an account of his own, the doc is shared with that
    alone, and Google holds it."""

    def setUp(self):
        super().setUp()
        for name, value in (("GOOGLE_DOCS_SUGGEST", True), ("GOOGLE_OAUTH_CLIENT_ID", WRITES[0]), ("GOOGLE_OAUTH_CLIENT_SECRET", WRITES[1])):
            self.enterContext(patch.object(fritz_utils, name, value))
        self.enterContext(patch.object(google_docs_write, "_HOUR", None))
        for of_a_talk in (google_docs_write._BEFORE,):
            self.enterContext(patch.dict(of_a_talk, clear=True))
        self.let_him()
        self.keys = []
        self.google.token = self.key_for
        self.shared_with()
        self.doc = self.holds(para(HOURS), para("The roof was mended in 2022, at a cost of £2,600."))

    def let_him(self):
        path = google_mcp.docs_key_file()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"refresh_token": "writes", "client_id": WRITES[0], "account": HIS, "owner": google_mcp._mailbox(fritz_utils.GOOGLE_USER_EMAIL)}, f)
        self.key = path

    def shared_with(self, *others, his="writer", shared=True):
        """Who can see the doc, as Drive tells the owner: they, he unless
        `his` is none, and `others`."""
        its = [{"type": "user", "role": "owner", "emailAddress": fritz_utils.GOOGLE_USER_EMAIL}, *others]
        its += [{"type": "user", "role": his, "emailAddress": HIS.lower()}] if his else []
        self.google.files = lambda path: (200, {"shared": shared, "permissions": its}) if DOC_ID in path else (200, {"files": []})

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

    def turn_of(self, words, flags=None, *, private=True, surface="discord", thread="a-thread", cancel=None, beneath=True, **more):
        """A turn of his begun, whose message is `words`, unless it is one of
        these `flags` already; as his tools are given it."""
        begun, self.flags = flags is not None, flags or self.turn(beneath)
        self.flags.their_words = words
        for name, value in more.items():
            setattr(self.flags, name, value)
        metadata = {"turn_flags": self.flags, "private": private, "surface": surface, "thread_id": thread, "cancel_event": cancel}
        if not begun:
            google_docs_write.begins(metadata, words)
        return {"metadata": metadata}

    def ends(self, config):
        """What is at the end of his reply, as it is shown."""
        return google_docs_write.ends_on(config["metadata"], self.flags, "")

    def asked_for(self, words="Put your suggestions on my doc " + LINK, *, document=LINK, **more):
        """A review, with what it finds put on the doc."""
        config = self.turn_of(words, **more)
        said = google_docs.make_tool().invoke({"document": document}, config=config)
        self.asks = self.ends(config)
        return said

    def told_a_review(self, words=f"Review {LINK}", **more):
        """One told in an earlier turn of this conversation."""
        said = self.asked_for(words, **more)
        self.beneath = "\n".join(self.flags.beneath or ())
        return said

    def mark(self, words="Put them on the doc", flags=None, *, private=True, surface="discord", thread="a-thread", cancel=None, beneath=True, **more):
        config = self.turn_of(words, flags, private=private, surface=surface, thread=thread, cancel=cancel, beneath=beneath)
        try:
            return google_docs_write.make_tool().invoke(more, config=config)
        finally:
            self.asks = self.ends(config)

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
# How he asks for that one, where the list isn't right above it.
ASKS_FOR_IT = "Shall I put (1) on “Evening hours”, as a suggestion? That is: “hours was cut” → “hours were cut”."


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
        self.assertEqual(self.reasons(), [["“Hours” is plural."]])
        self.assertIn("ON THE DOC NOW: (1) as a suggestion, with its reason beneath, and nothing else.", said)
        self.assertIn("The doc itself is as it was", said)
        self.assertIn(f"On “Evening hours” now: (1) as a suggestion, with its reason beneath. Nothing of the doc itself changes until you accept one."
                      f"\nhttps://docs.google.com/document/d/{DOC_ID}/edit", self.flags.beneath[0])
        self.assertEqual(self.flags.did, ["put 1 suggestion on “Evening hours”"])
        self.assertEqual(self.marks(), {"docs": [DOC_ID]})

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
        self.assertEqual(self.reasons(), [["A place. It was Monday."]])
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
        self.assertIn(f"ON THE DOC NOW: ({n})", self.mark(f"Put {n} on the doc"))
        self.assertEqual(len(self.doc.suggestions), 2)

    def test_a_remark_isnt_put_there_twice_after_a_second_review(self):
        self.finds(problems=[wrong("It never says what it costs.", 2)])
        self.told_a_review()
        self.mark("Add 1 to the doc")
        self.told_a_review()
        self.assertIn(f"Not (1): {google_docs_write.ALREADY}.", self.mark("Add 1 to the doc"))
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
        said = self.mark(f"Add {number}, {number} to the doc")
        self.assertIn(f"ON THE DOC NOW: ({number}) as a comment, and nothing else.", said)
        self.assertEqual(self.margin(), ["It never says what it costs. Name a figure."])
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
        said = self.mark("Put 1 on the doc")
        self.assertIn(f"Not (1): {google_docs_write.ALREADY}. {google_docs_write.TELL_NOT}", said)
        self.assertEqual(len(self.doc.suggestions), 2)
        self.assertEqual(self.flags.did, [])


def _ref(note):
    return StandInCharacter("\ue907", thing={"footnoteReference": {"footnoteId": note, "footnoteNumber": "1"}})


from google_doc_stand_in import _Character as StandInCharacter  # noqa: E402


class HisWordsThere(unittest.TestCase):
    def test_they_notify_nobody(self):
        for said, comes in (
                ("Ask +sam@example.com or @Sam.", "Ask [an address] or (at)Sam."),
                ("It is *not* `so`, nor ~that~.", "It is not so, nor that."),
                ("3 * 4 = 12, and 3*4 too", "3 × 4 = 12, and 3 × 4 too"),
                ("_Dune_ and a_name and __x__", "Dune and a_name and x"),
                ("Two\nlines\t here", "Two lines here")):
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
        self.assertEqual(self.reasons(), [["“Hours” is plural."]], "the reasons don't depend on where anything is")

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
        self.doc._insertText({"location": {"index": 75}, "text": "x"})       # his, from before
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
        self.assertEqual(self.marks(), {"docs": [DOC_ID]})

    def lost(self, typed=None):
        """Google does what he sends, and its answer never comes."""
        answers = self.google.given

        def given(method, path, body):
            status, said = answers(method, path, body)
            if method == "POST" and typed:
                typed()
            return (502, {}) if method == "POST" else (status, said)
        self.google.given = given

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

    def test_lost_and_somebody_elses_made_meanwhile(self):
        """What is his, Google says."""
        self.finds(CUT)
        self.lost(lambda: self.doc.suggested_by_somebody("The roof"))
        self.assertIn("the doc shows 1 new one of yours", self.asked_for())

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

    def test_a_doc_that_isnt_shared_with_him(self):
        """Or is, and not as an editor: Google refuses him its suggestions, or
        says there is no such doc, or gives no revision. He says with whom it
        is to be shared."""
        self.finds(CUT)
        answers, how = self.google.given, google_docs_write.SHARE_IT.format(address=HIS)
        self.assertIn(HIS, how)

        def reads(method, path, body):
            # Their own sign-in is given the doc as it is.
            if "suggestionsViewMode" not in path:
                return answers(method, path, body)
            return refused or answers(method, path, body)
        self.google.given = reads
        for refused in ((403, {"error": {"status": "PERMISSION_DENIED"}}), (404, {"error": {"status": "NOT_FOUND"}}), None):
            with self.subTest(refused):
                self.doc.editable = True
                google_docs._KEPT.clear()
                # What Drive says isn't known to him (a group's, say).
                self.shared_with(his=None)
                self.google.files = (200, {"shared": True, "permissions": [{"type": "user", "role": "owner", "emailAddress": fritz_utils.GOOGLE_USER_EMAIL},
                                                                           {"type": "user", "role": "reader", "emailAddress": HIS}]})
                with patch.object(google_docs_write, "_who_sees", return_value=(False, None)):
                    self.doc.editable = refused is not None
                    with patch.object(self.doc, "_read", self.without_a_revision if refused is None else self.doc._read):
                        said = self.asked_for()
                        self.assertIn(google_docs_write.TO_SHARE, said)
                        self.assertTrue(self.flags.beneath[0].endswith(how))
                        self.assertIn(google_docs_write.NOT_SHARED.format(address=HIS), self.wont())
                        self.assertEqual(self.flags.beneath, [how])
                self.assertEqual(self.doc.writes, [])

    def without_a_revision(self, asked):
        found = StandIn._read(self.doc, {name: one for name, one in asked.items() if name != "suggestionsViewMode"})
        found.pop("revisionId", None)
        return found

    def test_where_drive_says_that_it_isnt_shared_with_him(self):
        """Then nothing is tried, and the list ends on how to."""
        self.finds(CUT)
        how = google_docs_write.SHARE_IT.format(address=HIS)
        for answer in ({"shared": False}, {"his": None}, {"his": "commenter"}, {"his": "reader"}):
            with self.subTest(answer):
                google_docs._KEPT.clear()
                self.shared_with(**answer)
                said = self.told_a_review()
                self.assertIn(f"{google_docs_write.TO_SHARE} {google_docs_write.BENEATH_IT}", said)
                self.assertTrue(self.flags.beneath[0].endswith(how))
                self.assertEqual(self.asks, "", "he asks nothing that he can't do")
                # And at the desk, where nothing goes beneath it, he says so.
                self.assertIn(google_docs_write.SAY_IT.format(they=how), self.told_a_review(beneath=False))
        self.assertEqual(self.doc.writes, [])


from google_doc_stand_in import Refused  # noqa: E402

AssertionErrorAsRefusal = Refused("no")


class WhenHeMay(_Writing):
    """Their message is a request for it that can mean nothing else; or a yes
    to the question that stood at the end of his last reply."""

    def nothing_written(self):
        self.assertEqual(self.doc.writes, [])

    def test_only_what_they_ask_goes_on_a_doc_just_gone_through(self):
        self.finds(CUT)
        for words in (f"Review {LINK}", f"What do you make of {LINK}?", f"Suggest it on {LINK.replace('1Ab', '2Ab')}", "What do you think of Evening hours?",
                      f"Do you have any suggestions for {LINK}?", f"Go through {LINK}, suggestions in the chat only please", f"Review {LINK}. My boss left comments on it",
                      f"Put your suggestions on {LINK}, in the style of {LINK.replace('1Ab', '2Ab')}"):
            with self.subTest(words):
                google_docs._KEPT.clear()
                said = self.told_a_review(words)
                self.nothing_written()
                self.assertEqual(self.asks, "Shall I put (1) on “Evening hours”, as a suggestion?")
                self.assertIn(google_docs_write.ASKED_OF_THEM, said)
                self.assertNotIn(self.asks, said, "told the words, he wrote them himself as well")
                self.assertNotIn("ON THE DOC NOW", said)

    def test_where_they_ask_and_it_can_be_nothing_else_it_goes_on(self):
        self.finds(CUT)
        for words in (f"Put your suggestions on {LINK}", f"Could you go through {LINK} and add your edits to it?", f"Mark up {LINK}, please",
                      "Put your suggestions on “Evening Hours”, please", "Review my Evening hours doc and mark it up"):
            with self.subTest(words):
                google_docs._KEPT.clear()
                self.holds(para(HOURS))
                self.assertIn("ON THE DOC NOW: (1)", self.asked_for(words))
                self.assertEqual(self.asks, "")

    def test_their_yes_is_one_to_the_question_and_to_nothing_else(self):
        self.finds(CUT, change(2, "mended", "repaired"), problems=[wrong("It never says what it costs.", 2)])
        said = self.told_a_review()
        self.assertEqual(self.asks, "Shall I put my 2 changes of wording on “Evening hours”, as suggestions?")
        self.assertIn(google_docs_write.REMARKS_BY_NUMBER.format(those="(1)", is_are="is"), self.beneath)
        self.assertNotIn("(1) is no change", said.split("Say in two to four")[1])
        self.nothing_written()
        # Whatever his model makes of it.
        self.assertIn("ON THE DOC NOW: (2) and (3) as suggestions", self.mark("yes please", document="My CV", numbers=[1], take_back=True))
        self.assertEqual((len(self.doc.suggestions), self.doc.comments), (2, {}))

    def test_or_of_those_that_they_were_asked_about(self):
        self.a_list_of_three()
        self.assertIn("there is no point 9", self.wont("all but 9, please"))
        self.a_list_of_three()
        self.assertEqual(self.decided("all of them"), (False, DOC_ID, [2, 3]), "a remark isn't what they were asked about")

    def a_list_of_three(self):
        google_docs._KEPT.clear()
        self.finds(CUT, change(2, "mended", "repaired"), problems=[wrong("It never says what it costs.", 2)])
        self.told_a_review()

    def test_or_to_some_of_them(self):
        for words, there in (("yes, but only 2", [2]), ("2", [2]), ("All but 2, please", [1]), ("the last one", [2]), ("ok do the first one then", [1]), ("All of them", [1, 2]),
                             ("Put them on", [1, 2])):
            with self.subTest(words):
                google_docs._KEPT.clear()
                self.holds(para(HOURS), para("The roof was mended."))
                self.finds(CUT, change(2, "mended", "repaired"))
                self.told_a_review()
                self.mark(words)
                self.assertEqual(sorted(google_docs._KEPT[DOC_ID].on_it), there)

    def test_it_stands_for_the_one_message(self):
        """A yes to something else, later, isn't one to that."""
        self.finds(CUT)
        self.told_a_review()
        self.turn_of("What is the capital of Peru?")
        self.assertEqual(self.wont("Yes please"), google_docs_write.NOT_ASKED)
        self.assertEqual(self.asks, "")
        self.nothing_written()
        # Nor one that names some, which may be of something else: it is asked.
        self.mark("ok do the first one then", numbers=[1])
        self.assertEqual(self.asks, ASKS_FOR_IT)
        self.nothing_written()

    def test_and_another_to_those_he_has_just_put_there(self):
        self.finds(CUT, problems=[wrong("It never says what it costs.", 2)])
        self.asked_for()
        self.assertIn("ON THE DOC NOW: (1) as a comment", self.mark("And add number 1 as a comment"))
        self.turn_of("What is for dinner?")
        self.assertIsNone(self.decided("And add number 1"))

    def decided(self, words, **more):
        """What is sure of it, as (taken off, which doc, which points)."""
        made = self.turn_of(words, **more)["metadata"]["turn_flags"].doc_asked
        return made and (made.back, made.doc_id, made.numbers)

    def test_what_follows_on_what_he_has_just_done(self):
        self.finds(CUT, change(2, "mended", "repaired"), problems=[wrong("It never says what it costs.", 2)])
        for done, words, asks in (
                ("Put 2 on the doc", "and the last one as well", (False, DOC_ID, [3])), ("Put 2 on the doc", "add 1 and 3", (False, DOC_ID, [1, 3])),
                ("Put 2 on the doc", "take that off", (True, DOC_ID, [2])), ("Put 2 on the doc", "undo that", (True, DOC_ID, [2])), ("Put 2 on the doc", "take your suggestions off", (True, DOC_ID, None)),
                ("Put 2 on the doc", "Put all of them on the doc", None), ("Put 2 on the doc", "take all but 2 off", (True, DOC_ID, [])),
                ("Take 2 off", "and the first as well", (True, DOC_ID, [1])), ("Take 2 off", "undo that", (False, DOC_ID, [2])), ("Take 2 off", "put it back on", (False, DOC_ID, [2])),
                ("Take 2 off", "and the third too", None), ("Take 2 off", "take them off", None), ("Take 2 off", "take it off", None), ("Take 2 off", "take all of them off", (True, DOC_ID, None)),
                # It may be praise, or of something else.
                ("Put 2 on the doc", "the last one", None), ("Put 2 on the doc", "ok, that too", None), ("Put 2 on the doc", "add them", None), ("Put 2 on the doc", "yes", None),
                ("Put 2 on the doc", "Review it and 3 as well", None)):
            with self.subTest([done, words]):
                google_docs._KEPT.clear()
                self.holds(para(HOURS), para("The roof was mended."))
                self.told_a_review()
                self.mark("Put 1 and 2 on the doc" if done.startswith("Take") else done)
                if done.startswith("Take"):
                    self.mark(done)
                self.assertEqual(self.decided(words), asks)

    def test_an_answer_that_isnt_of_just_those(self):
        """Of five points: (1) is a remark, and (2) to (5) changes."""
        self.holds(para("They was late. He were ill. It are so. We is here."))
        self.finds(change(1, "They was", "They were"), change(1, "He were", "He was"), change(1, "It are", "It is"), change(1, "We is", "We are"),
                   problems=[wrong("It never says what it costs.", 1)])
        self.told_a_review()
        review = google_docs._kept(DOC_ID)
        review.on_it = {4: "x", 5: "y"}
        whole, some, off, both_off, unsure = ([2, 3], False), ([2], False), ([4], True), ([4, 5], True), "?"
        for (numbers, back), words, asks in (
                (whole, "yes", [2, 3]), (whole, "all of them", [2, 3]), (whole, "yes, both", [2, 3]), (whole, "yes, all 3", unsure), (whole, "yes, the 2 changes", [2, 3]),
                (whole, "yes, as suggestions", [2, 3]), (whole, "yes, as comments", unsure), (whole, "yes, 3", [3]), (whole, "yes, 1", unsure), (whole, "1", [1]), (whole, "yes, and 1", [2, 3, 1]),
                (whole, "yes, but not 1", unsure), (whole, "all but 2", [3]), (whole, "just 2, as a comment", unsure), (whole, "Put 1 on the doc as a comment", [1]),
                (whole, "Put 2 on the doc as a comment", unsure), (whole, "Put 1 on the doc as a suggestion", unsure), (whole, "the last one", unsure), (whole, "the first two", unsure),
                (whole, "just the 2nd", [2]), (some, "all of them", unsure), (some, "yes, both", unsure), (some, "put your suggestions on the doc", [2]), (off, "yes", [4]), (off, "all of them", unsure),
                (both_off, "all of them", None), (off, "take your suggestions off", None), (off, "put them on the doc", unsure)):
            with self.subTest([numbers, words]):
                google_docs_write._BEFORE["a-thread"] = google_docs_write.Before(DOC_ID, google_docs_write.Question(DOC_ID, "Evening hours", numbers, review, back=back))
                made = self.decided(words)
                self.assertEqual(made[2] if made else unsure, asks)

    def test_nor_of_what_he_did_where_that_cant_be_told(self):
        """After a restart, or from another conversation, he can't tell which
        of his are which."""
        self.finds(CUT, change(2, "mended", "repaired"))
        self.told_a_review()
        for did, words, asks in (("put", "take them off", None), ("put", "undo that", None), ("back", "put them back on", None), ("put", "take your suggestions off", (True, DOC_ID, None)),
                                 ("put", "Put all but 2 on the doc", None)):
            with self.subTest([did, words]):
                google_docs_write._BEFORE["a-thread"] = google_docs_write.Before(DOC_ID, did=did)
                self.assertEqual(self.decided(words), asks)

    def test_an_answer_that_is_of_something_else(self):
        """Than what they were asked."""
        bob = self.another("b" * 30, "Letter to Bob", "a-thread")
        self.finds(CUT)
        for words, asks in (("Put them on Letter to Bob", None), ("Put 1 on Letter to Bob", None), ("yes, Letter to Bob", None), ("Take them off", None), (f"Review {LINK} and mark it up", (False, DOC_ID, None)), (f"Put your suggestions on {LINK.replace('1Ab', '2Ab')} as comments", None),
                            ("Yes, on the doc", (False, DOC_ID, [1])), ("Put your suggestions on Letter to Bob", (False, "b" * 30, None)), ("undo that", None), ("2 as well", None)):
            with self.subTest(words):
                self.told_a_review()
                self.assertTrue(self.asks)
                self.assertEqual(self.decided(words), asks)
        self.assertIs(google_docs._kept("b" * 30), bob)

    def test_nothing_is_sure_where_others_read_or_by_a_reminder(self):
        self.finds(CUT)
        self.told_a_review()
        for more in ({"private": False}, {"surface": "scheduler"}):
            with self.subTest(more):
                self.assertIsNone(self.decided("Put them on the doc", **more))
                self.assertFalse(google_docs_write.of_his_marks(self.flags))

    def test_nor_after_a_day(self):
        self.finds(CUT)
        self.told_a_review()
        now = time.time()
        with patch.object(google_docs_write.time, "time", lambda: now + google_docs.KEPT_S + 1):
            self.assertIsNone(self.decided("Yes please"))

    def test_nor_sent_before_he_had_asked(self):
        """An "ok" to something else, which waited while he read the doc."""
        self.finds(CUT)
        for words in ("ok", "Put them on the doc"):
            self.told_a_review()
            self.assertIsNone(self.decided(words, sent_at=time.time() - 5))
        self.told_a_review()
        self.assertEqual(self.decided("ok", sent_at=time.time() + 5), (False, DOC_ID, [1]))
        # What he did is there to be seen once his reply is.
        self.told_a_review()
        config = self.turn_of("Yes")
        google_docs_write.make_tool().invoke({}, config=config)
        between = time.time()
        time.sleep(0.02)
        self.ends(config)
        self.assertIsNone(self.decided("Take them off", sent_at=between))

    def test_nor_in_answer_to_another_message_of_his(self):
        self.finds(CUT)
        for other, asks in (("Shall I look for a recipe, sir?", None), (f"The list.\n\n{ASKS_FOR_IT.split(' That is')[0]}", (False, DOC_ID, [1]))):
            self.told_a_review()
            self.assertEqual(self.decided("Yes please", answering=other), asks)
            self.told_a_review()
            self.assertEqual(self.decided("Put them on the doc", answering=other), asks)
            self.told_a_review()
            self.assertEqual(self.decided(f"Put your suggestions on {LINK}", answering=other), (False, DOC_ID, [1] if asks else None))

    def test_only_what_his_last_reply_was_of_is_them(self):
        """All of his went on at "Great, put that in the doc", which was of an
        opening sentence that he had just written."""
        self.finds(CUT, change(2, "mended", "repaired"))
        for words in ("Great, put that in the doc", "Put number 2 in the doc", "add that to my doc", "Right, delete that from the doc", "put them on"):
            with self.subTest(words):
                self.told_a_review()
                self.turn_of("Write me a better opening sentence")
                self.assertIsNone(self.decided(words))

    def test_what_is_of_a_list_that_ends_on_no_question(self):
        """He only said with whom it is to be shared, or there are remarks
        alone."""
        self.finds(CUT, change(2, "mended", "repaired"), problems=[wrong("It never says what it costs.", 2)])
        for words, asks in (("Put them on the doc", (False, DOC_ID, None)), ("Put your suggestions on the doc", (False, DOC_ID, None)), ("Put the last two on the doc", (False, DOC_ID, [2, 3])),
                            ("Put everything on the doc", (False, DOC_ID, [1, 2, 3])), ("Put the 2 changes on the doc", (False, DOC_ID, None)), ("Put all 3 on the doc", None),
                            ("Put all but 2 on the doc", None), ("yes", None), ("take them off", None)):
            with self.subTest(words):
                google_docs._KEPT.clear()
                self.shared_with(his=None)
                self.told_a_review()
                self.assertEqual(self.asks, "")
                self.assertEqual(self.decided(words), asks)

    def test_it_is_of_the_doc_that_it_names_whatever_he_did_since(self):
        """Gone through once more from the desk, by then: theirs is a yes to
        the points that they were shown."""
        self.finds(CUT)
        self.told_a_review()
        self.finds(change(2, "mended", "repaired"))
        self.told_a_review(thread="the-desk")
        self.mark("Yes", thread="a-thread")
        self.assertEqual(self.doc.text(accepted=True), "The hours were cut in 2011.\nThe roof was mended in 2022, at a cost of £2,600.\n")

    def test_the_doc_is_the_one_he_last_spoke_of_and_he_asks(self):
        self.finds(CUT)
        self.told_a_review()
        self.turn_of("Why is that wrong?")
        self.assertIn("They are asked first", self.mark("Put them on the doc"))
        self.assertEqual(self.asks, ASKS_FOR_IT)
        self.nothing_written()
        self.assertIn("ON THE DOC NOW: (1)", self.mark("ok"))

    def test_what_isnt_sure_is_asked_first(self):
        """Whatever his model takes it for."""
        self.finds(CUT, change(2, "mended", "repaired"))
        self.told_a_review()
        for words, numbers, asks in (
                ("Put the one about the roof on the doc", [2], "(2)"), ("Put the spelling ones on the doc", [1], "(1)"), ("Put some of them on", None, "my 2 changes of wording"),
                ("yes, but only the one on the roof", [2], "(2)"), ("I'd love to see those in there", None, "my 2 changes of wording"), ("Fix them in the doc for me", None, "my 2 changes of wording")):
            with self.subTest(words):
                said = self.mark(words, numbers=numbers)
                self.assertEqual(self.asks.split(" on “")[0], f"Shall I put {asks}")
                self.assertEqual(said, google_docs_write.ASKED_FIRST)
        self.nothing_written()
        self.assertIn("ON THE DOC NOW: (1) and (2)", self.mark("yes"))

    def test_and_of_the_points_that_they_named(self):
        """Not of those that his model takes them for."""
        self.finds(CUT, change(2, "mended", "repaired"))
        self.told_a_review()
        self.turn_of("Hm")
        self.mark("Put 1 on the doc", numbers=[2])
        self.assertIn("Shall I put (1) on", self.asks)
        self.turn_of("Hm")
        self.mark("Put it on the doc", numbers=[2])
        self.assertIn("Shall I put (2) on", self.asks)
        self.turn_of("Hm")
        self.mark("Put all my corrections on the doc", numbers=[2])
        self.turn_of("Hm")
        self.mark("Put your suggestions on the doc", numbers=[2])
        self.assertIn("Shall I put my 2 changes of wording on", self.asks)
        bob = self.another("b" * 30, "Letter to Bob", "a-thread")
        self.told_a_review()
        self.mark("Put 1 on Letter to Bob", numbers=[2])
        self.assertIn("Shall I put (1) on “Letter to Bob”", self.asks)
        self.assertIs(self.flags.doc_question.review, bob)
        # But for a remark, it is everything else; but for a change, the other changes.
        google_docs._KEPT.clear()
        self.finds(CUT, change(2, "mended", "repaired"), problems=[wrong("It never says what it costs.", 2), wrong("It never says who pays.", 1)])
        self.told_a_review()
        for n, those in ((1, "(2) to (4)"), (3, "(4)")):
            self.turn_of("Hm")
            self.mark(f"Put all but {n} on the doc")
            self.assertIn(f"Shall I put {those} on", self.asks)
        self.nothing_written()

    def test_few_are_asked_about_in_their_own_words(self):
        """His model picks them: "the one about the strap" was another."""
        self.finds(CUT, change(2, "mended", "repaired"), change(2, "roof", "", why="Not needed."), change(2, "was", "is"),
                   problems=[wrong("It never says what it costs, " + "nor who is to pay for it " * 8, 2)])
        self.told_a_review()
        ask = "Put the ones about the roof on the doc"
        self.mark(ask, numbers=[1])
        self.assertRegex(self.asks, r"^Shall I put \(1\) on “Evening hours”, as a comment\? That is: It never says what it costs, nor .{20,70}…$")
        self.mark(ask, numbers=[3, 2])
        self.assertIn("That is: “hours was cut” → “hours were cut”; “", self.asks)
        self.assertNotIn("plural", self.asks)
        self.mark(ask, numbers=[1, 2, 3, 4])
        self.assertNotIn("That is", self.asks)

    def test_nor_beneath_the_list_where_they_said_no_with_the_link(self):
        self.finds(CUT)
        self.assertIn("Nothing was written on the doc.", self.told_a_review(f"Review {LINK} but don't write anything on it"))
        self.assertEqual(self.asks, "")
        self.told_a_review(f"Review {LINK} but dont put anything on it")
        self.assertEqual(self.asks, "")
        self.assertIn("ON THE DOC NOW: (1)", self.mark("ok, put number 1 on it then"))

    def test_where_they_say_no_nothing_is_asked_either(self):
        self.finds(CUT)
        for words in ("No, don't put them on the doc", "dont put them on the doc", "No thanks", "I can't have comments on my doc", "I'll add them myself", "Leave my doc alone",
                      "Never write on my doc", "Thanks, that helps", "What is the capital of Peru?", "Why?", ""):
            with self.subTest(words):
                self.told_a_review()
                self.turn_of("And so?")
                self.assertEqual(self.wont(words), google_docs_write.NOT_ASKED)
                self.assertEqual(self.asks, "")
        self.nothing_written()

    def test_where_others_see_it_he_asks_first(self):
        self.finds(CUT)
        sam = {"type": "user", "role": "reader", "emailAddress": "sam@example.com"}
        for others in ([sam], [{"type": "anyone", "role": "reader"}], [{"type": "domain", "role": "reader"}], [{"type": "group", "role": "writer", "emailAddress": "all@example.com"}]):
            with self.subTest(others):
                google_docs._KEPT.clear()
                self.shared_with(*others)
                said = self.asked_for()
                self.nothing_written()
                self.assertIn(google_docs_write.NOT_ON_IT_YET, said)
                self.assertEqual(self.asks, "Shall I put (1) on “Evening hours”, as a suggestion? Others can see that doc, and would see it there.")
        self.assertIn("ON THE DOC NOW", self.mark("Yes, do"))

    def test_and_where_drive_doesnt_say_who(self):
        """A shared drive's has no list, nor one that they may not share."""
        self.finds(CUT)
        for answer in ((200, {"shared": True}), (200, {}), (200, {"permissions": []}), (404, {}), (500, {})):
            with self.subTest(answer):
                google_docs._KEPT.clear()
                self.google.files = answer
                self.assertIn(google_docs_write.NOT_ON_IT_YET, self.asked_for())
                self.assertIn("Others can see that doc", self.asks)
        self.nothing_written()

    def test_one_who_had_it_once_doesnt_see_it(self):
        self.finds(CUT)
        self.shared_with({"type": "user", "role": "reader", "emailAddress": "sam@example.com", "deleted": True})
        self.assertIn("ON THE DOC NOW", self.asked_for())

    def test_once_he_has_asked_he_waits(self):
        """His model called it twice, and the second time it was known that
        others see the doc."""
        self.finds(CUT)
        self.told_a_review()
        self.shared_with({"type": "anyone", "role": "reader"})
        config = self.turn_of("Yes please")
        for _ in range(2):
            self.assertEqual(google_docs_write.make_tool().invoke({}, config=config), google_docs_write.ASKED_FIRST)
        self.nothing_written()
        # Nor is it another question by then.
        self.finds(CUT, change(2, "mended", "repaired"))
        self.shared_with()
        self.told_a_review()
        config = self.turn_of("I'd love to see those in there")
        for numbers in ([1], [2]):
            google_docs_write.make_tool().invoke({"numbers": numbers}, config=config)
        self.assertIn("Shall I put (1) on", self.ends(config))

    def test_he_asks_by_number_where_the_list_is_there_and_in_words_else(self):
        self.finds(CUT)
        self.told_a_review()
        config = self.turn_of("Put the one about the hours on")
        self.flags.beneath.append("Something else.")
        google_docs_write.make_tool().invoke({"numbers": [1]}, config=config)
        self.assertEqual(self.ends(config), ASKS_FOR_IT)
        self.assertEqual(self.wont("I'd like those in there", document=LINK, thread="another"), google_docs_write.NOT_TOLD_HERE)

    def test_he_doesnt_ask_about_a_doc_that_isnt_his_to_write_on(self):
        self.finds(CUT)
        self.told_a_review()
        self.turn_of("Hm")
        self.shared_with(his=None)
        self.assertIn(google_docs_write.ASKED_OF_THEM.split(".")[0][:7], self.wont("I'd like those in there"))
        self.assertEqual((self.asks, self.flags.beneath), ("", [google_docs_write.SHARE_IT.format(address=HIS)]))

    def test_and_where_they_shared_it_as_he_had_said(self):
        """He said with whom to share it, and not yet that others see it."""
        self.finds(CUT)
        self.shared_with({"type": "anyone", "role": "reader"}, his=None)
        self.told_a_review()
        self.assertEqual(self.asks, "")
        self.shared_with({"type": "anyone", "role": "reader"})
        self.assertEqual(self.mark("Put them on the doc"), google_docs_write.ASKED_FIRST)
        self.assertIn("Others can see that doc", self.asks)
        self.nothing_written()
        self.assertIn("ON THE DOC NOW", self.mark("yes"))

    def test_shown_the_list_again_he_looks_again_who_sees_it(self):
        self.finds(CUT)
        self.shared_with(his=None)
        self.told_a_review()
        self.assertIn(google_docs_write.SHARE_IT.format(address=HIS), self.beneath)
        self.shared_with()
        config = self.turn_of("Show me the list again")
        google_docs.make_tool().invoke({"document": LINK, "show_again": True}, config=config)
        self.assertNotIn("Share it", "\n".join(self.flags.beneath))
        self.assertTrue(self.ends(config).startswith("Shall I put (1) on"))

    def test_where_others_were_let_in_since_he_asks_too(self):
        self.finds(CUT)
        self.told_a_review()
        self.shared_with({"type": "anyone", "role": "reader"})
        self.assertEqual(self.mark("Yes please"), google_docs_write.ASKED_FIRST)
        self.assertIn("Others can see that doc", self.asks)
        self.nothing_written()
        self.assertIn("ON THE DOC NOW", self.mark("Yes please"))

    def another(self, doc_id, title, thread, *changes):
        """A review of another doc, told in that conversation."""
        doc = google_docs.Doc(title, [google_docs.Paragraph("They was late.")], "")
        review = google_docs.Review(doc, "", [], [google_docs.Point([1], "No.", 0, 8, "They were")], 0, 0, 0, google_docs.time.monotonic())
        review.told_in.add(thread)
        google_docs._keep(doc_id, review)
        return review

    def test_which_doc_he_means(self):
        """For the question that he has the code ask."""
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

    def test_another_doc_that_they_name_isnt_the_last_one(self):
        """By its title or its link, whatever his model says: it put them on
        the last one once (the last check of 1 January 2027)."""
        self.another("b" * 30, "Letter to Bob", "a-thread")
        self.finds(CUT)
        self.told_a_review()
        self.turn_of("Hm")
        self.assertEqual(self.decided("Put your suggestions on my Letter to Bob"), (False, "b" * 30, None))
        self.assertEqual(self.wont(f"Put your suggestions on {LINK.replace('1Ab', '2Ab')}"), google_docs_write.NONE_KEPT)
        self.assertEqual(self.wont(f"I'd like them on {LINK.replace('1Ab', '2Ab')}"), google_docs_write.ANOTHER_DOC)
        # One that he knows nothing of is asked about, by the name of the one he would write on.
        self.mark("Now put your suggestions on my cover letter")
        self.assertIn("“Evening hours”", self.asks)
        self.nothing_written()

    def test_a_number_of_the_last_list_isnt_one_of_this(self):
        """"Put only 1 on it", with a link, for which he goes through it
        again: a new review has numbers of its own."""
        self.finds(CUT, change(2, "mended", "repaired"))
        self.told_a_review()
        self.asked_for(f"Put only 1 on {LINK}")
        self.nothing_written()
        self.assertIn("Shall I put my 2 changes of wording", self.asks)

    def test_what_he_did_stands_where_a_second_call_fails(self):
        self.finds(CUT)
        self.told_a_review()
        with patch.object(google_docs_write, "_put", side_effect=self.marked_then_busy):
            self.assertEqual(self.wont(), google_docs_write.BUSY)
        self.assertTrue(self.flags.marked)

    def marked_then_busy(self, *args):
        self.flags.marked = True        # the other call of the same step
        raise ValueError(google_docs_write.BUSY)

    def test_a_message_of_his_marks(self):
        """What he says to it waits until it is seen to be so. No other's
        does."""
        self.assertFalse(google_docs_write.of_his_marks(self.turn_of("Put them on the doc")["metadata"]["turn_flags"]))
        self.finds(CUT)
        self.told_a_review()
        self.turn_of("Take them off the doc")
        self.assertFalse(google_docs_write.of_his_marks(self.flags), "he has put nothing on any")
        google_docs_write._remember(DOC_ID)
        # One that he is to open first is of no points of his yet.
        self.turn_of(f"Put your suggestions on {LINK}", thread="another")
        self.assertEqual((google_docs_write.of_his_marks(self.flags), self.flags.of_his_points), (True, False))
        for words, is_one in (("Put them on the doc", True), ("Did you put it on the doc?", True), ("Is it on there?", False), ("Take them off the doc", True),
                              ("Remove your suggestions", True), ("Which one matters most?", False), ("What is 12 times 14?", False), ("What do you think of it?", False),
                              ("Write me a limerick about a cat", False), ("Add a second verse", False), ("Fix the grammar in this: me and him goes", False)):
            with self.subTest(words):
                self.turn_of("Hm")
                self.turn_of(words)
                self.assertIs(google_docs_write.of_his_marks(self.flags), is_one)
                with patch.object(fritz_utils, "GOOGLE_DOCS_SUGGEST", False):
                    self.turn_of(words)
                    self.assertFalse(google_docs_write.of_his_marks(self.flags))

    def test_nor_on_a_reminder_nor_after_the_web(self):
        self.finds(CUT)
        self.told_a_review()
        self.assertEqual(self.wont(surface="scheduler"), google_docs_write.NOT_BY_A_REMINDER)
        self.told_a_review()
        config = self.turn_of("Yes please")
        self.flags.read_the_web = self.flags.looked_up = True
        with self.assertRaises(ValueError):
            google_docs_write.make_tool().invoke({}, config=config)
        self.nothing_written()

    def test_a_reminders_review_puts_nothing_there(self):
        self.finds(CUT)
        with self.assertRaises(ValueError):
            self.asked_for(surface="scheduler")
        self.nothing_written()

    def test_nor_from_a_list_told_elsewhere(self):
        self.finds(CUT)
        self.told_a_review()
        self.assertEqual(self.wont("Put your fixes in there", thread="another"), google_docs_write.NOT_TOLD_HERE)
        # With the doc in it he may go through it for them here.
        self.assertEqual(self.wont(f"Put your suggestions on {LINK}", thread="another"), google_docs_write.NONE_KEPT)
        self.assertEqual(self.wont(f"Go through {LINK} again and put your suggestions on it"), google_docs_write.NONE_KEPT)
        self.nothing_written()

    def test_once_in_a_message(self):
        self.finds(CUT, change(2, "mended", "repaired"))
        self.told_a_review()
        self.mark("Put 1 on it")
        self.assertEqual(self.wont("Put 1 on it", self.flags, numbers=[2]), google_docs_write.ONCE_A_TURN)
        self.assertEqual(len(self.doc.suggestions), 1)

    def test_no_such_review_nor_point(self):
        self.assertEqual(self.wont(), google_docs_write.NONE_KEPT)
        self.finds(CUT)
        self.told_a_review()
        self.assertEqual(self.wont("Put those on the Lighthouse doc", document="The Lighthouse"), google_docs_write.NOT_TOLD_HERE)
        self.assertIn("there is no point 2", self.wont("Put 2 on the doc"))
        self.told_a_review()
        self.assertIn("there is no point 2", self.wont("Put 2 on the doc"))
        self.assertIn("there is no point 9", self.wont("Add that ninth thing", numbers=[9]))
        self.nothing_written()

    def test_what_is_there_isnt_asked_about(self):
        self.finds(CUT)
        self.asked_for()
        self.assertEqual(self.wont("I'd like those in there too"), google_docs_write.ALL_THERE)
        self.assertEqual(self.asks, "")

    def test_remarks_alone_arent_put_there_unnamed(self):
        self.finds(problems=[wrong("It never says what it costs.", 2)])
        said = self.told_a_review()
        self.assertIn(google_docs_write.OFFER_REMARKS, said)
        self.assertEqual(self.asks, "")
        self.assertIn(google_docs_write.REMARKS_BY_NUMBER.format(those="(1)", is_are="is"), self.beneath)
        self.assertEqual(self.wont(), google_docs_write.NO_WORDS_FOR_IT)
        self.nothing_written()
        self.told_a_review()
        self.assertIn("(1) as a comment", self.mark("Put everything on the doc"))

    def test_he_has_no_account_yet(self):
        self.finds(CUT)
        google_docs_key.forget_marks()
        os.remove(self.key)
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

    def test_where_others_read_along_nothing_is_done_nor_offered(self):
        self.finds(CUT)
        said = self.told_a_review(private=False)
        self.assertNotIn(google_docs_write.TOOL, said)
        self.assertIn("Nothing was written on the doc.", said)
        self.assertEqual(self.asks, "")
        google_docs._KEPT.clear()
        self.assertIn(google_docs_write.ASK_ELSEWHERE, self.asked_for(private=False))
        self.assertEqual(self.wont("Yes please", private=False), google_docs_write.NOT_IN_PUBLIC)
        self.assertEqual(self.wont("Take them off", private=False, take_back=True), google_docs_write.NOT_IN_PUBLIC)
        self.nothing_written()

    def test_what_is_known_of_a_conversation_goes_with_it(self):
        self.finds(CUT)
        for thread, whose in (("a-thread", "a-thread"), (None, "a-thread"), ("a-thread", "the-desk")):
            with self.subTest(forgotten=thread, asked=whose):
                google_docs._KEPT.clear()
                self.told_a_review()
                if whose == "the-desk":
                    # Asked there, of a review that was first told here.
                    config = self.turn_of("Show me the list again", thread=whose)
                    google_docs.make_tool().invoke({"document": LINK, "show_again": True}, config=config)
                    self.assertIn("Shall I put", self.ends(config))
                google_docs.forget(OWNER, thread)
                self.assertIsNone(self.turn_of("Yes please", thread=whose)["metadata"]["turn_flags"].doc_asked)

    def test_without_the_setting_there_is_no_such_thing(self):
        self.load()
        self.assertIn(google_docs_write.TOOL, google_mcp.tools())
        self.assertIn("or has them asked first", google_docs.make_tool().description)
        with patch.object(fritz_utils, "GOOGLE_DOCS_SUGGEST", False):
            self.load()
            self.assertNotIn(google_docs_write.TOOL, google_mcp.tools())
            self.assertIn("It writes nothing on the doc, and can't", google_docs.make_tool().description)
            self.assertIn(google_docs.NOT_ON_IT, self.told_a_review())
            self.assertEqual(self.asks, "")


class TakingBack(_Writing):
    def both_kinds(self):
        self.finds(CUT, problems=[wrong("It never says what it costs.", 2)])
        self.told_a_review()
        self.mark("Put 1 and 2 on it")
        self.assertEqual((len(self.doc.suggestions), len(self.doc.comments)), (1, 1))

    def left(self):
        return len(self.doc.suggestions), len(self.doc.comments)

    def test_all_of_his_and_nobody_elses(self):
        self.both_kinds()
        theirs, before = self.doc.suggested_by_somebody("mended"), self.doc.text()
        said = self.mark("Take them off", take_back=True)
        self.assertEqual((list(self.doc.suggestions), self.doc.comments), ([theirs], {}))
        self.assertEqual(self.doc.text(), before)
        self.assertIn("TAKEN OFF THE DOC: (1) and (2), 2 of your suggestions and comments, and nothing else.", said)
        self.assertEqual(self.flags.beneath, ["Taken off the doc: (1) and (2)."])
        self.assertEqual(self.flags.did, ["taken 2 of my suggestions and comments off the doc"])
        self.assertIn("ON THE DOC NOW: (1)", self.mark("Put 1 on the doc"), "and they can go on once more")

    def test_what_they_ask_and_not_what_his_model_makes_of_it(self):
        self.both_kinds()
        self.mark("Take the second off the doc", numbers=[1])
        self.assertEqual(self.left(), (0, 1))
        self.assertEqual(self.flags.beneath, ["Taken off the doc: (2)."])
        self.assertIn("ON THE DOC NOW: (2) as a suggestion", self.mark("Put 2 on the doc", take_back=True))
        self.assertEqual(list(google_docs._KEPT[DOC_ID].on_it), [1, 2])

    def test_them_is_what_he_has_just_put_there(self):
        self.both_kinds()
        self.turn_of("Good, thanks. What is the capital of Peru?")
        said = self.mark("Take them off", take_back=True)
        self.assertEqual(self.asks, "Shall I take all that I have put there off “Evening hours”?")
        self.assertEqual(said, google_docs_write.ASKED_FIRST)
        self.assertEqual(self.left(), (1, 1))
        self.assertIn("TAKEN OFF THE DOC", self.mark("Yes please"))

    def test_what_isnt_sure_is_asked_first(self):
        """He took six off, asked to take off one that wasn't there."""
        self.both_kinds()
        for words, numbers, asks in (("Take the one about the hours off", [2], "Shall I take (2) off"), ("take the roof fix off again", None, "Shall I take all that I have put there off"),
                                     ("Put the first one back", [1], "")):
            with self.subTest(words):
                if asks:
                    self.mark(words, take_back=True, numbers=numbers)
                self.assertTrue(self.asks.startswith(asks))
        self.assertEqual(self.left(), (1, 1))
        self.turn_of("hm")
        self.mark("Take the one about the hours off", take_back=True, numbers=[2])
        self.assertIn("TAKEN OFF THE DOC: (2)", self.mark("yes"))
        self.assertEqual(self.left(), (0, 1))

    def test_where_they_say_no_nothing_is_asked(self):
        self.both_kinds()
        for words in ("Don't take them off", "dont take them off", "No, leave them there, I'll take them off myself", "Did you take them off? They aren't there", "Leave them"):
            with self.subTest(words):
                self.assertEqual(self.wont(words, take_back=True), google_docs_write.NOT_ASKED)
                self.assertEqual(self.asks, "")
        self.assertEqual(self.left(), (1, 1))

    def test_one_that_isnt_there(self):
        self.both_kinds()
        google_docs._KEPT[DOC_ID].points.append(google_docs._KEPT[DOC_ID].points[0])
        self.assertEqual(self.wont("Take 3 off"), google_docs_write.NOT_THERE_YET.format(points="(3)"))
        google_docs_write._BEFORE["a-thread"] = google_docs_write.Before(DOC_ID, did="put", points=[1, 2])
        self.assertIn("there is no point 4", self.wont("Take 4 off the doc"))
        self.assertEqual(self.wont("take that third thing off", take_back=True, numbers=[3]), google_docs_write.NOT_THERE_YET.format(points="(3)"))
        self.assertEqual(self.left(), (1, 1))

    def test_from_another_conversation(self):
        """He can't tell which is which there; and never says that one isn't
        there which he can't tell apart."""
        self.both_kinds()
        self.assertEqual(self.wont(f"Take 2 off {LINK}", thread="the-desk", take_back=True, numbers=[2]), google_docs_write.CANT_TELL)
        self.assertEqual(self.wont("Take the one about the roof off", thread="the-desk", take_back=True, numbers=[1]), google_docs_write.CANT_TELL)
        self.mark("Take those off again", thread="the-desk", take_back=True)
        self.assertEqual(self.asks, "Shall I take all that I have put there off “Evening hours”?")
        self.assertEqual(self.left(), (1, 1))
        self.assertIn("TAKEN OFF THE DOC: 2 of your", self.mark("yes", thread="the-desk"))

    def test_one_they_refused_is_told_apart_from_the_rest(self):
        self.both_kinds()
        self.doc.refuse(next(iter(self.doc.suggestions)))
        self.assertEqual(self.wont("Take 2 off the doc"), google_docs_write.NOT_THERE_YET.format(points="(2)"))
        self.assertEqual(len(self.doc.comments), 1)

    def test_google_does_it_and_its_answer_is_lost(self):
        self.both_kinds()
        answers = self.google.given

        def lost(method, path, body):
            status, said = answers(method, path, body)
            return (502, {}) if method == "POST" else (status, said)
        self.google.given = lost
        self.assertIn("TAKEN OFF THE DOC: (1) and (2)", self.mark("Take them off"))
        self.assertEqual(google_docs._KEPT[DOC_ID].on_it, {})
        self.google.given = answers
        self.assertIn("ON THE DOC NOW: (1)", self.mark("Put 1 on the doc"))
        self.google.given = lambda method, path, body: (502, {}) if method == "POST" else answers(method, path, body)
        self.assertEqual(self.wont("Take them off"), google_docs_write.UNSURE_BACK)
        self.assertTrue(self.flags.marked)

    def test_after_a_restart(self):
        """What is his on a doc, Google says: nothing is needed of what he
        kept but which doc it was, and by its link not even that."""
        for words, more, forgets in (("Remove your suggestions", {"take_back": True}, False), (f"Take your suggestions off {LINK}", {}, True)):
            with self.subTest(words):
                self.both_kinds()
                google_docs._KEPT.clear()
                google_docs_write.forget()
                if forgets:
                    google_docs_key.forget_marks()
                self.mark(words, **more)
                if not forgets:
                    self.assertEqual(self.left(), (1, 1))
                    self.mark("Yes")
                self.assertEqual(self.left(), (0, 0))

    def test_one_that_somebody_answered_stays(self):
        self.both_kinds()
        self.doc.answer("comments", next(iter(self.doc.comments)), "I know, Fritz.")
        said = self.mark("Take them off")
        self.assertEqual(self.left(), (0, 1))
        self.assertIn("1 of yours stays there, as somebody has answered it", said)

    def test_what_they_ask_to_have_off_isnt_put_on(self):
        """Whatever his model makes of it, where it isn't sure of which doc."""
        self.both_kinds()
        self.turn_of("Hm")
        self.mark("Take 2 off the doc", numbers=[1])
        self.assertIn("Shall I take (2) off", self.asks)
        self.assertEqual(self.left(), (1, 1))

    def test_one_they_accepted_is_let_be(self):
        """Google would take the thread, and leave the words."""
        self.both_kinds()
        next(iter(self.doc.suggestions.values()))["status"] = "ACCEPTED"
        self.assertEqual(self.wont("Take 1 and 2 off"), google_docs_write.NOT_THERE_YET.format(points="(2)"))
        google_docs_write._BEFORE["a-thread"] = google_docs_write.Before(DOC_ID, did="put", points=[1, 2])
        self.mark("Take them off")
        self.assertEqual(self.left(), (1, 0))

    def test_nothing_there(self):
        self.assertEqual(self.wont("Take them off the doc", take_back=True), google_docs_write.NO_DOC_KNOWN)
        self.both_kinds()
        self.mark("Take them off")
        self.assertEqual(self.wont("Take them off", take_back=True), google_docs_write.NOTHING_BACK)
        self.assertEqual(self.wont("And take that off too", take_back=True, document=LINK), google_docs_write.NOTHING_BACK)
        self.assertEqual(self.asks, "")

    def test_which_docs_is_forgotten_with_his_key(self):
        self.both_kinds()
        self.assertEqual(self.marks(), {"docs": [DOC_ID]})
        google_docs_key.forget_marks()
        self.assertFalse(os.path.exists(google_docs_key.marks_file()))

    def test_the_last_doc_is_last_and_they_are_no_more_than_so_many(self):
        for n in range(google_docs_write.MOST_DOCS + 3):
            google_docs_write._remember(f"doc-{n}")
        google_docs_write._remember("doc-9")
        docs = google_docs_write._marked_docs()
        self.assertEqual((len(docs), docs[0], docs[-2:]), (google_docs_write.MOST_DOCS, "doc-3", ["doc-52", "doc-9"]))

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
    ASKS = "Shall I put (1) on “Evening hours”, as a suggestion?"

    def test_a_whole_turn_that_writes(self):
        self.finds(CUT)
        said = self.a_turn(f"Put your suggestions on my doc {LINK}", asks_for(), AIMessage(content="One suggestion is there, sir."))
        self.assertEqual(len(self.doc.suggestions), 1)
        self.assertTrue(said["text"].startswith("One suggestion is there, sir."))
        self.assertIn("On “Evening hours” now: (1) as a suggestion", said["text"])

    def test_a_review_and_then_their_yes(self):
        """The question is the code's, and last; and their yes is to that."""
        self.finds(CUT)
        said = self.a_turn(f"Review {LINK}", asks_for(), AIMessage(content="One slip, sir."))
        self.assertTrue(said["text"].endswith(f"\n\n{self.ASKS}"))
        self.assertLess(said["text"].index("“hours was"), said["text"].index(self.ASKS))
        self.assertEqual(self.doc.writes, [])
        notices = []
        said = self.a_turn("Yes please", asks_for(name=google_docs_write.TOOL), AIMessage(content="It is there, sir."), notices=notices)
        self.assertEqual(len(self.doc.suggestions), 1)
        self.assertIn("On “Evening hours” now: (1) as a suggestion", said["text"])
        self.assertNotIn(self.ASKS, said["text"])
        self.assertEqual(notices, ["🖋️ Pencilling it on your doc."])
        self.assertIn(google_docs_write.DO_PUT, str(self.shown[0]))

    def test_at_the_desk_it_is_in_what_he_says(self):
        """Nothing goes beneath his reply there."""
        self.finds(CUT)
        with patch.object(mister_fritz, "BENEATH_SURFACES", frozenset()):
            said = self.a_turn(f"Review {LINK}", asks_for(), AIMessage(content="One slip, sir."))
        self.assertEqual(said["own_words"], f"One slip, sir.\n\n{ASKS_FOR_IT}")

    def reviewed(self):
        self.finds(CUT)
        self.a_turn(f"Review {LINK}", asks_for(), AIMessage(content="One slip, sir."))

    def test_a_yes_to_something_else_by_then(self):
        """Six of his were written at a yes to another question of his (the
        last check of 1 January 2027)."""
        self.reviewed()
        self.a_turn("What is for dinner?", AIMessage(content="Shall I look for a recipe, sir?"))
        said = self.a_turn("Yes please", asks_for(name=google_docs_write.TOOL), AIMessage(content="Very good, sir."))
        self.assertEqual((said["text"], self.doc.writes), ("Very good, sir.", []))

    def test_a_yes_that_was_sent_before_he_asked(self):
        self.reviewed()
        said = self.a_turn("ok", asks_for(name=google_docs_write.TOOL), AIMessage(content="Very good, sir."), sent_at=time.time() - 60)
        self.assertEqual((said["text"], self.doc.writes), ("Very good, sir.", []))

    def test_what_he_only_promises_is_asked_all_the_same(self):
        """ "One moment while I attend to it", and nothing came of it."""
        self.finds(CUT, change(2, "mended", "repaired"), problems=[wrong("It never says what it costs.", 2)])
        self.a_turn(f"Review {LINK}", asks_for(), AIMessage(content="Two slips, sir."))
        self.a_turn("What is for dinner?", AIMessage(content="Fish, sir."))
        says = "One moment while I attend to it, sir."
        for words, ask in (("Put all but 2 on the doc", "Shall I put (3) on"), ("Put all but 1 on the doc", "Shall I put my 2 changes of wording on"), ("Great, put that in the doc", "Shall I put my 2 changes of wording on"),
                           ("put the last one on the doc", "Shall I put (3) on")):
            with self.subTest(words):
                said = self.a_turn(words, AIMessage(content=says))
                self.assertTrue(said["text"].startswith(f"{says}\n\n{ask}"), said["text"])
                self.a_turn("What is for dinner?", AIMessage(content="Fish, sir."))
        self.assertEqual(self.doc.writes, [])
        for words in ("Put them on my tab", "Take them off the doc"):
            self.assertEqual(self.a_turn(words, AIMessage(content=says))["text"], says)

    def test_a_promise_that_nothing_comes_of_is_answered(self):
        self.reviewed()
        self.a_turn("What is for dinner?", AIMessage(content="Fish, sir."))
        for says in ("I shall revert the changes to the document immediately.", "Very well. I shall apply the revision to the document as requested.",
                     "I'll put it in your doc at once, sir.", "I will take them off the document.", "I shall lower myself to the task of placing those suggestions upon the document.",
                     "I shall make the corrections in the document directly."):
            with self.subTest(says):
                self.assertEqual(self.a_turn("undo that", AIMessage(content=says))["text"], f"{says}\n\n{google_docs_write.NOT_SO}")
        for says in ("I shall refrain from applying those observations to the document for the time being.", "I shall leave the document as it is, sir.",
                     "I shall apply the first correction to the document, provided you would have me do so.", "Once you say so, I shall put them on the document.",
                     "I shall take a look at your document.", "I shall put my mind to it and look at your document.", "I will not add anything to the document.", "I shall put together a list of the slips in the document.",
                     "I shall address the slips in the document one by one.", "I shall add that to your shopping list."):
            with self.subTest(says):
                self.assertEqual(self.a_turn("undo that", AIMessage(content=says))["text"], says)
        # Where it ends on the question, that says it.
        says = "I shall place them upon the document."
        self.assertEqual(self.a_turn("Great, put that in the doc", AIMessage(content=says))["text"], f"{says}\n\n{ASKS_FOR_IT}")
        self.assertEqual(self.doc.writes, [])

    def test_what_isnt_sure_ends_on_a_question(self):
        self.reviewed()
        self.a_turn("What is for dinner?", AIMessage(content="Fish, sir."))
        said = self.a_turn("I'd like those in there", asks_for(name=google_docs_write.TOOL), AIMessage(content="By all means, sir."))
        self.assertEqual((said["text"], self.doc.writes), (f"By all means, sir.\n\n{ASKS_FOR_IT}", []))
        self.a_turn("yes", asks_for(name=google_docs_write.TOOL), AIMessage(content="It is there, sir."))
        self.assertEqual(len(self.doc.suggestions), 1)

    def test_it_stands_there_once(self):
        """Where he wrote it himself as well."""
        self.reviewed()
        self.a_turn("What is for dinner?", AIMessage(content="Fish, sir."))
        said = self.a_turn("I'd like those in there", asks_for(name=google_docs_write.TOOL), AIMessage(content=f"By all means, sir.\n\n{ASKS_FOR_IT}"))
        self.assertEqual(said["text"].count(self.ASKS), 1)
        self.a_turn("yes", asks_for(name=google_docs_write.TOOL), AIMessage(content="It is there, sir."))
        self.assertEqual(len(self.doc.suggestions), 1)

    def test_what_he_says_he_did_where_they_are_only_asked(self):
        self.reviewed()
        self.a_turn("What is for dinner?", AIMessage(content="Fish, sir."))
        said = self.a_turn("I'd like those in there", asks_for(name=google_docs_write.TOOL), AIMessage(content="I have processed that point for you."))
        self.assertEqual(said["text"], f"I have processed that point for you.\n\n{google_docs_write.NOT_SO}\n\n{ASKS_FOR_IT}")

    def test_the_question_is_beneath_and_not_kept_with_what_he_says(self):
        """It has the doc's own words in it, and he wrote it himself once he
        had seen it there."""
        self.reviewed()
        self.a_turn("What is for dinner?", AIMessage(content="Fish, sir."))
        said = self.a_turn("I'd like those in there", asks_for(name=google_docs_write.TOOL), AIMessage(content="By all means, sir."))
        self.assertEqual(said["own_words"], "By all means, sir.")
        self.a_turn("Why the first?", AIMessage(content="It is plural, sir."))
        self.assertNotIn("Shall I", str(self.shown[0]))
        self.assertNotIn("hours were cut", str(self.shown[0]))

    def test_thanked_for_it_he_may_tell_what_he_did(self):
        self.finds(CUT)
        says = "You are welcome. I have placed one suggestion on the document."
        for words, true in (("Thank you, Fritz!", True), ("Lovely, and which was it?", True), ("Now add the one on the roof to it", False)):
            with self.subTest(words):
                google_docs_write._BEFORE["a-thread"] = google_docs_write.Before(DOC_ID, did="put", points=[1])
                google_docs_write._remember(DOC_ID)
                self.turn_of(words)
                self.assertEqual(google_docs_write.not_so(says, words, self.flags, True), "" if true else google_docs_write.NOT_SO)

    def test_whether_it_is_there_opens_no_doc(self):
        self.reviewed()
        self.a_turn("What is for dinner?", AIMessage(content="Fish, sir."))
        read = len(self.google.reads())
        for words in ("Did you put it on the doc?", f"Did you put it on {LINK}?"):
            with self.subTest(words):
                self.assertEqual(self.a_turn(words, AIMessage(content="Nothing is there yet, sir."))["text"], "Nothing is there yet, sir.")
        self.assertEqual(len(self.google.reads()), read)

    def test_he_does_nothing_of_it_and_is_sent_to(self):
        for says in ("I have applied the first correction to the document.", "Very good, sir."):
            with self.subTest(says):
                google_docs._KEPT.clear()
                self.holds(para(HOURS))
                self.reviewed()
                written = []
                said = self.a_turn("ok do the first one then", AIMessage(content=says), asks_for(name=google_docs_write.TOOL, numbers=[1]),
                                   AIMessage(content="It is there now, sir."), written=written)
                self.assertEqual(len(self.doc.suggestions), 1)
                self.assertTrue(said["text"].startswith("It is there now, sir."))
                self.assertNotIn(says, "".join(written), "the first was never shown")
                self.assertNotIn(says, str(self.shown[1]), "nor is he shown it")
                self.assertIn("They wrote: “ok do the first one then” That asks for it.", str(self.shown[1]))

    def test_sent_to_open_one_where_he_has_gone_through_none(self):
        """"Go through B and put your suggestions on it": sent to this doc and
        its points, he would have written on the last."""
        self.finds(CUT)
        said = self.a_turn(f"Go through {LINK} and put your suggestions on it", AIMessage(content="At once, sir."), asks_for(), AIMessage(content="One is there, sir."))
        self.assertIn(f"Call {google_docs.TOOL} now, with the link or the title in those words", str(self.shown[1]))
        self.assertEqual(len(self.doc.suggestions), 1)
        self.assertIn("On “Evening hours” now", said["text"])

    def test_sent_once_and_not_into_another_review(self):
        self.reviewed()
        read = len(self.google.reads())
        says = AIMessage(content="I have placed them on the document.")
        for words, times in (("Put them on please", 2), ("Did you put it on the doc?", 1), ("Take them off the doc", 1)):
            with self.subTest(words):
                self.assertEqual(self.a_turn(words, *[says] * times)["text"], f"{says.content}\n\n{google_docs_write.NOT_SO}")
        self.assertEqual((len(self.google.reads()), self.doc.writes), (read, []))

    def test_what_he_said_stands_where_asking_again_fails(self):
        self.reviewed()
        says, written = "I have placed them on the document.", []
        said = self.a_turn("Put them on please", AIMessage(content=says), AIMessage(content=""), written=written)
        self.assertEqual(said["text"], f"{says}\n\n{google_docs_write.NOT_SO}")
        self.assertTrue(written[-1].startswith(says) and written[-1].endswith(google_docs_write.NOT_SO))

    def test_stopped_before_he_has_done_it_his_claim_isnt_kept(self):
        # Long enough that some of it would have been shown by then.
        says, again = ("I have placed them on the document. " * 8).strip(), ("They are on your document, sir. " * 8).strip()
        for words, first, second in (("Put them on please", says, None), ("Yes please", says, None), ("Yes please", says, again)):
            with self.subTest(words, second=second):
                self.reviewed()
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

    def test_what_he_wrote_beside_the_call_isnt_shown(self):
        """Nothing is on the doc yet as he says it."""
        self.reviewed()
        written = []
        said = self.a_turn("Yes please", asks_for(name=google_docs_write.TOOL, saying="I have placed them on the document. " * 8), AIMessage(content="It is there, sir."),
                           written=written)
        self.assertNotIn("I have placed", said["text"] + "".join(written))

    def test_going_round_in_circles_his_claim_is_answered_too(self):
        self.reviewed()
        google_docs_write._remember(DOC_ID)
        calls = [asks_for(name=google_docs_write.TOOL, saying="I have placed them on the document.") for _ in range(2)]
        with patch.object(mister_fritz, "AGENT_RECURSION_LIMIT", 4), patch.object(google_docs_write, "_put", side_effect=ValueError(google_docs_write.BUSY)):
            said = self.a_turn("Yes please", *calls)
        self.assertIn("going round in circles", said["text"])
        self.assertTrue(said["text"].endswith(google_docs_write.NOT_SO))

    def test_a_reply_of_something_else_is_shown_as_it_comes(self):
        """After a review, all that they asked was held back, and sent back to
        him as if it were of the doc."""
        self.reviewed()
        for words, says in (("Write me a limerick about a cat", "There once was a cat in the hall. " * 9), ("Add a second verse, please", "Who never did answer a call. " * 9),
                            ("Fix the grammar in this: me and him goes there", "He and I go there. Done. " * 9), ("No, don't put them on the doc", "Very good, sir. " * 9)):
            with self.subTest(words):
                written = []
                self.assertEqual(self.a_turn(words, AIMessage(content=says.strip()), written=written)["text"], says.strip())
                self.assertEqual(len(self.shown), 1)
                self.assertGreater(len(written), 1, "it came in parts")

    def test_he_says_so_and_it_isnt(self):
        self.reviewed()
        written = []
        says = AIMessage(content="I have placed it on the document, sir.")
        said = self.a_turn("Yes please", says, says, written=written)
        self.assertEqual(said["text"], f"I have placed it on the document, sir.\n\n{google_docs_write.NOT_SO}")
        self.assertTrue(written[-1].endswith(google_docs_write.NOT_SO))
        # And so after a tool that refused.
        self.reviewed()
        os.remove(self.key)
        said = self.a_turn("Yes please", asks_for(name=google_docs_write.TOOL), says)
        self.assertTrue(said["text"].endswith(google_docs_write.NOT_SO))
        self.assertEqual(len(self.shown), 2, "he had called it, and isn't asked again")
        self.assertEqual(self.doc.writes, [])

    def test_nor_where_they_asked_as_if_of_what_was_done(self):
        """"Did you see it? Put it on the doc, please" is no question of what
        he did alone."""
        self.reviewed()
        google_docs_write._remember(DOC_ID)
        says = "I have placed it on your document, sir."
        for words in ("Did you see my note? Put it on the doc, please", "Why not put it on the doc?", "How about those suggestions, on the doc?"):
            with self.subTest(words):
                self.assertTrue(self.a_turn(words, AIMessage(content=says))["text"].endswith(google_docs_write.NOT_SO))

    def test_without_the_setting_nothing_is_added(self):
        self.finds(CUT)
        says = "I have placed my notes on the document in the list below."
        with patch.object(fritz_utils, "GOOGLE_DOCS_SUGGEST", False):
            self.assertEqual(self.a_turn(f"Review {LINK}", asks_for(), AIMessage(content=says))["own_words"], says)

    def test_of_what_he_did_before_he_may_tell(self):
        self.finds(CUT)
        self.a_turn(f"Put your suggestions on {LINK}", asks_for(), AIMessage(content="One is there, sir."))
        says = "I have placed one on the document, sir."
        self.assertEqual(self.a_turn("Did you put it on the doc?", AIMessage(content=says))["text"], says)
        self.assertTrue(self.a_turn("Put it on the doc", AIMessage(content=says))["text"].endswith(google_docs_write.NOT_SO))

    def test_words_of_the_docs_own_that_changed_are_told_whatever_he_says(self):
        self.finds(CUT)
        self.doc.lands = True
        said = self.a_turn(f"Put your suggestions on {LINK}", asks_for(), AIMessage(content="All is well, sir."))
        self.assertIn(google_docs_write.CHANGED_TOLD.format(at=" at “The hours were cut in 2011.”"), said["text"])

    def test_taking_back_is_no_review_to_be_made_up(self):
        """Their message has the doc's link, and nothing opened it: he isn't
        sent to."""
        self.finds(CUT)
        self.a_turn(f"Put your suggestions on {LINK}", asks_for(), AIMessage(content="One is there, sir."))
        google_docs._KEPT.clear()
        asked = len(self.model.asked)
        for says in ("They are off the document, sir.", "There is nothing of mine on it, sir."):
            call = AIMessage(content="", tool_calls=[{"name": google_docs_write.TOOL, "args": {"document": LINK, "take_back": True}, "id": "back"}])
            self.assertEqual(self.a_turn(f"Take your suggestions off {LINK}", call, AIMessage(content=says))["own_words"], says)
        self.assertEqual(self.doc.suggestions, {})
        self.assertEqual(len(self.model.asked), asked)

    def test_a_review_made_up_as_he_is_sent_to_put_it_there(self):
        self.finds(CUT)
        made_up = "I have gone through your document, sir. It is well argued, but the second paragraph is weak and its dates contradict each other."
        with patch.object(google_docs, "untrue", return_value=True):
            said = self.a_turn(f"Put your suggestions on {LINK}", AIMessage(content="At once, sir."), AIMessage(content=made_up))
        self.assertNotIn("well argued", said["text"])
        self.assertEqual(self.doc.writes, [])


class WhatHeClaims(unittest.TestCase):
    def test_that_something_is_on_the_doc(self):
        for said in (
                "I have placed my suggested revisions and comments on the document as promised.", "I've put them on the doc.",
                "I have applied several corrections to your document regarding grammar.", "I have removed the suggestions and comments from the document as requested.",
                "The suggestions are now on your document, sir.", "Your document now carries my remarks.", "I have marked up The Lighthouse for you.",
                "Very well. I added the first point to the doc as a comment.", "The corrections have been placed directly in the margin.",
                "I left three notes in the margins of your essay.", "They are on the doc.", "I have included the final point in the document as well.",
                "I have reinstated the suggestions on the document.", "I have submitted several corrections to the document.",
                "I have reviewed the document and added my suggestions to the margins.", "I have gone ahead and placed the changes on your document, sir.",
                "Your document has been updated with my suggestions.", "You will find them in the margins of your document.", "You'll find my suggestions on the document.",
                "Each has been added to the document as a suggestion.", "All of them have now been put on your doc."):
            with self.subTest(said):
                self.assertTrue(google_docs_write.claims(said, True))

    def test_and_in_fewer_words_where_they_asked_for_it(self):
        for said in ("It is done, sir.", "As you wish: I have added them.", "Done.", "I have added them, sir.", "The suggestions are in place.", "I have made the changes.", "I have removed them.",
                     "They are on the doc.", "I've taken all of them off.", "I have processed that point for you.",
                     "I have updated the cover letter with the specific spelling corrections identified during my review."):
            with self.subTest(said):
                self.assertTrue(google_docs_write.claims(said, True))
                self.assertFalse(google_docs_write.claims(said))

    def test_nor_is_a_review_one(self):
        for said in (
                "I have noted six slips in your document.", "A comma has been left out of the text.", "There is a claim made in the document that isn't borne out.",
                "Your document has been gone through.", "I have made several observations on the document.", "I have marked six points in the document as weak.",
                "It is in the document that the dates disagree.", "The corrections are mostly small.", "I have read the document and set out what I found.",
                "I have ranked them in the order they come in the document.", "I have sorted my points by where they are in the document.", "I have gone through the document and noted three things.",
                "You will find the error in the second paragraph of the document.", "It has been noted in the document that the dates disagree.",
                "I have identified several corrections for the document.", "I have proofread it and listed the changes to your document."):
            with self.subTest(said):
                self.assertFalse(google_docs_write.claims(said), said)

    def test_or_isnt(self):
        for said in (
                "I am happy to place my suggested corrections onto the document for you.", "I have not yet placed these on the document itself.",
                "Shall I put them on the doc?", "I can add number 3 to the document as a comment.", "I cannot place these directly into the document.",
                "If you wish, I will mark it up.", "The document contradicts itself on the date of the strap.", "I found six slips in your document.",
                "There is nothing of mine on that doc.", "You will need to run the command first.", "I have read the document with care.",
                "I have listed my remarks on your document, sir.", "Nothing was put on the document.", "Once they are on the doc, you may accept each.",
                "Once you say so, you will find them on the document.", "If you share it with me, you will find them in the margins.", "You won't find them on the document yet.",
                "As I expressed before, I have catalogued fifteen points of concern.", "I have sorted my points by where they are in the document."):
            with self.subTest(said):
                self.assertFalse(google_docs_write.claims(said, True))


OTHER = "2Bb" + "y" * 30
TITLES = {DOC_ID: "Evening hours", OTHER: "Letter to Bob", "3Cc" + "z" * 30: "Notes", "4Dd" + "w" * 30: "Take them off the doc"}


class WhatTheyAsk(unittest.TestCase):
    """Nothing is written at a sentence of theirs that isn't known to him."""

    def asked(self, words):
        """(what, which points, of which doc, how), for what it is taken for."""
        made = google_docs_write._request(words, TITLES)
        how = made and " ".join(filter(None, ["again" if made.again else "", made.as_a and f"as a {made.as_a}", "by place" if made.by_place else ""]))
        return made and (made.kind, made.what, *([made.numbers] if made.numbers else []), *([made.doc] if made.doc else []), *([how] if how else []))

    def are(self, *known):
        for words, asks in known:
            with self.subTest(words):
                self.assertEqual(self.asked(words), asks)

    def test_for_points_of_his_on_a_doc(self):
        them = ("put", "them", "the")
        self.are(
            ("Put them on the doc", them), ("put them on", them), ("Put your suggestions on my document, please", ("put", "his", "the")), ("Add 1 to 3 to the doc", ("put", "some", [1, 2, 3], "the")),
            ("Put (1) and (3) on my Google Doc", ("put", "some", [1, 3], "the")), ("Put 2-4 on the doc", ("put", "some", [2, 3, 4], "the")), ("put the first two on the doc", ("put", "some", [1, 2], "the", "by place")),
            ("Put the last one on the doc", ("put", "some", [-1], "the", "by place")), ("Put the last two on the doc", ("put", "some", [-2, -1], "the", "by place")),
            ("Put the 2nd on the doc", ("put", "some", [2], "the", "by place")), ("Put number two on the doc", ("put", "some", [2], "the")), ("Put points one and three on the doc", ("put", "some", [1, 3], "the")),
            ("Put all of it on the doc", ("put", "all", "the")), ("Put all your suggestions on the doc", ("put", "his", "the")), ("Put all but the second on the doc", ("put", "but", [2], "the", "by place")),
            ("Put all 4 on the doc", ("put", "count", [4], "the")), ("put the 3 changes on the doc", ("put", "count", [3], "the")), ("add all five of them to the doc", ("put", "count", [5], "the")), ("put them both on the doc", ("put", "count", [2], "the")),
            ("Could you put them in the doc?", them), ("Put them on the doc! 🙂", them), ("Actually, put them back on", them), ("I'd like you to put them on the doc, Fritz, with your reasons", them), ("ok, put them on the doc, thanks", them),
            ("Yes. Put them on the doc.", them), ("put them back on the doc again", them), ("Put 1 on the doc as a comment", ("put", "some", [1], "the", "as a comment")),
            ("put them on the doc as comments", (*them, "as a comment")), ("Suggest those changes in the margin", ("put", "his", "the")), ("Put the first, 4 and 5 on the doc", ("put", "some", [1, 4, 5], "the", "by place")))

    def test_or_on_one_that_they_give(self):
        its = ("put", "his", DOC_ID)
        self.are(
            (f"Mark up {LINK}", its), (f"Mark {LINK} up", its), (f"Could you suggest edits on <{LINK}>?", its), (f"Review {LINK} and put your changes on it", (*its, "again")),
            (f"{LINK} put your changes there", its), ("Put them on evening hours", ("put", "them", DOC_ID)), ("Put them on my “Evening Hours” doc", ("put", "them", DOC_ID)), ("Mark up Letter to Bob", ("put", "his", OTHER)),
            ("Put your suggestions on my Google Doc, Evening hours", its), ("Review my Evening hours doc and mark it up", (*its, "again")), (f"Put 1 on {LINK}", ("put", "some", [1], DOC_ID)),
            (f"Go through {LINK} again and put your suggestions on it", (*its, "again")), (f"Make your suggestions on {LINK}", its),
            (f"{LINK} take your suggestions off", ("back", "his", DOC_ID)), (f"{LINK}: put your suggestions on {LINK}", its))
        # Of two that are called that, it can't be told which.
        self.assertIsNone(google_docs_write._request("Put your suggestions on Evening hours", {**TITLES, "5Ee" + "v" * 30: "Evening hours"}))

    def test_or_off_it(self):
        self.are(
            ("Take them off", ("back", "them")), ("take them off again, please", ("back", "them")), ("undo that", ("undo", "them")), ("Remove your suggestions", ("back", "his")), ("Take 2 off", ("back", "some", [2])),
            ("Take the second off the doc", ("back", "some", [2], "the", "by place")), ("Could you take them all off, please?", ("back", "all")), (f"Delete your edits from {LINK}", ("back", "his", DOC_ID)),
            ("Remove all but 1", ("back", "but", [1])))

    def test_or_the_same_with_others(self):
        self.are(
            ("and the last one as well", ("more", "some", [-1], "by place")), ("great, and 2 too", ("more", "some", [2])), ("add 1 and 3", ("more", "some", [1, 3])), ("3 as well please", ("more", "some", [3])),
            ("Add number 3 as a comment", ("more", "some", [3], "as a comment")))

    def test_or_yes(self):
        for words in ("Yes please", "yes", "Yes, go ahead", "ok", "Sure! 👍", "yes, do", "Of course.", "Please do", "yes, do that", "Yes, thanks", "ok, go ahead, thanks",
                      "ok please, thank you", "y", "yes, go for it", "yes you may", "Great, yes", "just do it", "yes, perfect"):
            with self.subTest(words):
                self.assertEqual(self.asked(words), ("yes", "them"))
        self.are(
            ("1 and 4", ("yes", "some", [1, 4])), ("- 2\n- 5", ("yes", "some", [2, 5])), ("the second one please", ("yes", "some", [2], "by place")), ("yes, but only 1", ("yes", "some", [1])),
            ("just 1 and 3", ("yes", "some", [1, 3])), ("Do 2", ("yes", "some", [2])), ("yes, but 2 only", ("yes", "some", [2])), ("yes, but 1 and 3 only", ("yes", "some", [1, 3])),
            ("yes but not 2", ("yes", "but", [2])), ("yes, not 2", ("yes", "but", [2])), ("2. please", ("yes", "some", [2])), ("All but 2, please", ("yes", "but", [2])), ("yes, except the first", ("yes", "but", [1], "by place")), ("yes, all 4", ("yes", "count", [4])), ("yes, both", ("yes", "count", [2])), ("both of them", ("yes", "count", [2])),
            ("yes, the 4 changes", ("yes", "count", [4])), ("yes to all", ("yes", "all")), ("All of them, please", ("yes", "all")), ("yes, 2", ("yes", "among", [2])), ("yes to 1 and 3", ("yes", "among", [1, 3])),
            ("yes, and 5", ("yes", "plus", [5])), ("yes, and number 1 as well", ("yes", "plus", [1])), ("yes, 1 too", ("yes", "plus", [1])), ("yes, as comments", ("yes", "them", "as a comment")),
            ("Yes, on the doc", ("yes", "them", "the")))

    def test_nothing_that_can_mean_something_else(self):
        for words in (
                # No, in any spelling.
                "No, don't put them on the doc", "dont put them on the doc", "Please dont put them on the doc", "don’t put them on the doc", "not on the doc", "never put them on the doc",
                "I can't have comments on my doc", "Leave them on the doc", "No, leave them there, I'll take them off myself", "dont take them off", "Put nothing on the doc",
                "absolutely not", "no, 2", "1 yes, 2 no", "yes 👎", "of course not", "Of course not 2", "please not 2", "certainly not 1 and 3",
                # Thanks, or praise.
                "ok thanks", "Okay, great, thank you", "ok great", "ok, nice", "all good, thanks", "All good!", "all great, thanks", "Ok thanks, that will do", "Good, thanks", "great", "Thanks", "Absolutely perfect", "definitely good, thanks",
                "thanks for number 2 too", "Put them on the doc 👎", "Put them on the doc? No",
                # A question, or something told.
                "Did you put it on the doc?", "Put them on the doc?", "Did you take them off?", "How do I remove a suggestion?", "Why not put them on the doc?", "I put them on the doc", "yes?",
                f"Do you have any suggestions for {LINK}?", f"Any comments on {LINK}?", f"What would you change in {LINK}?", f"Review {LINK}. My boss left comments on it", "Yes, I saw them",
                # In the chat.
                f"Review {LINK}, suggestions in the chat only please", f"Go through {LINK} and give me your comments here",
                # Of which points isn't said, or to whom; or how.
                "Put the spelling ones on the doc", "Put some of them on the doc", "Put two of them on the doc", "Put two on the doc", "Put the one on money on the doc", "Take the one about the roof off",
                "Put number 2 and the one on the doc", "Put 1.5 on the doc", "Put them on the doc at 5", "Put 3/4 on the doc", "Put the top one on the doc", "Put all but those on the doc",
                "put 3 on the doc first", "do 3 first", "yes, just the comments", "remove your comments", "Delete the comments", f"Go through {LINK} and add comments only to it", "Put 5 to 2 on the doc",
                # Of which doc.
                "Put them on my cover letter", "Can you also mark up my cover letter?", f"Put them on {LINK}, as in {LINK.replace('1Ab', '2Ab')}", "Put them on https://example.com/x",
                f"Put them on Letter to Bob and {LINK}", "Put them on https://docs.google.com/spreadsheets/d/" + "q" * 30, "Put them on Evening hours 2", "Mark up chapter 2 please", "and put 2 on the notes",
                # Of something else.
                "do it again", "again please", "", "²", "🙂", "Hm.", "Take one", "Evening hours", LINK, f"Review {LINK}", "Take it from there", "Put my doc on it", "delete my doc", "Delete the second sentence",
                "Take those", "three", "and a limerick too", "Milk and eggs as well", "put a comma in the doc", "Write me a limerick", "Add a second verse", f"Review {LINK} and take your suggestions off it",
                # Both, or after one another.
                "Take them off and put 3 on", "Take them off and on again", "Make the doc", "Put them up on the doc 2", "Mark them on the doc", "Make the changes in my doc", "Fix them in the doc",
                # Not their own words, or too many.
                "> put them on the doc", "He wrote:\n> put them on the doc", "Put them on the doc " + "please " * 80, "Put them on \0d", f"{LINK} yes, on it",
                f"{LINK} put your suggestions on {LINK.replace('1Ab', '2Ab')}"):
            with self.subTest(words):
                self.assertIsNone(google_docs_write._request(words, TITLES))

    def test_a_title_is_no_word_of_theirs(self):
        """Nor one of common words a doc they name."""
        self.assertEqual(self.asked("Take them off the doc"), ("back", "them", "the"))
        # "Notes" is a doc of theirs, and "Doc 2": but by those words he can't know it.
        self.assertEqual(google_docs_write._request("2 please", {DOC_ID: "Doc 2"}), google_docs_write._Request("yes", "some", [2]))
        self.assertIsNone(self.asked("Put them on my take on dogs"))

    def test_nothing_is_slow(self):
        for words in ("x" * 90_000, "{" + "a" * 90_000 + "}", "http" * 20_000, "put them " * 9_000, "1-" * 190, "?" * 90_000, f"{LINK} " * 400, "a." * 40_000, "what " * 9_000):
            with self.subTest(words[:12]):
                began = time.perf_counter()
                google_docs_write._request(words, TITLES)
                for look in (google_docs_write._docs_in, google_docs_write._bare, google_docs_write._says_no):
                    look(words)
                google_docs_write._asks_what_he_did(words, google_docs_write.Before(DOC_ID), "a-thread")
                self.assertLess(time.perf_counter() - began, 1)


class WhatHeIsToldBefore(_Writing):
    def rule(self, words, to_open=False, **more):
        config = self.turn_of(words, **more)
        return google_docs_write.rule(config["metadata"], words, to_open)

    def test_it(self):
        self.assertEqual(self.rule("Yes please"), "")
        self.assertEqual(self.rule("I want suggestions in the doc", True), google_docs_write.OPEN_AND_MARK)
        self.assertEqual(self.rule(f"Put your suggestions on {LINK}", True), google_docs_write.OPEN_AND_MARK)
        self.assertEqual(self.rule("Review the doc", True), "")
        self.finds(CUT)
        self.told_a_review()
        self.assertEqual(self.rule("Yes please"), google_docs_write.DO_PUT)
        self.assertEqual(self.rule("Yes please"), "", "it was for the one message")
        self.assertEqual(self.rule("Add them to it"), google_docs_write.HAS_A_LIST)
        self.assertEqual(self.rule("Hm, why?"), "")
        self.assertEqual(self.rule("Add them to it", thread="another"), "")
        self.assertEqual(self.rule("Add them to it", private=False), "")
        self.assertEqual(self.rule("Put them on the doc", surface="scheduler"), "")
        self.assertEqual(self.rule("dont add them to it"), "")
        self.told_a_review()
        self.assertEqual(self.rule("Hm, why the first?"), google_docs_write.WAS_ASKED.format(question="put (1) on “Evening hours”, as a suggestion"))
        self.told_a_review()
        self.mark()
        self.assertEqual(self.rule("Take them off"), google_docs_write.DO_BACK)
        self.assertEqual(self.rule("Take them off it again"), google_docs_write.HAS_BACK)

    def test_what_is_there_so_far(self):
        """"Did you put it on the doc?" had him go through it once more."""
        self.assertEqual(self.rule("Did you put it on the doc?"), "")
        self.finds(CUT, change(2, "mended", "repaired"))
        self.told_a_review()
        so = google_docs_write.SO_FAR.format
        self.assertEqual(self.rule("Did you put it on the doc?", True), so(so="Nothing of yours is on “Evening hours” now."))
        self.assertTrue(self.flags.of_his_points)
        self.told_a_review()
        self.mark("Put 2 on the doc")
        self.assertEqual(self.rule("Which ones did you put on the doc?"), so(so="Of your points, (2) was put on “Evening hours”, and the others weren't."))
        self.assertIn("What is there still you can't tell here", self.rule("Did you put it on the doc?", thread="the-desk"))
        google_docs_write._remember("another-doc")
        google_docs._KEPT[DOC_ID].on_it = {}
        self.assertIn("and on “Evening hours” you have put nothing", self.rule("Did you put it on the doc?"))
        for words in ("Did it rain?", f"Is there anything wrong in this doc? {LINK.replace('1Ab', '2Ab')}", "Is my doc any good?", "Which of your suggestions is the most important?",
                      "Have you added milk to my shopping list?", "Did you put the reminder in for Friday?", "Did I turn the oven off?", "Did you put it in there?",
                      f"Did you put them on {LINK.replace('1Ab', '2Ab')}?"):
            with self.subTest(words):
                self.assertNotIn("what you did on their doc", self.rule(words, True))
                self.assertFalse(self.flags.of_his_points)

    def test_what_is_to_be_done_goes_before_what_the_docs_rule_says(self):
        """Else he would be told to open it again."""
        self.finds(CUT)
        self.told_a_review()
        config = self.turn_of("Put them on the doc")
        self.assertEqual(google_docs.rule(config["metadata"], "Put them on the doc", True), google_docs_write.DO_PUT)


if __name__ == "__main__":
    unittest.main()
