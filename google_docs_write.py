"""What Fritz puts on a Google Doc of the owner's when they ask (plan 30, R3):
suggestions and comments, and nothing else.

google_docs reads a doc and goes through it, with the owner's sign-in; this puts
points of that review on it as somebody else: with the key of a Google account
of his own (google_docs_key), which the owner has shared the doc with. So they
stand there under his name. That key would allow any edit of such a doc, as
Google has none for suggestions alone. So:

- every write is made in one place (_suggest), which says SUGGEST and can't be
  told otherwise, and holds KINDS of request and no other: words put in and
  words taken out, which so become a suggestion, a comment, a reply, and a
  suggestion or a comment taken back. He accepts none, his or anybody's.
- each names the revision of the doc it was worked out on, and Google refuses
  it where the doc has moved on. Then it is worked out once more.
- and after each the doc is read as it would be with every suggestion refused,
  and must have the words it had before (_words). Google says itself that a
  suggestion may fail to be saved and its words stand all the same. Were that
  so, the owner is told which words, and nothing is mended: that would be an
  edit.

When he may is settled here, not by his model: their own message asks for it in
words that can mean nothing else, or says yes to a question that the code put to
them (begins); never on a reminder, nor where others read along, nor after the
web or with somebody else's words in the turn (google_mcp.may_read). Where others
can see the doc, the critique comes first and they are asked.

An address or an @ in what goes on it could notify somebody, so neither gets
there. All that is his on a doc is what Google says his account wrote, so it can
be taken back after a restart too; which docs, by their IDs alone, is kept
beside the key. One that somebody has answered stays, with their answer.
"""
from __future__ import annotations

import contextlib
import difflib
import json
import logging
import os
import re
import secrets
import threading
import time
import urllib.request
from dataclasses import dataclass, field, replace
from urllib.parse import quote, urlencode

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool

import fritz_utils
import google_docs
import google_docs_key
import google_mcp
from google_docs import Doc, Paragraph, Review, units
from observability import METRICS

logger = logging.getLogger(__name__)

TOOL = "mark_up_google_doc"
LINE = ("Put points of a review you gave the owner on their Google Doc, as suggestions and comments, or take back what you put "
        "there (never a change to the doc itself)")

# The requests a write may hold (_suggest).
KINDS = frozenset({"insertText", "deleteContentRange", "insertComment", "addCommentReply", "deleteSuggestion", "deleteComment"})
# A comment's or a reply's most, in bytes, is 2,048.
MOST_SAID = 1900
# How often a write is worked out anew where somebody is typing in the doc.
TRIES = 3
# What Google says of a write that is all there; the second where nothing in it
# has a thread.
SAVED = ("ALL_SAVED", "NO_UPDATES_REQUESTED")

# ── what he is told ─────────────────────────────────────────────────────────

_NONE_OF_IT = "Nothing was put on the doc, nor taken off it."
SETUP = "python scripts/setup.py --google-docs"
NO_KEY = (f"{_NONE_OF_IT} You need a Google account of your own for that, and aren't signed in to one, or that has lapsed. The owner can do it "
          f"with `{SETUP}`, run on the computer you run on: tell them that command as it is.")
NOT_BY_A_REMINDER = f"{_NONE_OF_IT} That isn't done on a reminder. {google_mcp.UNTIL_THEIR_NEXT}"
NOT_ASKED = (f"{_NONE_OF_IT} Their message doesn't ask for that, or may say not to. Answer what they wrote.")
ASKED_FIRST = (f"{_NONE_OF_IT} They are asked first whether you should: that stands beneath your reply, and isn't yours to write. Never ask it "
               "yourself, nor say that anything is done. Answer in a sentence whatever else they wrote.")
ONCE_A_TURN = f"That was done already in this message, and once is all: tell the owner what came of it. {google_mcp.UNTIL_THEIR_NEXT}"
NOT_IN_PUBLIC = (f"{_NONE_OF_IT} That is done only where nobody else reads along: have them ask you in a direct message, or at their desk.")
NOT_TOLD_HERE = (f"{_NONE_OF_IT} They were given no list of these points in this conversation, and only such a list is put on a doc. Ask whether you "
                 "are to go through the doc here.")
ANOTHER_DOC = (f"{_NONE_OF_IT} Their message has a link to another doc than that. Should they want suggestions on that one, call {google_docs.TOOL} "
               "with the link.")
NONE_KEPT = (f"{_NONE_OF_IT} There is no review of that doc for this conversation now: one is kept for a day, or until you are started again. If "
             f"their message names the doc, call {google_docs.TOOL} for it. If not, ask whether you are to go through it once more.")
NO_WORDS_FOR_IT = (f"{_NONE_OF_IT} There is no change of wording in that review to suggest. Its remarks can go on the doc as comments, if the "
                   "owner names their numbers.")
NOT_SHARED = (f"{_NONE_OF_IT} Your own Google account, {{address}}, can't edit that doc. The owner has to share it with that address, as an "
              "Editor, and then ask you again.")
BUSY = f"{_NONE_OF_IT} Somebody is typing in the doc, and it changed each time you began. Have the owner ask again in a while."
TROUBLE = f"{_NONE_OF_IT} Google had trouble with it (HTTP {{status}}). It may work in a minute."
AWAY = f"{_NONE_OF_IT} Google can't be reached just now."
UNSURE = ("Google didn't answer as you put your points on the doc, and it can't be told whether they are there. Tell the owner so, and "
          "that they can see by opening it. Don't try again.")
NOTHING_BACK = "Nothing was taken off: there is nothing of yours left on that doc that can be."
STOPPED = f"{_NONE_OF_IT} The owner stopped you first."
CANT_TELL = (f"{_NONE_OF_IT} Which of yours there is which can't be told here any more. You can take all of them off, or they can delete the one "
             "they mean in the doc: ask which they would rather.")
NO_DOC_KNOWN = (f"{_NONE_OF_IT} You know of no doc with anything of yours on it. There may be one all the same: ask for its link.")
ALL_THERE = f"{_NONE_OF_IT} All of those are on the doc already: tell them so."
NOT_THERE_YET = f"{_NONE_OF_IT} There is no {{points}} of yours on the doc: it was never put there, or they have accepted or refused it since."
UNSURE_BACK = ("Google didn't answer as you took your points off the doc, and it can't be told whether they are gone. Tell the owner so, and that they "
               "can see by opening it. Don't try again.")

# Why one of the points isn't on it, to go after its number.
CHANGED = "the doc has changed there since"
THEIRS = "a suggestion is waiting there already"
NOT_WORDS = "it isn't in words that can be marked"
ALREADY = "it is there already"

# ── what they ask ───────────────────────────────────────────────────────────
#
# He writes at once only where their message is one of a few sentences that
# can mean nothing else (_request), word for word and in that order; and where
# "them", "the doc" and a number in it can only be of what his last reply was of
# (Before). A "yes" is one to the question that the code put to them in that
# reply (Question), and to nothing else. Whatever else he takes for a request is
# such a question first, so a sentence that is missing here costs a question,
# and never a write. Words without their order were tried before: "yes, but 2
# only" was then all but 2, and "all good, thanks" was all of them.

# The doc, in what is read of them: one that they name or give a link to, and
# "my doc".
_NAMED_DOC, _THE_DOC_ITSELF = "\0l", "\0d"
_COUNTED = dict(zip("one two three four five six seven eight nine ten eleven twelve".split(), range(1, 13)))
_NTHS = dict(zip("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split(), range(1, 13)))
_ONE_NUMBER = rf"\d{{1,2}}|{'|'.join(_COUNTED)}"
_CHANGES = r"(?:suggested )?(?:suggestions?|changes|corrections?|edits?|fixes|revisions?)"
_PRAISE = "great|good|perfect|lovely|excellent|brilliant|wonderful|splendid|nice"
_SURELY = ("yes|yeah|yea|yep|yup|y|aye|sure|absolutely|certainly|definitely|of course|by all means|please do|please|go ahead|go for it|(?:just )?do it|do that|do so|do them|do"
           "|you may")
_OK = "ok|okay"
_LAST_WORDS = r"(?: (?:,|please|thanks|then|now|fritz|sir))*"
# "Ok great" and "ok, thanks" may be for the list, and "absolutely perfect" is.
_YES = (rf"(?:(?:(?:{_PRAISE}|{_OK}|thanks|and|,) )*(?:{_SURELY})(?: (?:{_SURELY}|{_OK}|, (?:{_PRAISE})|thanks|then|now|fritz|sir|,))*"
        rf"|(?:{_OK})(?: (?:{_OK}|then|fritz|sir|,))*)")
_FIRST_WORDS = (rf"(?:(?:{_PRAISE}|{_OK}|yes|yeah|yep|yup|sure|of course|go ahead(?: and)?|and|so|now|then|just|also|right|alright|actually|well|oh|thanks|please|fritz|hi|hello|hey|,) )*"
                r"(?:(?:can|could|would|will) you |i(?:'d| would) like you to |i want you to )?(?:(?:please|just|also|now|then|kindly|go ahead and) )*")
_ENDS = (r"(?: (?:,|please|thanks|now|then|again|fritz|sir|for me|straight away|right away|too|as well|also|with (?:your |the )?reasons?"
         r"|if you (?:would|could|can|please)))*")
_AS = r"(?: as (?:a )?(?P<as_{0}>suggestion|comment)s?)?"
_DOC = rf"(?:(?:{_THE_DOC_ITSELF} (?:, )?(?:called |named )?)?{_NAMED_DOC}|{_THE_DOC_ITSELF})"
_ON_IT = rf"(?:(?:on|onto|in|into|to) (?P<doc>{_DOC}|it|there)|(?P<there>there|on))"
_FORMS = tuple((kind, re.compile(f"{first}{form}")) for kind, first, form in (
    ("put", _FIRST_WORDS, rf"(?:put|add|place|insert) (?P<what>.+?){_AS.format(1)} (?:(?:straight|directly|right|back|up) )*{_ON_IT}{_AS.format(2)}{_ENDS}"),
    ("put", _FIRST_WORDS, rf"(?:suggest (?P<what>(?:(?:your|those|these|the) )?{_CHANGES}|them|those|these)|make (?:your |the |those )?suggest(?:ions|ed changes)) {_ON_IT}{_AS.format(2)}{_ENDS}"),
    ("put", _FIRST_WORDS, rf"mark (?:up (?P<doc>{_DOC})|(?P<doc_2>{_DOC}|it) up){_ENDS}"),
    ("back", _FIRST_WORDS, rf"(?:take|pull) (?P<what>.+?) (?:back )?(?:off|out|down)(?: (?:of|from))?(?: (?P<doc>{_DOC}|it|there))?{_ENDS}"),
    ("back", _FIRST_WORDS, rf"(?:take off|remove|delete|withdraw|retract) (?P<what>.+?)(?: (?:from|off|on|in) (?P<doc>{_DOC}|it|there))?{_ENDS}"),
    ("undo", _FIRST_WORDS, rf"undo (?:that|it|this|them|those){_ENDS}"),
    # To what he has just done.
    ("more", _FIRST_WORDS, rf"(?:put|add) (?P<some>.+?){_AS.format(1)}(?: (?:too|as well|also))?{_LAST_WORDS}"),
    ("more", rf"(?:(?:{_PRAISE}|{_OK}|,) )*(?:and|also) ", rf"(?P<some>.+?){_AS.format(1)}(?: (?:too|as well|also))?{_LAST_WORDS}"),
    ("more", rf"(?:(?:{_PRAISE}|{_OK}|,) )*", rf"(?P<some>.+?){_AS.format(1)} (?:too|as well|also){_LAST_WORDS}"),
    # To what they were asked.
    ("yes", "", rf"{_YES}{_AS.format(1)}"),
    ("yes", "", rf"{_YES} (?:, )?(?:on|onto|in|into|to) (?P<doc>{_DOC}|it|there){_LAST_WORDS}"),
    ("yes", "", rf"(?:{_YES} (?:, )?(?:but )?)?(?:only|just|do|do only|do just) (?P<some>.+?)(?: (?:only|alone))?{_LAST_WORDS}"),
    ("yes", "", rf"(?:{_YES} (?:, )?)?(?:but )?(?P<some>.+?) (?:only|alone){_LAST_WORDS}"),
    ("yes", "", rf"(?P<some>.+?){_LAST_WORDS}"),
    ("yes", "", rf"(?:{_YES} (?:, )?(?:but )?)?(?:to )?(?P<those>.+?){_LAST_WORDS}"),
    ("yes", "", rf"{_YES} (?:, )?(?:to )?(?P<among>.+?){_LAST_WORDS}"),
    ("yes", "", rf"{_YES} (?:, )?(?:(?:but|(?<=, )) ?not|except(?: for)?|apart from) (?P<but>.+?){_LAST_WORDS}"),
    ("yes", "", rf"{_YES} (?:, )?(?:and|plus|also)(?: (?:add|put|also))? (?P<plus>.+?)(?: (?:too|as well|also))?{_LAST_WORDS}"),
    ("yes", "", rf"{_YES} (?:, )?(?P<plus>.+?) (?:too|as well|also){_LAST_WORDS}")))
# The doc gone through first; or its link, and then what of it.
_AND_THEN = re.compile(rf"(?:{_FIRST_WORDS}(?P<again>review|proof-? ?read|read|check|critique|go (?:over|through)|look (?:at|over|through)|(?:have|take) a look at) )?"
                       rf"(?P<doc>{_DOC}) (?(again)(?:(?:again|once more) )?)(?:(?:,|and|then) )*(?P<rest>.+)")
_ALL = r"(?:all|everything|(?:them|those|these|it) all|all (?:of )?(?:them|those|these|it))"
_WHAT = (
    ("them", re.compile("them|those|these|it|that|this")),
    ("his", re.compile(rf"(?:all )?(?:of )?(?:(?:your|those|these|the) )?{_CHANGES}")),
    ("all", re.compile(_ALL)),
    ("but", re.compile(rf"{_ALL} (?:but|except(?: for)?|apart from) (?P<numbers>.+)")),
    ("count", re.compile(rf"(?:all (?:of )?(?:the |your )?(?P<all>{_ONE_NUMBER})(?: of (?:them|those|these))?(?: {_CHANGES})?"
                         rf"|(?:(?:them|those|these) )?(?P<both>both)(?: of (?:them|those|these))?|(?:the |your |those |these )?(?P<many>{_ONE_NUMBER}) {_CHANGES})")))
_A_POINT = "numbers?|points?|suggestions?|changes?|corrections?|comments?"
_BY_NUMBER = re.compile(rf"(?:(?:the |your )?(?P<numbered>{_A_POINT}) )?(?P<a>{_ONE_NUMBER})(?: (?:to|through) (?P<b>{_ONE_NUMBER}))?")
_BY_PLACE = re.compile(rf"(?:the |your )?(?:(?P<nth>{'|'.join(_NTHS)}|last|\d{{1,2}}(?:st|nd|rd|th))(?: (?:one|{_A_POINT}))?"
                       rf"|(?P<end>first|last) (?P<many>{_ONE_NUMBER})(?: (?:ones|{_A_POINT}))?)")
# Of these a title may be made ("Notes", "My take on it"), and then it isn't
# seen for one.
_OUR_WORDS = frozenset(re.findall(r"[a-z]+", " ".join([*(form.pattern for _, form in (*_FORMS, *_WHAT)), _AND_THEN.pattern, _BY_PLACE.pattern, "notes remarks on it me my"])))
_POLITELY = re.compile(r"\b(?:can|could|would|will) you\b")
# Longer, it is of more than this.
MOST_ASKED = 400


@dataclass
class _Request:
    """What a message asks for. `kind`: "put", "back" (taken off), "undo",
    "more" (the same with others) or "yes". `what`, the points: "them", "his"
    ("your suggestions"), "all", "count", "but", "some", "among" ("yes, 2"),
    "plus" ("yes, and 2")."""
    kind: str
    what: str = "them"
    numbers: list[int] = field(default_factory=list)        # the last as -1; of "count", how many
    doc: str = ""                   # by its ID; or "the", for "my doc" and "it"
    again: bool = False             # the doc gone through first
    as_a: str = ""                  # "suggestion" or "comment"
    by_place: bool = False          # "the first two", and not "1 and 2"


def _a_link(word: str) -> bool:
    return "://" in word or "docs.google." in word or "drive.google." in word


def _docs_in(words: str) -> set[str]:
    """The docs there are links to in it, by their IDs; "" for a link to
    something else."""
    found = set()
    for word in filter(_a_link, words.split()):
        try:
            found.add(google_docs.which(word.strip("<>()[].,;:!?\"'“”")))
        except ValueError:
            found.add("")
    return found


def _bare(words: str) -> str:
    """Their message without the links in it, which say "edit" and hold
    digits."""
    return " ".join(word for word in words.split() if not _a_link(word))


def _evenly(words: str, titles: dict[str, str], a_question: bool = False) -> tuple[str, str] | None:
    """A message in one line of words and commas, with the doc that it names,
    if any; None where it names two, or can't be one of _FORMS, as one that
    asks something can't, unless `a_question`."""
    if len(words) > MOST_ASKED or "\0" in words:
        return None
    docs = _docs_in(words)
    lines = [re.sub(r"^\s*[-*•]\s+", "", line) for line in words.splitlines()]
    text = " , ".join(" ".join(f" {_NAMED_DOC} " if _a_link(word) else word for word in line.split()) for line in lines if line.strip())
    text = re.sub(r"[\"“”‘]|(?<!\w)'|'(?!\w)", " ", text.lower().replace("’", "'"))
    named: dict[tuple[str, ...], list[str]] = {}
    for doc_id, title in titles.items():
        named.setdefault(tuple(google_docs._name(title)), []).append(doc_id)
    for its in sorted(named, key=len, reverse=True):
        if any(len(word) > 1 and word.isalpha() and word not in _OUR_WORDS for word in its):
            text, n = re.subn(rf"(?<!\w)(?:(?:my|the)\W+)?{r'\W+'.join(map(re.escape, its))}(?!\w)(?:\W+(?:google )?(?:doc|document)(?!\w))?", f" {_NAMED_DOC} ", text)
            docs.update(named[its] if n else ())
    if len(docs) > 1 or "" in docs or re.search(r"\d[.:/]\d", text) or ("?" in text and not (a_question or _POLITELY.search(text))):
        return None
    text = re.sub(r"\b(?:my|the|this|that) (?:google )?(?:doc|document)\b(?!['-])(?: itself)?|\b(?:the|its) margins?\b", f" {_THE_DOC_ITSELF} ", text)
    text = re.sub(r"\b(?:thank you|thanks|cheers)(?: (?:so much|very much|a lot))?\b", "thanks", text)
    text = re.sub(r"(?<![\d-])(\d{1,2}) ?[-–] ?(?=\d{1,2}(?![\d-]))", r"\1 to ", text)
    text = re.sub(r"[()#🙂😀😄😊👍🙏?]", " ", text)
    text = re.sub(r"[.!;:,…]|(?<=\s)[-–—](?=\s)", " , ", text).replace("&", " and ")
    text = re.sub(r"(?: ,)+(?= )", " ,", f" {' '.join(text.split())} ").strip(" ,")
    return text, next(iter(docs), "")


def _the_numbers(text: str) -> tuple[list[int], bool] | None:
    """"1, 3 and the last one", and whether one is told by its place; None
    where a word of it is another."""
    found, numbered, by_place = [], False, False
    for one in re.split(r" (?:, and|,|and) ", text):
        if m := _BY_PLACE.fullmatch(one):
            by_place = True
            if m["end"]:
                many = int(_COUNTED.get(m["many"], m["many"]))
                found += range(1, many + 1) if m["end"] == "first" else range(-many, 0)
            else:
                found.append(-1 if m["nth"] == "last" else _NTHS.get(m["nth"]) or int(m["nth"][:-2]))
            continue
        m = _BY_NUMBER.fullmatch(one)
        numbered = numbered or bool(m and m["numbered"])
        # "number two", and not "two of them".
        if m is None or not (numbered or m["a"].isdecimal()):
            return None
        a, b = (int(_COUNTED.get(n, n)) for n in (m["a"], m["b"] or m["a"]))
        if a > b or m["b"] and a == b:
            return None
        found += range(a, b + 1)
    return list(dict.fromkeys(found)), by_place


def _those_named(text: str) -> tuple[str, list[int], bool] | None:
    """Which points the words say, as _Request has them."""
    for what, form in _WHAT:
        if m := form.fullmatch(text):
            if what == "but":
                return (what, *found) if (found := _the_numbers(m["numbers"])) else None
            many = (m["both"] and "two" or m["all"] or m["many"]) if what == "count" else ""
            return what, [int(_COUNTED.get(many, many))] if many else [], False
    return ("some", *found) if (found := _the_numbers(text)) else None


def _request(words: str, titles: dict[str, str] | None = None) -> _Request | None:
    """What a message asks for, where it can be nothing else; `titles`, the
    docs that it may name, by their IDs."""
    if (even := _evenly(words, titles or {})) is None:
        return None
    text, doc_id = even

    def its(doc: str) -> str:
        return doc_id if _NAMED_DOC in doc else "the"
    if (m := _AND_THEN.fullmatch(text)) and (asked := _in_form(m["rest"], its)) and asked.kind in ("put", "back"):
        if _THE_DOC_ITSELF in m["rest"] or asked.kind == "back" and m["again"]:
            return None
        asked.doc, asked.again = its(m["doc"]), bool(m["again"])
        return asked
    return _in_form(text, its)


def _in_form(text: str, its) -> _Request | None:
    for kind, form in _FORMS:
        if (m := form.fullmatch(text)) is None:
            continue
        got = {name: value for name, value in m.groupdict().items() if value}
        asked = _Request(kind, as_a=got.get("as_1") or got.get("as_2") or "")
        if doc := got.get("doc") or got.get("doc_2") or got.get("there"):
            asked.doc = its(doc)
        if text_of := got.get("what") or got.get("those"):
            if (what := _those_named(text_of)) is None or "those" in got and what[0] not in ("all", "but", "count"):
                continue
            asked.what, asked.numbers, asked.by_place = what
        elif kind == "put":
            asked.what = "his"              # "mark it up"
        for what in ("some", "among", "but", "plus"):
            if what in got:
                if (found := _the_numbers(got[what])) is None:
                    break
                asked.what, (asked.numbers, asked.by_place) = what, found
        else:
            return asked
    return None


NAMED = 3       # points that a question says the words of


@dataclass
class Question:
    """What the code asks them at the end of his reply, and what their yes, in
    the message after it, is a yes to."""
    doc_id: str
    title: str
    numbers: list[int]              # the points; none for a taking back of all
    review: Review | None = None
    back: bool = False
    shown: bool = False             # the whole list stands right above it

    def asks(self) -> str:
        """The question alone."""
        return self._said()[0]

    def text(self) -> str:
        return " ".join(filter(None, self._said()))

    def _said(self) -> tuple[str, str, str]:
        on = f"“{google_docs._short(google_docs._plain(self.title) or 'Untitled document', 60)}”"
        if self.back:
            return f"Shall I take {_listed(self.numbers) if self.numbers else 'all that I have put there'} off {on}?", self._which(), ""
        review, changes = self.review, [n for n in self.numbers if n in _with_words(self.review)]
        alone = len(self.numbers) == 1
        if len(changes) > 1 and self.numbers == [n for n in _with_words(review) if n not in review.on_it]:
            what = f"my {len(changes)} changes of wording"
            those = ""
        else:
            what, those = _listed(self.numbers), self._which()
        how = ("a suggestion" if alone else "suggestions") if len(changes) == len(self.numbers) else (
            ("a comment" if alone else "comments") if not changes else "suggestions and comments")
        others = f"Others can see that doc, and would see {'it' if alone else 'them'} there." if review.shared else ""
        return f"Shall I put {what} on {on}, as {how}?", those, others

    def _which(self) -> str:
        """What the points are, where there are few: his model chose them by
        what the owner said of them, and took another for "the one about the
        strap" (the trial of 1 January 2027)."""
        if self.shown or self.review is None or not 0 < len(self.numbers) <= NAMED:
            return ""
        points, paragraphs = self.review.points, self.review.doc.paragraphs
        those = "; ".join(google_docs._short(google_docs._told(n, replace(points[n - 1], why="") if points[n - 1].change else points[n - 1],
                                                                                paragraphs).split(" ", 1)[1].rstrip("."), 90) for n in self.numbers)
        return f"That is: {those}{'' if those.endswith('…') else '.'}"


@dataclass
class Before:
    """What his last reply in a conversation leaves for their next message,
    and for that alone."""
    doc_id: str = ""                # the doc whose list they had in it, or that he wrote on
    question: Question | None = None
    did: str = ""                   # "put", where he put points on it, or "back", where he took some off
    points: list[int] = field(default_factory=list)     # those, as far as they can be told
    at: float = field(default_factory=time.time)        # when it stood there


@dataclass
class Decision:
    """What they have asked for, and is to be done: without a word of his
    model's about which doc or which points."""
    back: bool
    doc_id: str
    review: Review | None
    numbers: list[int] | None       # None: each change of wording, or all of his
    by_name: bool = False           # they said which; "them" are those that are still there
    in_the_way: str = ""            # why it can't be, as he is told


# By conversation: what his last reply leaves.
MOST_TALKS = 50
_BEFORE: dict[str, Before] = {}


def _leaves(metadata: dict, before: Before) -> None:
    thread = str(metadata.get("thread_id") or "")
    with google_docs._LOCK:
        _BEFORE.pop(thread, None)
        _BEFORE[thread] = before
        while len(_BEFORE) > MOST_TALKS:
            del _BEFORE[next(iter(_BEFORE))]


def forget(thread: str | None = None) -> None:
    """What is known of their docs from one conversation, or from all."""
    with google_docs._LOCK:
        if thread is None:
            _BEFORE.clear()
            return
        _BEFORE.pop(thread, None)
        for before in _BEFORE.values():
            if before.question and before.question.review and thread in before.question.review.threads:
                before.question = None


def begins(metadata: dict, words: str) -> None:
    """A message of theirs, as its turn begins: what his last reply left is for
    this one alone, whatever it is of."""
    thread, flags = str(metadata.get("thread_id") or ""), metadata.get("turn_flags")
    with google_docs._LOCK:
        before = _BEFORE.pop(thread, None) or Before()
    if flags is None or not fritz_utils.GOOGLE_DOCS_SUGGEST or metadata.get("private") is not True or metadata.get("surface") == "scheduler":
        return
    # Sent before that reply stood there; or in answer to another message.
    if (flags.sent_at and flags.sent_at < before.at or time.time() - before.at > google_docs.KEPT_S
            or flags.answering and not (before.question and _in_it(before.question.asks(), flags.answering))):
        before = Before()
    flags.doc_before = before
    flags.doc_asked = what = _decided(thread, words, before)
    flags.of_his_points = what is not None and (what.back or what.review is not None) or (
        what is None and _asks_what_he_did(words, before, thread))
    flags.of_his_marks = what is not None or flags.of_his_points or _sounds_like_it(words, thread)


def _sounds_like_it(words: str, thread: str) -> bool:
    """Whether it has the form of asking him for that, sure or not, where
    there is any doc that it can be of."""
    asked = _request(words, _titles())
    return asked is not None and (asked.kind == "put" and _last_told(thread) is not None or asked.kind == "back" and bool(_marked_docs()))


def _titles() -> dict[str, str]:
    return {one.doc_id: one.doc.title for one in google_docs.kept()}


def _in_it(words: str, text: str) -> bool:
    return " ".join(words.split()) in " ".join(text.split())


def _last_told(thread: str) -> Review | None:
    return next((one for one in google_docs.kept() if thread in one.told_in), None)


def _decided(thread: str, words: str, before: Before) -> Decision | None:
    """What they ask for, where that is sure; else None, and he is to ask."""
    kept, question = google_docs.kept(), before.question
    titles = {one.doc_id: one.doc.title for one in kept}
    if question:
        titles[question.doc_id] = question.title
    asked = _request(words, titles)
    if asked is None or (question is None if asked.kind == "yes" else asked.kind in ("undo", "more") and not before.did):
        return None
    back = asked.kind == "back" or (asked.kind == "undo" and before.did == "put") or (asked.kind == "more" and before.did == "back") or (
        asked.kind == "yes" and question.back)
    here = not asked.again and asked.doc in ("", "the", before.doc_id)
    doc_id = before.doc_id if asked.doc in ("", "the") else asked.doc
    if not doc_id:
        return None
    review = None if asked.again else next((one for one in kept if one.doc_id == doc_id and thread in one.told_in), None)
    if question and question.review and question.doc_id == doc_id and not asked.again:
        review = question.review        # the very list that they were shown
    decision = Decision(back, doc_id, review, None)
    if not here:
        # By its name, whatever his last reply was of: "them" and a number
        # may be that reply's.
        return decision if asked.as_a != "comment" and (asked.what == "his" or asked.again and asked.what == "them") else None
    return _of_these(decision, asked, before)


def _of_these(decision: Decision, asked: _Request, before: Before) -> Decision | None:
    """Those that they mean, of a doc that his last reply was of; None where
    that isn't sure."""
    question, review, back, what = before.question, decision.review, decision.back, asked.what
    changes, on_it = (_with_words(review), list(review.on_it)) if review else ([], [])
    # Whether "them" can only be those that the reply named, and which they
    # are; None for all there are: each change of wording, or all of his.
    if question and question.back == back:
        sure, its = True, question.numbers or None
    elif before.did == ("put" if back else "back"):
        sure, its = bool(before.points), before.points
    else:
        sure, its = not (back or question or before.did), None
    every = its or (on_it if back else changes)
    if what in ("them", "his", "all", "count"):
        if what == "his" and (back or not sure):
            sure, its = True, None
        elif what == "all" and back:
            sure, its = not (question and question.back and set(on_it) - set(every)), None
        elif what == "all" and question:
            sure = sure and not set(changes) - set(on_it) - set(every)
        elif what == "all" and not before.did:
            sure, its = review is not None, list(range(1, len(review.points) + 1)) if review else None
        elif what == "count":
            sure = sure and len(every) == asked.numbers[0]
        decision.numbers = its
        return decision if sure and (not asked.as_a or asked.as_a == "suggestion" and set(its or ()) <= set(changes)) else None
    if review is None:
        decision.in_the_way = CANT_TELL if back else NONE_KEPT
        return decision
    many = len(review.points)
    those = [n if n > 0 else many + 1 + n for n in asked.numbers]
    if wrong := [n for n in those if not 1 <= n <= many]:
        decision.in_the_way = f"{_NONE_OF_IT} {google_docs.NO_SUCH_POINT.format(points=google_docs._points(review), point=wrong[0])}"
        return decision
    there = set(those) <= set(every)
    # "The first two" may be of those that the reply named, or of the list.
    if not there and (what in ("but", "among") or asked.by_place and (back or its)) or what == "but" and not (sure or back):
        return None
    if what == "but" and not (its or back) and len(changes) < many:
        return None                     # of the changes, or of everything
    if what == "but":
        those = [n for n in every if n not in those]
    elif what == "plus":
        those = [*every, *(n for n in those if n not in every)]
    # A remark goes there as a comment, and a change as a suggestion.
    if asked.as_a and any((n in changes) != (asked.as_a == "suggestion") for n in those):
        return None
    decision.numbers, decision.by_name = those, True
    if not those:
        decision.in_the_way = NO_WORDS_FOR_IT
    return decision


# Whether his points are on the doc, or which. "It" can be of something else,
# but where his last reply was of them.
_A_THING_OF_HIS = (rf"(?:(?:all|any) (?:of )?(?:it|them|those)|it|them|those|these|anything|everything|(?:your |the |any |any of your )?(?:{_CHANGES}|comments?|remarks?|notes?)"
                   r"|(?:(?:number|point) )?\d{1,2})")
_DEEDS = "put|add(?:ed)?|placed?|insert(?:ed)?|made?|make|write|written|leave|left|take|taken|removed?|deleted?"
_ON_OR_OFF = rf"(?:on|onto|in|into|to|off|from|off of|up on) (?P<doc>{_DOC}|it|there)"
_HIS_DEEDS = tuple(re.compile(rf"(?:(?:and|so|but|ok|okay|wait|hm|fritz|,) )*{form}(?: (?:yet|already|now|then|again|fritz|sir|please|,))*") for form in (
    rf"(?:did|have) you (?:already |actually |really |just )?(?:{_DEEDS}) {_A_THING_OF_HIS} (?:{_ON_OR_OFF}|(?P<off>off))",
    rf"(?:did|have) you (?:already |actually |really |just )?mark(?:ed)? (?:up (?P<doc>{_DOC})|(?P<doc_2>{_DOC}|it) up)",
    rf"(?:what|which(?: ones| points| of (?:them|those|these))?|how many(?: of (?:them|those|these))?) (?:did|have) you (?:already |just )?(?:{_DEEDS}) {_ON_OR_OFF}",
    rf"(?:is|are) {_A_THING_OF_HIS} (?:already |now |all |really |still )*(?:on|in) (?P<doc>{_DOC}|it|there)"))


def _asks_what_he_did(words: str, before: Before, thread: str) -> bool:
    marked, told = _marked_docs(), [one for one in google_docs.kept() if thread in one.told_in]
    even = _evenly(words, {one.doc_id: one.doc.title for one in told}, True) if marked or told else None
    if even is None or (m := next(filter(None, (form.fullmatch(even[0]) for form in _HIS_DEEDS)), None)) is None:
        return False
    doc = next((value for name, value in m.groupdict().items() if value), "")
    if _NAMED_DOC in doc:
        return even[1] in marked or any(one.doc_id == even[1] for one in told)
    return _THE_DOC_ITSELF in doc or bool(before.doc_id)


# It says no, or that they will do it: then nothing is asked of them either.
_SAYS_NO = re.compile(r"\b(?:no|nope|nah|not|never|stop|nothing|none|cannot|myself|leave|keep|i['’]?ll|(?:do|did|does|wo|ca|could|should|would|is|are|have|has|need)n['’]?t)\b",
                      re.IGNORECASE)
_NO_HARM = re.compile(r"\bwhy (?:not|don['’]?t (?:you|we))\b|\b(?:ca|could|would|wo)n['’]?t you\b|\bif you don['’]?t mind\b|\bno (?:problem|worries|rush|hurry)\b", re.IGNORECASE)
# What may be a request, for what he is told at the start of a turn.
_MAY_ASK = re.compile(r"\b(?:suggest\w*|mark(?:s|ed|ing|-?up)?|comments?|annotat\w*|edits?|put|add|insert|apply|write|correct|fix|change|place)\b", re.IGNORECASE)
_MAY_ASK_BACK = re.compile(r"\b(?:take|taking|remove|delete|undo|withdraw|clear|revert|get rid|scrap|drop|strip)\b", re.IGNORECASE)
_OF_MARKS = re.compile(r"\b(?:suggest\w*|comments?|marks?|edits?|docs?|document|points?|them|those|it|everything)\b", re.IGNORECASE)


def _says_no(words: str) -> bool:
    words = _bare(words)            # "yes, but not 2" is some of them
    return _SAYS_NO.search(_NO_HARM.sub(" ", words)) is not None and not re.search(r"\d", words)


# ── Google ──────────────────────────────────────────────────────────────────

# The key for an hour: when the lasting one was written, the key, and until
# when it is good (monotonic). In memory alone.
_HOUR: tuple[float | None, str, float] | None = None
_ASKING = threading.Lock()
# One write at a time, with its check.
_WRITING = threading.Lock()


class _Lost(Exception):
    """A write was sent, and no answer came: it may have been made."""


class _NotShared(ValueError):
    """The doc isn't his to edit."""

    def __init__(self) -> None:
        super().__init__(NOT_SHARED.format(address=_his_address()))


def _key(anew: bool = False) -> str:
    global _HOUR
    held, written = google_mcp.docs_key(), google_mcp.written_at(google_mcp.docs_key_file())
    if not held:
        raise ValueError(NO_KEY)
    with _ASKING:
        if not anew and _HOUR and _HOUR[0] == written and time.monotonic() < _HOUR[2]:
            return _HOUR[1]
        _HOUR = None
        hour = google_docs._an_hours({**held, "client_secret": fritz_utils.GOOGLE_OAUTH_CLIENT_SECRET})
        if hour is None:
            raise ValueError(NO_KEY)
        _HOUR = (written, *hour)
        return hour[0]


def _call(url: str, body: dict | None = None) -> dict:
    """What Google's Docs answers at `url`, to `body` where there is one: a
    write, of which _Lost is raised where no answer came."""
    for anew in (False, True):
        headers = {"Authorization": f"Bearer {_key(anew)}"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, headers=headers, data=None if body is None else json.dumps(body).encode("ascii"),
                                         method="GET" if body is None else "POST")
        try:
            return google_docs._fetch(request)
        except ValueError:
            if body is not None:
                raise _Lost from None
            raise ValueError(AWAY) from None
        except google_docs._Said as e:
            if e.status == 401 and not anew:
                continue                # a key Google took back within its hour
            if e.status == 401:
                raise ValueError(NO_KEY) from None
            if e.status >= 500 and body is not None:
                raise _Lost from None
            if e.status == 403 and ("SERVICE_DISABLED" in e.reasons or "has not been used in project" in e.words):
                raise google_docs._switch_it_on("docs") from None
            raise
    raise AssertionError("unreachable")


def _suggest(doc_id: str, requests: list[dict], revision: str) -> dict:
    """The one write there is: `requests` of KINDS, as suggestions, on the doc
    as it was at `revision`."""
    if not requests or not revision or not all(len(one) == 1 and KINDS.issuperset(one) for one in requests):
        raise AssertionError("not a write he may make")
    return _call(f"{google_docs.DOCS_URL}{quote(doc_id, safe='')}:batchUpdate",
                 {"requests": requests, "writeControl": {"writeMode": "SUGGEST", "requiredRevisionId": revision}})


def _read(doc_id: str, refused: bool = False) -> dict:
    """The doc, its suggestions in it and its comments with it; or as it would
    be with every one of those `refused`."""
    how = ({"suggestionsViewMode": "PREVIEW_WITHOUT_SUGGESTIONS"} if refused else
           {"suggestionsViewMode": "SUGGESTIONS_INLINE", "commentsViewMode": "COMMENTS_VIEW_MODE_INCLUDED"})
    try:
        return _call(f"{google_docs.DOCS_URL}{quote(doc_id, safe='')}?{urlencode({**how, 'includeTabsContent': 'true'})}")
    except google_docs._Said as e:
        # One that he may only read has its suggestions refused him, and one
        # that he can't see is as good as none.
        if e.status in (403, 404):
            raise _NotShared from None
        raise ValueError(TROUBLE.format(status=e.status)) from None


def _revision(given: dict) -> str:
    """The revision it is at; Google gives it to those who may edit it."""
    revision = given.get("revisionId")
    if not isinstance(revision, str) or not revision:
        raise _NotShared
    return revision


def _moved_on(e: google_docs._Said) -> bool:
    return e.status == 400 and "revision" in e.words.lower()


def _words(found) -> list[str]:
    """Every paragraph's words in what Google gave of a doc, wherever it
    stands, a footnote's and a page's head with them."""
    if isinstance(found, list):
        return [words for one in found for words in _words(one)]
    if not isinstance(found, dict):
        return []
    if isinstance(elements := found.get("elements"), list):
        return ["".join(str((one.get("textRun") or {}).get("content") or "") for one in elements if isinstance(one, dict))]
    return [words for name in sorted(found) for words in _words(found[name])]


_MAY_EDIT = ("owner", "organizer", "fileOrganizer", "writer")


def _his_address() -> str:
    return str(google_mcp.docs_key().get("account") or "")


def _who_sees(doc_id: str, path: str) -> tuple[bool, bool | None]:
    """Whether anybody can see the doc but the owner and he, or may for all
    Drive says; and whether he may edit it, None where that can't be told.
    Asked with the sign-in that reads (`path`)."""
    asked = urlencode({"fields": "shared,permissions(type,role,emailAddress,deleted)", "supportsAllDrives": "true"})
    try:
        given = google_docs._asked(f"{google_docs.FILES_URL}/{quote(doc_id, safe='')}?{asked}", path, "drive")
    except (ValueError, google_docs._Said, google_docs._ToSay):
        return True, None
    if given.get("shared") is False:
        return False, False
    those = [one for one in given.get("permissions") or () if isinstance(one, dict) and not one.get("deleted")]
    if not those:                       # not theirs to share, or in a shared drive
        return True, None
    theirs, his = (google_mcp._mailbox(address) for address in (fritz_utils.GOOGLE_USER_EMAIL or "", _his_address()))
    others, may = False, False
    for one in those:
        whose = google_mcp._mailbox(str(one.get("emailAddress") or "")) if one.get("type") == "user" else ""
        others = others or whose not in (theirs, his) or not whose
        if one.get("role") in _MAY_EDIT and whose != theirs:
            if whose == his or one.get("type") == "anyone":
                may = True
            elif not whose and not may:
                may = None              # a group's or a firm's, that he may be in
    return others, may


# ── his points, as requests ─────────────────────────────────────────────────

@dataclass
class _Mark:
    """One thing to put on the doc: points of the review, by number."""
    numbers: list[int]
    where: dict                     # the range of the doc's it is on
    said: str                       # a comment's words, or a suggestion's reason
    instead: str | None = None      # what is to stand there; None for a comment
    its_id: str = ""                # Google's, once it is there


def _of(p: Paragraph, start: int, end: int) -> dict:
    return {"startIndex": start, "endIndex": end, **({"tabId": p.tab} if p.tab else {}), **({"segmentId": p.note} if p.note else {})}


def _range(p: Paragraph, a: int, b: int) -> dict | None:
    """The doc's range for p's text from a to b; None where the doc has
    something else between those words."""
    parts = []
    for at, long, index in p.places:
        first, last = max(a, at), min(b, at + long)
        if first < last:
            parts.append((first, last, index + units(p.text[at:first]), index + units(p.text[at:last])))
    if not parts or (parts[0][0], parts[-1][1]) != (a, b) or any(
            one[1] != after[0] or one[3] != after[2] for one, after in zip(parts, parts[1:])):
        return None
    return _of(p, parts[0][2], parts[-1][3])


_A_PIECE = re.compile(r"\w+|\s+|\.{3}|.", re.DOTALL)
_OPENS_AFTER = re.compile(r"(?:^|[\s(\[{–—-])$")


def _curls(doc: Doc) -> bool:
    """Whether its quotes are mostly the curled ones."""
    text = "".join(p.text for p in doc.paragraphs)
    return sum(map(text.count, "’‘“”")) > sum(map(text.count, "'\""))


def _as_written(p: Paragraph, start: int, end: int, new: str, curls: bool) -> str:
    """What is to stand for p's evened start:end, in the doc's own characters:
    what it keeps of the words there as they are, curled quotes and dashes and
    all, and the rest with quotes as the doc has them."""
    was = [(m.start() + start, m.end() + start) for m in _A_PIECE.finditer(p.even, start, end)]
    was = [(a - start, b - start) for a, b in was]
    to = _A_PIECE.findall(new)
    made, before = "", p.text[:p.at[start]]

    for how, a, b, c, d in difflib.SequenceMatcher(None, [p.even[a:b] for a, b in was], to, autojunk=False).get_opcodes():
        if how == "equal":
            made += p.text[p.at[was[a][0]]:p.at[was[b - 1][1]] if was[b - 1][1] < end else p.at[end - 1] + 1]
            continue
        for character in "".join(to[c:d]):
            if curls and character in "'\"":
                opens = _OPENS_AFTER.search(before + made)
                character = ("‘" if opens else "’") if character == "'" else "“" if opens else "”"
            made += character
    # Of a character evened into several ("…"), a part may have gone.
    return made if google_docs.even(made)[0] == google_docs.even(new)[0] else new


_ADDRESS = re.compile(r"\S*@[\w-]+\.\S+")


def _from_him(text: str) -> str:
    """Words of his for the doc's margin: nobody is notified by them, and
    Google takes none for bold."""
    text = re.sub(r"(?<=\d)\s*\*\s*(?=\d)", " × ", _ADDRESS.sub("[an address]", text))
    text = re.sub(r"[*~`]|(?<!\w)_+|_+(?!\w)", "", text).replace("@", "(at)")
    text = " ".join(text.split())
    if len(text.encode("utf-8")) > MOST_SAID:
        text = text.encode("utf-8")[:MOST_SAID].decode("utf-8", "ignore").rsplit(" ", 1)[0] + "…"
    return text


def _why(review: Review, number: int) -> str:
    point = review.points[number - 1]
    return " ".join(google_docs._ended(google_docs._named(one, review.doc.paragraphs, point.paragraphs)) for one in (point.why, point.advice) if one)


def _as_now(review: Review, doc: Doc) -> dict[int, Paragraph]:
    """The doc's paragraphs as they are now, by their numbers in the review:
    those that say there what they did then, in the same tab or note."""
    then, now = ([(p.tab, p.note, p.kind, p.text) for p in one.paragraphs] for one in (review.doc, doc))
    return {a + i + 1: doc.paragraphs[b + i] for a, b, long in difflib.SequenceMatcher(None, then, now, autojunk=False).get_matching_blocks()
            for i in range(long)}


def _waiting(given: dict) -> dict[tuple[str, str], list[tuple[int, int]]]:
    """Where somebody's suggestions stand that wait for an answer, by tab and
    segment, in all that Google gave of the doc: a paragraph's end is taken
    out or put in like any word, and nothing in Paragraph says so."""
    found: dict[tuple[str, str], list[tuple[int, int]]] = {}

    def look(at, segment: tuple[str, str]) -> None:
        if isinstance(at, list):
            for one in at:
                look(one, segment)
        elif isinstance(at, dict):
            if isinstance(at.get("endIndex"), int) and any(
                    one.get(name) for one in (at, *(held for held in at.values() if isinstance(held, dict)))
                    for name in ("suggestedInsertionIds", "suggestedDeletionIds")):
                found.setdefault(segment, []).append((at.get("startIndex") or 0, at["endIndex"]))
            for held in at.values():
                look(held, segment)

    def tabs(those) -> None:
        for tab in those or ():
            its, held = str((tab.get("tabProperties") or {}).get("tabId") or ""), tab.get("documentTab") or {}
            look(held.get("body"), (its, ""))
            for kind in ("footnotes", "headers", "footers"):
                for name, one in (held.get(kind) or {}).items():
                    look(one, (its, name))
            tabs(tab.get("childTabs"))

    tabs(given.get("tabs"))
    return found


def _his_open(given: dict) -> tuple[set[str], set[str]]:
    """The IDs of what waits on the doc for an answer, and the words of its
    comments."""
    there, said = set(), set()
    for kind, name in (("suggestions", "suggestionId"), ("comments", "commentId")):
        for one in given.get(kind) or ():
            if isinstance(one, dict) and one.get("status") in (None, "OPEN"):
                there.add(str(one.get(name)))
                if kind == "comments":
                    said.add(str((one.get("headPost") or {}).get("content") or ""))
    return there, said


def _by_him(post) -> bool:
    """Whether his own account wrote it."""
    return isinstance(post, dict) and (post.get("author") or {}).get("me") is True


def _of_his(given: dict) -> list[tuple[dict, str, bool]]:
    """What of his waits on the doc: the request that takes each off, its ID,
    and whether somebody has answered it."""
    return [({back: {name: one.get(name)}}, str(one.get(name)), not all(map(_by_him, one.get("replies") or ())))
            for kind, name, back in (("suggestions", "suggestionId", "deleteSuggestion"), ("comments", "commentId", "deleteComment"))
            for one in given.get(kind) or () if isinstance(one, dict) and one.get("status") in (None, "OPEN") and _by_him(one.get("headPost"))]


def _settle(review: Review, given: dict) -> None:
    """What they have answered since is no longer his, on the doc as it is."""
    there, _ = _his_open(given)
    review.on_it = {n: its_id for n, its_id in review.on_it.items() if its_id in there}


def _worked_out(review: Review, numbers: list[int], given: dict) -> tuple[list[_Mark], dict[int, str]]:
    """Those points as marks on the doc as it is `given` now, and why any of
    them is none."""
    doc = google_docs.laid_out(given)
    now, curls, left = _as_now(review, doc), _curls(doc), {}
    waiting, (_, said) = _waiting(given), _his_open(given)
    comments, changes = [], []
    for n in numbers:
        point, p = review.points[n - 1], now.get(review.points[n - 1].paragraphs[0])
        if n in review.on_it:
            left[n] = ALREADY
        elif p is None:
            left[n] = CHANGED
        elif point.change and point.instead is not None:
            a, b = p.at[point.start], p.at[point.end - 1] + 1
            where = _range(p, a, b)
            if p.pending and google_docs._untouchable(p, point.start, point.end) or where and any(
                    where["startIndex"] <= t and s <= where["endIndex"] for s, t in waiting.get(_segment(where), ())):
                left[n] = THEIRS
            # Its two lines are " / " in his words.
            elif where is None or google_docs._untouchable(p, point.start, point.end) or google_docs.A_LINE in p.text[a:b]:
                left[n] = NOT_WORDS
            else:
                changes.append(_Mark([n], where, _why(review, n), _as_written(p, point.start, point.end, point.instead, curls)))
        else:
            where = _range(p, p.at[point.start], p.at[point.end - 1] + 1) if point.change else None
            if where is None and p.around:
                where = _of(p, *p.around)
            if where is None:
                left[n] = NOT_WORDS
            elif _from_him(_why(review, n)) in said:
                left[n] = ALREADY           # from a review before this one
            else:
                comments.append(_Mark([n], where, _why(review, n)))
    return [*comments, *_joined(changes)], left


def _joined(changes: list[_Mark]) -> list[_Mark]:
    """Two that touch as one, as Google would make one suggestion of them, and
    give the second no ID."""
    made: list[_Mark] = []
    for one in sorted(changes, key=lambda mark: (*_segment(mark.where), mark.where["startIndex"])):
        last = made[-1] if made else None
        if last and _segment(last.where) == _segment(one.where) and last.where["endIndex"] == one.where["startIndex"]:
            made[-1] = _Mark([*last.numbers, *one.numbers], {**last.where, "endIndex": one.where["endIndex"]},
                             f"{last.said} {one.said}", f"{last.instead}{one.instead}")
        else:
            made.append(one)
    return made


def _segment(where: dict) -> tuple[str, str]:
    return where.get("tabId", ""), where.get("segmentId", "")


def _asked_for(marks: list[_Mark]) -> list[tuple[dict, _Mark]]:
    """The requests that put them there, each with its mark: the comments, which
    move nothing, then the changes from the last to the first, so that none
    moves another; of each, the new words after the old, which so give them
    their look."""
    made = [({"insertComment": {"range": one.where, "content": _from_him(one.said)}}, one) for one in marks if one.instead is None]
    for one in reversed([mark for mark in marks if mark.instead is not None]):       # in the doc's order, by _joined
        if one.instead:
            at = {name: value for name, value in one.where.items() if name not in ("startIndex", "endIndex")}
            made.append(({"insertText": {"location": {"index": one.where["endIndex"], **at}, "text": one.instead}}, one))
        made.append(({"deleteContentRange": {"range": one.where}}, one))
    return made


# ── putting them there ──────────────────────────────────────────────────────

@dataclass
class _Outcome:
    doc_id: str
    title: str
    put: list[_Mark] = field(default_factory=list)
    left: dict[int, str] = field(default_factory=dict)
    unsaved: bool = False           # Google says it couldn't save all
    unreasoned: bool = False        # the suggestions are there without their reasons
    as_it_was: bool | None = None   # the doc's own words; None where that can't be told
    changed: str = ""               # the words that stand changed
    lost: int | None = None         # Google's answer didn't come: how many are there

    @property
    def suggestions(self) -> list[_Mark]:
        return [one for one in self.put if one.instead is not None]

    @property
    def comments(self) -> list[_Mark]:
        return [one for one in self.put if one.instead is None]


def _stopped(config) -> bool:
    event = ((config or {}).get("metadata") or {}).get("cancel_event")
    return event is not None and event.is_set()


def _put(review: Review, numbers: list[int], config) -> _Outcome:
    """Put those points on the doc, and look at it after. From the first write
    on it isn't stopped: that one is to be looked at, and told of."""
    doc_id, made = review.doc_id, _Outcome(review.doc_id, review.doc.title)
    with _WRITING:
        for _ in range(TRIES):
            given = _read(doc_id)
            revision = _revision(given)
            _settle(review, given)
            marks, made.left = _worked_out(review, numbers, given)
            if not marks:
                return made
            before = _read(doc_id, refused=True)
            if before.get("revisionId") != revision:
                continue
            if _stopped(config):
                raise ValueError(STOPPED)
            asked = _asked_for(marks)
            try:
                said = _suggest(doc_id, [one for one, _ in asked], revision)
            except google_docs._Said as e:
                if _moved_on(e):
                    continue
                raise ValueError(TROUBLE.format(status=e.status)) from None
            except _Lost:
                made.lost = _there_after_all(doc_id, given)
                made.as_it_was, _ = _looked_at(doc_id, before, None)
                if not made.lost and not made.as_it_was:
                    raise ValueError(UNSURE) from None
                return made
            break
        else:
            raise ValueError(BUSY)
        google_mcp.worked()
        _take_their_ids(asked, said)
        made.put = [one for one in marks if one.its_id]
        made.unsaved = said.get("commentUpdateState") not in SAVED or len(made.put) < len(marks)
        _remember(doc_id)
        for one in made.put:
            review.on_it.update(dict.fromkeys(one.numbers, one.its_id))
        last = _reasons(doc_id, made, (said.get("writeControl") or {}).get("requiredRevisionId"))
        made.as_it_was, made.changed = _looked_at(doc_id, before, last)
    return made


def _take_their_ids(asked: list[tuple[dict, _Mark]], said: dict) -> None:
    """Google's ID for each mark, from its answers to the requests."""
    def nth(name: str, i: int) -> dict:
        found = said.get(name)
        return found[i] if isinstance(found, list) and i < len(found) and isinstance(found[i], dict) else {}

    for i, (_, mark) in enumerate(asked):
        if mark.instead is None:
            its = ((nth("replies", i).get("insertComment") or {}).get("commentThread") or {}).get("commentId")
        else:
            its = next(iter(nth("suggestionResponses", i).get("createdSuggestionIds") or ()), None)
        mark.its_id = mark.its_id or str(its or "")


def _reasons(doc_id: str, made: _Outcome, revision: str | None) -> str | None:
    """His reason beneath each suggestion, as a reply; the revision the doc is
    at then, where nobody has changed it since his first write. Without them
    the suggestions stand."""
    asked = [{"addCommentReply": {"suggestionId": one.its_id, "post": {"content": _from_him(one.said)}}} for one in made.suggestions if one.said]
    for again in (False, True):
        if not asked:
            return revision
        try:
            # Nothing in them depends on where anything is in the doc.
            said = _suggest(doc_id, asked, _revision(_read(doc_id)) if again or not revision else revision)
        except google_docs._Said as e:
            if _moved_on(e) and not again:
                continue
            made.unreasoned = True
            return revision
        except (ValueError, _Lost, google_docs._ToSay):
            made.unreasoned = True
            return revision
        made.unreasoned = said.get("commentUpdateState") not in SAVED
        return None if again else (said.get("writeControl") or {}).get("requiredRevisionId")
    return revision


def _looked_at(doc_id: str, before: dict, revision: str | None) -> tuple[bool | None, str]:
    """Whether the doc, but for what is suggested, has the words it had; and
    those it has now where it hadn't. None where it can't be told: it can't be
    read, or somebody has typed in it since his last write."""
    try:
        after = _read(doc_id, refused=True)
    except (ValueError, google_docs._ToSay):
        return None, ""
    was, now = _words(before.get("tabs")), _words(after.get("tabs"))
    if was == now:
        return True, ""
    if after.get("revisionId") != revision:
        return None, ""
    METRICS.increment("google_docs.own_text_changed")
    logger.error("google_docs_write: a doc's own words aren't what they were before his suggestions")
    at = next((i for i, (a, b) in enumerate(zip(was, now)) if a != b), min(len(was), len(now)))
    return False, google_docs._short(now[at] if at < len(now) else was[at], 120)


def _there_after_all(doc_id: str, before: dict) -> int:
    """How many of his are on the doc that weren't, where Google's answer to a
    write was lost."""
    try:
        now = _read(doc_id)
    except (ValueError, google_docs._ToSay):
        raise ValueError(UNSURE) from None
    new = {its_id for _, its_id, _ in _of_his(now)} - {its_id for _, its_id, _ in _of_his(before)}
    if new:
        _remember(doc_id)
    return len(new)


# ── which docs he has put something on ──────────────────────────────────────

MOST_DOCS = 50


def _marked_docs() -> list[str]:
    """Their IDs, the last of them last."""
    held = google_mcp.tokens_in(google_docs_key.marks_file()).get("docs")
    return [one for one in held if isinstance(one, str)] if isinstance(held, list) else []


def _remember(doc_id: str) -> None:
    path = google_docs_key.marks_file()
    beside = f"{path}.{secrets.token_hex(4)}"
    try:
        with open(beside, "w", encoding="utf-8") as f:
            json.dump({"docs": [*(one for one in _marked_docs() if one != doc_id), doc_id][-MOST_DOCS:]}, f)
        os.replace(beside, path)
    except OSError as e:
        logger.warning("google_docs_write: that something of his is on a doc couldn't be noted (%s)", type(e).__name__)
        with contextlib.suppress(OSError):
            os.remove(beside)


def _take_back(doc_id: str, config, only: set[str] | None = None) -> tuple[list[str], int, bool | None, str]:
    """Take off the doc what of his is on it and waits still, or `only` those:
    which that were, how many stay as somebody has answered, and whether the
    doc's own words are what they were, or which aren't."""
    with _WRITING:
        for _ in range(TRIES):
            given = _read(doc_id)
            revision, his = _revision(given), [one for one in _of_his(given) if only is None or one[1] in only]
            asked, gone = [back for back, _, spoken in his if not spoken], [its_id for _, its_id, spoken in his if not spoken]
            answered = len(his) - len(gone)
            if not asked:
                return [], answered, True, ""
            before = _read(doc_id, refused=True)
            if before.get("revisionId") != revision:
                continue
            if _stopped(config):
                raise ValueError(STOPPED)
            try:
                said = _suggest(doc_id, asked, revision)
            except google_docs._Said as e:
                if _moved_on(e):
                    continue
                raise ValueError(TROUBLE.format(status=e.status)) from None
            except _Lost:
                with contextlib.suppress(ValueError, google_docs._ToSay):
                    there, _ = _his_open(_read(doc_id))
                    if there.isdisjoint(gone):
                        return gone, answered, *_looked_at(doc_id, before, None)
                raise ValueError(UNSURE_BACK) from None
            return gone, answered, *_looked_at(doc_id, before, (said.get("writeControl") or {}).get("requiredRevisionId"))
        raise ValueError(BUSY)


# ── and how it is told ──────────────────────────────────────────────────────

TELL = ("Tell the owner in one to three sentences what is on the doc now. Say nothing is there that isn't named here, and never that you "
        "changed the doc.")
TELL_NOT = "Tell the owner in a sentence that nothing was put there now, and why: never that you did."
ITS_OWN_CHANGED = ("FIRST OF ALL tell them this: words of the doc's own have changed, which no suggestion may do{at}. In the doc, File › "
                   "Version history has it as it was. Don't try to mend it.")
ASKED_OF_THEM = ("Nothing was written on the doc. They are asked beneath your reply whether your changes are to go on it, and that isn't yours to "
                 "write: never ask it yourself, nor say that something is on the doc.")
NOT_ON_IT_YET = "NOT ON THE DOC YET, though they asked for that: others can see it. Say so."
OFFER_REMARKS = "Nothing was written on the doc. Any of these can go on it as a comment, if they ask. Never say that something is on the doc."
ASK_ELSEWHERE = ("Nothing was written on the doc, though they asked for that: it is only done where nobody else reads along. Tell them to ask you in a "
                 "direct message, or at their desk.")
TO_SHARE = ("Nothing was written on the doc: your own Google account can't edit it, and they may share it with you. Never say that something is on "
            "the doc.")
BENEATH_IT = "How stands beneath your reply: leave that to it."
SAY_IT = "Tell them so, in these words: “{they}”"
CHANGED_TOLD = ("**Words of the doc's own have changed, which they shouldn't have,**{at}. File › Version history in the doc has it as it "
                "was.")
SHARE_IT = ("For my suggestions on the doc itself, share it with my own Google account: *Share*, at the top of the doc, then {address} as an *Editor*. "
            "Then say “put them on the doc”.")
REMARKS_BY_NUMBER = "{those} {is_are} no change of wording: say which of them you want on the doc as a comment, if any."


def _listed(numbers: list[int]) -> str:
    """"(1), (3) and (5) to (8)"."""
    runs: list[list[int]] = []
    for n in sorted(numbers):
        if runs and runs[-1][-1] == n - 1:
            runs[-1].append(n)
        else:
            runs.append([n])
    said = [one for run in runs for one in ([f"({run[0]}) to ({run[-1]})"] if len(run) > 2 else [f"({n})" for n in run])]
    return said[0] if len(said) == 1 else f"{', '.join(said[:-1])} and {said[-1]}"


def _numbers(marks: list[_Mark]) -> list[int]:
    return [n for one in marks for n in one.numbers]


def _count(made: _Outcome) -> str:
    """"two suggestions and a comment", for what he did."""
    found = [f"{len(some)} {name}{'s' * (len(some) != 1)}" for some, name in ((made.suggestions, "suggestion"), (made.comments, "comment")) if some]
    return " and ".join(found)


def _what(made: _Outcome) -> str:
    """Which points are on it, and as what."""
    found = []
    if made.suggestions:
        reasons = "" if made.unreasoned else (", each with its reason beneath" if len(made.suggestions) > 1 else ", with its reason beneath")
        found.append(f"{_listed(_numbers(made.suggestions))} as {'suggestions' if len(made.suggestions) > 1 else 'a suggestion'}{reasons}")
    if made.comments:
        found.append(f"{_listed(_numbers(made.comments))} as {'comments' if len(made.comments) > 1 else 'a comment'}")
    return ", and ".join(found)


def _left(made: _Outcome) -> str:
    """Which aren't, by why."""
    whys = list(dict.fromkeys(made.left.values()))
    return " ".join(f"Not {_listed([n for n, why in made.left.items() if why == one])}: {one}." for one in whys)


def _told(made: _Outcome) -> str:
    """What came of it, as his model is told."""
    if made.lost is not None:
        said = [f"Google's answer was lost on its way, but the doc shows {made.lost} new {'ones' if made.lost > 1 else 'one'} of yours." if made.lost else
                f"{_NONE_OF_IT} Google didn't answer. It may work in a minute."]
    elif not made.put and not made.unsaved:
        said = [_NONE_OF_IT]
    else:
        said = [f"ON THE DOC NOW: {_what(made)}, and nothing else." if made.put else "",
                "The doc itself is as it was: they accept or refuse each there. It all stands under your own Google account's name."
                if made.as_it_was else "",
                "Google couldn't save all that you put there: say that some may be missing." if made.unsaved else "",
                "The reasons couldn't be put beneath the suggestions: say so." if made.unreasoned else ""]
    said.append(_left(made))
    if made.as_it_was is False:
        said.insert(0, ITS_OWN_CHANGED.format(at=f", at “{google_docs._plain(made.changed)}”"))
    elif made.as_it_was is None and (made.put or made.lost):
        said.append("Whether the doc's own words are all as they were couldn't be seen, as somebody has typed in it since, or Google "
                    "couldn't be asked: say so.")
    return " ".join(filter(None, [*said, TELL if made.put or made.lost or made.unsaved else TELL_NOT]))


def _for_them(made: _Outcome) -> str:
    """And as the owner reads it beneath his reply, written here."""
    title = google_docs._plain(made.title) or "Untitled document"
    lines = []
    if made.put:
        lines.append(f"On “{title}” now: {_what(made)}."
                     + (" Nothing of the doc itself changes until you accept one." if made.as_it_was and made.suggestions else ""))
    if made.lost:
        lines.append(f"On “{title}” now: {made.lost} new {'ones' if made.lost > 1 else 'one'} of mine.")
    if made.unsaved:
        lines.append("Google couldn't save all of it.")
    lines.append(_left(made))
    if made.put or made.lost:
        lines.append(f"https://docs.google.com/document/d/{made.doc_id}/edit")
    return "\n".join(filter(None, lines))


def _meant(document: str, thread: str, there: bool = False) -> Review | None:
    """The review of the doc they name, by its link, its ID or its title; or,
    with none of those, the last that was told in this conversation, `there`
    the last with something on its doc."""
    kept = google_docs.kept()
    with contextlib.suppress(ValueError):
        doc_id = google_docs.which(document)
        return next((one for one in kept if one.doc_id == doc_id), None)
    its = google_docs._name(document)
    if not its or document.strip().lower() == google_docs.LAST_ONE:
        return next((one for one in kept if thread in one.told_in and (one.on_it or not there)), None)
    titles = [(one, google_docs._name(one.doc.title)) for one in kept]
    if same := [one for one, title in titles if title == its]:
        return next((one for one in same if thread in one.told_in), same[0])
    like = [one for one, title in titles if title and (_runs_in(its, title) or _runs_in(title, its))]
    return like[0] if len(like) == 1 else None


def _runs_in(some: list[str], words: list[str]) -> bool:
    return any(words[i:i + len(some)] == some for i in range(len(words) - len(some) + 1))


def _with_words(review: Review) -> list[int]:
    """The points that have something to put in the doc's words' place."""
    return [n for n, point in enumerate(review.points, 1) if point.change and point.instead is not None]


def _by_whom(flags, he: str, they: str) -> tuple[str, str]:
    """What they are to read beneath his reply, or to hear from him where
    nothing goes beneath it."""
    beneath = isinstance(getattr(flags, "beneath", None), list)
    return f"{he} {BENEATH_IT if beneath else SAY_IT.format(they=they)}", they if beneath else ""


def _share_it(flags, he: str = "") -> tuple[str, str]:
    return _by_whom(flags, he or TO_SHARE, SHARE_IT.format(address=_his_address()))


def offer(metadata: dict, review: Review) -> tuple[str, str]:
    """What his model is told of the doc itself where nothing of the review
    was put on it, and what the owner reads beneath the list; and the question
    for the end of his reply (Question). Where others read along he offers
    nothing."""
    flags, nothing = metadata.get("turn_flags"), "Nothing was written on the doc."
    if metadata.get("private") is not True or flags is None:
        return nothing, ""
    flags.doc_told = review.doc_id
    numbers = [n for n in range(1, len(review.points) + 1) if n not in review.on_it]
    there = f"On the doc already: {_listed(list(review.on_it))}." if review.on_it else ""
    if not numbers or _says_no(getattr(flags, "their_words", "")):
        # "Review it, but don't write on it" isn't answered with a question.
        return there or nothing, there
    if not google_mcp.docs_key():
        return NO_KEY, there
    if review.his_to_edit is False:
        he, they = _share_it(flags)
        return he, "\n\n".join(filter(None, [there, they]))
    changes = [n for n in numbers if n in _with_words(review)]
    remarks = [n for n in numbers if n not in changes]
    they = " ".join(filter(None, [there, REMARKS_BY_NUMBER.format(those=_listed(remarks), is_are="is" if len(remarks) == 1 else "are") if remarks else ""]))
    if not changes:
        return _by_whom(flags, OFFER_REMARKS, they)
    flags.doc_question = Question(review.doc_id, review.doc.title, changes, review)
    return " ".join(filter(None, [there, ASKED_OF_THEM])), they


def _did(config, made: _Outcome) -> None:
    """The turn marked as having written on a doc; and where the doc's own
    words changed with it, that said whatever becomes of his reply."""
    metadata = (config or {}).get("metadata") or {}
    flags, its_own = metadata["turn_flags"], ""
    if made.put or made.lost or made.unsaved:
        flags.marked = True
        _leaves(metadata, Before(made.doc_id, did="put", points=_numbers(made.put)))
    if made.as_it_was is False:
        at = f" at “{google_docs._plain(made.changed)}”"
        its_own = f", and words of its own changed, which they shouldn't have,{at}"
        flags.doc_changed = CHANGED_TOLD.format(at=at)
    if made.put or made.lost:
        what = _count(made) or f"{made.lost} of my suggestions and comments"
        fritz_utils.did(config, f"put {what} on “{google_docs._short(google_docs._plain(made.title), 60)}”{its_own}")


def after(config, review: Review, path: str) -> tuple[str, str]:
    """A doc just gone through, and its points on it where their message asks
    for that and can mean nothing else: what his model is told of it, and what
    the owner reads beneath the list. Nothing here is raised but a Stop: the
    review is there, and to be told."""
    metadata = (config or {}).get("metadata") or {}
    flags, private = metadata.get("turn_flags"), metadata.get("private") is True
    review.shared, review.his_to_edit = _who_sees(review.doc_id, path) if google_mcp.docs_key() else (True, None)
    asked = _request(getattr(flags, "their_words", ""), {review.doc_id: review.doc.title})
    # A number in it is of a list that they had before, and not of this.
    sure = (asked is not None and asked.kind == "put" and asked.doc == review.doc_id and (asked.what == "his" or asked.again and asked.what == "them")
            and asked.as_a != "comment" and metadata.get("surface") != "scheduler")
    if not sure:
        return offer(metadata, review)
    if not private:
        return ASK_ELSEWHERE, ""
    if not review.points:
        return "There was nothing to put on the doc.", ""
    if review.shared and google_mcp.docs_key():
        he, they = offer(metadata, review)
        return f"{NOT_ON_IT_YET} {he}" if flags.doc_question else he, they
    if not (numbers := _with_words(review)):
        return offer(metadata, review)
    try:
        _say_so(config)
        made = _put(review, numbers, config)
    except _NotShared:
        flags.doc_told = review.doc_id
        return _share_it(flags)
    except (ValueError, google_docs._ToSay) as e:
        if str(e) == UNSURE:
            flags.marked = True
            return UNSURE, "Whether any of it is on the doc I couldn't see: Google didn't answer."
        return f"They asked for it on the doc too. {e}", "Nothing of it is on the doc."
    _did(config, made)
    return _told(made), _for_them(made)


def _say_so(config) -> None:
    if progress := ((config or {}).get("metadata") or {}).get("progress_callback"):
        progress(google_mcp.notice(TOOL) or google_mcp.ANY_NOTICE[0])


# Said to him for one turn, after google_docs.rule's.
_NOT_BEFORE = "Never say that anything is there before the tool has."
DO_PUT = (f"Their message asks you to put points of your review on their Google Doc itself. Call {TOOL} now: it knows which, and on which doc. Don't go "
          f"through the doc again. {_NOT_BEFORE}")
DO_BACK = f"Their message asks you to take what you put on their Google Doc off it. Call {TOOL} now, with `take_back` true. Never say that it is gone before the tool has."
OPEN_AND_MARK = (f"If they ask for suggestions, edits or comments on the doc itself, call {google_docs.TOOL} all the same: it puts them there, or asks. "
                 f"{_NOT_BEFORE}")
WAS_ASKED = ("Beneath your last reply they were asked whether you should {question}. If their message says which of the points they want instead, call "
             f"{TOOL} with those `numbers`. If it says no, or is about something else, leave it. Don't ask it again yourself. {_NOT_BEFORE}")
HAS_A_LIST = (f"If their message asks you to put points of that review on the doc itself, call {TOOL}, with `numbers` if they named any, and don't go "
              f"through the doc again first. {_NOT_BEFORE}")
HAS_BACK = (f"You have put suggestions or comments on a Google Doc of theirs before. If their message asks you to take them off, call {TOOL} "
            "with `take_back` true.")


SO_FAR = "Their message asks what you did on their doc, and opens none: answer it from this. {so}"


def _so_far(thread: str) -> str:
    """What he has put on their docs, for all he can tell in this
    conversation."""
    review, marked = _last_told(thread), _marked_docs()
    if review is None or marked and marked[-1] != review.doc_id and not review.on_it:
        return f"You have put something on a doc of theirs before. What is there still you can't tell here: they can see it in the doc{'' if review is None else f', and on “{google_docs._short(google_docs._plain(review.doc.title), 60)}” you have put nothing'}."
    on = f"“{google_docs._short(google_docs._plain(review.doc.title), 60)}”"
    if not review.on_it:
        return f"Nothing of yours is on {on} now."
    return f"Of your points, {_listed(list(review.on_it))} {'was' if len(review.on_it) == 1 else 'were'} put on {on}, and the others weren't."


def rule(metadata: dict, words: str, to_open: bool) -> str:
    """What is to be said to him of writing on their docs, on a turn whose
    message is `words` (begins); `to_open`, whether he may be to open one."""
    flags, thread = metadata.get("turn_flags"), str(metadata.get("thread_id") or "")
    if metadata.get("private") is not True or flags is None or metadata.get("surface") == "scheduler":
        return ""
    if what := flags.doc_asked:
        return DO_BACK if what.back else DO_PUT if what.review else OPEN_AND_MARK
    if flags.of_his_points:
        return SO_FAR.format(so=_so_far(thread))
    if _says_no(words):
        return ""
    words, question = _bare(words), flags.doc_before.question if flags.doc_before else None
    may, back = _MAY_ASK.search(words) is not None, _MAY_ASK_BACK.search(words) is not None
    return "\n".join(filter(None, [
        WAS_ASKED.format(question=question.asks().removeprefix("Shall I ").rstrip("?")) if question else OPEN_AND_MARK if to_open and may else
        HAS_A_LIST if may and _meant(google_docs.LAST_ONE, thread) else "",
        HAS_BACK if back and _OF_MARKS.search(words) and _marked_docs() else ""]))


def of_his_marks(flags) -> bool:
    """Whether a message is of his points on a doc: it asks for them there, or
    off it, or whether they are there. What he says to it isn't shown before
    it is seen to be so (executor)."""
    return flags.of_his_marks


SENT_TO = {
    "put": f"They wrote: “{{words}}” That asks for it. Call {TOOL} now: it knows which points, and on which doc. Then tell them what it says.",
    "back": f"They wrote: “{{words}}” That asks you to take yours off. Call {TOOL} now, with `take_back` true. Then tell them what it says.",
    "open": f"They wrote: “{{words}}” Call {google_docs.TOOL} now, with the link or the title in those words: it goes through the doc and puts your "
            "suggestions there. Then tell them what it says."}


def sent_to(flags, words: str) -> str:
    """What he is to do who did nothing of what they asked for."""
    what = flags.doc_asked
    return SENT_TO["back" if what.back else "put" if what.review or what.in_the_way else "open"].format(words=" ".join(words.split()))


def ends_on(metadata: dict, flags, reply: str) -> str:
    """The question for the end of a reply that is shown whole, which their
    next message may be an answer to, but for what he wrote of it himself; and
    what else that message may be of (Before)."""
    if not fritz_utils.GOOGLE_DOCS_SUGGEST or metadata.get("private") is not True:
        return ""
    question = flags.doc_question
    if flags.marked:
        # They see only now what he did.
        if before := _BEFORE.get(str(metadata.get("thread_id") or "")):
            before.at = time.time()
        return ""
    if question is None:
        if flags.doc_told:
            _leaves(metadata, Before(flags.doc_told))
        return ""
    if question.review and question.review.shared:
        question.review.said_so = True
    question.shown = flags.of_a_doc and bool(flags.beneath)
    _leaves(metadata, Before(question.doc_id, question))
    return question.text().removeprefix(question.asks() if _in_it(question.asks(), reply) else "").strip()


# ── what he says he did ─────────────────────────────────────────────────────

NOT_SO = "(For the record: in answer to this message, nothing was put on a Google Doc or taken off one.)"
_THE_DOC = r"(?:the|your|that|this|its) (?:[\w'’-]+ ){0,3}?(?:docs?|document|margins?|essay|draft|manuscript|story|proposal|report|letter)\b"
_ON_THE_DOC = rf"(?:on|upon|onto|to|in|into|within|from|off|at|throughout)\b (?:the (?:top|margins?|body) of )?{_THE_DOC}"
# Whatever he says he did, but for what one does in reading and telling: of a
# list of what puts something somewhere, "included" and "reinstated" weren't in
# it (1 January 2027).
_READS = (r"(?:\w*read|\w*viewed|\w*examined|\w*checked|noted|noticed|found|identified|looked|considered|weighed|assessed|evaluated|analy[sz]ed|studied|perused|gone|went"
          r"|inspected|scanned|scrutini[sz]ed|listed|outlined|summari[sz]ed|described|detailed|explained|mentioned|discussed|addressed|pointed|highlighted|flagged|suggested|proposed"
          r"|recommended|advised|offered|observed|spotted|detected|discovered|uncovered|counted|tallied|received|understood|refrained|avoided|limited|focus+ed|concentrated|attempted"
          r"|tried|failed|finished|completed|concluded|decided|asked|wanted|wished|liked|need\w*|hoped|trusted|believed|suspected|gathered|compiled|prepared|provided|given|gave"
          r"|shared|presented|enjoyed|appreciated|encountered|located|accessed|opened|compared|confirmed|verified|indicated|stated|said|told|called|referred|seen|saw|been|had|used"
          r"|ranked|sorted|ordered|grouped|performed|conducted|catalogu?ed|encouraged|impressed|pleased|delighted|inclined|obliged|compelled|required|supposed|afraid|assumed"
          r"|presumed|determined|regarded|deemed|judged|questioned|expressed|remarked|reported|replied)\b")
_DID = rf"(?!{_READS})(?:\w+ed|put|made|left|taken|took|withdrawn|withdrew|written|wrote|stuck|done)\b"
# "I have read it, and added them to the margins."
_I_DID = (rf"\bI(?:(?:['’]ve| have| did)? (?:(?:now|just|also|indeed|already|since|then|therefore|all|\w+ly),? ){{0,2}}?|\b[^.!?\n]{{1,100}}? and (?:(?:also|then|now|\w+ly) )?){_DID}")
_THINGS = (r"(?:them|it|these|those|this|that|all|suggest\w*|comments?|corrections?|changes?|edits?|revisions?|remarks?|notes?|annotations?|points?|marks?"
           r"|observations?|one|number|first|second|third|last|\(?\d+\)?)(?!\w)")
_IS = r"(?:['’]s|['’]re|['’]ve been| is| are| has been| have been)"
_CHANGES = r"(?:suggestions?|comments?|corrections?|edits?|revisions?|changes|remarks?|annotations?)"
# What is said of a doc and of nothing else. "I have noted six slips in your
# document" is a review.
_PUT_IT = re.compile(
    rf"{_I_DID}(?<!made)(?<!marked)[^.!?\n]{{0,60}}?\b{_THINGS}[^.!?\n]{{0,80}}?\b{_ON_THE_DOC}|{_I_DID}[^.!?\n]{{0,40}}?\b(?:corrections|changes|edits|revisions)\b"
    rf"[^.!?\n]{{0,60}}?\b{_ON_THE_DOC}|\b{_CHANGES}{_IS} (?:now |all ){{0,2}}[^.!?\n]{{0,40}}?\b{_ON_THE_DOC}|\b(?:they|it){_IS} now [^.!?\n]{{0,40}}?\b{_ON_THE_DOC}"
    rf"|\b(?:they|these|those|it|each|both|all|everything)(?: of (?:them|these|those))? (?:has|have) (?:now |already |all |each )?been (?!{_READS})\w+(?:ed|ut|en|de|ft) [^.!?\n]{{0,40}}?\b{_ON_THE_DOC}"
    rf"|\b{_THE_DOC} now (?:carries|has|holds|bears|contains|shows)\b"
    rf"|\b{_THE_DOC} (?:(?:has|have) (?:now |already |just )?been|is now) (?:updated|marked up|annotated|amended|revised|corrected|edited)\b"
    rf"|\bI(?:['’]ve| have)? (?:\w+ )?(?:marked|annotated) (?:[^.!?\n]{{1,60}}? )?up\b", re.IGNORECASE)
# Its "will" is no promise, as _DIDNT takes it for.
_FIND_IT = re.compile(rf"\byou(?:['’]ll| will| can| may)? (?:now )?(?:find|see) (?:them|these|those|it|each|(?:all )?(?:my|the) {_CHANGES})\b[^.!?\n]{{0,40}}?\b{_ON_THE_DOC}", re.IGNORECASE)
_NOT_YET = re.compile(r"\b(?:(?<!at )once|if|when|until|unless|after|before|not|never)\b|n['’]t\b", re.IGNORECASE)
# And what is said of it where they have just asked for that.
_DONE = re.compile(
    rf"{_I_DID} (?:[^.!?\n]{{0,80}}? )?{_THINGS}|\b(?<!where )(?:it|that|this|they|all|{_CHANGES}){_IS} (?:now |all ){{0,2}}(?:done|there|gone|in place|{_ON_THE_DOC}"
    r"|added|placed|applied|inserted|removed|made|taken off)(?!\w)|^\W*(?:all |now )?done\b|\bin place\b", re.IGNORECASE)
# "I shall revert the changes to the document immediately", at "undo that",
# with nothing of his there (2 January 2027). Nothing comes after a reply.
_PROMISE = re.compile(
    rf"\bI(?:['’]ll| shall| will)\b[^.!?\n]{{0,80}}?\b(?:apply|plac|put(?! together)|add(?!ress)|insert|remov|revert|undo|restor|amend|updat|correct|withdraw"
    rf"|incorporat|implement|(?:make|making) (?:\w+ ){{0,3}}?{_CHANGES}|tak(?:e|ing)(?= [^.!?\n]{{1,40}}?\b(?:off|from)\b))\w*[^.!?\n]{{0,80}}?\b(?!at\b){_ON_THE_DOC}", re.IGNORECASE)
_ONLY_IF = re.compile(r"\b(?:provided|should you|would|could|refrain\w*|avoid\w*|leav\w+|hesitat\w+|gladly|happily|whenever|upon your)\b", re.IGNORECASE)


def _promises(reply: str) -> bool:
    return any(_PROMISE.search(one) and not (_NOT_YET.search(one) or _ONLY_IF.search(one)) for one in re.split(r"(?<=[.!?])\s+|\n+", reply))


def claims(reply: str, asked: bool = False) -> bool:
    """Whether he says that he has put something on their doc, or taken it
    off; `asked`, where they had asked for that, in fewer words."""
    for one in re.split(r"(?<=[.!?])\s+|\n+", reply):
        if _FIND_IT.search(one) and not _NOT_YET.search(one):
            return True
        said = _PUT_IT.search(one) or (_DONE.search(one) if asked else None)
        if said and not re.search(r"\b(?:nothing|none)\b", one[:said.end()], re.IGNORECASE) and not google_docs._DIDNT.search(one[:said.end()]):
            return True
    return False


def not_so(reply: str, words: str, flags, told: bool) -> str:
    """What is to go beneath a reply that tells of a write on a doc where the
    turn made none, or promises one and ends on no question; "" where it did,
    or he tells of none. `told`, whether a review of his is in what he was
    shown."""
    if not fritz_utils.GOOGLE_DOCS_SUGGEST or flags.marked:
        return ""
    # He asked for it to be done, or they did.
    sure, before, words = flags.doc_asked is not None or (flags.doc_question is not None and not flags.of_a_doc), flags.doc_before, _bare(words)
    # Of what he did before he may well tell.
    if not sure and (flags.of_his_points and _marked_docs() or before and before.did and not (_MAY_ASK.search(words) or _MAY_ASK_BACK.search(words))):
        return ""
    if not (sure or told or flags.of_a_doc or flags.doc_question or _marked_docs() and _OF_MARKS.search(words)):
        return ""
    return NOT_SO if claims(reply, sure) or flags.doc_question is None and _promises(reply) else ""


# ── the tool ────────────────────────────────────────────────────────────────

def _its_id(document: str, path: str, thread: str) -> str:
    """The doc they mean to have cleared, as his model has it: by its link, its
    ID or its title, or the last that he put something on, in this
    conversation if in any."""
    with contextlib.suppress(ValueError):
        return google_docs.which(document)
    if review := _meant(document, thread, there=True):
        return review.doc_id
    if document.strip().lower() == google_docs.LAST_ONE or not google_docs._name(document):
        if marked := _marked_docs():
            return marked[-1]
        raise ValueError(NO_DOC_KNOWN)
    return google_docs._by_its_name(document, path, True)


def look_again(review: Review, flags) -> None:
    """Who can see its doc now, where he tells of it once more: they may have
    shared it with him since."""
    if google_mcp.docs_key():
        with contextlib.suppress(ValueError):
            review.shared, review.his_to_edit = _who_sees(review.doc_id, google_mcp.may_read("drive", flags))


def _told_here(doc_id: str, thread: str) -> Review | None:
    return next((one for one in google_docs.kept() if one.doc_id == doc_id and thread in one.told_in), None)


def _there(review: Review | None, numbers: list[int], given: dict, each: bool = True) -> None:
    """Raised where any of those isn't on the doc now, or none is (not
    `each`), or it can't be told."""
    if review is None:
        raise ValueError(CANT_TELL if _of_his(given) else NOTHING_BACK)
    _settle(review, given)
    if (not_there := [n for n in numbers if n not in review.on_it]) and (each or len(not_there) == len(numbers)):
        strays = {its_id for _, its_id, _ in _of_his(given)} - set(review.on_it.values())
        raise ValueError(CANT_TELL if strays else NOT_THERE_YET.format(points=_listed(not_there)))


def _asked_first(metadata: dict, document: str, numbers: list[int], take_back: bool, path: str) -> str:
    """What he takes them to want, as a question for them."""
    flags, thread = metadata["turn_flags"], str(metadata.get("thread_id") or "")
    words, plain = _bare(flags.their_words), _request(flags.their_words, _titles())
    if _says_no(words) or not (_OF_MARKS.search(words) or _MAY_ASK.search(words) or _MAY_ASK_BACK.search(words) or re.search(r"\d", words)
                               or plain and plain.what != "them" or flags.doc_before and flags.doc_before.question):
        raise ValueError(NOT_ASKED)
    if plain:
        # Nor what he takes them to mean, where they say so in so many words.
        take_back = take_back if plain.kind in ("yes", "more") else plain.kind != "put"
        document = plain.doc if plain.doc not in ("", "the") else document
    linked = _docs_in(flags.their_words) - {""}
    if take_back:
        doc_id = _its_id(document, path, thread)
        if linked and doc_id not in linked:
            raise ValueError(ANOTHER_DOC)
        given = _read(doc_id)
        if not _of_his(given):
            raise ValueError(NOTHING_BACK)
        review = _told_here(doc_id, thread)
        if numbers := _as_they_say(plain, review, numbers, list(review.on_it) if review else []):
            _there(review, numbers, given)
        question = Question(doc_id, str(given.get("title") or ""), sorted(numbers), review, back=True)
    else:
        review = _meant(document, thread)
        if review is None or thread not in review.told_in:
            raise ValueError(NONE_KEPT if review is None and not google_docs.kept() else NOT_TOLD_HERE)
        if linked and review.doc_id not in linked:
            raise ValueError(ANOTHER_DOC)
        numbers = _as_they_say(plain, review, numbers, _with_words(review))
        for n in numbers:
            if not 1 <= n <= len(review.points):
                raise ValueError(f"{_NONE_OF_IT} {google_docs.NO_SUCH_POINT.format(points=google_docs._points(review), point=n)}")
        if not (those := numbers or _with_words(review)):
            raise ValueError(NO_WORDS_FOR_IT)
        if not (those := sorted(n for n in those if n not in review.on_it)):
            raise ValueError(ALL_THERE)
        review.shared, review.his_to_edit = _who_sees(review.doc_id, path)
        if review.his_to_edit is False:
            raise _NotShared
        question = Question(review.doc_id, review.doc.title, those, review)
    flags.doc_question = question
    return ASKED_FIRST


def _as_they_say(plain: _Request | None, review: Review | None, numbers: list[int], of: list[int]) -> list[int]:
    """The points for a question: those that their own words name, and his
    model's (`numbers`) where they name none; [] for all of them (`of`)."""
    if plain is None or plain.what in ("them", "count") or review is None:
        return numbers
    many = len(review.points)
    those = [n if n > 0 else many + 1 + n for n in plain.numbers]
    if plain.what == "but":
        # Of the changes; or of everything, where it leaves out a remark.
        of = of if set(those) <= set(of) else list(range(1, many + 1))
        return [n for n in of if n not in those]
    return those


def asks_itself(metadata: dict, flags) -> None:
    """The question for a message that sounds like it and isn't sure, where
    his model did nothing with it: "one moment while I attend to it" was all
    they heard (the trial of 2 January 2027)."""
    if flags.of_his_marks and not (flags.doc_asked or flags.of_his_points or flags.doc_question or flags.marked):
        with contextlib.suppress(ValueError, google_docs._ToSay):
            _answer({"metadata": metadata}, google_docs.LAST_ONE, None, False)


def _clear(config, what: Decision) -> str:
    metadata = (config or {}).get("metadata") or {}
    flags, review, only = metadata["turn_flags"], what.review or google_docs._kept(what.doc_id), None
    if what.numbers is not None:
        _there(what.review, what.numbers, _read(what.doc_id), what.by_name)
        only = {review.on_it[n] for n in what.numbers if n in review.on_it}
    try:
        gone, answered, as_it_was, changed = _take_back(what.doc_id, config, only)
        changed = google_docs._plain(changed)
    except ValueError as e:
        flags.marked = flags.marked or str(e) == UNSURE_BACK
        raise
    stay = (f"{answered} of yours stay{'s' * (answered == 1)} there, as somebody has answered {'them' if answered > 1 else 'it'}: they can delete "
            f"{'them' if answered > 1 else 'it'} in the doc.") if answered else ""
    if not gone:
        raise ValueError(" ".join(filter(None, [NOTHING_BACK, stay])))
    flags.marked = True
    its = [n for n, its_id in review.on_it.items() if its_id in gone] if review else []
    # By their numbers only where they have the list, and that is all there was.
    by_number = what.review is not None and {review.on_it[n] for n in its}.issuperset(gone)
    if review:
        review.on_it = {n: its_id for n, its_id in review.on_it.items() if its_id not in gone}
    _leaves(metadata, Before(what.doc_id, did="back", points=its if by_number else []))
    many = f"{len(gone)} of my suggestions and comments" if len(gone) > 1 else "one of my suggestions and comments"
    fritz_utils.did(config, f"taken {many} off the doc")
    if isinstance(flags.beneath, list):
        flags.beneath.append(f"Taken off the doc: {_listed(its) if by_number else many}.")
    if as_it_was is False:
        flags.doc_changed = CHANGED_TOLD.format(at=f", at “{changed}”")
    odd = "" if as_it_was else ("Whether the doc's own words are as they were couldn't be seen: say so." if as_it_was is None else
                                ITS_OWN_CHANGED.format(at=f", at “{changed}”"))
    return " ".join(filter(None, [f"TAKEN OFF THE DOC: {_listed(its) + ', ' if by_number else ''}{len(gone)} of your suggestions and comments, and nothing else. "
                                  "Any the owner had accepted stay in its text.",
                                  stay, odd, "Tell the owner in a sentence."]))


def _mark_up(config, document: str, numbers: list[int] | None, take_back: bool) -> str:
    metadata = (config or {}).get("metadata") or {}
    flags = metadata.get("turn_flags")
    if metadata.get("surface") == "scheduler":
        raise ValueError(NOT_BY_A_REMINDER)
    if metadata.get("private") is not True or flags is None:
        raise ValueError(NOT_IN_PUBLIC)
    if not google_mcp.docs_key():
        raise ValueError(NO_KEY)
    path = google_mcp.may_read("drive", flags)
    if flags.marked:
        raise ValueError(ONCE_A_TURN)
    if flags.doc_question is not None:
        return ASKED_FIRST              # and once he has, it waits for their answer
    what = flags.doc_asked
    if what is None:
        return _asked_first(metadata, document, list(dict.fromkeys(numbers or ())), take_back, path)
    # From here on nothing that his model said counts.
    if what.in_the_way:
        raise ValueError(what.in_the_way)
    if what.back:
        return _clear(config, what)
    if (review := what.review) is None:
        raise ValueError(NONE_KEPT)
    if not (numbers := what.numbers if what.numbers is not None else _with_words(review)):
        raise ValueError(NO_WORDS_FOR_IT)
    others, _ = _who_sees(review.doc_id, path)
    if others and not review.said_so:
        # They haven't been told so: others were let in since, or he had only
        # said with whom to share it.
        review.shared = True
        flags.doc_question = Question(review.doc_id, review.doc.title, sorted(numbers), review)
        return ASKED_FIRST
    began = time.monotonic()
    # His reply is of that review, whatever comes of this.
    google_docs._tells(metadata, review, time.perf_counter())
    try:
        made = _put(review, numbers, config)
    except ValueError as e:
        flags.marked = flags.marked or str(e) == UNSURE
        raise
    logger.info("google_docs_write: %d suggestions and %d comments put on a doc in %.1f s, %d points left out", len(made.suggestions),
                len(made.comments), time.monotonic() - began, len(made.left))
    _did(config, made)
    if isinstance(flags.beneath, list):
        flags.beneath.append(_for_them(made))
    return _told(made)


def _answer(config, *asked) -> str:
    try:
        return _mark_up(config, *asked)
    except google_docs._ToSay as e:
        return str(e)
    except _NotShared as e:
        flags = ((config or {}).get("metadata") or {})["turn_flags"]
        he, they = _share_it(flags, str(e))
        if they and they not in flags.beneath:
            flags.beneath.append(they)
        raise ValueError(he) from None


def make_tool() -> BaseTool:
    @tool(TOOL)
    def mark_up_google_doc(config: RunnableConfig, document: str = google_docs.LAST_ONE, numbers: list[int] | None = None,
                           take_back: bool = False) -> str:
        """Put points of a review you already gave the owner on their Google Doc itself: changes of wording
        as suggestions, which they accept or refuse there, and remarks as comments. Use it when they say
        yes to that, or ask for it ("put them on the doc", "add 3 and 5"). Never say that something is on
        the doc unless this says so. For a doc you haven't gone through yet, call review_google_doc
        instead. It can't change the doc, nor accept a suggestion.
        document: "the last one", or the doc's link or title if they gave one.
        numbers: the points' numbers, if they named some ([3, 5]). Left out, every change of wording.
        take_back: true only when they ask you to remove what you put on the doc: all of it, or with
        numbers those alone."""
        return _answer(config, document, numbers, take_back)

    return mark_up_google_doc
