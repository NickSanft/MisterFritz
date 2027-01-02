"""What Fritz puts on a Google Doc of the owner's when they ask (plan 30, R3):
suggestions and comments, and nothing else.

google_docs reads a doc and goes through it; this puts points of that review on
it, with a key of its own (google_docs_key). That key would allow any edit, as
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

When he may is settled here, not by his model: their own message asks for it
(_asks_for, _asks_back) and names the doc, or the points are from a list they were
given before this turn; never on a reminder, nor after the web or with somebody
else's words in the turn (google_mcp.may_read). Where others can see the doc,
the critique comes first and he asks.

What goes on it begins "Fritz:", as Google shows all of it as the owner's. An
address or an @ in it could notify somebody, so neither gets there.

What he put on a doc is kept by Google's IDs, so that it can be taken back after
a restart too (MARKS, beside the key): no title and no words. One that somebody
has answered stays, with their answer.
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
from dataclasses import dataclass, field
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
NO_KEY = (f"{_NONE_OF_IT} The owner hasn't let you write on their docs, or that has lapsed. They can with `{SETUP}`, run on the computer "
          "you run on: tell them that command as it is.")
NOT_BY_A_REMINDER = f"{_NONE_OF_IT} That isn't done on a reminder. {google_mcp.UNTIL_THEIR_NEXT}"
NOT_ASKED = (f"{_NONE_OF_IT} Their message doesn't ask for that, or may say not to. Answer what they wrote, and if you can't tell, ask. Should they "
             "want what is there taken off, call this with `take_back` true.")
ONCE_A_TURN = f"That was done already in this message, and once is all: tell the owner what came of it. {google_mcp.UNTIL_THEIR_NEXT}"
NOT_TOLD_YET = (f"{_NONE_OF_IT} They haven't seen these points yet: tell them what you found, and ask whether to put them on the doc. "
                f"{google_mcp.UNTIL_THEIR_NEXT}")
NOT_TOLD_HERE = (f"{_NONE_OF_IT} They were given no list of these points in this conversation where nobody else reads it, and only such a list "
                 "is put on a doc. Have them ask you in a direct message, or at their desk, to go through the doc there.")
NONE_KEPT = (f"{_NONE_OF_IT} There is no review of that doc now: one is kept for a day, or until you are started again. If their message names the "
             f"doc, call {google_docs.TOOL} for it with `on_the_doc` true. If not, ask whether you are to go through it once more.")
NO_WORDS_FOR_IT = (f"{_NONE_OF_IT} There is no change of wording in that review to suggest. Its remarks can go on the doc as comments, if the "
                   "owner names their numbers.")
NOT_THEIRS_TO_EDIT = (f"{_NONE_OF_IT} The owner's account may read that doc and not edit it, and only somebody who may can have "
                      "suggestions put on it. Your critique stays here, in the chat.")
BUSY = f"{_NONE_OF_IT} Somebody is typing in the doc, and it changed each time you began. Have the owner ask again in a while."
TROUBLE = f"{_NONE_OF_IT} Google had trouble with it (HTTP {{status}}). It may work in a minute."
AWAY = f"{_NONE_OF_IT} Google can't be reached just now."
UNSURE = ("Google didn't answer as you put your points on the doc, and it can't be told whether they are there. Tell the owner so, and "
          "that they can see by opening it. Don't try again.")
NOTHING_BACK = "Nothing was taken off: there is nothing of yours left on that doc that can be."
STOPPED = f"{_NONE_OF_IT} The owner stopped you first."
WHICH_ONE = (f"{_NONE_OF_IT} Not yet: their message seems to mean some of them, and you gave no numbers. These are all there "
             f"are. Call {TOOL} again with the numbers of those they mean in `numbers`; if none of them is what they mean, tell them that.\n"
             "{points}")
CANT_TELL = (f"{_NONE_OF_IT} Which of yours there is which can't be told any more. You can take all of them off, or they can delete the one they "
             "mean in the doc: ask which they would rather.")
NOT_THAT_ONE = (f"{_NONE_OF_IT} They mean the one about “{{about}}”, and {{points}} says nothing of that. These are all there are. If "
                f"another is about it, call {TOOL} again with its number; if none is, tell them so, and ask for its number.\n")
NOT_THERE_YET = f"{_NONE_OF_IT} There is no {{points}} of yours on the doc: it was never put there, or they have accepted or refused it since."
UNSURE_BACK = ("Google didn't answer as you took your points off the doc, and it can't be told whether they are gone. Tell the owner so, and that they "
               "can see by opening it. Don't try again.")

# Why one of the points isn't on it, to go after its number.
CHANGED = "the doc has changed there since"
THEIRS = "a suggestion is waiting there already"
NOT_WORDS = "it isn't in words that can be marked"
ALREADY = "it is there already"

# ── what they ask ───────────────────────────────────────────────────────────

# In their own message, for something to be put on a doc: what can't be meant
# for the chat alone ("review this" is not).
ON_IT = re.compile(r"\b(?:suggest(?:s|ed|ing|ions?)?|mark(?:s|ed|ing|-?up)?|comments?|annotat\w*|edits?|put|add|insert|apply|write|correct|fix|change"
                   r"|place|stick|pop|leave\b[^.!?]*\b(?:on|in)|do (?:it|this|that|so|them) (?:right |straight |directly )?on)\b", re.IGNORECASE)
# Of a list they have: "yes, please" will do, and "1 and 4".
_YES = re.compile(r"\b(?:yes|yeah|yep|aye|ok|okay|sure|please do|go (?:ahead|on)|do (?:it|so|that|them))\b", re.IGNORECASE)
_NTH = r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last)"
_WHICH = rf"(?:ones?|all|both|every|everything|them|these|those|{_NTH}|\d+)"
_THOSE = re.compile(rf"(?:\W|\b(?:the|numbers?|points?|no|and|or|but|except|just|only|please|then|now|too|as|well|also|of|great|good|fine|thanks|{_WHICH})\b)+", re.IGNORECASE)
# It may say not to, and where it may he asks. But not by these.
_NO_HARM = re.compile(r"\bwhy (?:not|don['’]t (?:you|we))\b|\b(?:what|how) about\b|\bif you don['’]t mind\b|\bno (?:problem|worries|rush|hurry)\b|\bnot only\b"
                      r"|\bI (?:can(?:['’]t|not)|couldn['’]t|don['’]t (?:know|have|see|mind))\b|\b(?:ca|could|would|wo)n['’]t you\b", re.IGNORECASE)
_NOT = re.compile(r"\b(?:no|nope|not|never|without|nothing|none|neither|nor|cannot|stop|I['’]ll|I will|let me|I['’]d rather)\b|n['’]t\b"
                  r"|\bleave (?:[\w'’-]+ ){1,4}?(?:alone|as it is|as is|be)\b|\bkeep (?:[\w'’-]+ ){0,3}?off\b", re.IGNORECASE)
_DONT = re.compile(r"\b(?:don['’]t|do not|never|not)\b", re.IGNORECASE)
_OFF = re.compile(r"\b(?:take|taking|remove|delete|undo|withdraw|clear|revert|get rid|scrap|drop|strip)\b", re.IGNORECASE)
_BACK = re.compile(_OFF.pattern + r"|\b(?:off|away|back)\b", re.IGNORECASE)
_PUT = re.compile(r"\b(?:put|add|insert|apply|write|place|stick|pop|suggest|mark(?!-?up|\w| up))\b", re.IGNORECASE)
# A question of what was done or found, or what he would do.
_ABOUT = re.compile(r"^\W*(?:(?:and|so|but|ok|okay|wait|hang on),? )*(?:did|(?:have|has|had|is|are|was|were) (?:you|it|they|that|this|those|these|there|any|my|the)"
                    r"|what|which|where|who|when|how|why)\b", re.IGNORECASE)
_TELL_ME = re.compile(r"\b(?:tell|show) me\b|\bexplain\b|\bwhat you(?:['’]d| would| found)\b", re.IGNORECASE)
_POLITE = re.compile(r"\b(?:please|(?:can|could|would|will) you)\b", re.IGNORECASE)


def _bare(words: str, title: str = "") -> str:
    """Their message without the links in it, which say "edit" and hold digits,
    and without the doc's title, which may say anything."""
    words = re.sub(r"\S*(?:://|docs\.google\.|drive\.google\.)\S*", " ", words)
    if its := google_docs._name(title):
        words = re.sub(rf"\b{r'\W+'.join(map(re.escape, its))}\b", " ", words, flags=re.IGNORECASE)
    return words


def _asks_for(words: str, title: str = "", of_a_list: bool = False) -> bool:
    """Whether their message asks for something to be put on a doc; `of_a_list`
    that they have had, a yes will do. One that may say not to doesn't."""
    said = _NO_HARM.sub(" ", _bare(words, title))
    if _NOT.search(said) or (_OFF.search(said) and not _PUT.search(said)):
        return False
    for one in re.split(r"(?<=[.!?])\s+|\n+", said):
        about = (_ABOUT.search(one) and not _POLITE.search(one)) or (_TELL_ME.search(one) and not _PUT.search(one))
        if not about and (ON_IT.search(one) or (of_a_list and (_YES.search(one) or _THOSE.fullmatch(one) and re.search(rf"\b{_WHICH}\b", one, re.IGNORECASE)))):
            return True
    return False


def _asks_back(words: str) -> bool:
    """Whether it asks for what he put there to be taken off."""
    said = _NO_HARM.sub(" ", _bare(words))
    if _DONT.search(said) or not _BACK.search(said):
        return False
    return not _PUT.search(said) or re.search(r"\b(?:off|remove|delete|undo|withdraw)\b", said, re.IGNORECASE) is not None


# Some of them and not all: by a number, or by what one is about.
_BY_NUMBER = re.compile(rf"(?<![\w/.:,-])\(?#?\d{{1,2}}\)?(?![\w/:%]|[.,]\d)|\b{_NTH}\b|\b(?:except|but|apart from|other than|save for)\b", re.IGNORECASE)
_ONE_OF_THEM = re.compile(r"\b(?:the|that|this|only|just) (?:[\w'’-]+ ){0,2}?(?:one|point|suggestion|comment|remark|change|correction)\b", re.IGNORECASE)
_ALL_OF_THEM = re.compile(r"\b(?:all|both|every\w*|them|these|those)\b", re.IGNORECASE)


def _means_some(words: str) -> bool:
    words = _bare(words)
    return _BY_NUMBER.search(words) is not None or (_ONE_OF_THEM.search(words) is not None and _ALL_OF_THEM.search(words) is None)


def _names(words: str, doc_id: str, title: str) -> bool:
    """Whether their message names that doc: by its link, or its whole title."""
    for word in words.split():
        with contextlib.suppress(ValueError):
            if google_docs.which(word) == doc_id:
                return True
    its = google_docs._name(title)
    return bool(its) and _runs_in(its, re.findall(r"\w+", words.lower()))


# ── Google ──────────────────────────────────────────────────────────────────

# The key for an hour: when the lasting one was written, the key, and until
# when it is good (monotonic). In memory alone.
_HOUR: tuple[float | None, str, float] | None = None
_ASKING = threading.Lock()
# One write at a time, with its check.
_WRITING = threading.Lock()


class _Lost(Exception):
    """A write was sent, and no answer came: it may have been made."""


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
        # Somebody who may only read a doc is refused its suggestions.
        if e.status == 403:
            raise ValueError(NOT_THEIRS_TO_EDIT) from None
        raise ValueError(google_docs.NOT_THERE if e.status == 404 else TROUBLE.format(status=e.status)) from None


def _revision(given: dict) -> str:
    """The revision it is at; Google gives it to those who may edit it."""
    revision = given.get("revisionId")
    if not isinstance(revision, str) or not revision:
        raise ValueError(NOT_THEIRS_TO_EDIT)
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


def _others_see(doc_id: str, path: str) -> bool:
    """Whether the doc is shared with anybody, or may be for all Drive says:
    asked with the sign-in that reads (`path`)."""
    asked = urlencode({"fields": "shared", "supportsAllDrives": "true"})
    try:
        given = google_docs._asked(f"{google_docs.FILES_URL}/{quote(doc_id, safe='')}?{asked}", path, "drive")
    except (ValueError, google_docs._Said, google_docs._ToSay):
        return True
    return given.get("shared") is not False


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
    text = f"Fritz: {' '.join(text.split())}"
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
                made.lost = _there_after_all(doc_id, given, len([one for one in marks if one.instead is not None]))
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
        _remember(doc_id, [one.its_id for one in made.suggestions], [one.its_id for one in made.comments])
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


def _there_after_all(doc_id: str, before: dict, changes: int) -> int:
    """How many suggestions and comments of the owner's account's are on the
    doc that weren't, where Google's answer to a write was lost; they are kept
    as his. A comment of their own made meanwhile isn't his, nor is any of the
    suggestions known to be where there are more than the `changes` he sent."""
    def theirs(given: dict, kind: str, name: str) -> list[str]:
        return [str(one.get(name)) for one in given.get(kind) or () if isinstance(one, dict)
                and ((head := one.get("headPost") or {}).get("author") or {}).get("me") is True
                and (kind != "comments" or str(head.get("content") or "").startswith("Fritz:"))]

    try:
        now = _read(doc_id)
    except (ValueError, google_docs._ToSay):
        raise ValueError(UNSURE) from None
    new = [[one for one in theirs(now, *of) if one not in theirs(before, *of)] for of in (("suggestions", "suggestionId"), ("comments", "commentId"))]
    _remember(doc_id, new[0] if len(new[0]) <= changes else [], new[1])
    return min(len(new[0]), changes) + len(new[1])


# ── what of his is on which doc ─────────────────────────────────────────────

MOST_DOCS = 50


def _marks() -> dict[str, dict]:
    held = google_mcp.tokens_in(google_docs_key.marks_file())
    return {doc_id: one for doc_id, one in held.items() if isinstance(one, dict)}


def _write_marks(marks: dict[str, dict]) -> None:
    path = google_docs_key.marks_file()
    beside = f"{path}.{secrets.token_hex(4)}"
    try:
        with open(beside, "w", encoding="utf-8") as f:
            json.dump(marks, f)
        os.replace(beside, path)
    except OSError as e:
        logger.warning("google_docs_write: what is his on a doc couldn't be noted (%s)", type(e).__name__)
        with contextlib.suppress(OSError):
            os.remove(beside)


def _remember(doc_id: str, suggestions: list[str], comments: list[str]) -> None:
    """That these are his, beside those there were; the doc the last of them."""
    if not (suggestions or comments):
        return
    marks = _marks()
    its = marks.pop(doc_id, {})
    marks[doc_id] = {"suggestions": [*(its.get("suggestions") or ()), *suggestions], "comments": [*(its.get("comments") or ()), *comments]}
    _write_marks(dict(list(marks.items())[-MOST_DOCS:]))


def _take_back(doc_id: str, config, only: set[str] | None = None) -> tuple[list[str], int, bool | None, str]:
    """Take off the doc what of his is on it and waits still, or `only` those:
    which that were, how many stay as somebody has answered, and whether the
    doc's own words are what they were, or which aren't."""
    with _WRITING:
        for _ in range(TRIES):
            his = _marks().get(doc_id) or {}
            given = _read(doc_id)
            revision, asked, gone, answered = _revision(given), [], [], 0
            for kind, name, back in (("suggestions", "suggestionId", "deleteSuggestion"), ("comments", "commentId", "deleteComment")):
                for one in given.get(kind) or ():
                    if not isinstance(one, dict) or one.get(name) not in (his.get(kind) or ()) or one.get("status") not in (None, "OPEN") or (
                            only is not None and one[name] not in only):
                        continue
                    if all(str(reply.get("content") or "").startswith("Fritz:") for reply in one.get("replies") or ()):
                        asked.append({back: {name: one[name]}})
                        gone.append(one[name])
                    else:
                        answered += 1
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
OFFER = ("Nothing was written on the doc. You can put {what}: offer that in one short sentence. Only once they say so, in a message "
         f"after this one, call {TOOL}.")
OFFER_CHANGES = "your changes of wording on it as suggestions, each with its reason, and any remark as a comment"
OFFER_REMARKS = "any of these on it as a comment"
OTHERS_SEE = "Others can see that doc, and would see what you put there, under the owner's name: say so."
ASK_FIRST = ("NOT ON THE DOC YET, though they asked for that. Others can see that doc, and would see what you put there, under the owner's name. "
             f"Say so, and ask whether you are to. Once they say yes, in their next message, call {TOOL}.")
ASK_ELSEWHERE = ("Nothing was written on the doc, though they asked for that: others can see it, and you would have to ask first, which you can "
                 "in a direct message. Tell them so.")
CHANGED_TOLD = ("**Words of the doc's own have changed, which they shouldn't have,**{at}. File › Version history in the doc has it as it "
                "was.")
TO_OTHERS = "Others can see this doc. What I put on it they would see too, under your name."


def _listed(numbers: list[int]) -> str:
    said = [f"({n})" for n in sorted(numbers)]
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


def _told(made: _Outcome, private: bool) -> str:
    """What came of it, as his model is told; and no words of the doc's where
    others read what he says of it."""
    if made.lost is not None:
        said = [f"Google's answer was lost on its way, but the doc shows {made.lost} new {'ones' if made.lost > 1 else 'one'} of yours." if made.lost else
                f"{_NONE_OF_IT} Google didn't answer. It may work in a minute."]
    elif not made.put and not made.unsaved:
        said = [_NONE_OF_IT]
    else:
        said = [f"ON THE DOC NOW: {_what(made)}, and nothing else." if made.put else "",
                "The doc itself is as it was: they accept or refuse each there. It all stands under their own name, and begins “Fritz:”."
                if made.as_it_was else "",
                "Google couldn't save all that you put there: say that some may be missing." if made.unsaved else "",
                "The reasons couldn't be put beneath the suggestions: say so." if made.unreasoned else ""]
    said.append(_left(made))
    if made.as_it_was is False:
        said.insert(0, ITS_OWN_CHANGED.format(at=f", at “{google_docs._plain(made.changed)}”" if private else ""))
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


def offer(review: Review, private: bool) -> tuple[str, str]:
    """What his model is told of the doc itself where nothing of the review
    was put on it, and what the owner reads beneath the list. Where others
    read along he offers nothing: only points they were given a list of can go
    on it after."""
    if not private:
        return "Nothing was written on the doc.", ""
    numbers = [n for n in range(1, len(review.points) + 1) if n not in review.on_it]
    there = f"On the doc already: {_listed(list(review.on_it))}." if review.on_it else ""
    if not numbers:
        return there or "Nothing was written on the doc.", there
    what = OFFER_CHANGES if set(numbers) & set(_with_words(review)) else OFFER_REMARKS
    return (" ".join(filter(None, [there, OFFER.format(what=what), OTHERS_SEE if review.shared else ""])),
            " ".join(filter(None, [there, TO_OTHERS if review.shared else ""])))


def _did(config, made: _Outcome) -> None:
    """The turn marked as having written on a doc; and where the doc's own
    words changed with it, that said whatever becomes of his reply."""
    metadata = (config or {}).get("metadata") or {}
    flags, private = metadata.get("turn_flags"), metadata.get("private") is True
    if flags is not None and (made.put or made.lost or made.unsaved):
        flags.marked = True
    its_own = ""
    if made.as_it_was is False:
        at = f" at “{google_docs._plain(made.changed)}”" if private else ""
        its_own = f", and words of its own changed, which they shouldn't have,{at}"
        if flags is not None:
            flags.doc_changed = CHANGED_TOLD.format(at=at)
    if made.put or made.lost:
        what = _count(made) or f"{made.lost} of my suggestions and comments"
        on = f"“{google_docs._short(google_docs._plain(made.title), 60)}”" if private else "the doc"
        fritz_utils.did(config, f"put {what} on {on}{its_own}")


NOT_YET = "None of this is on the doc itself. Should you want it there, say “put them on the doc”."


def after(config, review: Review, path: str, asked: bool, before: Review | None = None) -> tuple[str, str]:
    """A doc just gone through, and its points on it where that was `asked`:
    what his model is told of it, and what the owner reads beneath the list.
    `before`, the review of it there was: a number in their message is of that
    one's, and not of this. Nothing here is raised but a Stop: the review is
    there, and to be told."""
    metadata = (config or {}).get("metadata") or {}
    words, title, private = getattr(metadata.get("turn_flags"), "their_words", ""), review.doc.title, metadata.get("private") is True
    review.shared = _others_see(review.doc_id, path)
    of_before = before is not None and str(metadata.get("thread_id") or "") in before.told_in and _means_some(_bare(words, title))
    if of_before or not (_asks_for(words, title) and _names(words, review.doc_id, title)):
        return offer(review, private)
    if not asked:
        # He took it as asked for here alone, which it may be: that's theirs
        # to say.
        he, they = offer(review, private)
        return he, " ".join(filter(None, [they, NOT_YET if review.points else ""]))
    if review.shared:
        return (ASK_FIRST, TO_OTHERS) if private else (ASK_ELSEWHERE, "")
    if not (numbers := _with_words(review)):
        return (NO_WORDS_FOR_IT, "") if review.points else ("There was nothing to put on the doc.", "")
    try:
        _say_so(config)
        made = _put(review, numbers, config)
    except (ValueError, google_docs._ToSay) as e:
        if str(e) == UNSURE:
            metadata["turn_flags"].marked = True
            return UNSURE, "Whether any of it is on the doc I couldn't see: Google didn't answer."
        return f"They asked for it on the doc too. {e}", "Nothing of it is on the doc."
    _did(config, made)
    return _told(made, private), _for_them(made)


def _say_so(config) -> None:
    if progress := ((config or {}).get("metadata") or {}).get("progress_callback"):
        progress(google_mcp.notice(TOOL) or google_mcp.ANY_NOTICE[0])


# Said to him for one turn, after google_docs.rule's.
HAS_A_LIST = (f"If their message asks you to put points of that review on the doc itself, or says yes to your offer of it, call {TOOL}, with "
              "`numbers` if they named any, and don't go through the doc again first. Nothing else puts anything there: never say that it is there before the tool has.")
OPEN_AND_MARK = (f"If they ask for suggestions, edits or comments on the doc itself, call {google_docs.TOOL} with `on_the_doc` true; never say "
                 "that something is on it before the tool has.")
HAS_BACK = (f"You have put suggestions or comments on a Google Doc of theirs before. If their message asks you to take them off, call {TOOL} "
            "with `take_back` true.")
_OF_MARKS = re.compile(r"\b(?:suggest\w*|comments?|marks?|edits?|docs?|document|points?|them|those|it|everything)\b", re.IGNORECASE)


def rule(metadata: dict, words: str, to_open: bool) -> str:
    """What is to be said to him of writing on their docs, on a turn whose
    message is `words`; `to_open`, whether he may be to open one."""
    review = _meant(google_docs.LAST_ONE, str(metadata.get("thread_id") or "")) if metadata.get("private") is True else None
    # Of that very doc, or of none that they name: not one to be opened first.
    if review and to_open and google_docs._LINK.search(words) and not _names(words, review.doc_id, ""):
        review = None
    of_a_list = review is not None and _asks_for(words, review.doc.title, of_a_list=True)
    return "\n".join(filter(None, [
        HAS_A_LIST if of_a_list else OPEN_AND_MARK if to_open and _asks_for(words) else "",
        HAS_BACK if _asks_back(words) and _OF_MARKS.search(_bare(words)) and _marks() else ""]))


def of_his_marks(metadata: dict, words: str) -> bool:
    """Whether a message is of his points on a doc: it asks for those of a
    list they have, or for them to be taken off, or whether they are there.
    What he says to it isn't shown before it is seen to be so (executor)."""
    if not fritz_utils.GOOGLE_DOCS_SUGGEST or metadata.get("private") is not True:
        return False
    review, said = _meant(google_docs.LAST_ONE, str(metadata.get("thread_id") or "")), _bare(words)
    return (review is not None and _asks_for(words, review.doc.title, of_a_list=True)) or (
        (review is not None or bool(_marks())) and _OF_MARKS.search(said) is not None
        and (_asks_back(words) or (_ABOUT.search(said) is not None and (ON_IT.search(said) is not None or _THERE.search(said) is not None))))


_THERE = re.compile(r"\b(?:on|off) (?:the|my|that|it|there)\b", re.IGNORECASE)


# ── what he says he did ─────────────────────────────────────────────────────

NOT_SO = "(For the record: in answer to this message, nothing was put on a Google Doc or taken off one.)"
_THE_DOC = r"(?:the|your|that|this|its) (?:[\w'’-]+ ){0,3}?(?:docs?|document|margins?|essay|draft|manuscript|story|proposal|report|letter)\b"
_ON_THE_DOC = rf"(?:on|onto|to|in|into|within|from|off|at|throughout)\b (?:the (?:top|margins?|body) of )?{_THE_DOC}"
_I_DID = (r"\bI(?:['’]ve| have| did)? (?:(?:now|just|also|duly|indeed|already|accordingly|gladly|successfully|since|then|therefore|all),? ){0,2}?"
          r"(?:put|placed|added|applied|inserted|entered|attached|appended|transferred|transcribed|incorporated|posted|pencill?ed|left|marked|made"
          r"|reinstated|restored|removed|taken|took|withdrawn|withdrew|deleted|cleared|retracted|stripped)\b")
_THINGS = (r"(?:them|it|these|those|this|that|all|suggest\w*|comments?|corrections?|changes?|edits?|revisions?|remarks?|notes?|annotations?|points?|marks?"
           r"|observations?|one|number|first|second|third|last|\(?\d+\)?)(?!\w)")
_IS = r"(?:['’]s|['’]re|['’]ve been| is| are| has been| have been)"
_CHANGES = r"(?:suggestions?|comments?|corrections?|edits?|revisions?|changes|remarks?|annotations?)"
# What is said of a doc and of nothing else. "I have noted six slips in your
# document" is a review.
_PUT_IT = re.compile(
    rf"{_I_DID}(?<!made)(?<!marked)[^.!?\n]{{0,60}}?\b{_THINGS}[^.!?\n]{{0,80}}?\b{_ON_THE_DOC}|{_I_DID}[^.!?\n]{{0,40}}?\b(?:corrections|changes|edits|revisions)\b"
    rf"[^.!?\n]{{0,60}}?\b{_ON_THE_DOC}|\b{_CHANGES}{_IS} (?:now |all ){{0,2}}[^.!?\n]{{0,40}}?\b{_ON_THE_DOC}|\b(?:they|it){_IS} now [^.!?\n]{{0,40}}?\b{_ON_THE_DOC}"
    rf"|\b{_THE_DOC} now (?:carries|has|holds|bears|contains|shows)\b|\bI(?:['’]ve| have)? (?:\w+ )?(?:marked|annotated) (?:[^.!?\n]{{1,60}}? )?up\b", re.IGNORECASE)
# And what is said of it where they have just asked for that.
_DONE = re.compile(
    rf"{_I_DID} (?:\w+ ){{0,3}}?{_THINGS}|\b(?:it|that|this|they|all|{_CHANGES}){_IS} (?:now |all ){{0,2}}(?:done|there|gone|in place|{_ON_THE_DOC}"
    r"|added|placed|applied|inserted|removed|made|taken off)(?!\w)|^\W*(?:all |now )?done\b|\bin place\b", re.IGNORECASE)


def claims(reply: str, asked: bool = False) -> bool:
    """Whether he says that he has put something on their doc, or taken it
    off; `asked`, where they had asked for that, in fewer words."""
    for one in re.split(r"(?<=[.!?])\s+|\n+", reply):
        said = _PUT_IT.search(one) or (_DONE.search(one) if asked else None)
        if said and not re.search(r"\b(?:nothing|none)\b", one[:said.end()], re.IGNORECASE) and not google_docs._DIDNT.search(one[:said.end()]):
            return True
    return False


def not_so(reply: str, words: str, flags, told: bool) -> str:
    """What is to go beneath a reply that tells of a write on a doc where the
    turn made none; "" where it did, or he tells of none. `told`, whether a
    review of his is in what he was shown."""
    if not fritz_utils.GOOGLE_DOCS_SUGGEST or flags.marked or not (told or flags.of_a_doc or _OF_MARKS.search(_bare(words))):
        return ""
    if not claims(reply, _asks_for(words, of_a_list=True) or _asks_back(words)):
        return ""
    # Of what he did before he may well tell.
    return "" if _ABOUT.search(words) and _marks() else NOT_SO


# ── the tool ────────────────────────────────────────────────────────────────

def _its_id(document: str, path: str, thread: str, private: bool) -> str:
    """The doc they mean to have cleared: by its link, its ID or its title, or
    the last that he put something on, in this conversation if in any."""
    with contextlib.suppress(ValueError):
        return google_docs.which(document)
    if review := _meant(document, thread, there=True):
        return review.doc_id
    if document.strip().lower() == google_docs.LAST_ONE or not google_docs._name(document):
        if marks := _marks():
            return list(marks)[-1]
        raise ValueError(NOTHING_BACK)
    return google_docs._by_its_name(document, path, private)


# One of them by what it is about: "the one about the strap", "the strap one".
_ONE = r"(?:one|point|suggestion|comment|remark|change|correction)\b"
_ABOUT_WHAT = re.compile(rf"\b{_ONE} (?:about|on|regarding|concerning|with|for) ([^.,;!?\n]+)|\b(?:the|that|your) ((?:[\w'’-]+ ){{1,3}}){_ONE}", re.IGNORECASE)
_NOT_WHAT = frozenset("the and but this that these those his her its their our you your with from for about off back out away again please too also as well now then "
                      "doc docs document margin page there here one ones just only very other same next new old whole last first second third fourth fifth sixth "
                      "seventh eighth ninth tenth final latest word words sentence paragraph bit part thing put take add remove delete can could would will".split())


def _subject(words: str) -> list[str]:
    """What the one that they mean is about, in words of theirs; none where
    they mean it by its number."""
    found = [] if re.search(r"\d", words) else [one for said in _ABOUT_WHAT.findall(words) for one in re.findall(r"\w+", " ".join(said).lower())]
    return [one for one in found if len(one) > 2 and one not in _NOT_WHAT]


def _which(review: Review | None, numbers: list[int], of: list[int], words: str) -> None:
    """Raised where their message means some of several and he gave no number,
    or one that isn't what they mean: those that it may be (`of`)."""
    if review is None or not of:
        return

    def told(n: int) -> str:
        return google_docs._told(n, review.points[n - 1], review.doc.paragraphs)

    def says(n: int) -> str:
        """What it says, and the sentence that it is in, or what it is of."""
        point, paragraphs = review.points[n - 1], review.doc.paragraphs
        of = google_docs._sentence(paragraphs[point.paragraphs[0] - 1], point)[0] if point.change else " ".join(paragraphs[i - 1].even for i in point.paragraphs)
        return f"{told(n)} {of}".lower()

    words = _bare(words, review.doc.title)
    what, those = _subject(words), numbers or (of if len(of) == 1 else [])
    points = "\n".join(map(told, of))
    # Not an error's words, as they hold the doc's.
    if not those and _means_some(words):
        raise google_docs._ToSay(WHICH_ONE.format(points=points), "")
    # The start of a word will do: "battery" for "batteries".
    if what and those and (not_it := [n for n in those if not any((one[:-3] if len(one) > 6 else one.removesuffix("s")) in says(n) for one in what)]):
        raise google_docs._ToSay(NOT_THAT_ONE.format(about=" ".join(what), points=_listed(not_it)) + points, "")


def _clear(config, document: str, path: str, numbers: list[int]) -> str:
    metadata = (config or {}).get("metadata") or {}
    flags, thread, private = metadata["turn_flags"], str(metadata.get("thread_id") or ""), metadata.get("private") is True
    doc_id = _its_id(document, path, thread, private)
    review, had = google_docs._kept(doc_id), False
    if review and review.on_it:
        had = True
        _settle(review, _read(doc_id))
    there = sorted(review.on_it) if review and thread in review.told_in else []
    _which(review, numbers, there, flags.their_words)
    if (numbers or _means_some(flags.their_words)) and not there and not had:
        raise ValueError(CANT_TELL if _marks().get(doc_id) else NOTHING_BACK)
    if numbers and (not_there := [n for n in numbers if n not in there]):
        raise ValueError(NOT_THERE_YET.format(points=_listed(not_there)))
    only = {review.on_it[n] for n in numbers} if numbers else None
    try:
        gone, answered, as_it_was, changed = _take_back(doc_id, config, only)
        changed = google_docs._plain(changed)
    except ValueError as e:
        flags.marked = flags.marked or str(e) == UNSURE_BACK
        raise
    stay = (f"{answered} of yours stay{'s' * (answered == 1)} there, as somebody has answered {'them' if answered > 1 else 'it'}: they can delete "
            f"{'them' if answered > 1 else 'it'} in the doc.") if answered else ""
    if not gone:
        raise ValueError(" ".join(filter(None, [NOTHING_BACK, stay])))
    flags.marked = True
    its = [n for n in there if review.on_it[n] in gone]
    if review:
        review.on_it = {n: its_id for n, its_id in review.on_it.items() if its_id not in gone}
    many = f"{len(gone)} of my suggestions and comments" if len(gone) > 1 else "one of my suggestions and comments"
    fritz_utils.did(config, f"taken {many} off the doc")
    if isinstance(beneath := flags.beneath, list) and private:
        beneath.append(f"Taken off the doc: {_listed(its) if its else many}.")
    changed = f", at “{changed}”" if private else ""
    if as_it_was is False:
        flags.doc_changed = CHANGED_TOLD.format(at=changed)
    odd = "" if as_it_was else ("Whether the doc's own words are as they were couldn't be seen: say so." if as_it_was is None else
                                ITS_OWN_CHANGED.format(at=changed))
    return " ".join(filter(None, [f"TAKEN OFF THE DOC: {_listed(its) + ', ' if its else ''}{len(gone)} of your suggestions and comments, and nothing else. "
                                  "Any the owner had accepted stay in its text.",
                                  stay, odd, "Tell the owner in a sentence."]))


def _mark_up(config, document: str, numbers: list[int] | None, take_back: bool) -> str:
    metadata = (config or {}).get("metadata") or {}
    flags = metadata.get("turn_flags")
    if metadata.get("surface") == "scheduler":
        raise ValueError(NOT_BY_A_REMINDER)
    words, thread = getattr(flags, "their_words", ""), str(metadata.get("thread_id") or "")
    review = None if take_back else _meant(document, thread)
    if not (_asks_back(words) if take_back else _asks_for(words, review.doc.title if review else "", of_a_list=True)):
        raise ValueError(NOT_ASKED)
    if not google_mcp.docs_key():
        raise ValueError(NO_KEY)
    path = google_mcp.may_read("drive", flags)
    if getattr(flags, "marked", False):
        raise ValueError(ONCE_A_TURN)
    numbers = list(dict.fromkeys(numbers or ()))
    if take_back:
        flags.taking_back = True
        return _clear(config, document, path, numbers)
    if review is None:
        others = document.strip().lower() == google_docs.LAST_ONE and google_docs.kept()
        raise ValueError(NOT_TOLD_HERE if others else NONE_KEPT)
    if thread not in review.told_in or metadata.get("private") is not True:
        raise ValueError(NOT_TOLD_HERE)
    if any(review is one for one in flags.just_told):
        raise ValueError(NOT_TOLD_YET)
    for n in numbers:
        if not 1 <= n <= len(review.points):
            raise ValueError(f"{_NONE_OF_IT} {google_docs.NO_SUCH_POINT.format(points=google_docs._points(review), point=n)}")
    _which(review, numbers, [n for n in range(1, len(review.points) + 1) if n not in review.on_it], flags.their_words)
    if not (numbers := numbers or _with_words(review)):
        raise ValueError(NO_WORDS_FOR_IT)
    # They may have let others in since, or he couldn't ask then.
    if not review.shared and _others_see(review.doc_id, path):
        review.shared = True
        flags.just_told.append(review)
        if isinstance(flags.beneath, list):
            flags.beneath.append(TO_OTHERS)
        raise google_docs._ToSay(ASK_FIRST, "")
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
    if isinstance(beneath := getattr(flags, "beneath", None), list) and metadata.get("private") is True:
        beneath.append(_for_them(made))
    return _told(made, True)


def _answer(config, *asked) -> str:
    try:
        return _mark_up(config, *asked)
    except google_docs._ToSay as e:
        return str(e)


def make_tool() -> BaseTool:
    @tool(TOOL)
    def mark_up_google_doc(config: RunnableConfig, document: str = google_docs.LAST_ONE, numbers: list[int] | None = None,
                           take_back: bool = False) -> str:
        """Put points of a review you already gave the owner on their Google Doc itself: changes of wording
        as suggestions, which they accept or refuse there, and remarks as comments. Use it when they say
        yes to your offer of that, or ask for it ("put them on the doc", "add 3 and 5"). Never say
        that something is on the doc unless this says so. For a doc you haven't gone through yet, call
        review_google_doc with on_the_doc instead. It can't change the doc, nor accept a suggestion.
        document: "the last one", or the doc's link or title if they gave one.
        numbers: the points' numbers, if they named some ([3, 5]). Left out, every change of wording.
        take_back: true only when they ask you to remove what you put on the doc: all of it, or with
        numbers those alone."""
        return _answer(config, document, numbers, take_back)

    return mark_up_google_doc
