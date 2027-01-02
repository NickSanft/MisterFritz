"""A Google Doc on this PC that takes suggestions as Google's did in the trial
of 1 January 2027 (plan 30, *Google's half*): its places counted in UTF-16, a
table's as there, suggestions that join where they touch, a revision that each
write moves on and an old one refused, a batch that is done whole or not at
all, threads with replies, and the same doc as it would be with every
suggestion refused.

It takes nothing but suggestions: a write that isn't marked SUGGEST, or holds
another kind of request, is an edit, kept in `edits` and refused.
"""
import copy
import itertools
import json
from urllib.parse import parse_qs, urlparse

ALLOWED = {"insertText", "deleteContentRange", "insertComment", "addCommentReply", "deleteSuggestion", "deleteComment"}


class _Character:
    def __init__(self, c, style=None, thing=None):
        self.c, self.style, self.thing = c, style or {}, thing
        self.coming = self.going = None         # the suggestion that puts it in, or takes it out
        self.at = 0

    def units(self):
        return 2 if self.c > "\uffff" else 1


def para(text, style="NORMAL_TEXT", bullet=False, bold=""):
    """A paragraph; `bold`, words of it that are. A dict in a list of pieces is
    something that isn't text ({"person": ...})."""
    made = []
    for piece in [text] if isinstance(text, str) else text:
        made += [_Character(c) for c in piece] if isinstance(piece, str) else [_Character("\ue907", thing=piece)]
    if bold:
        at = text.index(bold)
        for one in made[at:at + len(bold)]:
            one.style = {"bold": True}
    return {"characters": [*made, _Character("\n")], "style": style, "bullet": bullet}


def table(*rows):
    return {"rows": [[[para(cell)] if isinstance(cell, str) else cell for cell in row] for row in rows]}


class Refused(Exception):
    def __init__(self, message, status=400, reason="INVALID_ARGUMENT"):
        super().__init__(message)
        self.status, self.said = status, {"error": {"code": status, "message": message, "status": reason}}


class StandIn:
    def __init__(self, doc_id, *blocks, title="Evening hours", tabs=None, notes=None):
        """`tabs`, blocks by a tab's ID, or the one; `notes`, a footnote's by
        its ID, in the first tab."""
        self.doc_id, self.title = doc_id, title
        self.segments = {(tab, ""): list(its) for tab, its in (tabs or {"t.0": blocks}).items()}
        self.notes = list(notes or {})
        self.segments |= {(next(iter(self.segments))[0], note): its for note, its in (notes or {}).items()}
        self.suggestions, self.comments = {}, {}
        self.numbers, self.revision = itertools.count(1), 1
        self.writes, self.edits = [], []
        self.saves = "ALL_SAVED"
        self.before_write = None        # called once, as a write comes: somebody typing
        self.after_write = None
        self.editable = True            # by his own account, which is who asks
        self.lands = False              # its suggestions land as edits, as Google says they may

    # ── what somebody does in the doc ──

    def type(self, words, instead):
        """Somebody changes the doc's own words."""
        for p in self._paragraphs():
            text = "".join(one.c for one in p["characters"])
            if words in text:
                at = text.index(words)
                p["characters"][at:at + len(words)] = [_Character(c) for c in instead]
                self.revision += 1
                return
        raise AssertionError(f"no {words!r} in it")

    def suggested_by_somebody(self, words):
        for p in self._paragraphs():
            text = "".join(one.c for one in p["characters"])
            if words in text:
                its = self._thread("suggestions", "suggestionId", me=False)
                for one in p["characters"][text.index(words):text.index(words) + len(words)]:
                    one.going = its
                self.revision += 1
                return its
        raise AssertionError(f"no {words!r} in it")

    def put_in_by_somebody(self, after, words):
        """Words that somebody would add, after some that are there."""
        for p in self._paragraphs():
            text = "".join(one.c for one in p["characters"])
            if after in text:
                its, at = self._thread("suggestions", "suggestionId", me=False), text.index(after) + len(after)
                p["characters"][at:at] = new = [_Character(c) for c in words]
                for one in new:
                    one.coming = its
                self.revision += 1
                return its
        raise AssertionError(f"no {after!r} in it")

    def refuse(self, its):
        """The owner says no to a suggestion."""
        self._deleteSuggestion({"suggestionId": its})
        self.revision += 1

    def answer(self, kind, its, content, me=False):
        getattr(self, kind)[its]["replies"].append(self._post(content, me))
        self.revision += 1

    def text(self, accepted=False):
        """The doc's own words; or those with every suggestion accepted."""
        return "".join(one.c for p in self._paragraphs() for one in p["characters"]
                       if not (one.going if accepted else one.coming))

    # ── what Google answers ──

    def __call__(self, method, path, body):
        """Its answer to a request: a status, and what it says."""
        try:
            if method == "POST":
                return 200, self._written(json.loads(body))
            return 200, self._read({name: one[0] for name, one in parse_qs(urlparse(path).query).items()})
        except Refused as e:
            return e.status, e.said

    def _read(self, asked):
        refused = asked.get("suggestionsViewMode") == "PREVIEW_WITHOUT_SUGGESTIONS"
        if asked.get("suggestionsViewMode") == "SUGGESTIONS_INLINE" and not self.editable:
            raise Refused("no", 403, "PERMISSION_DENIED")
        tabs = []
        for (tab, note), blocks in self.segments.items():
            content = self._content(blocks, refused, 0 if note else 1)
            if note:
                tabs[0]["documentTab"].setdefault("footnotes", {})[note] = {"footnoteId": note, "content": content}
            else:
                tabs.append({"tabProperties": {"tabId": tab, "title": f"Tab {tab}", "index": len(tabs)},
                             "documentTab": {"body": {"content": [{"endIndex": 1, "sectionBreak": {}}, *content]}}})
        found = {"title": self.title, "documentId": self.doc_id, "tabs": tabs, "suggestionsViewMode": asked.get("suggestionsViewMode")}
        if self.editable:
            found["revisionId"] = f"r{self.revision}"
        if asked.get("commentsViewMode") == "COMMENTS_VIEW_MODE_INCLUDED":
            for kind, name in (("suggestions", "suggestionId"), ("comments", "commentId")):
                if threads := getattr(self, kind):
                    found[kind] = [{name: its, **copy.deepcopy(thread)} for its, thread in threads.items()]
        return found

    def _paragraphs(self, blocks=None):
        for block in itertools.chain(*self.segments.values()) if blocks is None else blocks:
            if "rows" in block:
                for row in block["rows"]:
                    for cell in row:
                        yield from self._paragraphs(cell)
            else:
                yield block

    def _content(self, blocks, refused, at):
        made = []
        for block in blocks:
            start = at
            if "rows" in block:
                at, rows = at + 1, []
                for row in block["rows"]:
                    at, cells = at + 1, []
                    for cell in row:
                        content = self._content(cell, refused, at + 1)
                        at = content[-1]["endIndex"]
                        cells.append({"content": content})
                    rows.append({"tableCells": cells})
                at += 1
                made.append({"startIndex": start, "endIndex": at, "table": {"rows": len(rows), "tableRows": rows}})
                continue
            elements = []
            there = [one for one in block["characters"] if not (refused and one.coming)]
            for how, run in itertools.groupby(there, lambda one: (json.dumps(one.style), None if refused else one.coming,
                                                                  None if refused else one.going, one.thing and id(one))):
                run = list(run)
                first = at
                for one in run:
                    one.at = at
                    at += one.units()
                held = {"content": "".join(one.c for one in run), "textStyle": run[0].style}
                kind = "textRun"
                if run[0].thing:
                    [(kind, held)] = copy.deepcopy(run[0].thing).items()
                for name, its in (("suggestedInsertionIds", how[1]), ("suggestedDeletionIds", how[2])):
                    if its:
                        held[name] = [its]
                elements.append({"startIndex": first, "endIndex": at, kind: held})
            made.append({"startIndex": start, "endIndex": at, "paragraph": {
                "elements": elements, "paragraphStyle": {"namedStyleType": block["style"]}, **({"bullet": {"listId": "k"}} if block["bullet"] else {})}})
        return made

    # ── a write ──

    def _written(self, body):
        self.writes.append(body)
        how = body.get("writeControl") or {}
        if how.get("writeMode") != "SUGGEST" or not all(len(one) == 1 and set(one) <= ALLOWED for one in body["requests"]):
            self.edits.append(body)
            raise Refused("that is an edit")
        if self.before_write:
            typed, self.before_write = self.before_write, None
            typed()
        if not self.editable:
            raise Refused("no", 403, "PERMISSION_DENIED")
        if how.get("requiredRevisionId") != f"r{self.revision}":
            raise Refused(f"The required revision ID '{how.get('requiredRevisionId')}' does not match the latest revision.")
        kept = copy.deepcopy((self.segments, self.suggestions, self.comments))
        answers = []
        try:
            for i, request in enumerate(body["requests"]):
                [(kind, held)] = request.items()
                try:
                    answers.append(getattr(self, f"_{kind}")(held))
                except Refused as e:
                    raise Refused(f"Invalid requests[{i}].{kind}: {e}") from None
        except Refused:
            self.segments, self.suggestions, self.comments = kept
            raise
        self.revision += 1
        if self.lands:
            for p in self._paragraphs():
                p["characters"] = [one for one in p["characters"] if not one.going]
                for one in p["characters"]:
                    one.coming = None
        said = {"documentId": self.doc_id, "replies": [reply for reply, _ in answers], "suggestionResponses": [its for _, its in answers],
                "writeControl": {"requiredRevisionId": f"r{self.revision}"}, "commentUpdateState": self.saves}
        if self.after_write:
            typed, self.after_write = self.after_write, None
            typed()
        return said

    def _segment(self, where):
        key = (where.get("tabId") or next(iter(self.segments))[0], where.get("segmentId", ""))
        if key not in self.segments:
            raise Refused("no such segment")
        self._content(self.segments[key], False, 0 if key[1] else 1)     # for the places of each
        return list(self._paragraphs(self.segments[key]))

    def _insertText(self, held):
        at = held["location"]["index"]
        for p in self._segment(held["location"]):
            for i, one in enumerate(p["characters"]):
                if one.at == at:
                    beside = [near.coming or near.going for near in (p["characters"][i - 1:i] if i else []) + [one]]
                    its = next(filter(None, beside), None)
                    new = its is None
                    its = its or self._thread("suggestions", "suggestionId")
                    look = p["characters"][i - 1].style if i else {}
                    made = [_Character(c, look) for c in held["text"]]
                    for character in made:
                        character.coming = its
                    p["characters"][i:i] = made
                    return {}, {"createdSuggestionIds" if new else "updatedSummarySuggestionIds": [its]}
        raise Refused(f"Index {at} must be less than the end index of the referenced segment.")

    def _deleteContentRange(self, held):
        start, end = held["range"]["startIndex"], held["range"]["endIndex"]
        if start >= end:
            raise Refused("The range should not be empty.")
        characters = [one for p in self._segment(held["range"]) for one in p["characters"]]
        taken = [i for i, one in enumerate(characters) if start <= one.at < end]
        if not taken or characters[taken[0]].at != start or characters[taken[-1]].at + characters[taken[-1]].units() != end:
            raise Refused("The range must be within the segment, and on whole characters.")
        near = [characters[i] for i in (taken[0] - 1, taken[-1] + 1) if 0 <= i < len(characters)]
        its = next(filter(None, (one.coming or one.going for one in [*near, *(characters[i] for i in taken)])), None)
        new = its is None
        its = its or self._thread("suggestions", "suggestionId")
        for i in taken:
            characters[i].going = its
        return {}, {"createdSuggestionIds" if new else "updatedSummarySuggestionIds": [its]}

    def _insertComment(self, held):
        self._said(held["content"])
        where = held["range"]
        there = [one for p in self._segment(where) for one in p["characters"] if where["startIndex"] <= one.at < where["endIndex"]]
        if not there:
            raise Refused("The range is empty.")
        its = self._thread("comments", "commentId", held["content"])
        self.comments[its]["plainTextQuote"] = "".join(one.c for one in there)
        return {"insertComment": {"commentThread": {"commentId": its, **copy.deepcopy(self.comments[its])}}}, {}

    def _addCommentReply(self, held):
        self._said(held["post"]["content"])
        threads = self.suggestions if "suggestionId" in held else self.comments
        its = held.get("suggestionId") or held.get("commentId")
        if its not in threads:
            raise Refused("no such thread")
        threads[its]["replies"].append(self._post(held["post"]["content"], True))
        return {"addCommentReply": {"post": threads[its]["replies"][-1]}}, {}

    def _deleteSuggestion(self, held):
        its = held["suggestionId"]
        if its not in self.suggestions or not self.suggestions[its]["headPost"]["author"]["me"]:
            raise Refused("no", 403, "PERMISSION_DENIED")
        del self.suggestions[its]
        for p in self._paragraphs():
            p["characters"] = [one for one in p["characters"] if one.coming != its]
            for one in p["characters"]:
                one.going = None if one.going == its else one.going
        return {}, {"deletedSuggestionIds": [its]}

    def _deleteComment(self, held):
        if held["commentId"] not in self.comments or not self.comments[held["commentId"]]["headPost"]["author"]["me"]:
            raise Refused("no", 403, "PERMISSION_DENIED")
        del self.comments[held["commentId"]]
        return {}, {}

    def _thread(self, kind, name, content=None, me=True):
        its = f"{kind[:-1]}.{next(self.numbers)}"
        getattr(self, kind)[its] = {"headPost": self._post(content, me), "replies": [], "status": "OPEN"}
        return its

    def _post(self, content, me):
        return {"postId": f"post.{next(self.numbers)}", "author": {"displayName": "Mister Fritz" if me else "Sam", "me": me},
                **({} if content is None else {"content": content})}

    @staticmethod
    def _said(content):
        if len(content.encode("utf-8")) >= 2048:
            raise Refused("content must not exceed 2048 UTF-8 code units.")
