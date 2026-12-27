"""Sentences for the desk to speak (plan 14, PR 9).

A reply streams in as deltas, and a desk that speaks text itself (its hello's
`speak-local`, the body's Kokoro) is sent it a sentence at a time, so the
first words are spoken while the rest is still being written, not after the
whole reply. `SentenceChunker` cuts the stream into sentences: each is let go
once the next has begun, so the last of a reply always comes from `flush()`
and can be said to be the last. Short ones ("Yes.", "Mr.") are joined to the
one after. A numbered item's "1." is its marker, not a sentence, and isn't
said; a number that can't be one ("144. Anything else, sir?") is the answer,
and is. `speakable` takes out what is for the eye only: Markdown's marks and
fences, and a link's address; and puts in words what is written otherwise than
it is said: "$12.75", "3-5 PM", "km/h".

Pure, and without the TTS engine: COMPANION_TTS=local, the only mode built so
far, leaves the speaking to the desk.
"""
from __future__ import annotations

import re

# A sentence ends at . ! ? or … followed by space, or at a line break; but
# not at the stop of an abbreviation, unless a line break follows it, nor at
# a month's before a number ("Dec. 24"), nor at the stop of a number that
# begins a line ("1. Open the door").
SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|\n+")
ABBREVIATIONS = frozenset({"mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "e.g", "i.e", "cf", "approx"})
MIN_CHARS = 12

# Before a number, whose stop ends nothing either: "(p. 12)", "No. 5".
_NUMBERED = frozenset({"p", "pp", "no", "nos", "fig", "figs", "vol", "ch"})
_OPENERS, _CLOSERS, _ENDS = "([{\"'“‘*_", "\"'”’)]}*_", ".!?…:;,—–-"

# A link's address may hold one level of brackets (Wikipedia's "_(planet)").
_LINK = re.compile(r"\[([^\]]+)\]\((?:[^()\s]|\([^()\s]*\))+\)")
# An autolink's <> say where it ends, so it is "a link" whole.
_AUTOLINK = re.compile(r"<https?://[^\s<>]+>")
# A bare address runs to a space, a tag or an em dash (an en dash or an
# ellipsis can be part of one: "2023–24_Premier_League", ".../…/api.md");
# then, as a linkifier does, the stops, commas, quotes and marks at its end,
# and any bracket it didn't open, are left to be said (see _a_link).
_BARE_URL = re.compile(r"https?://[^\s<>—]+")
_TRAILING = frozenset(".,;:!?…*_~`'\"”’")
_OPENS = {")": "(", "]": "["}
# A code fence's line, its language ("```python") with it.
_FENCE = re.compile(r"^[ \t]*(?:```|~~~)[\w+#.-]*[ \t]*$", re.M)
_MARKS = re.compile(r"\*\*|__|\*|`+|~~")
_CODE = re.compile(r"(`[^`]+`)")
_HEADING_OR_ITEM = re.compile(r"^\s*(?:#{1,6}\s+|[-*+]\s+|\d+\)\s+|>\s*)")
# What can be a numbered item's marker, where a line begins with it.
_NUMBER = re.compile(r"\s*(\d+)\.(?=\s|$)")

# ── what is written otherwise than it is said ────────────────────────────────
# espeak-ng reads "$12.75" as "dollar twelve point seven five", "15 km/h" as
# "fifteen K M slash H", "5:00 PM" as "five zero zero P M", and "Dec" as "deck".
# Only what has one meaning is put in words: "3/4" may be a date, "10-3" a
# score and "5 m" miles, minutes or metres, so they stay as they are; and so
# does code, where "$1" is no dollar.

_MONTHS = {name[:3]: name for name in ("January", "February", "March", "April", "June", "July", "August", "September",
                                       "October", "November", "December")} | {"Sept": "September"}
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))
_MONTH_BEFORE_A_NUMBER = re.compile(rf"\b({_MONTH})\b\.?(?=\s+\d)")
_MONTH_AFTER_A_DAY = re.compile(rf"\b(\d{{1,2}}(?:st|nd|rd|th)?\s+)({_MONTH})\b(?:\.(?=\s+[a-z\d]|,))?")
_ISO_DATE = re.compile(r"(?<![\w-])(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])(?:T(?=\d\d:)|(?![\w-]))")
_MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
                "November", "December")
_DAYS = {name[:3]: name for name in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")} | {
    "Tues": "Tuesday", "Thur": "Thursday", "Thurs": "Thursday"}
# Before a date or a time, and not "the Sun 8 minutes ago".
_DAY = re.compile(rf"(?<!the )(?<!The )\b({'|'.join(sorted(_DAYS, key=len, reverse=True))})\b\.?"
                  rf"(?=,?\s+(?:\d|{'|'.join(_MONTH_NAMES)}))")

_AMOUNT = r"\d+(?:,\d{3})*(?:\.\d+)?"
_SIZE = r"(?:(k|m|bn|b)\b|\s?(thousand|million|billion|trillion)\b)?"
_SIZES = {"k": "thousand", "m": "million", "b": "billion", "bn": "billion"}
_COINS = {"$": ("dollar", "dollars", "cent", "cents"), "£": ("pound", "pounds", "penny", "pence"),
          "€": ("euro", "euros", "cent", "cents")}
# "a $50 note" and "$50-a-head" are said in the singular; and "$20s", or the
# "$1" before "-5", is no price.
_MONEY = re.compile(rf"(\ban?\s)?(?:(?<!\w)US)?([$£€])\s?({_AMOUNT}){_SIZE}(?!\w|[-–.,]?\d)"
                    r"(?:\s(?:dollars?|pounds?|euros?)\b|(-(?=[a-z]))(?:(?:dollar|pound|euro)\b)?)?", re.IGNORECASE)
_MONEY_RANGE = re.compile(rf"(\ban?\s)?(?:(?<!\w)US)?([$£€])\s?({_AMOUNT})(\s?[-–]\s?)([$£€]?)({_AMOUNT}){_SIZE}(?!\w|[-–.,]?\d|\s*=)",
                          re.IGNORECASE)

# A unit after a number: for one of it, and for more.
_UNITS = {
    "km/h": ("kilometre per hour", "kilometres per hour"), "kph": ("kilometre per hour", "kilometres per hour"),
    "mph": ("mile per hour", "miles per hour"), "m/s": ("metre per second", "metres per second"),
    "km": ("kilometre", "kilometres"), "cm": ("centimetre", "centimetres"), "mm": ("millimetre", "millimetres"),
    "kg": ("kilogram", "kilograms"), "ft": ("foot", "feet"),
    "°C": ("degree Celsius", "degrees Celsius"), "°F": ("degree Fahrenheit", "degrees Fahrenheit"),
    "min": ("minute", "minutes"), "mins": ("minute", "minutes"), "hr": ("hour", "hours"), "hrs": ("hour", "hours"),
    "sec": ("second", "seconds"), "secs": ("second", "seconds"),
}
_UNIT = re.compile(rf"(\b[Aa]n?\s(?:{_AMOUNT}\sto\s)?)?(?<![\w.,])({_AMOUNT})(\s?|-)({'|'.join(sorted(_UNITS, key=len, reverse=True))})(?![\w/])")
# "5 dollars/month", "3 times/week", and not "day/night".
_PER = re.compile(r"(?:(?<=[\ds%])|(?<=dollar)|(?<=pound)|(?<=euro))/(second|minute|hour|day|night|week|month|year|person)\b")
_WITH = re.compile(r"(?<!\S)w/(o\b)?\s?(?=\w{2})")

# A dash between two numbers is "to" only where what is beside them says so:
# "3-5 PM", "9:30–11:00", "3-5 days", "pages 3-5" and "1914-1918". By itself
# "3-5" may be a score, a sum, or part of a name or a number.
_BEFORE = r"(?<![\w.,:/$£€#\[–−-])"
_TIME, _HALF = r"\d{1,2}(?::[0-5]\d)?", r"\s?(?:[ap]m\b|[ap]\.m\.)"
_HOURS = re.compile(rf"{_BEFORE}({_TIME})({_HALF})?(\s?[-–]\s?)({_TIME})({_HALF})?(?![\w/]|[-–.,:]\d|\s*=)", re.IGNORECASE)
_NUMBERS = re.compile(rf"{_BEFORE}({_AMOUNT})[-–]({_AMOUNT})(?![\d/]|[-–.,:]\d|\s*=)")
_COUNTED = re.compile(
    rf"\s?(?:%|°|(?:{'|'.join(sorted(_UNITS, key=len, reverse=True))})(?![\w/]))|"
    r"\s(?:(?:business|working|more|gold|silver|copper)\s)?(?:seconds?|minutes?|hours?|days?|nights?|weeks?|months?|years?|times|people|"
    r"percent|per\scent|degrees?|miles?|kilomet(?:re|er)s?|met(?:re|er)s?|feet|inches|pounds|cups|gold|silver|copper|coins|items|pages|"
    rf"players|{'|'.join(_MONTH_NAMES)})\b")
_OF = re.compile(rf"\b(?:(?i:pages|levels|chapters|steps|ages|aged|tiers|lines|verses|years|days|weeks)|{'|'.join(_MONTH_NAMES)})\s$")
_YEAR = re.compile(r"[12]\d{3}")

# "10:00" is a time of day, but for "4:00 left", "it ran 4:00" and a zone's
# "+02:00".
_ON_THE_HOUR = re.compile(r"(?<![\w.,:+])(?<!\d-)(\d\d?):00(?![\w:]|\.\d)(\s?[ap]\.?m\b)?"
                          r"(?!\s(?:left|remaining|minutes?|mins?|seconds?|hours?|timer|long|mark|to\sgo)\b)", re.IGNORECASE)
_LASTING = re.compile(r"\b(?:runs|ran|lasts|lasted|took|takes)\s$", re.IGNORECASE)
_ABOUT = re.compile(r"(?<!\w)[~≈]\s?(?=[\d$£€])")


def _rises(first: str, last: str) -> bool:
    return float(first.replace(",", "")) < float(last.replace(",", ""))


def _money(found: re.Match) -> str:
    a, sign, amount, letter, size, hyphen = found.groups()
    one, many, coin, coins = _COINS[sign]
    a, hyphen = a or "", hyphen or ""
    if hyphen and not found.group().endswith("-"):
        hyphen = "-" + one                      # "$20 billion-dollar"
    if a or hyphen:
        many, coins = one, coin
    size = _SIZES[letter.lower()] if letter else size
    if size:
        return f"{a}{amount} {size}" + (hyphen if len(hyphen) > 1 else f" {many}{hyphen}")
    if len(hyphen) > 1:
        return f"{a}{amount}{hyphen}"
    whole, _, part = amount.partition(".")
    if len(part) != 2:
        return f"{a}{amount} {one if amount == '1' else many}{hyphen}"
    said = [f"{whole} {one if whole == '1' else many}"] if whole.strip("0,") or not int(part) else []
    if int(part):
        said.append(f"{int(part)} {coin if int(part) == 1 else coins}")
    return a + " and ".join(said) + hyphen


def _money_range(found: re.Match) -> str:
    a, sign, first, dash, again, last, letter, size = found.groups()
    if not _rises(first, last) or again not in ("", sign) or not again and dash.strip() != dash:
        return found.group()
    size = _SIZES[letter.lower()] if letter else size
    return " ".join(filter(None, ((a or "").strip(), first, "to", last, size, _COINS[sign][not a])))


def _hours(found: re.Match) -> str:
    first, its_half, dash, last, half = found.groups()
    times = [bool(half) or ":" in time for time, half in ((first, its_half), (last, half))]
    if not (all(times) or any(times) and dash.strip() == dash):
        return found.group()
    return f"{first}{its_half or ''} to {last}{half or ''}"


def _numbers(found: re.Match) -> str:
    first, last = found.groups()
    beside = _COUNTED.match(found.string, found.end()) or _OF.search(found.string[max(0, found.start() - 12):found.start()])
    if (beside or _YEAR.fullmatch(first) and _YEAR.fullmatch(last)) and _rises(first, last):
        return f"{first} to {last}"
    return found.group()


def _on_the_hour(found: re.Match) -> str:
    hour, half = int(found[1]), found[2]
    lasting = _LASTING.search(found.string[max(0, found.start() - 8):found.start()]) and not found.string.startswith(" to ", found.end())
    if hour > 23 or half and not 0 < hour < 13 or lasting:
        return found.group()
    if half:
        return f"{hour}{half}"
    if hour == 0:
        return "midnight"
    if hour > 12:
        return f"{hour - 12} PM"
    return f"{hour} AM" if found[1][0] == "0" else f"{hour} o'clock"


def _in_words(text: str) -> str:
    """What `text` says in signs and short forms, in words."""
    text = _ISO_DATE.sub(lambda m: f"{int(m[3])} {_MONTH_NAMES[int(m[2]) - 1]} {m[1]}" + (" at " if m.group()[-1] == "T" else ""), text)
    text = _MONTH_BEFORE_A_NUMBER.sub(lambda m: _MONTHS[m[1]], text)
    text = _MONTH_AFTER_A_DAY.sub(lambda m: m[1] + _MONTHS[m[2]], text)
    text = _DAY.sub(lambda m: _DAYS[m[1]], text)
    text = _ABOUT.sub("about ", text)
    text = _MONEY_RANGE.sub(_money_range, text)
    text = _MONEY.sub(_money, text)
    text = _HOURS.sub(_hours, text)
    text = _NUMBERS.sub(_numbers, text)
    text = _ON_THE_HOUR.sub(_on_the_hour, text)
    # "a 10 min walk", "a 5-min walk", as with money.
    text = _UNIT.sub(lambda m: f"{m[1] or ''}{m[2]} {_UNITS[m[4]][not m[1] and m[3] != '-' and m[2] != '1']}", text)
    text = _PER.sub(r" per \1", text)
    text = re.sub(r"\b24/7\b", "24 7", text)
    text = re.sub(r"\band/or\b", "and or", text)
    return _WITH.sub(lambda m: "without " if m[1] else "with ", text)


# ── what is for the eye ──────────────────────────────────────────────────────


def _a_link(address: re.Match) -> str:
    """A bare address said as "a link", with what ends the sentence or
    closes around the address still said after it."""
    url = address.group()
    # Brackets it closed but didn't open; only closers are trimmed, so the
    # openers' count stands.
    unopened = {closer: url.count(closer) - url.count(opener) for closer, opener in _OPENS.items()}
    end = len(url)
    while True:
        last = url[end - 1]
        if last in _TRAILING:
            end -= 1
        elif unopened.get(last, 0) > 0:
            unopened[last] -= 1
            end -= 1
        else:
            return "a link" + url[end:]


def _item(text: str, items: int | None) -> re.Match | None:
    """The numbered item's marker `text` begins with, or None. `items` is the
    highest number of an item before it, 0 if there was none and None where
    nothing came before: an item is numbered one more at most, and a reply
    that begins with a number begins with its answer. "144.", "1969." or "0."
    is none, so it is said."""
    number = _NUMBER.match(text)
    return number if number and items is not None and len(number[1]) < 4 and 0 < int(number[1]) <= items + 1 else None


def speakable(text: str, items: int | None = 0, line: bool = True, code: bool = False) -> str:
    """`text` as it should be said: a link's words without its address, a
    bare address as "a link", no Markdown marks or fences, and signs in words
    (_in_words) but in code. Where it begins a `line`, that line's heading,
    bullet or number (_item) is left out."""
    text = _LINK.sub(r"\1", text)
    text = _AUTOLINK.sub("a link", text)
    text = _BARE_URL.sub(_a_link, text)
    text = _FENCE.sub("", text)
    if line:
        marker = _item(text, items)
        text = text[marker.end():] if marker else _HEADING_OR_ITEM.sub("", text)
    parts = ((_MARKS.sub("", part), code or n % 2) for n, part in enumerate(_CODE.split(text)))
    return re.sub(r"\s+", " ", "".join(part if as_it_is else _in_words(part) for part, as_it_is in parts)).strip()


def _sentence_end(text: str, line: bool) -> re.Match | None:
    """Where the first sentence in `text` ends, or None. Where `text` begins a
    `line`, the number it may begin with is none by itself: "1." is said with
    its item, and "144." with what follows."""
    for end in SENTENCE_END.finditer(text):
        if "\n" not in end.group():
            before = text[:end.start()]
            word = before[max(0, len(before) - 24):].split()[-1:]
            last = word[0].lstrip(_OPENERS).rstrip(".") if word else ""
            if last.lower() in ABBREVIATIONS:
                continue
            if (last in _MONTHS or last.lower() in _NUMBERED) and text[end.end():end.end() + 1].isdigit():
                continue
            number = _NUMBER.match(before) if line else None
            if number and number.end() == len(before):
                continue
        return end
    return None


def _together(held: str, sentence: str) -> str:
    """Two pieces said as one: a line that ends without a mark has a comma, or
    a list's short items would be said in one breath."""
    if not held or not sentence:
        return held or sentence
    return f"{held}{' ' if held.rstrip(_CLOSERS)[-1:] in _ENDS else ', '}{sentence}"


class SentenceChunker:
    """Feed a reply's deltas as they stream; sentences come back as they are
    complete, and what is left, the last, from `flush()`.

    A sentence is complete once something to say has begun after its end, so
    the one that ends the reply waits for `flush()`. One shorter than
    `min_chars` waits to be joined to the next. `restart` (a new segment of
    the reply, after a tool call, which the client clears) drops what is not
    yet let go: sentences already let go have been spoken and can't be
    unsaid.
    """

    def __init__(self, min_chars: int = MIN_CHARS):
        self.min_chars = min_chars
        self._start()

    def _start(self) -> None:
        self._buf = ""
        self._held = ""
        # Whether _buf begins a line, as it does until a sentence ends mid-line.
        self._line_start = True
        # The highest number of an item so far (see _item).
        self._items: int | None = None
        # Whether it is code, between two fences.
        self._code = False

    def feed(self, delta: str, restart: bool = False) -> list[str]:
        if restart:
            self._start()
        self._buf += delta
        out: list[str] = []
        while True:
            end = _sentence_end(self._buf, self._line_start)
            if end is None:
                break
            next_line = "\n" in end.group()
            if not speakable(self._buf[end.end():], 0, next_line):
                break
            sentence, self._buf = self._buf[:end.start()], self._buf[end.end():]
            sentence = self._said(sentence)
            self._line_start = next_line
            out += self._take(sentence)
        return out

    def flush(self) -> list[str]:
        """What is left, whatever its length, as the reply's last piece; none
        if nothing is left to say. The chunker is empty after."""
        text = self._held
        for line in self._buf.split("\n"):
            text = _together(text, self._said(line))
            self._line_start = True
        self._start()
        return [text] if text else []

    def _said(self, sentence: str) -> str:
        """`sentence` as it is said, and an item's number remembered."""
        if _FENCE.fullmatch(sentence):
            self._code = not self._code
        said = speakable(sentence, self._items, self._line_start, self._code)
        marker = _item(sentence, self._items) if self._line_start else None
        if marker:
            self._items = max(self._items or 0, int(marker[1]))
        elif said and self._items is None:
            self._items = 0
        return said

    def _take(self, sentence: str) -> list[str]:
        if not sentence:
            return []
        text = _together(self._held, sentence)
        if len(text) < self.min_chars:
            self._held = text
            return []
        self._held = ""
        return [text]
