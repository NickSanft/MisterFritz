"""About how many tokens a text is, with no tokenizer for his model to be had.

Four characters to a token, the usual rule, holds for prose alone. By Gemma
4's own tokenizer a page of prose is 3.3 characters to one, code 3.6, JSON 2, a
log 1.7, a table of figures 1.1 and digits 1: eight thousand characters are
2,400 tokens of one and 7,200 of another. So this counts what they are made
of: words by their length, each digit by itself, and marks, two that stand
together as one.

It was held against that tokenizer over some thirty kinds of text (December
2026). English, code, JSON, logs and tables come within a twentieth or so.
Polish is a sixth more than it says and base64 a quarter; Japanese, Russian,
Hindi and Thai it takes for up to half as much again as they are.
tests/test_tokens.py keeps some of those figures.
"""
import re

_WORD = re.compile(r"[A-Za-z]+")
# Inside a word: base64, and aNameLikeThis.
_HUMP = re.compile(r"(?<=[a-z])(?=[A-Z])")
# A space before a figure is a token of its own; one before a word is part of it.
_APART = re.compile(r" (?=\d)|\n+|[ \t]{2,}|\t")
# A ruler, or the dots of a table of contents: some sixteen to a token.
_RULER = re.compile(r"([^\w\s\U00010000-\U0010ffff])\1{7,}")
# Marks one after another are often one: "}, or ":
_MARKS = re.compile(r"[!-/:-@\[-`{-~]+")
_DIGIT = re.compile(r"[0-9]")
_OTHER = re.compile(r"[^\x00-\x7f]")


def about(text: str) -> int:
    """About how many tokens `text` is."""
    text = _RULER.sub(lambda run: run[1] * (1 + len(run[0]) // 8), text)
    words = sum(1 if len(word) <= 6 else len(word) / 5 for word in _WORD.findall(text))
    marks = len(_DIGIT.findall(text)) + sum((len(run) + 1) // 2 for run in _MARKS.findall(text))
    other = _OTHER.findall(text)
    # An accented letter, or one of Cyrillic, Greek or Arabic, is a part of a
    # token; a Chinese one most of one; an emoji one or two.
    others = sum(1.3 if c >= "\U00010000" else 0.45 if c.isalpha() and c < "\u2e80" else 0.75 for c in other)
    apart = len(_APART.findall(text)) + len(_HUMP.findall(text))
    return round(words + marks + others + apart)


def cut(text: str, most: int) -> str:
    """As much of the beginning of `text` as is about `most` tokens, or fewer."""
    while (long := about(text)) > most:
        text = text[:int(len(text) * most / long * 0.99)]
    return text
