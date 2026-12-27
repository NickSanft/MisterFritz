"""Dice, as people write them down: `1d20+7 adv; 1d8+4 slashing` (plan 28, F31).

/roll throws them, and so does his model's roll_dice (agent_tools), so the two
can't disagree. The notation is Avrae's, with what Roll20 writes otherwise
where the two can't be mistaken for one another:

    2d6 + 1d4 - 1    (1d8+3)*2    7/2 (rounded down)    d%    4dF (Fate's)
    4d6kh3 4d6dl1    keep the three highest, drop the lowest: kh kl dh dl ph pl
    2d6rr1 2d6ro<3   thrown again until it is no 1; once where it is below 3
                     (Avrae's: `<3` is 1 and 2)
    3d6e6  3d6!      one more for every 6; for every highest
    6d10>=8          how many of them are 8 or more. `>8` is refused, as the
                     books differ on whether an 8 counts
    adv, dis         two d20s for one, and the better or the worse
"""
from __future__ import annotations

import operator
import random
import re
from dataclasses import dataclass, field

# As many as anybody rolls: a million took a quarter of a second, and their
# numbers filled the context of whoever asked.
DICE_MAX = 100
SIDES_MAX = 1_000_000
# With those thrown again, and those a die that bursts adds.
THROWN_MAX = 300
LENGTH_MAX = 200
_ROLLS_MAX, _DEEPEST, _TOTAL_MAX = 10, 10, 10 ** 12

FOR_EXAMPLE = "`1d20+7 adv`, `4d6kh3`, `2d6+3 fire; 1d4`, `6d10>=8`, `4dF`"

# The system's own, which nobody can foretell from the rolls before.
CHANCE = random.SystemRandom()


class Unreadable(ValueError):
    """What is wrong with it, for whoever wrote it."""


@dataclass
class Die:
    sides: int              # 0 for Fate's, which shows a minus, nothing or a plus
    shows: int
    counts: bool = True
    burst: bool = False     # so one more was thrown

    def face(self) -> str:
        return str(self.shows) if self.sides else {-1: "−", 0: "0", 1: "+"}[self.shows]


@dataclass
class Rolled:
    label: str = ""
    total: int = 0
    counts: bool = False                    # its total is a count of successes
    groups: list[list[Die]] = field(default_factory=list)
    _steps: list[str | list[Die]] = field(default_factory=list)

    @property
    def dice(self) -> list[Die]:
        return [die for group in self.groups for die in group]

    @property
    def natural(self) -> int:
        """20 or 1, where one d20 alone counts and shows it; else 0."""
        for group in self.groups:
            alone = [die for die in group if die.counts]
            if not self.counts and len(alone) == 1 and alone[0].sides == 20 and alone[0].shows in (1, 20):
                return alone[0].shows
        return 0

    def sum(self, struck: str = "~~{}~~") -> str:
        """Every die that was thrown, with those that don't count as `struck`
        has them: "2d20kh1 (~~4~~, 18) + 7"."""
        return "".join(step if isinstance(step, str) else "(" + ", ".join(
            (die.face() if die.counts else struck.format(die.face())) + "!" * die.burst for die in step) + ")"
            for step in self._steps)

    def comes_to(self) -> str:
        return _signed(self.total)

    def what(self) -> str:
        """Of what its total is, or what is to be said of it."""
        if self.counts:
            return "success" if self.total == 1 else "successes"
        return {20: "a natural 20", 1: "a natural 1"}.get(self.natural, "")


def _signed(number: int) -> str:
    return str(number).replace("-", "−")


_ABOVE = {">": operator.gt, "<": operator.lt, ">=": operator.ge, "<=": operator.le, "=": operator.eq, "": operator.eq}
_WHICH = r"(?P<{0}_how>[<>]=?|=)?(?P<{0}>\d+)"
_DIGITS = re.compile(r"\d+")
_DICE = re.compile(r"(?P<count>\d*)d(?P<sides>\d+|%|f(?![a-z]))")
_NEXT = re.compile(
    r"(?P<keep>[kdp])(?P<end>[hl])(?P<many>\d*)"
    r"|(?P<again>rr|ro|r)" + _WHICH.format("those")
    + r"|(?P<burst>e)(?:" + _WHICH.format("at") + r"|(?![a-z<>=]))|(?P<top>!)(?![!<>=])"
    r"|(?P<than>[<>]=?|=)(?P<aim>\d+)")
_LUCK = re.compile(r"(?<![a-z])(?P<none>(?:no|not|without)\s+)?(?:(?:with|at)\s+)?"
                   r"(?:(?P<good>adv|advantage)|(?P<bad>dis|disadv|disadvantage))\b", re.I)
# In the name of a roll: more of the sum, which would be left out of it unsaid.
_MORE = re.compile(r"[+\-*/×÷]\s*\d|\b(?:plus|minus|times|by|and|x)\s*\d"
                   r"|^(?:plus|minus|times|keep|drop|reroll|re-roll|explode|exploding|highest|lowest|dropping|keeping)\b", re.I)


class _Reader:
    """Of one roll, which is thrown as it is read."""

    def __init__(self, text: str, thrown: list[int], luck: int) -> None:
        self.text, self.at, self.low = text, 0, text.lower()
        self.thrown = thrown            # how many of whoever's whole request, by now
        self.luck = luck
        self.out = Rolled()

    def _next(self) -> int:
        """Where what comes next begins, past the spaces."""
        return len(self.low) - len(self.low[self.at:].lstrip())

    def _take(self, *signs: str) -> str:
        """The sign that comes next, if it is one of these."""
        at = self._next()
        for sign in signs:
            if self.low.startswith(sign, at):
                self.at = at + len(sign)
                return sign
        return ""

    def _say(self, step) -> None:
        self.out._steps.append(step)

    def sum(self) -> int:
        total = self.product()
        while sign := self._take("+", "-"):
            self._say(" + " if sign == "+" else " − ")
            total += self.product() * (1 if sign == "+" else -1)
        return _within(total)

    def product(self) -> int:
        total = self.one()
        while sign := self._take("*", "×", "/", "÷"):
            times = sign in "*×"
            self._say(" × " if times else " ÷ ")
            by = self.one()
            if not times and not by:
                raise Unreadable("Nothing can be divided by nought.")
            total = _within(total * by if times else total // by)
        return total

    def one(self) -> int:
        if self._take("("):
            self._say("(")
            total = self.sum()
            if not self._take(")"):
                raise Unreadable("A bracket in that is never closed.")
            self._say(")")
            return total
        if self._take("-"):
            self._say("−")
            return -self.one()
        self.at = self._next()
        if found := _DICE.match(self.low, self.at):
            return self.dice(found)
        if found := _DIGITS.match(self.low, self.at):
            self.at = found.end()
            self._say(str(number := _number(found[0])))
            return number
        raise self._lost()

    def _lost(self) -> Unreadable:
        before, rest = self.text[:self.at].strip(), " ".join(self.text[self.at:].split())
        where = f"I follow that as far as `{before}`, " if before else ""
        shown = rest[:40].replace("`", "'")
        what = f"{'and' if before else 'I'} can make nothing of `{shown}`." if rest else "and there it breaks off."
        return Unreadable((where + what) if before or rest else "There is nothing in that to roll.")

    # --- dice ------------------------------------------------------------------

    def _throw(self, sides: int) -> Die:
        self.thrown[0] += 1
        if self.thrown[0] > THROWN_MAX:
            raise Unreadable(f"That comes to more than {THROWN_MAX} throws, with those thrown again, and I stop there.")
        return Die(sides, CHANCE.randint(1, sides) if sides else CHANCE.randint(-1, 1))

    def dice(self, found: re.Match) -> int:
        many = _number(found["count"] or "1", DICE_MAX)
        sides = {"%": 100, "f": 0}.get(found["sides"])
        if sides is None and not (sides := _number(found["sides"], SIDES_MAX)):
            raise Unreadable("A die has one side at the least.")
        if not many:
            raise Unreadable("That is no dice at all.")
        self.at, says, better = found.end(), found[0].replace("df", "dF"), ""
        if self.luck and sides == 20 and many == 1:         # the first of them alone
            better, self.luck, many = "h" if self.luck > 0 else "l", 0, 2
            says = f"2d20k{better}1"
        group = [self._throw(sides) for _ in range(many)]
        if better:
            _keep(group, better, 1)
        counts = False
        while not counts and (then := self._then()):
            self.at = then.end()
            says += then[0]
            if then["keep"]:
                _keep(group, then["end"], _number(then["many"] or "1"), drop=then["keep"] != "k")
            elif then["again"]:
                if then["again"] == "r" and then["those_how"] in ("<", ">"):
                    those = f"{then['those_how']}{then['those']}"
                    raise Unreadable(f"Is the {then['those']} thrown again too? Say `rr{those[0]}={those[1:]}` if it is, and "
                                     f"`rr{those}` if it isn't.")
                group = self._again(group, sides, _those(then["those_how"], then["those"]), once=then["again"] == "ro")
            elif then["than"]:
                if then["than"] in ("<", ">"):
                    least = _number(then["aim"])
                    raise Unreadable(f"Does the {least} count? Say `{then['than']}={least}` if it does, and "
                                     f"`{then['than']}={least + (1 if then['than'] == '>' else -1)}` if it doesn't.")
                meets, counts = _those(then["than"], then["aim"]), True
                for die in group:
                    die.counts = die.counts and meets(die.shows)
            else:
                at = then["at"]
                group = self._burst(group, sides, _those(then["at_how"], at) if at else (lambda shows: shows == (sides or 1)))
        if re.match(r"k\d", self.low[self.at:]):
            raise Unreadable("Say `kh` to keep the highest of them, or `kl` for the lowest: `4d6kh3`.")
        if re.match(r"[a-z!<>=\d%]", self.low[self.at:]) and not _LUCK.match(self.low, self.at):
            raise self._lost()
        if self.out.groups and self.out.counts != counts:
            raise Unreadable("What is counted can't be added to what is summed: put a `;` between the two.")
        self.out.counts = counts
        self.out.groups.append(group)
        self._say(says + " ")
        self._say(group)
        return sum(1 if counts else die.shows for die in group if die.counts)

    def _then(self) -> re.Match | None:
        """What is to be done with the dice just thrown, a space before it or
        none: "4d6 kh3". After one, a word that only begins so is the roll's name."""
        if found := _NEXT.match(self.low, self.at):
            return found
        found = _NEXT.match(self.low, self._next())
        return found if found and not re.match(r"-?[a-z]", self.low[found.end():]) else None

    def _again(self, group: list[Die], sides: int, those, *, once: bool) -> list[Die]:
        _ends(sides, those, once)
        out = []
        for die in group:
            out.append(die)
            while die.counts and those(die.shows):
                die.counts = False
                out.append(die := self._throw(sides))
                if once:
                    break
        return out

    def _burst(self, group: list[Die], sides: int, those) -> list[Die]:
        _ends(sides, those)
        out = []
        for die in group:
            out.append(die)
            while die.counts and those(die.shows):
                die.burst = True
                out.append(die := self._throw(sides))
        return out


def _number(digits: str, most: int = SIDES_MAX) -> int:
    if len(digits) > 9 or int(digits) > most:
        raise Unreadable(f"I roll at most {DICE_MAX} dice at once, of at most {SIDES_MAX:,} sides each, and take no "
                         "greater number.")
    return int(digits)


def _within(total: int) -> int:
    if abs(total) > _TOTAL_MAX:
        raise Unreadable("That comes to more than I can count.")
    return total


def _those(how: str | None, number: str):
    than, by = _ABOVE[how or ""], _number(number)
    return lambda shows: than(shows, by)


def _ends(sides: int, those, once: bool = False) -> None:
    """Whether it can: every side may be among `those`."""
    least, most = (1, sides) if sides else (-1, 1)
    if not once and those(least) and those(most):
        raise Unreadable("Every side of that die would be thrown again, and I should never be done.")


def _keep(group: list[Die], end: str, many: int, *, drop: bool = False) -> None:
    """The `many` highest ("h") or lowest of those that count, or all but them."""
    now = sorted((die for die in group if die.counts), key=lambda die: die.shows, reverse=end == "h")
    for die in now[:many] if drop else now[many:]:
        die.counts = False


def roll(text: str) -> list[Rolled]:
    """What is thrown for each roll in `text`, between semicolons. Raises
    Unreadable, with what to say, and then nothing was rolled."""
    text = text.replace("−", "-").replace("–", "-")
    rolls = [one.strip() for one in text.split(";") if one.strip()]
    if not rolls:
        raise Unreadable("There is nothing in that to roll.")
    if len(text) > LENGTH_MAX or len(rolls) > _ROLLS_MAX or text.count("(") > _DEEPEST:
        raise Unreadable("That is more than I can roll at once.")
    # Counted before any is thrown.
    if sum(int(many[:4] or 1) for many in re.findall(r"(?<![a-z\d])(\d*)d(?=[\d%f])", text.lower())) > DICE_MAX:
        raise Unreadable(f"I roll at most {DICE_MAX} dice at once, of at most {SIDES_MAX:,} sides each.")
    thrown = [0]
    return [_roll(one, thrown) for one in rolls]


def _roll(text: str, thrown: list[int]) -> Rolled:
    luck = sum(0 if found["none"] else 1 if found["good"] else -1 for found in _LUCK.finditer(text))
    luck = max(-1, min(1, luck))                # both, and neither is
    reader = _Reader(text, thrown, luck)
    reader.out.total = reader.sum()
    out, rest = reader.out, text[reader.at:]
    if rest and not rest[0].isspace() and not _LUCK.match(rest):
        raise reader._lost()
    out.label = " ".join(_LUCK.sub(" ", rest).split())
    if re.search(r"(?<![a-z\d])\d*d(?:\d|%)", out.label.lower()):
        raise Unreadable("Two rolls want a `;` between them: `1d20+7; 1d8+4`.")
    if out.label and not out.label[0].isalpha():
        raise reader._lost()
    if _MORE.search(out.label):
        raise Unreadable(f"I follow that as far as `{text[:reader.at].strip()}`. The whole sum comes first and in signs, "
                         "and then its name: `(1d8+3)*2 fire`, `4d6dl1 strength`.")
    if not out.groups:
        raise Unreadable(f"There are no dice in that. For example: {FOR_EXAMPLE}.")
    if reader.luck:
        raise Unreadable("Advantage is for one d20: `1d20+7 adv`.")
    return out


def in_words(rolls: list[Rolled]) -> str:
    """For his model: a line for each."""
    return "\n".join((f"{one.label}: " if one.label else "") + f"{one.sum('{} (dropped)')} = {one.comes_to()}"
                     + (f" {one.what()}" if one.counts else f", {one.what()}" if one.what() else "") for one in rolls)
