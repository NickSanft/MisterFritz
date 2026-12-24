"""Guild Wars 2's stat combinations by name: what each gives, and who asks.

A player asked which of his gear had "the giver stat distribution" (22
December). No tool said, so Fritz made up what Giver's gives ("Power 25%,
Precision 25%, Conditioning 25%, Vitality 25%"), and then took his Marauder
trinkets for it. The two share nothing.

So the names and what they give are kept here, as ArenaNet's public
/v2/itemstats had them on 22 December 2026, for a turn that speaks of stats
(NOTE); gw2_tools' gw2_stats says which of a person's gear has one. Pure:
nothing here asks ArenaNet anything.
"""
import difflib
import re

# ArenaNet's names for the attributes, and the game's.
ATTRIBUTES = {"Power": "Power", "Precision": "Precision", "Toughness": "Toughness", "Vitality": "Vitality",
              "CritDamage": "Ferocity", "Healing": "Healing Power", "ConditionDamage": "Condition Damage",
              "BoonDuration": "Concentration", "ConditionDuration": "Expertise"}

# What each name gives: the attributes it gives most of, then after a ";"
# those it gives less of. Where there is more than one, which a piece has
# depends on the piece. One that is part of another of the same name
# (lower-rarity gear) is left out.
COMBINATIONS: dict[str, tuple[str, ...]] = {
    "Apostate's": ("Condition Damage; Toughness, Healing Power",),
    "Apothecary's": ("Healing Power; Toughness, Condition Damage",),
    "Assassin's": ("Precision; Power, Ferocity",),
    "Berserker's": ("Power; Precision, Ferocity",),
    "Bringer's": ("Expertise; Precision, Vitality",),
    "Captain's": ("Precision; Power, Toughness",),
    "Carrion": ("Condition Damage; Power, Vitality",),
    "Cavalier's": ("Toughness; Power, Ferocity",),
    "Celestial": ("Power, Precision, Toughness, Vitality, Ferocity, Healing Power, "
                  "Condition Damage, Concentration, Expertise",),
    "Cleric's": ("Healing Power; Power, Toughness",),
    "Commander's": ("Power, Precision; Toughness, Concentration",),
    "Crusader": ("Power, Toughness; Ferocity, Healing Power",),
    "Demolisher's": ("Power, Precision; Toughness, Ferocity",),
    "Deserter's": ("Condition Damage; Toughness",),
    "Dire": ("Condition Damage; Toughness, Vitality",),
    "Diviner's": ("Power, Concentration; Precision, Ferocity",),
    "Dragon's": ("Power, Ferocity; Precision, Vitality",),
    "Forsaken": ("Power; Toughness, Healing Power",),
    "Giver's": ("Toughness; Healing Power, Concentration", "Expertise; Vitality"),
    "Grieving": ("Power, Condition Damage; Precision, Ferocity",),
    "Harrier's": ("Power; Healing Power, Concentration",),
    "Healing": ("Healing Power",),
    "Hearty": ("Vitality; Toughness",),
    "Honed": ("Power; Ferocity",),
    "Hunter's": ("Precision; Power",),
    "Knight's": ("Toughness; Power, Precision",),
    "Lingering": ("Condition Damage; Vitality",),
    "Magi's": ("Healing Power; Precision, Vitality",),
    "Malign": ("Condition Damage",),
    "Marauder": ("Power, Precision; Vitality, Ferocity",),
    "Marshal's": ("Power, Healing Power; Precision, Condition Damage",),
    "Mending": ("Healing Power; Vitality",),
    "Mighty": ("Power",),
    "Minstrel's": ("Toughness, Healing Power; Vitality, Concentration",),
    "Nomad's": ("Toughness; Vitality, Healing Power",),
    "Penetrating": ("Precision; Ferocity",),
    "Plaguedoctor's": ("Vitality, Condition Damage; Healing Power, Concentration",),
    "Potent": ("Power; Condition Damage",),
    "Precise": ("Precision",),
    "Rabid": ("Condition Damage; Precision, Toughness",),
    "Rampager's": ("Precision; Power, Condition Damage",),
    "Ravaging": ("Condition Damage; Precision",),
    "Rejuvenating": ("Healing Power; Power",),
    "Resilient": ("Toughness",),
    "Ritualist's": ("Vitality, Condition Damage; Concentration, Expertise",),
    "Sentinel's": ("Vitality; Power, Toughness",),
    "Seraph": ("Precision, Condition Damage; Healing Power, Concentration",),
    "Settler's": ("Toughness; Healing Power, Condition Damage",),
    "Shaman's": ("Vitality; Healing Power, Condition Damage",),
    "Sinister": ("Condition Damage; Power, Precision",),
    "Soldier's": ("Power; Toughness, Vitality",),
    "Stout": ("Toughness; Condition Damage",),
    "Strong": ("Power; Precision",),
    "Survivor's": ("Healing Power; Toughness",),
    "Trailblazer's": ("Toughness, Condition Damage; Vitality, Expertise",),
    "Vagabond's": ("Power; Toughness",),
    "Valkyrie": ("Power; Vitality, Ferocity",),
    "Vigilant": ("Power, Toughness; Concentration, Expertise",),
    "Vigorous": ("Power; Vitality",),
    "Viper's": ("Power, Condition Damage; Precision, Expertise",),
    "Vital": ("Vitality",),
    "Wanderer's": ("Power, Vitality; Toughness, Concentration",),
    "Zealot's": ("Power; Precision, Healing Power",),
}


def sets_of(entries) -> dict[str, tuple[str, ...]]:
    """COMBINATIONS, as /v2/itemstats' `entries` give it: how it was made,
    and how a name newer than it is read."""
    found: dict[str, list[dict[str, float]]] = {}
    for entry in entries if isinstance(entries, list) else ():
        name = entry.get("name") if isinstance(entry, dict) else None
        # "Rabid and Apothecary's" is two in one, of an old few.
        if not isinstance(name, str) or not name.strip() or " and " in name:
            continue
        given = {ATTRIBUTES[a["attribute"]]: a["multiplier"] for a in entry.get("attributes") or ()
                 if isinstance(a, dict) and a.get("attribute") in ATTRIBUTES
                 and isinstance(a.get("multiplier"), (int, float)) and a["multiplier"] > 0}
        if given:
            found.setdefault(" ".join(name.split()), []).append(given)
    made = {}
    for name, sets in sorted(found.items()):
        kept: list[dict[str, float]] = []
        for given in sorted(sets, key=len, reverse=True):
            if not any(given.keys() <= other.keys() for other in kept):
                kept.append(given)
        made[name] = tuple("; ".join(", ".join(a for a in ATTRIBUTES.values() if given.get(a) == most)
                                     for most in sorted(set(given.values()), reverse=True)) for given in kept)
    return made


# ── What a name means ────────────────────────────────────────────────────────

# What players call some of them.
_CALLED = {"zerk": "berserker", "zerker": "berserker", "cele": "celestial"}
# Words said beside a name that are no part of it.
_BESIDE = re.compile(r"\b(?:stats?|statistics?|distributions?|combinations?|combos?|spreads?|types?|sets?|prefix(?:es)?|"
                     r"gear|equipment|items?|pieces?|armou?r|weapons?|trinkets?|the|of|with)\b", re.IGNORECASE)


def key_of(name) -> str:
    """`name` for comparing: "Giver's", "givers" and "giver stats" are one."""
    said = _BESIDE.sub(" ", name if isinstance(name, str) else "").replace("\u2019", "'").casefold()
    word = " ".join(re.sub(r"'s?\b|'", "", said).split()).strip(" .,!?\"")
    word = word[:-1] if word.endswith("s") else word
    return _CALLED.get(word, word)


def named(asked, names) -> str | None:
    """The one of `names` that `asked` means, if any."""
    want = key_of(asked)
    return next((name for name in names if want and key_of(name) == want), None)


def nearest(asked, names) -> list[str]:
    """Those of `names` spelled most like `asked`."""
    keys = {key_of(name): name for name in names}
    return [keys[k] for k in difflib.get_close_matches(key_of(asked), keys, n=2, cutoff=0.75)]


def gives(sets) -> str:
    """What a name's `sets` give, in words."""
    def listed(said: str) -> str:
        return " and ".join(said.rsplit(", ", 1))

    def one(said: str) -> str:
        most, _, less = said.partition("; ")
        if most.count(",") >= 5:
            return "every attribute alike"
        return f"{listed(most)} most, then {listed(less)}" if less else listed(most)

    return ", or, on some pieces, ".join(one(s) for s in sets)


# ── What a turn says of them ─────────────────────────────────────────────────

# Names that in talk of the game are little else, so one said alone counts.
# The rest are ordinary words, a rank, an animal or an elite specialization:
# they count beside a word for stats or gear, or as "Berserker's" with
# nothing after it that it could be the owner of ("a commander's tag").
ALONE = ("Apothecary's", "Cavalier's", "Celestial", "Demolisher's", "Diviner's", "Giver's", "Harrier's", "Marauder",
         "Marshal's", "Minstrel's", "Nomad's", "Plaguedoctor's", "Rampager's", "Ritualist's", "Settler's",
         "Trailblazer's", "Viper's", "Zealot's")
# Below level 80 gear's, one or two attributes each: left out of note's whole list.
_FULL = tuple(name for name, sets in COMBINATIONS.items() if sets[0].count(",") + sets[0].count(";") >= 2)
_STAT_WORD = r"stats?|stat (?:distributions?|combinations?|combos?|spreads?|sets?)"
_GEAR_WORD = (r"gear|equipment|armou?r|weapons?|trinkets?|pieces?|items?|prefix|sets?|stuff|builds?|rings?|amulets?|"
              r"accessor(?:y|ies)|back ?(?:piece|pack|item)s?|helms?|coats?|chests?|shoulders?|gloves|leggings|boots")


def _any_of(names, called=()) -> str:
    """A pattern for any of `names`, as "Viper's", "vipers" or "viper", or
    of what players call them."""
    stems = sorted((*(re.escape(re.sub(r"'s$", "", name)) for name in names), *called), key=len, reverse=True)
    return rf"\b(?P<name>{'|'.join(stems)})(?:['\u2019]?s)?"


# "A quest giver" is none, nor a care giver's gear.
_ALONE = re.compile(r"(?<!quest )(?<!care )(?<!gift )" + _any_of(ALONE, _CALLED) + r"\b", re.IGNORECASE)
_BESIDE_GEAR = re.compile(_any_of(_FULL) + rf"[ -](?:{_STAT_WORD}|{_GEAR_WORD})\b", re.IGNORECASE)
_OWNS_NOTHING = re.compile(rf"\b(?P<name>{'|'.join(re.escape(n[:-2]) for n in _FULL if n.endswith(chr(39) + 's'))})"
                           r"['\u2019]s(?=\s*(?:$|[?.!,;:)*]|(?:or|and|on|in|equipped)\b))", re.IGNORECASE)
# A name and "stats", which outside talk of the game are still of it.
_SURELY = re.compile(_any_of(_FULL, _CALLED) + rf"[ -](?:{_STAT_WORD})\b", re.IGNORECASE)
_STATS = re.compile(r"\bstats?\b|\b(?:condition damage|condi(?:tion)? duration|boon duration|healing power|ferocity|"
                    r"concentration|expertise|crit(?:ical)? damage)\b", re.IGNORECASE)
_THESE_STATS = re.compile(r"\b(?:this|that|these|those|the same) (?:stats?|(?:distribution|combination)s?)\b",
                          re.IGNORECASE)
# What asks which gear has one...
_HAVING = re.compile(
    r"\b(?:have|has|had|having|got|owns?|owned|wear(?:s|ing)?|worn|equipped|who|show|list|find|check|count|see|"
    r"any (?:with|of|in)|(?:is|are|which|what) (?:\w+ ){0,2}(?:my|mine|characters?)|which of|"
    r"in (?:my|the|our) (?:bank|bags?|inventory|templates?)|i mean(?:t)?)\b", re.IGNORECASE)
# ...and what asks something else of it: what it gives, or is worth, or
# which to choose, or how it is made.
_OTHERWISE = re.compile(
    r"\bgiv(?:es?|ing)\b(?! me\b)|\b(?:mean|means|worth|costs?|prices?|sell|selling|buy|craft|crafting|should|better|best|"
    r"recommend|versus|vs|differences?|compared?|same as|how (?:do|can|could|to))\b", re.IGNORECASE)


def names_in(text) -> list[str]:
    """The combinations `text` names, in the order named, where Guild Wars
    2 is the talk."""
    if not isinstance(text, str):
        return []
    hits = sorted((m.start(), m.group("name")) for words in (_ALONE, _BESIDE_GEAR, _OWNS_NOTHING)
                  for m in words.finditer(text))
    return list(dict.fromkeys(name for _, said in hits if (name := named(said, COMBINATIONS))))


# What asks for another combination than the one it names, or for one with some
# attribute: gw2_stats finds them by name alone.
_OF_OTHERS = re.compile(
    r"\b(?:(?:something|anything|ones?|sets?|stats?|gear|combinations?|prefix(?:es)?|is|are|most|more|just) like|others?|another|else|instead|"
    r"similar|alternatives?|besides|except|apart from|rather than|closest|nearest|without|but (?:with|no|not)|"
    r"power|precision|toughness|vitality|ferocity|healing|concentration|expertise|condi(?:tion)? (?:damage|duration)|"
    r"boon duration|crit(?:ical)?)\b", re.IGNORECASE)


def asks_for_others(text) -> bool:
    """Whether `text`, which speaks of stats, asks which combination is like
    another or has some attribute."""
    return isinstance(text, str) and bool(_OF_OTHERS.search(text))


def asked_about(text) -> list[str]:
    """The combinations to have beside a message about stats (note): those it
    names, or none, for all of them, where it names none or asks for others
    as well."""
    return [] if asks_for_others(text) else names_in(text)


def speaks_of_stats(text, in_talk: bool) -> bool:
    """Whether `text` speaks of the game's stats: `in_talk`, or as "viper
    stats", which nothing else has."""
    if not isinstance(text, str):
        return False
    return bool(_SURELY.search(text) or (in_talk and (names_in(text) or _STATS.search(text))))


def asks_of_their_gear(text, in_talk: bool) -> bool:
    """Whether `text` asks which gear of theirs has a combination it names,
    or "this stat distribution"."""
    if not isinstance(text, str) or _OTHERWISE.search(text) or not _HAVING.search(text):
        return False
    return bool(_SURELY.search(text) or (in_talk and (names_in(text) or _THESE_STATS.search(text))))


def _names(answer: str, name: str) -> bool:
    return bool(re.search(_any_of((name,)) + r"\b", answer or "", re.IGNORECASE))


def unread(asked: str, said: str, answers) -> list[str]:
    """Of a turn that asks which gear has a combination: those `asked`
    names, or for "this stat distribution" those the reply `said` does,
    that none of `answers`, the tools' of the turn, names."""
    names = names_in(asked) or names_in(said)
    return [name for name in names if not any(_names(answer, name) for answer in answers)]


def note(named=()) -> str:
    """What each combination gives, said on a turn that speaks of stats, for
    that turn alone: those it `named` (asked_about), or where there are none, all
    that a level 80 piece can have. That list is most of the room there is
    beside a message (mister_fritz.KNOWN_NOTE)."""
    which, rest = ((named, "The others are not here: gw2_stats knows them.") if named
                   else (_FULL, "Low-level gear has simpler ones, which gw2_stats knows."))
    return ("Guild Wars 2: the game's stat combinations, each with the attributes it gives most of, then after "
            "a \";\" those it gives less of. Each is its own: a piece has the one its tool's line names and no other, so "
            "Marauder gear is never Giver's. Never give one attributes, or percentages, that are neither here nor in a "
            "tool's answer. (Ferocity is critical damage, Concentration boon duration, Expertise condition duration. "
            f"Players say zerk for Berserker's. {rest})\n"
            + "\n".join(f"{name}: {' | or, on some pieces: '.join(COMBINATIONS[name])}" for name in which))
