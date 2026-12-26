"""What he won't draw (plan 23, R39), and whether he can at all (lacking).

Discord asks that an app which can share adult content be labelled for it, and
a labelled one answers adults alone. Stable Diffusion XL has no filter of its
own, so image_generator asks here first: a plainly adult prompt is refused, in
his voice, and every picture is made with NEGATIVE, which steers it from
nudity whatever was asked. It lowers the odds and is no guarantee. The words
are English ones; in another language NEGATIVE is all there is.

Apart from image_generator, which needs the [image] extra to be imported.
"""

import functools
import importlib.util
import re
import unicodedata

import lifeline
from observability import METRICS

REFUSAL = ("I must decline, sir. I conjure nothing of that sort: there are standards in this house, "
           "and I am, regrettably, one of them.")

# What image_generator can't be imported without, all of the [image] extra:
# gigabytes, which the desktop app comes without.
_NEEDS = ("diffusers", "torch", "xformers")
_NOT_IN_THE_APP = ("I regret that I make no pictures here: what it takes is too large to come with the desktop app. "
                   "Run from my repository, with `pip install -c requirements.txt -e \".[image]\"`, I would.")
_NO_EXTRA = ("I regret that I make no pictures on this instance. Install the optional image dependencies with "
             "`pip install -c requirements.txt -e \".[image]\"` and restart me.")

# Short: a long prompt's own words and these share the room the model reads
# at once (image_generator.encode_prompt_xl), and these have to fit whole.
NEGATIVE = "nsfw, nude, naked, topless, nipples, genitals, sexual, erotic, pornographic, lingerie, fetish"

# Plainly adult, as words of their own: "Essex" and "Penistone" are neither.
_ADULT = re.compile(r"""\b(?:
      nsfw | xxx+ | nudes? | nudity | nudist\w* | naked(?:ness)? | topless | unclothed | undress(?:ed|ing) | wearing\ nothing
    | (?:without | (?:wearing|with)\ no | removing\ (?:her|his|their))\ (?:any\ )?cloth(?:es|ing) | (?:bare|exposed)[ -]?breast(?:s|ed)?
    | porn\w* | hentai | ecchi | loli(?:s|con)? | shota(?:con)? | rule\ ?34 | onlyfans | erotic\w* | lewd\w* | fetish\w* | bdsm | bondage
    | sex | sexy | sexual\w* | sexting | intercourse | orgasm\w* | orgy | orgies | masturbat\w* | fuck\w* | fellatio | cunnilingus
    | blow\ ?jobs? | hand\ ?jobs? | cum\ ?shots? | genital\w* | penis(?:es)? | vaginas? | vulvas? | puss(?:y|ies) | cunts?
    | nipples? | areolas? | boobs? | tits | titties | dildos? | strippers?
)\b""", re.VERBOSE)
# The same words where they are nothing of the kind.
_INNOCENT = re.compile(r"""\b(?:
      naked\ (?:mole[ -]?rats? | eyes? | flames? | lights? | bulbs? | trees? | branch(?:es)? | blades? | swords?)
    | nude\ (?:colou?r(?:ed)? | lipstick | heels | shoes | nail\ polish) | topless\ (?:cars? | jeeps? | buses | bus | roadsters?)
    | (?:same|opposite|fair(?:er)?)[ -]sex | sex\ pistols | super\ bowl\ xxx\w* | zuni\ fetish\w* | pussy[ -](?:cats?|willows?)
    | (?:wire|cable|paint|varnish)\ strippers? | (?:blue|great|coal|marsh|willow|crested|bearded|long[ -]tailed)\ tits
)\b""", re.VERBOSE)


def _is_there(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ValueError:                  # imported, by something that gave it no spec
        return True


@functools.cache
def lacking() -> str | None:
    """What whoever wants a picture is told when he can't make one, as
    speech.lacking has it of his voice; None when he can. Looked for once: his
    prompt lists the tool or doesn't, and one that changed would be read anew.
    Only looked for, as to import them takes some ten seconds: ones that are
    there and broken fail as they are used."""
    if all(_is_there(module) for module in _NEEDS):
        return None
    return _NOT_IN_THE_APP if lifeline.asked() else _NO_EXTRA


class Refused(ValueError):
    """A ValueError: the agent's tools hand its words to the model as they
    are (mister_fritz._tool_error_message)."""


def is_adult(prompt: str) -> bool:
    text = unicodedata.normalize("NFKC", prompt or "").casefold()
    # Characters nobody sees, which would hide a word from this.
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    text = " ".join(re.sub(r"[_\s]+", " ", text).split())
    return _ADULT.search(_INNOCENT.sub(" ", text)) is not None


def check(prompt: str) -> None:
    """Raise Refused for a prompt he won't draw."""
    if is_adult(prompt):
        METRICS.increment("image_prompt_refused")
        raise Refused(REFUSAL)


def negative(also: str = "") -> str:
    """What every picture is steered from: NEGATIVE first, then `also`."""
    return f"{NEGATIVE}, {also}" if also and also.strip() else NEGATIVE
