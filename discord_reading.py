"""What he reads of a message on Discord (plan 23): its words, the recordings,
pictures and small text files with it, its stickers by their names, a poll (R9),
and in a direct message what is forwarded in it (R11). The message it is a reply to
(R25), and any that somebody chose to ask him about (R23). And what he is told
of where it was said (R16).

What he can't read he says, and a message with nothing in it for him is no
turn at all: he used to answer an empty prompt.
"""
from __future__ import annotations

import asyncio
import codecs
import logging
import math
import os
import re
import uuid
from zoneinfo import ZoneInfo

import discord

import discord_cards
import discord_events
import discord_polls
import discord_seals
import discord_turns
import fritz_utils
import relay_format
import stt
import tokens
from bot_adapters import run_blocking
from observability import METRICS
from scheduler import unstamped

logger = logging.getLogger(__name__)

# The largest text file he reads, and how much text the files and forwarded
# messages of one message may bring him between them: the model's context
# holds his own instructions, and the conversation, as well. In tokens too: so
# many characters are 7,000 of prose but 24,000 of a table of figures, and
# beside the owner's 11,000 of instructions there was no room for those.
TEXT_FILE_MAX_BYTES = 100 * 1024
TEXT_MAX_CHARS = 24_000
TEXT_MAX_TOKENS = 10_000
# How long a forwarded message waits for what its sender says of it: words put
# in Discord's Forward window come as a message of their own, right after.
COMMENT_WAIT_S = 1.5

# Text by another name. Discord goes by the file's extension, and gives one it
# doesn't know no type at all: that is text if it reads as text.
_TEXT_TYPES = ("text/", "application/json", "application/xml", "application/yaml", "application/x-yaml",
               "application/toml", "application/javascript", "application/x-javascript", "application/x-sh",
               "application/sql")

# His words for what he couldn't read, each a sentence: said by themselves when
# there was nothing else, and beneath his answer when there was.
CANT_OPEN = "I can't open {name}."
TOO_BIG = "{name} is {size} MB, and I take nothing over {most} MB."
TOO_LONG = "{name} runs to {size} minutes, and I listen to {most} at most."
TOO_MUCH_TEXT = "{name} is {size} KB of text, and I read {most} KB at most."
NOT_FETCHED = "I could not fetch {name} from Discord: do send it again."
NOT_HEARD = "I could not make out a word of {name}."
SILENT = "There is no speech in {name}."
NOTHING_WRITTEN = "There is nothing written in {name}."
CUT_SHORT = "I read only the beginning of {name}: it is too long to keep in mind whole."
NO_ROOM = "I had no room left for {name}: do send it by itself."
NOTHING_FORWARDED = "There is nothing in that forwarded message I can read."
NOTHING_THERE = "There is nothing in that message I can read."
# Of the message that theirs is a reply to.
NOTHING_BEFORE = "There is nothing in the message you replied to that I can read."
GONE = "The message you replied to is gone, so I can't read it."
NOT_SHOWN = ("Discord doesn't show me the message you replied to. To ask me about it, right-click it, or press and hold "
             "it on a phone, and choose **Apps → Ask Fritz about this**.")
KEY_THERE = "There is a Guild Wars 2 API key in the message you replied to, so I have left that message unread."
NOTHING = "I find nothing in that I can read."
# Then, where he was sent a kind of thing he doesn't read.
WHAT_HE_READS = "Pictures, recordings and text files I can manage, sir, and whatever you put in writing."
# And to his owner, of documents he reads in a folder of theirs and not here:
# taking them from a message as well is a thing of its own (their parsers are
# only ever given what the owner put there).
IN_THE_FOLDER = ("Put in my documents folder, I can read it: the desktop app opens that from Settings › Documents & data.")
_FOR_THE_FOLDER = (".pdf", ".docx", ".xlsx")
# A recording that is the whole message.
ONLY_NOT_HEARD = "I could not make out a word of that, sir. Do send it again, or put it in writing."
ONLY_SILENT = "There is no speech in that recording, sir. Silence has its place, but I cannot answer it."

# The turn's prompt when all they sent is somebody else's: it is kept with the
# conversation, and the forwarded message isn't.
FORWARD_ALONE = "[a forwarded message, with no word of mine]"
CHOSEN_ALONE = "[about a message, with no word of mine]"

# What he is told of the message besides, for its turn alone.
WAS_HEARD = "It came as a recording, written down here by a speech recogniser: a word of it may be wrong."
PARTLY_HEARD = "What is marked as heard was written down here by a speech recogniser: a word of it may be wrong."
NOT_ALL_READ = ("Something they sent with it, or reply to, could not be read, or not to its end, and a line beneath "
                "your answer tells them what and why. Never guess at what you were not given.")
# Whose a message is that he is quoted. Of a forwarded one Discord never says.
FORWARDED = "Forwarded, written"
HIS_OWN = fritz_utils.HIS_OWN
THEIR_OWN = "Written by the user"
SOMEBODYS = 'Written by "{name}"'
# Of one he carried himself (relay_format), whose words are seldom his.
CARRIED = "Written by {by}, and carried by you to {to}"
CARRIED_WORDED = "Worded by you at the asking of {by}, and carried to {to}"
# How the line above a quoted message begins. In the message itself nothing
# may pass for one: he would take what follows for somebody else's.
# (No more than a few signs before the word: any number would take seconds.)
_WHOSE = re.compile(r"^([\W_]*)\[(?=(?:[^\w\]]|_){0,16}(?:written|worded|forwarded)\b)", re.IGNORECASE)
# Where a message somebody asks about holds a Guild Wars 2 key not their own.
KEY_IN_THAT = ("There is a Guild Wars 2 API key in that message, sir, and I have not kept it. Whoever wrote it should "
               "delete the message, and the key at account.arena.net/applications.")
ONLY_THEM = "This is a direct message: nobody else has your answer."
REMINDS_BY_DM = ("A reminder you set for them now comes to them as a direct message, not in the channel, and only if their "
                 "direct messages are open to you: tell them so.")
# What takes a message, to reply to or to read their very words in. Without
# the tool for a thing a model may say all the same that it did it.
_NOT_FROM_A_COMMAND = ("They used a command, and in your answer to one you can't {these}. Only if they ask for that: say that you "
                       "have not done it, and that they can ask you for it in a message {where}.")


def not_from_a_command(in_a_server: bool, relays: bool = False) -> str | None:
    """What he does for a message and not for /ask or a form of his; `relays`,
    if he carries messages at all (mister_fritz.relay_tool_on)."""
    these = ["make a poll", "propose a server event"] if in_a_server else []
    if relays:
        these.append("carry a message to anybody")
    where = "in a channel, one that mentions you" if in_a_server else "here, without a command"
    return _NOT_FROM_A_COMMAND.format(these=" or ".join(these), where=where) if these else None

_MENTION = re.compile(r"<@[!&]?([0-9]+)>")
_CHANNEL = re.compile(r"<#[0-9]+>")


class Reading:
    """What there was to read in a message, and in what was forwarded in it."""

    def __init__(self) -> None:
        self.words = ""             # the turn's prompt: theirs, typed, said or in a text file
        self.quoted = ""            # somebody else's, forwarded, asked about or replied to (ask_stuff's `quoted`)
        self.answering = ""         # what they reply to, of their conversation with him (ask_stuff's `answering`)
        self.images: list[str] = []         # where its pictures were saved
        self.earlier = 0            # how many of them, the last, are in what they reply to
        self.fetched: list[str] = []        # every file saved for it, to be deleted once he has answered
        self.passed: list[tuple[str, str]] = []     # what he couldn't read: why (the sentence above), as he says it
        self.heard = False          # a recording was heard, of theirs or forwarded
        self.said = False           # their own words are recordings alone
        self.spoken = False         # and there is nothing else
        self.folder = False         # one of those is a document he would read in his owner's folder
        self.held = ""              # a text with a Guild Wars 2 key in it, whole: he may be given less of it
        self.refusal = ""           # said instead of an answer: there is nothing here for him

    def about(self) -> list[str]:
        """What he is told of it, beside the words."""
        heard = [WAS_HEARD] if self.said else [PARTLY_HEARD] if self.heard else []
        return [*heard, *([NOT_ALL_READ] if self.passed else [])]

    def passes(self, why: str, name: str = "", size=None, most=None) -> None:
        said = why.format(name=name, size=size, most=most)
        self.passed.append((why, said[:1].upper() + said[1:]))

    def cant_open(self, attachment, user_id: str) -> None:
        self.passes(CANT_OPEN, _shown(attachment))
        if attachment.filename.lower().endswith(_FOR_THE_FOLDER) and fritz_utils.resolve_identity(user_id) == fritz_utils.ROOT_USER:
            self.folder = True

    def beneath(self) -> str:
        """The line beneath his answer, or nothing."""
        return f"\n\n-# {self._unread()}" if self.passed else ""

    def refuses(self, forwarded: bool) -> str:
        """What he says when there was nothing for him to answer."""
        whys = {why for why, _ in self.passed}
        if whys and whys <= {NOT_HEARD, SILENT} and not forwarded:
            return ONLY_NOT_HEARD if NOT_HEARD in whys else ONLY_SILENT
        said = self._unread() or NOTHING
        return (f"{said} {WHAT_HE_READS}" if not whys or whys & {CANT_OPEN, NOTHING_FORWARDED, NOTHING_THERE, NOTHING_BEFORE}
                else said)

    def _unread(self) -> str:
        return " ".join([*(said for _, said in self.passed), *([IN_THE_FOLDER] if self.folder else [])])


class _Part:
    """What was read of one message: theirs, or one forwarded in it."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.heard: list[tuple[str, str]] = []      # its recordings: what each is, its words
        self.files: list[tuple[str, str]] = []      # its text files: name, text
        self.images = 0
        self.stickers: list[str] = []

    def says(self) -> str:
        """All of it, as he is given it."""
        parts = [self.text] if self.text else []
        parts += [f"[{what}, as it was heard:]\n{words}" for what, words in self.heard]
        parts += [f"[The file {name}:]\n{text}" for name, text in self.files]
        parts += [f"[A sticker: {name}]" for name in self.stickers]
        return "\n\n".join(parts)


class _Room:
    """How much more of files and forwarded text fits, in characters and in
    tokens."""

    def __init__(self, got: Reading) -> None:
        self.left, self.tokens, self._got = TEXT_MAX_CHARS, TEXT_MAX_TOKENS, got

    def beside(self, got: Reading) -> "_Room":
        """What is left of it, for what is read into `got`."""
        room = _Room(got)
        room.left, room.tokens = self.left, self.tokens
        return room

    def take(self, text: str, shown: str) -> str:
        """As much of `text` as fits. What doesn't is passed over, by the name
        he is `shown` it by; but a key is looked for in all of it."""
        if fritz_utils.secret_shaped(text):
            self._got.held = text
        fits = tokens.cut(text[:self.left], self.tokens)
        self.left -= len(fits)
        self.tokens = max(0, self.tokens - tokens.about(fits))
        if len(fits) < len(text):
            self._got.passes(CUT_SHORT if fits else NO_ROOM, shown)
        return fits


def _name(given, most: int = 80) -> str:
    """A name somebody gave a file, a sticker, a channel: on one line, with no
    quotation mark to end the one it stands in, and not for ever."""
    name = " ".join(str(given).replace('"', "'").split())
    return name if len(name) <= most else name[:most - 1] + "…"


def _shown(attachment) -> str:
    """What an attachment is called, to whoever sent it."""
    if attachment.is_voice_message():
        return "that voice message"
    return f"“{discord.utils.escape_markdown(_name(attachment.filename))}”"


def _decoded(raw: bytes, declared: bool) -> str | None:
    """A text file's text, or None if it isn't one. Windows' older editors
    write UTF-16, and code pages: that last only where it is `declared` text,
    as any bytes at all are some code page's."""
    try:
        text = raw.decode("utf-16" if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig")
    except UnicodeDecodeError:
        if not declared:
            return None
        text = raw.decode("cp1252", errors="replace")
    return None if "\x00" in text else text


async def _fetch(attachment, folder: str, user_id: str, got: Reading) -> str:
    """The attachment, saved. By its id, and the kind of file it is: its name
    is whatever its sender made it. And by a name of its own each time: one
    forwarded has the id it had where it was first sent, and another turn may
    be done with it, and delete it, before this one is."""
    os.makedirs(folder, exist_ok=True)
    kind = re.sub(r"[^.\w]", "", os.path.splitext(attachment.filename)[1])[:12]
    path = os.path.join(folder, f"{fritz_utils.safe_user_token(user_id)}_{uuid.uuid4().hex[:8]}_{attachment.id}{kind}")
    got.fetched.append(path)
    await attachment.save(path)
    return path


async def _read_attachments(attachments, part: _Part, got: Reading, room: _Room, user_id: str, listen) -> None:
    """Each of a message's `attachments` into `part`, or into what he passes over."""
    most_mb, most_min = fritz_utils.DISCORD_FILE_MAX_MB, fritz_utils.DISCORD_RECORDING_MAX_MIN
    for attachment in attachments:
        kind = (attachment.content_type or "").lower()
        shown = _shown(attachment)
        if fritz_utils.secret_shaped(attachment.filename):
            got.held = attachment.filename          # he names what he can't read, too
        if kind and not kind.startswith(("image/", "audio/", *_TEXT_TYPES)):
            got.cant_open(attachment, user_id)
        elif attachment.size > most_mb * 1024 * 1024:
            got.passes(TOO_BIG, shown, math.ceil(attachment.size / (1024 * 1024)), most_mb)
        elif kind.startswith("image/"):
            try:
                got.images.append(await _fetch(attachment, "temp_images", user_id, got))
                part.images += 1
            except Exception as e:
                METRICS.record_error("attachment_save", e)
                logger.warning("Error saving image attachment: %s", e)
                got.passes(NOT_FETCHED, shown)
        elif kind.startswith("audio/"):
            # A voice message says how long it is; any other recording is
            # looked at once it is here, before it is listened to.
            length = attachment.duration
            try:
                if length is None or length <= most_min * 60:
                    path = await _fetch(attachment, "temp_audio", user_id, got)
                    length = await run_blocking(stt.length_s, path) if length is None else length
                if length is not None and length > most_min * 60:
                    got.passes(TOO_LONG, shown, math.ceil(length / 60), most_min)
                    continue
                heard = await listen(path)
            except Exception as e:
                METRICS.record_error("attachment_audio", e)
                logger.warning("Error handling audio attachment: %s", e)
                got.passes(NOT_FETCHED, shown)
                continue
            # How much at INFO, the words only at DEBUG (as stt's own): they
            # are the speaker's, and may ask for his mail.
            logger.info("Voice text: %s", "unreadable" if heard is None else f"{len(heard)} characters")
            logger.debug("Voice text: %r", heard)
            if heard:
                part.heard.append(("A voice message" if attachment.is_voice_message() else
                                   f"The recording {_name(attachment.filename)}", heard))
                got.heard = True
            else:
                got.passes(NOT_HEARD if heard is None else SILENT, shown)
        elif attachment.size > TEXT_FILE_MAX_BYTES:
            if kind:
                got.passes(TOO_MUCH_TEXT, shown, math.ceil(attachment.size / 1024), TEXT_FILE_MAX_BYTES // 1024)
            else:       # as likely no text at all
                got.cant_open(attachment, user_id)
        else:
            try:
                text = _decoded(await attachment.read(), declared=bool(kind))
            except Exception as e:
                METRICS.record_error("attachment_text", e)
                logger.warning("Error reading a text attachment: %s", e)
                got.passes(NOT_FETCHED, shown)
                continue
            if text is None:
                got.cant_open(attachment, user_id)
            elif not text.strip():
                got.passes(NOTHING_WRITTEN, shown)
            else:
                text = room.take(text.strip(), shown)
                if text:
                    part.files.append((_name(attachment.filename), text))


def _written(message) -> str:
    """What is written in a message that isn't said to him, or in one that was
    forwarded."""
    # Whom and where it mentions comes as bare numbers. Discord says who they
    # are, but not of a forwarded one; and whoever asks may not see the channel.
    known = {str(user.id): _name(user.display_name) for user in getattr(message, "mentions", ())}
    said = [_CHANNEL.sub("#a-channel", _MENTION.sub(lambda m: "@" + known.get(m[1], "someone"), message.content)).strip()]
    for embed in message.embeds:
        if embed.type == "rich":            # a bot's own message, and not a link's preview
            shown = "\n".join(filter(None, [embed.title, embed.description, *(f"{field.name}: {field.value}" for field in embed.fields)]))
            said.append(discord_events.unmarked(shown) if discord_events.is_one(embed) else shown)
    said.append(discord_cards.in_words(message))
    if getattr(message, "poll", None):      # which none that is forwarded has
        said.append(discord_polls.in_words(message.poll))
    return unstamped(discord_seals.named("\n".join(filter(None, said))))


async def _read_quoted(message, whose: str, nothing: str, got: Reading, room: _Room, user_id: str, listen) -> str:
    """A message as it is quoted to him, with `whose` it is, or nothing: then
    he passes it over with the word `nothing`, if there is no other."""
    before = len(got.passed)
    part = _Part(room.take(_written(message), "that forwarded message" if whose == FORWARDED else "that message"))
    part.stickers = [_name(sticker.name) for sticker in message.stickers]
    await _read_attachments(message.attachments, part, got, room, user_id, listen)
    says = part.says()
    if part.images:
        says = "\n\n".join(filter(None, (says, "[It has a picture.]")))
    if not says:
        if nothing and len(got.passed) == before:
            got.passes(nothing)
        return ""
    says = "\n".join(_WHOSE.sub(r"\1(", line) for line in says.splitlines())
    # His day, as his clock has it, and not Greenwich's.
    written = message.created_at.astimezone(ZoneInfo(fritz_utils.SCHEDULE_TIMEZONE))
    return f"[{whose} on {written:%d %B %Y}:]\n{says}"


async def _read_whole(message, whose: str, nothing: str, got: Reading, room: _Room, user_id: str, listen) -> str:
    """The same, with what it forwards itself."""
    snapshots = message.message_snapshots
    return "\n\n".join(filter(None, [
        await _read_quoted(message, whose, "" if snapshots else nothing, got, room, user_id, listen),
        *[await _read_quoted(one, FORWARDED, NOTHING_FORWARDED, got, room, user_id, listen) for one in snapshots]]))


async def read(got: Reading, ctx, forwarded: list, me, user_id: str, listen) -> None:
    """`ctx`, the messages `forwarded` with it and the one it is a reply to,
    read into `got`: the caller's, who deletes what was fetched even if this
    is cut short. `me` is his own account. `listen` writes down what is said
    in a recording at a path: "" for one with no speech, None for one it can't
    make out."""
    room = _Room(got)
    # His name alone is no word to him, where something came with it.
    typed = discord_seals.named(ctx.clean_content) if _MENTION.sub("", ctx.content).strip() else ""
    part = _Part("\n\n".join(filter(None, (typed, discord_polls.in_words(ctx.poll) if ctx.poll else ""))))
    part.stickers = [_name(sticker.name) for sticker in ctx.stickers]
    await _read_attachments(ctx.attachments, part, got, room, user_id, listen)
    got.said = bool(part.heard) and not (part.text or part.files or part.stickers)
    got.spoken = got.said and not (part.images or forwarded)
    # One recording is what they say, with nothing to tell it from.
    got.words = part.heard[0][1] if got.said and len(part.heard) == 1 else part.says()
    got.quoted = "\n\n".join(filter(None, [
        await _read_quoted(snapshot, FORWARDED, NOTHING_FORWARDED, got, room, user_id, listen) for snapshot in forwarded]))
    alone = FORWARD_ALONE if got.quoted else CHOSEN_ALONE
    await _read_replied(got, ctx, me, room, user_id, listen)
    if (got.quoted or got.answering) and not got.words:
        got.words = alone
    if not got.words and (got.images or not got.passed):
        got.words = ctx.clean_content.strip()       # his name, if that
    if not (got.words or got.images):
        got.refusal = got.refuses(bool(forwarded))


def replied_to(ctx):
    """The message `ctx` is a reply to, as Discord sends it along: None if it
    is none, or Discord sent nothing."""
    # By its type: a pin, a forward or a thread's first message refers to one too.
    return ctx.reference.resolved if ctx.type is discord.MessageType.reply and ctx.reference else None


async def _read_replied(got: Reading, ctx, me, room: _Room, user_id: str, listen) -> None:
    """The message `ctx` is a reply to (plan 23, R25), into `got`: as what was
    said before, where it is of their conversation with him, and quoted as a
    forwarded one is where it isn't."""
    if ctx.type is not discord.MessageType.reply:
        return
    message = replied_to(ctx)
    if isinstance(message, discord.DeletedReferencedMessage):
        got.passes(GONE)
        return
    seen = "" if message is None else glance(message)
    if message is None or not (seen or ctx.guild is None or message.author.id == me.id):
        # In a server Discord sends him another's words where they mention him,
        # and leaves them out where they don't.
        got.passes(NOT_SHOWN)
        return
    # Read apart: a key in it is no reason to refuse what they say, nor to
    # delete their message.
    its = Reading()
    its.fetched = got.fetched
    says = "" if fritz_utils.secret_shaped(seen) else await _read_whole(
        message, whose(message, me, ctx.author), NOTHING_BEFORE, its, room.beside(its), user_id, listen)
    if its.held or fritz_utils.secret_shaped(seen) or fritz_utils.secret_shaped(says):
        got.passes(KEY_THERE)
        return
    got.images += its.images
    got.earlier = len(its.images)
    got.passed += its.passed
    got.heard = got.heard or its.heard
    if _between_them(message, ctx, me):
        got.answering = says
    else:
        got.quoted = "\n\n".join(filter(None, (got.quoted, says)))


def _between_them(message, ctx, me) -> bool:
    """Whether `message` is one of his to whoever wrote `ctx`, or of theirs to
    him. Not where it holds somebody else's words: one he carried, one that
    forwards another, or one with a link whose preview Discord makes as it
    does a bot's message, a post on X with all its text."""
    if (message.message_snapshots or relay_format.carried(message, me) is not None
            or any(embed.type == "rich" for embed in message.embeds)):
        return False
    if message.author.id == me.id:
        return ctx.guild is None or discord_turns.answered_whom(message.id) == ctx.author.id
    return message.author.id == ctx.author.id and (ctx.guild is None or any(user.id == me.id for user in message.mentions))


async def read_command(got: Reading, typed: str, attachments: list, user_id: str, listen) -> None:
    """What was `typed` for a command, and the files given with it, as read()
    does a message's."""
    part = _Part(discord_seals.named(typed.strip()))
    await _read_attachments(attachments, part, got, _Room(got), user_id, listen)
    got.words = part.says()
    if not (got.words or got.images):
        got.refusal = got.refuses(False)


# ── a message somebody asks about ──────────────────────────────────────────

def glance(message) -> str:
    """All there is to read in `message` with nothing fetched: its words, and
    what its files and stickers are called."""
    said = []
    for one in (message, *message.message_snapshots):
        said += [_written(one), *(f"[{file.filename}]" for file in one.attachments), *(f"[{it.name}]" for it in one.stickers)]
    return " ".join(filter(None, said))


def begins(message, me, asker) -> str:
    """How `message` begins and whose it is, for the form that covers it."""
    carried = relay_format.carried(message, me)
    if carried is not None:
        return relay_format.beginning(glance(message), asker.display_name if carried.copy else carried.name,
                                      composed=carried.worded)
    return relay_format.beginning(glance(message), message.author.display_name,
                                  forwarded=bool(message.message_snapshots) and not _written(message))


def refuses_key(message, asker) -> str:
    """What he says of a `message` with a key in it to whoever asks about it."""
    if message.author.id == asker.id:
        return fritz_utils.with_gw2_pointer(fritz_utils.PASTED_KEY_REPLY)
    return KEY_IN_THAT


async def read_chosen(got: Reading, message, typed: str, whose: str, user_id: str, listen) -> None:
    """The `message` somebody chose to ask him about, and what they `typed` of
    it, as read() does a forwarded one. All of it is quoted, their own as
    well: they may have written it to somebody else."""
    got.quoted = await _read_whole(message, whose, NOTHING_THERE, got, _Room(got), user_id, listen)
    got.words = discord_seals.named(typed) or CHOSEN_ALONE
    if not got.quoted:
        got.refusal = got.refuses(True)         # a question about nothing


def whose(message, me, asker) -> str:
    """Who wrote `message`: he himself (`me`), whoever asks, or somebody else,
    whose words he may have carried."""
    carried = relay_format.carried(message, me)
    if carried is not None:
        ends = ["the user", f'"{_name(carried.name)}"']
        by, to = ends if carried.copy else reversed(ends)
        return (CARRIED_WORDED if carried.worded else CARRIED).format(by=by, to=to)
    if me is not None and message.author.id == me.id:
        return HIS_OWN
    return THEIR_OWN if message.author.id == asker.id else SOMEBODYS.format(name=_name(message.author.display_name))


# ── what is said of a forwarded message ────────────────────────────────────

class _Waiting:
    """Forwarded messages that wait for a word of their sender's."""

    def __init__(self, forwards: list, turn) -> None:
        self.forwards, self.turn = forwards, turn
        self.taken_up = asyncio.Event()


_waiting: dict[tuple[int, int], _Waiting] = {}          # by channel and sender


async def forwarded(ctx, turn) -> list | None:
    """The forwarded messages the answer to `ctx` is about, which is `turn`'s
    (discord_turns.Turn): those in it, and those that came from the same
    person just before it. None if whatever they sent next has taken this one
    up, and is answered with it instead, or if it was taken back meanwhile.

    In direct messages alone: in a server nothing forwarded can mention him."""
    if not isinstance(ctx.channel, discord.DMChannel):
        return []
    key = (ctx.channel.id, ctx.author.id)
    forwards = list(ctx.message_snapshots)
    comment = not forwards or ctx.content.strip()
    before = _waiting.pop(key, None)
    if before is not None:
        before.taken_up.set()
        if not before.turn.withdrawn:
            forwards = [*before.forwards, *forwards]
            turn.takes_up(before.turn)
    if comment:
        return forwards
    mine = _waiting[key] = _Waiting(forwards, turn)
    try:
        await asyncio.wait_for(mine.taken_up.wait(), COMMENT_WAIT_S)
    except asyncio.TimeoutError:
        pass
    finally:
        if _waiting.get(key) is mine:
            del _waiting[key]
    return None if mine.taken_up.is_set() or turn.withdrawn else forwards


# ── where he is speaking ───────────────────────────────────────────────────

def place(channel, guild, *, alone: bool = False) -> str:
    """Where his answer goes, read or heard, and who has it there: whoever
    asked `alone`, or everybody."""
    if isinstance(channel, discord.DMChannel):
        return ONLY_THEM
    if guild is None:
        return "This is a group conversation: others in it have your answer too."
    if isinstance(channel, discord.Thread):
        where = f"{_named('the thread', channel)} of {_named('the channel', channel.parent)}"
    else:
        where = _named("the channel", channel)
    where = f"This is {where} in {_named('the server', guild)}"
    if alone:
        return f"{where}, but only they see your answer: nobody else there has it, nor what they asked."
    return f"{where}: others there have your answer too."


def _named(what: str, it) -> str:
    """With its name, if Discord has told him: a thread's channel may be hidden
    from him, and of a server he isn't in there is only the number."""
    name = _name(getattr(it, "name", None) or "")
    return f'{what} "{name}"' if name else what
