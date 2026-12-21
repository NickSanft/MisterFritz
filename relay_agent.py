"""The relay tool's send, on the bot's side: find whom they named, and carry it as /tell does.

Plan 12, PR 9. agent_tools.make_relay_tool runs on a pool thread and reaches
here through relay_service, which main_discord installs with deliver() bound
to the client. deliver() finds the member the person named, among the servers
they share with Fritz, takes the send through relay_store's one gate, and
carries it as /tell does: the same embed and buttons, the same schedule for a
refusal, the same audit lines and bookkeeping, and a copy to the sender. Its
answer is the tool's, led by DELIVERED, AMBIGUOUS or FAILED.

Who may be sent to is settled in three steps, the first two before this runs.
main_discord passes what the person typed (typed_words: no Discord markup, none
of Fritz's own names) and the members they mentioned by typing (not a reply's
ping). The tool passes on only a name in those (decision 25). Here a member
they mentioned answers by any name; one found by a search only by their
username, unique on Discord and nobody else's to borrow. Someone who merely
goes by the name, two who answer to it, or a search too full to be sure of,
is AMBIGUOUS, and nothing is sent.

A guild turn looks in its own server; a DM looks in each server Fritz is in
that the sender is a member of. Members are fetched one at a time
(Guild.fetch_member) and searched by name (Guild.query_members), neither of
which needs the members intent by the library's own account, though
query_members is yet to be tried on the live bot (plan 12's experiment). A
lookup that does not answer within LOOKUP_SEC sends nothing.

In a server, Fritz's reply is read by everyone in the channel, so what /tell
says to its sender alone (a refusal, a limit) goes to the sender's DMs, and
the model is told only that it was not carried.

Like relay_router it never imports the brain: what passes through here is
someone's message, on its way to someone else.
"""
from __future__ import annotations

import asyncio
import logging
import re

import discord

import fritz_utils
import relay_format
import relay_router
import relay_store
from fritz_utils import canonical_user_id, split_user_id
from observability import METRICS, audit_log

logger = logging.getLogger(__name__)

# Finding whom they named, all of it. Within relay_service's limit, and with
# most of that left for the send: past this, nothing is sent.
LOOKUP_SEC = 6.0
# The servers a DM's sender is looked for in, at most, and how many of them
# are searched once found; the members a search returns (a full page is too
# many to be sure of); the members named in the message who are matched first.
MAX_CHECKED = 50
MAX_GUILDS = 10
MAX_FOUND = 25
MAX_MENTIONS = 5
# How many people an AMBIGUOUS answer names.
MAX_SHOWN = 5

# The people an AMBIGUOUS answer lists are named back to the asker as the
# tool gave them: asked only "which one?", they could not say (a live turn
# answered so).
_ASK = ("Name each of them to them, as written here, and ask whom they mean; send only once they "
        "mention that one, or write the username shown after the @.")
NO_SERVER = ("FAILED: I carry messages only between members of a server I am in, and they share "
             "none with me. Nothing was sent.")
NO_ONE = ("FAILED: no one in a server they share with me answers to {name}. Nothing was sent. "
          "Say so, and ask for the name as it shows in the server.")
MANY = "AMBIGUOUS: more than one member answers to {name}: {who}. Nothing was sent. " + _ASK
BORROWED = ("AMBIGUOUS: {who} goes by {name}, but it is not their username, and anyone may go by a "
            "name. Nothing was sent. " + _ASK)
NEAR = "AMBIGUOUS: no one answers to {name} exactly; the nearest are {who}. Nothing was sent. " + _ASK
TOO_MANY = ("AMBIGUOUS: too many members' names begin with {name} for me to be sure whom they mean. "
            "Nothing was sent. Ask them to mention the person, or to use /tell.")
SLOW = ("FAILED: I could not find whom they mean in time. Nothing was sent. Say so; they may try "
        "again shortly, or use /tell.")
LOOKUP_BROKE = "FAILED: something went wrong on my side as I looked for them. Nothing was sent."
TOO_LONG = ("FAILED: that is longer than a relayed message may be ({limit} characters). Nothing "
            "was sent. Shorten it, then try again.")
UNARRANGED = "FAILED: I could not arrange that. " + relay_format.NOTHING_SENT
TOLD_PRIVATELY = ("FAILED: it was not carried. Why is theirs alone to know, so I have told them in "
                  "their DMs: say only that it was not carried, and that the reason is in their DMs.")
NOT_TOLD = ("FAILED: it was not carried, and I could not reach their DMs to say why. Say only that "
            "it was not carried.")

# Discord's markup: mentions of people, roles and channels, custom emoji,
# timestamps, command and guild links. Names in it are none the person typed.
_MARKUP = re.compile(r"<(?:@[!&]?[0-9]+|#[0-9]+|a?:\w+:[0-9]+|t:-?[0-9]+(?::[A-Za-z])?|/[^<>:]+:[0-9]+|id:\w+)>")

# Sends carried to the end after the wait for them was given up (deliver).
_IN_FLIGHT: set = set()


def names_of(member) -> set[str]:
    """What a member answers to: username, display name, nickname, case and
    spacing aside."""
    return {" ".join(n.split()).casefold()
            for n in (getattr(member, attr, None) for attr in ("name", "global_name", "nick", "display_name"))
            if isinstance(n, str) and n.strip()}


def _username(member) -> str | None:
    name = getattr(member, "name", None)
    return " ".join(name.split()).casefold() if isinstance(name, str) else None


def own_names(*selves) -> set[str]:
    """Every name Fritz goes by (his user, his member in the server: the
    accounts given), and each word of them: what a turn calls him, and never
    the name of anyone to carry to."""
    names: set[str] = set()
    for me in selves:
        if me is None:
            continue
        for name in names_of(me):
            names.add(name)
            names.update(word for word in name.split() if len(word) >= 2)
    return names


def typed_words(content, own: set[str]) -> str:
    """What the person typed, as the relay tool's guard reads it: Discord's
    markup taken out (a mention shows a name no one typed, a reply's ping
    none at all) and every name of Fritz's (who is addressed on every turn in
    a server, and is no one to carry to)."""
    text = _MARKUP.sub(" ", content if isinstance(content, str) else "")
    for name in sorted(own, key=len, reverse=True):
        text = re.sub(r"(?<!\w)" + re.escape(name) + r"(?!\w)", " ", text, flags=re.IGNORECASE)
    return " ".join(text.split())


async def deliver(client, *, sender: str, guild_id: int | None, name: str, body: str,
                  mentions: tuple = ()) -> str:
    """Carry `body` from `sender` (a canonical Discord account, the turn's
    own) to the one member who answers to `name`, looked for in `guild_id`,
    or with no guild (a DM) in every server they share with Fritz.
    `mentions` are the ids they mentioned by typing. Every outcome is
    answered, none raised: relay_service counts one that escapes as a fault
    of ours."""
    limit = relay_format.max_body_chars(fritz_utils.RELAY_MAX_BODY_CHARS)
    if len(body) > limit:
        return TOO_LONG.format(limit=limit)
    try:
        found = await asyncio.wait_for(
            _find(client, int(split_user_id(sender)[1]), guild_id, name, tuple(mentions)),
            LOOKUP_SEC)
    except TimeoutError:
        METRICS.increment("relay.tool_lookup_slow")
        logger.warning("the relay tool's lookup took over %g s; nothing sent", LOOKUP_SEC)
        return SLOW
    except Exception as e:
        METRICS.increment("relay.tool_error")
        logger.warning("the relay tool's lookup failed: %s", type(e).__name__)
        return LOOKUP_BROKE
    if isinstance(found, str):
        return found
    recipient, guild, sender_member = found
    # Once it is reserved, a send is carried and settled to the end, though
    # the wait for it be given up (relay_service's limit): cancelled midway,
    # its row would stay reserved, or a DM go with no record that it went.
    task = asyncio.ensure_future(_carry(client, sender, sender_member, recipient, guild, body,
                                        in_public=guild_id is not None))
    _IN_FLIGHT.add(task)
    task.add_done_callback(_IN_FLIGHT.discard)
    return await asyncio.shield(task)


async def _member(guild, user_id: int):
    """`user_id` as a member of `guild`, or None. Fetched, not read from the
    cache, which with the members intent off can hold someone who has left."""
    try:
        return await guild.fetch_member(user_id)
    except discord.NotFound:
        return None
    except discord.HTTPException as e:
        logger.info("the relay tool could not fetch a member: %s %s",
                    type(e).__name__, getattr(e, "status", ""))
        return None


async def _find(client, sender_id: int, guild_id: int | None, name: str, mentions: tuple):
    """(recipient, guild, sender's member there) for the one member who
    answers to `name`, else the answer to give."""
    if guild_id is not None:
        guild = client.get_guild(guild_id)
        guilds = [guild] if guild is not None else []
    else:
        guilds = list(client.guilds)[:MAX_CHECKED]
    key = " ".join(name.split()).casefold()
    typed: dict[int, tuple] = {}       # mentioned, answering by any name
    answers: dict[int, list] = {}      # searched, answering: [member, guild, me, by username]
    near: dict[int, object] = {}
    shared = 0
    full = False
    for guild in guilds:
        if shared >= MAX_GUILDS:
            break
        me = await _member(guild, sender_id)
        if me is None:
            continue
        shared += 1
        for uid in mentions[:MAX_MENTIONS]:
            member = await _member(guild, uid)
            if member is not None and key in names_of(member):
                typed.setdefault(member.id, (member, guild, me))
        if typed:
            continue
        searched = await guild.query_members(query=name, limit=MAX_FOUND, cache=False)
        full = full or len(searched) >= MAX_FOUND
        for member in searched:
            if member.id == sender_id:
                continue
            if key in names_of(member):
                entry = answers.setdefault(member.id, [member, guild, me, False])
                entry[3] = entry[3] or _username(member) == key
            else:
                near.setdefault(member.id, member)
    if not shared:
        return NO_SERVER
    quoted = f'"{name}"'
    if typed:
        if len(typed) == 1:
            return next(iter(typed.values()))
        return MANY.format(name=quoted, who=_shown([found[0] for found in typed.values()]))
    if full:
        return TOO_MANY.format(name=quoted)
    if len(answers) > 1:
        return MANY.format(name=quoted, who=_shown([entry[0] for entry in answers.values()]))
    if answers:
        member, guild, me, by_username = next(iter(answers.values()))
        if by_username:
            return member, guild, me
        return BORROWED.format(name=quoted, who=relay_format.author_line(member))
    if near:
        return NEAR.format(name=quoted, who=_shown(list(near.values())))
    return NO_ONE.format(name=quoted)


def _shown(members: list) -> str:
    return ", ".join(relay_format.author_line(m) for m in members[:MAX_SHOWN])


async def _store(fn, *args, **kwargs):
    """A relay_store call, on a thread of the loop's default executor: never
    bot_adapters' pool, a thread of which the turn that asked for this send
    holds as it waits, so that with BLOCKING_POOL_SIZE turns in flight a call
    queued there could only time out."""
    return await asyncio.to_thread(fn, *args, **kwargs)


async def _settle(fn, relay_id: str, *args) -> None:
    """As relay_format.settle, on _store's threads: how a relay ended, never
    letting a store error eat the answer."""
    try:
        await _store(fn, relay_id, *args)
    except Exception as e:
        logger.error("relay %s: %s failed: %s", relay_id, getattr(fn, "__name__", repr(fn)), type(e).__name__)


async def _carry(client, sender: str, sender_member, recipient, guild, body: str, *,
                 in_public: bool) -> str:
    """Through the gate and into their DMs, as /tell's _deliver_relay."""
    # Drawn now, after the lookup, so that a block and a 403 are measured
    # from the same start, however long finding them took.
    deadline = relay_format.refusal_deadline()
    recipient_id = canonical_user_id("discord", recipient.id)
    fritz = getattr(client, "user", None)
    try:
        outcome = await _store(
            relay_store.reserve_send, sender, recipient_id, body,
            guild_id=guild.id, composed=True,
            recipient_is_bot=bool(recipient.bot),
            recipient_is_fritz=fritz is not None and recipient.id == fritz.id)
    except Exception as e:
        logger.error("the relay tool's send could not be reserved: %s", type(e).__name__)
        return UNARRANGED

    if not outcome.ok:
        METRICS.increment(f"relay.denied.{outcome.reason}")
        if outcome.relay_id is not None:
            # A block: the same schedule, row and audit line a 403 gets.
            audit_log("relay_refused", **relay_format.refusal_audit(
                sender, recipient_id, outcome.relay_id, guild.id, body))
            said = await _refused(outcome.relay_id, deadline)
        else:
            audit_log("relay_denied", sender=sender, recipient=recipient_id, guild_id=guild.id,
                      reason=outcome.reason, chars=len(body), body_digest=relay_format.audit_digest(body))
            said = "FAILED: " + outcome.message
        return await _privately(sender_member, recipient, said, in_public)

    where = relay_format.plain(guild.name) if isinstance(guild.name, str) else ""
    where = where or "a server you share"
    shown_as = relay_format.author_line(sender_member)
    # The footer says whose asking it was and whose the wording: unlike
    # /tell's, these words are his.
    embed = relay_format.relay_embed(
        body, shown_as=shown_as, icon_url=sender_member.display_avatar.url,
        footer=(f"{relay_format.FOOTER_ASKED} {where}. They asked me to; the wording is mine.\n"
                "Not welcome? Apps \u2192 Block this sender, on this message \u2014 or /relay block."))
    audit = dict(sender=outcome.sender_id, recipient=outcome.recipient_id, relay_id=outcome.id,
                 guild_id=guild.id, chars=len(body), body_digest=relay_format.audit_digest(body))
    try:
        sent = await recipient.send(embed=embed, view=relay_router.relay_view(outcome.id),
                                    allowed_mentions=discord.AllowedMentions.none())
    except discord.Forbidden as e:
        # DMs closed, or Fritz blocked: terminal, and answered as a block is.
        logger.info("relay %s refused by Discord: status=%s code=%s", outcome.id, e.status, e.code)
        audit_log("relay_refused", **relay_format.refusal_audit(
            outcome.sender_id, outcome.recipient_id, outcome.id, guild.id, body))
        return await _privately(sender_member, recipient, await _refused(outcome.id, deadline), in_public)
    except Exception as e:
        note, mark = _failure(e)
        status = getattr(e, "status", None)
        reason = type(e).__name__ + (f" {status}" if status else "")
        logger.warning("relay %s failed: %s", outcome.id, reason)
        await _settle(mark, outcome.id, reason)
        METRICS.increment("relay.failed")
        audit_log("relay_failed", error=reason, **audit)
        return "FAILED: " + note

    recorded = True
    try:
        await _store(relay_store.mark_sent, outcome.id, sent.id, sent.channel.id, shown_as)
    except Exception as e:
        # Delivered, and it cannot be un-delivered: said so, not a failure.
        recorded = False
        logger.error("relay %s delivered but not recorded: %s", outcome.id, type(e).__name__)
    METRICS.increment("relay.delivered")
    METRICS.increment("relay.tool_delivered")
    audit_log("relay_sent", **audit)

    copy = await _receipt(sender_member, recipient, body, where)
    said = (f"DELIVERED: carried by DM to {relay_format.author_line(recipient)}, under the name of "
            "the person you are talking with.")
    said += (" They have a copy in their own DMs." if copy else
             " I could not leave them a copy in their own DMs.")
    if not recorded:
        said += " I failed to note it down, however, so a reply to it may not find its way back."
    return said


def _failure(e: BaseException) -> tuple[str, object]:
    """What a failed send is told as, and how its row is settled: as /tell's.
    RateLimited is not an HTTPException, so it is asked of first."""
    nothing = relay_format.NOTHING_SENT
    if isinstance(e, discord.NotFound):
        return "Discord could not find that account. " + nothing, relay_store.mark_failed
    if isinstance(e, discord.RateLimited):
        return (f"Discord has asked me to wait {e.retry_after:.0f} seconds before sending more. "
                f"{nothing} Try again shortly.", relay_store.mark_failed)
    if isinstance(e, discord.DiscordServerError):
        return (f"Discord is having difficulties of its own. {nothing} Try again shortly.",
                relay_store.mark_failed)
    if isinstance(e, discord.HTTPException):
        if e.status == 400:
            # The content itself, so charged to the sender (STATUS_REJECTED).
            return f"Discord declined that message as written. {nothing}", relay_store.mark_rejected
        if e.status == 429:
            return f"Discord is rate-limiting me. {nothing} Try again in a minute.", relay_store.mark_failed
        return f"Discord would not take that message. {nothing}", relay_store.mark_failed
    return f"Something went wrong on my side. {nothing}", relay_store.mark_failed


async def _refused(relay_id: str, deadline: float) -> str:
    """A block or a 403, settled and answered on the one schedule
    (relay_format.REFUSAL_WINDOW_SEC), so neither says which it was."""
    await relay_format.sleep_until(deadline)
    await _settle(relay_store.mark_refused, relay_id)
    METRICS.increment("relay.refused")
    return "FAILED: " + relay_store.REFUSED


async def _privately(sender_member, recipient, said: str, in_public: bool) -> str:
    """What /tell tells its sender alone (a refusal, a limit) kept out of a
    server's channel, where his reply is read by everyone: sent to the
    sender's DMs instead, and the model told only that."""
    if not in_public:
        return said
    try:
        await sender_member.send(
            f"The message you asked me to carry to {relay_format.author_line(recipient)} was not "
            f"carried. {said.removeprefix('FAILED: ')}",
            allowed_mentions=discord.AllowedMentions.none())
    except Exception as e:
        logger.info("the relay tool's reason did not reach its sender: %s", type(e).__name__)
        return NOT_TOLD
    return TOLD_PRIVATELY


async def _receipt(sender_member, recipient, body: str, where: str) -> bool:
    """The sender's copy of what went, in their own DMs: the words were his,
    so this is where they see them. Best-effort; the relay already stands."""
    embed = relay_format.relay_embed(
        body, shown_as=f"To {relay_format.author_line(recipient)}",
        icon_url=recipient.display_avatar.url,
        footer=(f"{relay_format.FOOTER_ASKED_RECEIPT} {where}, as delivered. "
                "Their answer, if they send one, arrives here as a new message."))
    try:
        await sender_member.send(embed=embed, allowed_mentions=discord.AllowedMentions.none())
    except Exception as e:
        logger.info("the relay tool's copy did not reach its sender: %s", type(e).__name__)
        return False
    return True
