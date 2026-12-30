"""A server on Discord for the tests of his tables (discord_table.py), with
Discord itself stood in for: it keeps its messages, as they were sent and
changed, and a press goes the way it goes there, by discord.py's own store."""
import asyncio
import copy
import itertools
import json
import os
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import discord

import bot_commands
import discord_seals
import discord_table
import fritz_utils
import tables
from stand_ins import with_his_commands
from test_discord_answers import _within

SERVER, CHANNEL, CABIN, FRITZ, HIS_ROLE = 900, 901, 902, 903, 904
ANN, BOB, CY, MOD, KEEPER = 1001, 1002, 1003, 1004, 1005
ALL = discord.Permissions(view_channel=True, send_messages=True, attach_files=True, read_message_history=True)
# What each may do there, beside what everybody may.
RIGHTS = {MOD: discord.Permissions(manage_messages=True), KEEPER: discord.Permissions(manage_guild=True)}
V2 = discord.MessageFlags(components_v2=True).value
ALONE, SILENT = 64, 4096


def no(kind=discord.NotFound, status=404, code=10008):
    return kind(MagicMock(status=status, reason="no"), {"code": code, "message": "no"})


def _person(who: int) -> dict:
    return {"id": str(who), "username": f"n{who}", "discriminator": "0", "avatar": None, "bot": who == FRITZ}


class TableCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.bot = await with_his_commands()
        self.cog, self.http = self.bot.get_cog("FritzCommands"), self.bot.http
        self.bot.add_dynamic_items(discord_table.Press)
        self.bot._connection.user = discord.ClientUser(state=self.bot._connection, data=_person(FRITZ))
        self.numbers = itertools.count(5000)
        self.there = {}         # his messages that are there, by number, as Discord keeps them
        self.told = []          # what one of them alone was told: (whom, the words)
        self.gone = []          # whose own first answer was taken away again
        self.forms = []         # the forms he opened, as sent
        self.did = []           # by his own right, not in answer: ("send", number) and so on
        self.on = {}            # what Discord means by @original, by the press's own token
        self.refuses = []       # what the next things he does by his own right end in
        self.clock = [1_800_000_000.0]
        for name in ("send_message", "edit_message", "delete_message"):
            setattr(self.http, name, AsyncMock(side_effect=getattr(self, f"_{name}")))
        for target, name, value in (
                (fritz_utils, "SCHEDULE_DB", os.path.join(folder.name, "fritz.db")), (fritz_utils, "GW2_ENABLED", True),
                (fritz_utils, "is_admin", lambda user_id, **_: user_id == "discord-1"),
                (discord_table.time, "time", lambda: self.clock[0]), (discord_table.CLOCK, "client", self.bot)):
            patched = patch.object(target, name, value)
            patched.start()
            self.addCleanup(patched.stop)
        patched = patch("discord.webhook.async_.AsyncWebhookAdapter.request", self._request)
        patched.start()
        self.addCleanup(patched.stop)
        self.addCleanup(discord_seals._there.clear)
        self.addCleanup(discord_table._coming.clear)
        self.addCleanup(discord_table.CLOCK._tried.clear)
        self.may = ALL
        self.channel = self.server()

    def server(self, his=ALL, everybody=ALL) -> discord.TextChannel:
        """Everybody may see its channel, but only his own role the cabin."""
        roles = ((SERVER, "@everyone", everybody, {}), (HIS_ROLE, "Fritz", his, {"tags": {"bot_id": str(FRITZ)}}))
        shut = [{"id": str(SERVER), "type": 0, "allow": "0", "deny": str(discord.Permissions(view_channel=True).value)}]
        self.guild = discord.Guild(state=self.bot._connection, data={
            "id": str(SERVER), "name": "The Harbour", "owner_id": "1", "emojis": [], "features": [],
            "roles": [{"id": str(number), "name": name, "permissions": str(may.value), "position": 0, "color": 0, "hoist": False,
                       "colors": {"primary_color": 0, "secondary_color": None, "tertiary_color": None}, "managed": False,
                       "mentionable": False, "flags": 0, **more} for number, name, may, more in roles],
            "members": [{"user": _person(FRITZ), "roles": [str(HIS_ROLE)], "joined_at": None, "deaf": False, "mute": False, "flags": 0}],
            "channels": [{"id": str(CHANNEL), "type": 0, "name": "general", "position": 0, "permission_overwrites": []},
                         {"id": str(CABIN), "type": 0, "name": "cabin", "position": 1, "permission_overwrites": shut}]})
        self.bot._connection._add_guild(self.guild)
        return self.guild.get_channel(CHANNEL)

    # Discord's end.

    def _message(self, number: int) -> dict:
        kept = self.there.get(number, {})
        return {"id": str(number), "channel_id": str(kept.get("channel", CHANNEL)), "content": kept.get("content", ""), "type": 0, "tts": False,
                "author": _person(FRITZ), "timestamp": "2026-12-28T12:00:00+00:00", "edited_timestamp": None, "mention_everyone": False,
                "mentions": [], "mention_roles": [], "attachments": [], "embeds": [], "pinned": False,
                "components": copy.deepcopy(kept.get("components", [])), "flags": kept.get("flags", 0)}

    def _keep(self, number: int, sent: dict, files) -> dict:
        kept = self.there.setdefault(number, {})
        kept.update({name: sent[name] for name in ("content", "components", "flags", "allowed_mentions", "channel") if name in sent})
        if files or "attachments" in sent:
            kept["files"] = {file.filename: file.fp.read() for file in files or ()}
        if "components" in kept:
            self.assertEqual(kept.get("allowed_mentions"), {"parse": []}, "nobody is pinged by a table")
        # Each picture that a card shows is a file it has.
        shown = {item["media"]["url"].removeprefix("attachment://") for one in _within(kept.get("components", [])) if one["type"] == 12
                 for item in one["items"]}
        self.assertLessEqual(shown, set(kept.get("files", {})))
        return self._message(number)

    async def _request(self, route, session, *, payload=None, multipart=None, files=None, **_):
        sent = payload or (json.loads(multipart[0]["value"]) if multipart else {})
        path = route.url.split("?")[0].split("/")
        token = next(part for part in path if part in self.on)
        asked, press = f"{route.method} {path[-1]}", self.on[token]
        data = sent.get("data") or {}
        if asked == "POST callback":
            if sent["type"] == 9:
                self.forms.append((token, data))
            elif sent["type"] in (4, 5):
                alone = bool(data.get("flags", 0) & ALONE)
                press["on"], press["alone"], press["waits"] = next(self.numbers), alone, sent["type"] == 5
                if sent["type"] == 4 and alone:
                    self._tell(press, data)
                elif sent["type"] == 4:
                    self._keep(press["on"], data, files)
            elif sent["type"] == 7:
                self.assertTrue(press["alone"], "a message of everybody's is changed after the press was answered")
                self._tell(press, data)
            return {"interaction": {"id": "1", "type": 3, "response_message_loading": sent["type"] == 5,
                                    "response_message_ephemeral": press["alone"], "response_message_id": str(press["on"] or 0)}}
        if asked == "PATCH @original":
            if press["alone"]:
                press["waits"] = False
                self._tell(press, sent)
                return self._message(press["on"])
            if press["on"] not in self.there and not press["waits"]:
                raise no()
            press["waits"] = False
            return self._keep(press["on"], sent, files)
        if asked == "DELETE @original":
            self.gone.append(press["who"])
            return None
        self.assertEqual(asked, f"POST {token}")
        number = next(self.numbers)
        if press["waits"] or not sent.get("flags", 0) & ALONE:
            return self._keep(number, sent, files)
        self._tell({**press, "on": number}, sent)       # a message of its own
        return self._message(number)

    def _tell(self, press, sent) -> None:
        self.told.append((press["who"], sent.get("content")))
        if sent.get("components"):
            self.menu = press, sent["components"]

    def _once(self) -> None:
        if self.refuses and (refusal := self.refuses.pop(0)):
            raise refusal

    @staticmethod
    def _of(params) -> tuple[dict, list]:
        return params.payload or json.loads(params.multipart[0]["value"]), params.files or []

    async def _send_message(self, channel_id, *, params):
        self._once()
        number, (sent, files) = next(self.numbers), self._of(params)
        self.did.append(("send", number))
        return self._keep(number, {**sent, "channel": channel_id}, files)

    async def _edit_message(self, channel_id, number, *, params):
        self._once()
        if number not in self.there:
            raise no()
        self.did.append(("edit", number))
        return self._keep(number, *self._of(params))

    async def _delete_message(self, channel_id, number, *, reason=None):
        self._once()
        if number not in self.there:
            raise no()
        self.did.append(("delete", number))
        del self.there[number]

    # Theirs.

    def interaction(self, kind, who: int, data: dict, message: int | None = None, channel: int = CHANNEL,
                    was: dict | None = None) -> discord.Interaction:
        token = f"token{len(self.on)}"
        self.on[token] = {"who": who, "on": message, "alone": False, "waits": False}
        may = discord.Permissions(ALL.value | RIGHTS.get(who, discord.Permissions()).value)
        return discord.Interaction(state=self.bot._connection, data={
            "id": "1", "application_id": "2", "type": kind, "token": token, "version": 1, "guild_id": str(SERVER),
            "member": {"user": _person(who), "nick": f"N{who}", "roles": [], "joined_at": None, "deaf": False, "mute": False, "flags": 0,
                       "permissions": str(may.value)},
            "entitlements": [], "authorizing_integration_owners": {}, "context": 0, "app_permissions": str(self.may.value),
            "attachment_size_limit": 1, "locale": "en-US", "channel": {"id": str(channel), "type": 0}, "channel_id": str(channel),
            **({"message": was or self._message(message)} if message else {}), "data": data})

    async def run_command(self, name: str, who: int = ANN, channel: int = CHANNEL, cog=None, **asked) -> None:
        command = getattr(cog or self.cog, name)
        await command.callback(cog or self.cog, self.interaction(2, who, {"id": "3", "name": "x", "type": 1}, channel=channel), **asked)

    async def _through(self, *interactions) -> None:
        store, before = self.bot._connection._view_store, asyncio.all_tasks()
        for interaction in interactions:
            if interaction.type is discord.InteractionType.modal_submit:
                store.dispatch_modal(interaction.data["custom_id"], interaction, interaction.data["components"], {})
            else:
                store.dispatch_view(interaction.data["component_type"], interaction.data["custom_id"], interaction)
        ours = [task for task in asyncio.all_tasks() - before if "discord-ui" in task.get_name()]
        self.assertEqual(len(ours), len(interactions), "a press nobody answers")
        await asyncio.wait_for(asyncio.gather(*ours), 10)

    @property
    def up(self) -> int:
        """The message that went up last."""
        return max(self.there)

    def says(self, number: int | None = None) -> list[str]:
        return [one["content"] for one in _within(self.there[number or self.up]["components"]) if one["type"] == 10]

    def buttons(self, number: int | None = None) -> dict[str, str]:
        return {one["label"]: one["custom_id"] for one in _within(self.there[number or self.up]["components"]) if "custom_id" in one}

    async def press(self, label: str, *who: int, on: int | None = None, was: dict | None = None) -> None:
        """All of `who`, at once; on the message as it `was`, if they were slow."""
        on = on or self.up
        [pressed] = [one["custom_id"] for one in _within((was or self.there[on])["components"]) if one.get("label") == label and "custom_id" in one]
        await self._through(*(self.interaction(3, one, {"custom_id": pressed, "component_type": 2}, on, was=was) for one in who or (ANN,)))

    async def fill_in(self, *values: str, who: int = ANN, on: int | None = None) -> None:
        """The form he opened last, and send it."""
        token, form = self.forms.pop()
        values, on = list(values), on or self.on[token]["on"]
        parts = [{"type": 18, "id": one.get("id"), "component": {**{k: one["component"].get(k) for k in ("type", "custom_id", "id")}, "value": values.pop(0)}}
                 if one["type"] == 18 else {"type": one["type"], "id": one.get("id")} for one in form["components"]]
        self.assertEqual(values, [])
        await self._through(self.interaction(5, who, {"custom_id": form["custom_id"], "components": parts}, on))

    async def choose(self, value: str) -> None:
        """In the menu that somebody alone was shown last."""
        press, components = self.menu
        [menu] = [one for one in _within(components) if "custom_id" in one]
        interaction = self.interaction(3, press["who"], {"custom_id": menu["custom_id"], "component_type": 3, "values": [value]}, press["on"])
        self.on[interaction.token]["alone"] = True
        await self._through(interaction)

    async def later(self, seconds: float) -> None:
        """That time goes by, and he looks what is due."""
        self.clock[0] += seconds
        for number in tables.due(self.clock[0]):
            await discord_table.CLOCK.end(number)

    def started_anew(self) -> None:
        """All he has of it but fritz.db is gone."""
        store = self.bot._connection._view_store
        for kept in (store._dynamic_items, store._views, store._modals):
            kept.clear()
        self.bot.add_dynamic_items(discord_table.Press)


__all__ = ["ANN", "BOB", "CY", "MOD", "KEEPER", "CHANNEL", "CABIN", "SERVER", "TableCase", "bot_commands", "no"]
