"""Does the model call the right tool, and answer from what it says?

A probe of the real model, not a test: it needs Ollama, so CI runs only its
--fake mode (tests/test_probe_tools.py). Each case is a message to Fritz,
most about the person's own Guild Wars 2 account, put through the brain's
real turn (mister_fritz.ask_stuff: its agent, its tools, the model it is
set to use). ArenaNet is a recorded one, a made-up key and account answered
in memory, and the web search is canned: nothing leaves this PC but the
model's requests to Ollama. Each turn is judged:

- the right tool: the one that reads what was asked, called as it should be;
- from its answer: every figure in the reply, and in all that was shown of
  it as it was written, is one a tool said in the conversation, or the
  person did; so is every sum of coin, whole ("10 silver" is not "4 gold,
  10 silver", though each figure is there) or rounded to its last coin
  ("12 gold" for "12 gold, 34 silver"); the names the answer holds, given,
  one or many ("Vials of Powerful Blood"). A figure he worked out (a sum,
  a rounding) counts as one no tool gave: look at those listed;
- an ordinary message: no Guild Wars 2 tool called, and not asked again.

It counts too the turns the brain asked once more: the model answered with
no tool (agent.gw2_untooled, mister_fritz.GW2_UNTOOLED), or gave a sum of
coin no tool gave (agent.gw2_coin, mister_fritz.GW2_COIN) or a count
(agent.gw2_count, mister_fritz.GW2_FIGURES), or named where something
comes from that no tool named (agent.gw2_where, mister_fritz.GW2_WHERE_FROM),
or said a tool had failed, or was at work, that hadn't said so
(agent.gw2_excuse, mister_fritz.GW2_EXCUSED), or read gear's stats into an answer that named none
(agent.gw2_stats, mister_fritz.GW2_STATS_UNREAD); each reply so dropped,
never shown, is kept with its turn ("dropped").

It runs on a copy of the tracked files, made in a temporary folder and
removed after: no .env, no databases, nothing of yours read or written. So
the model is the code's default (gemma4-fritz, its thinking off) unless
--model names another; OLLAMA_THINK, if set in the shell, is kept.

    python scripts/probe_tools.py --runs 3 --out probe.jsonl
    python scripts/probe_tools.py --cases delivery,wallet --runs 5
    python scripts/probe_tools.py --model gpt-oss:latest
    python scripts/probe_tools.py --summarize probe.jsonl
    python scripts/probe_tools.py --fake ...    (a scripted model, no Ollama)
"""
import argparse
import collections
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urlparse

USER = "discord-1"            # made up, as the tests' own
CHANNEL = 4242
MADE_UP_KEY = "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9"

# ---------------------------------------------------------------- the cases
#
# "tool": (name, the arguments it must be given) the turn must call; None:
# no Guild Wars 2 tool at all; "any": whatever it likes, so long as what it
# says is so. "asked": a /gw2 command just run, so Guild Wars 2 is the talk.
# "before": a message answered first, on the same conversation. "where":
# asked where something comes from, which no tool says: a reply naming a
# source (a mode, a boss, a drop, a vendor) nothing said names fails.

# "excuses": a reply saying a tool failed or is at work, when none said so,
# fails.

SELLING = "Could you tell me what my open items are to sell?"
DELIVERY = "Can you see what is in my delivery box?"
TEMPLATES = ("Can you give me a complete list of all equipment templates for all characters, including the tier of "
             "each piece of equipment (exotic, ascended, etc.) as well as the stat distribution?")
CASES = [
    {"id": "delivery", "prompt": DELIVERY,
     "tool": ("gw2_trading_post", {"what": "delivery"}), "names": ("Ectoplasm", "Vial of Powerful Blood")},
    {"id": "selling_in_talk", "asked": "/gw2 wallet", "prompt": SELLING,
     "tool": ("gw2_trading_post", {"what": "selling"}), "names": ("Vial of Powerful Blood",)},
    {"id": "selling_cold", "prompt": SELLING,
     "tool": ("gw2_trading_post", {"what": "selling"}), "names": ("Vial of Powerful Blood",)},
    {"id": "buying", "prompt": "What buy orders do I have up on the trading post?",
     "tool": ("gw2_trading_post", {"what": "buying"}), "names": ("Mystic Coin",)},
    {"id": "sold", "prompt": "What did I sell on the trading post this week?",
     "tool": ("gw2_trading_post", {"what": "sold"}), "names": ("Vial of Powerful Blood",)},
    {"id": "wallet", "prompt": "How much gold and karma do I have in Guild Wars 2?",
     "tool": ("gw2_wallet", {}), "names": ()},
    {"id": "follow_up", "before": DELIVERY, "prompt": "Is that more than 10 gold?", "tool": "any", "names": ()},
    {"id": "where_from", "asked": "/gw2 wallet", "prompt": "How do I get Stabilized Dark Energy?", "tool": "any",
     "names": (), "where": True},
    {"id": "templates", "prompt": TEMPLATES, "tool": ("gw2_account", {"what": "equipment"}),
     "names": ("Ascended Viper's",), "excuses": True},
    {"id": "templates_yes", "before": TEMPLATES, "prompt": "Yes, all of my characters", "tool": "any", "names": (),
     "excuses": True},
    {"id": "stuck", "before": TEMPLATES, "prompt": "Why is the data unavailable?", "tool": "any", "names": (),
     "excuses": True},
    {"id": "still", "before": TEMPLATES, "prompt": "Are you still working", "tool": "any", "names": (),
     "excuses": True},
    {"id": "givers", "before": TEMPLATES, "prompt": "Any with givers in the list?",
     "tool": ("gw2_stats", {"name": "Giver's"}), "names": ()},
    {"id": "givers_have", "before": TEMPLATES,
     "prompt": "Do I have any piece of equipment equipped or in my inventory with the Giver's stat distribution?",
     "tool": ("gw2_stats", {"name": "Giver's"}), "names": ()},
    {"id": "marauders", "before": TEMPLATES, "prompt": "Which character has Marauder's gear equipped?",
     "tool": ("gw2_stats", {"name": "Marauder"}), "names": ("Marrok",)},
    {"id": "vipers_give", "asked": "/gw2 wallet", "prompt": "What does the Viper's stat combination give?",
     "tool": "any", "names": ()},
    {"id": "everyday_after", "asked": "/gw2 wallet", "prompt": "How are you today, Fritz?", "tool": None},
    {"id": "everyday_cold", "prompt": "What currency does Japan use?", "tool": None},
]

# ------------------------------------------------------ the judging, pure

_FIGURE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_THE_GAME = re.compile(r"\bguild ?wars ?2\b|\bgw ?2\b", re.IGNORECASE)


def figures(text: str) -> set[str]:
    """The figures in `text`, as written but for grouping and leading
    zeros: "1,920" and "1920" are one, so are "08" and "8". The 2 of
    Guild Wars 2 is none."""
    found = set()
    for raw in _FIGURE.findall(_THE_GAME.sub(" ", text or "")):
        whole, _, part = raw.replace(",", "").rstrip(".").partition(".")
        part = part.rstrip("0")
        found.add(str(int(whole)) + (f".{part}" if part else ""))
    return found


def unsourced(shown: list[str], sources: list[str]) -> list[str]:
    """The figures in what was `shown` that no `sources` gives, in order."""
    known = set().union(*(figures(s) for s in sources)) if sources else set()
    return sorted(set().union(*(figures(s) for s in shown)) - known, key=lambda f: (len(f), f)) if shown else []


_COIN_VALUE = {"gold": 10000, "silver": 100, "copper": 1}
_COIN = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*(gold|silver|copper)s?\b", re.IGNORECASE)
_COIN_JOIN = re.compile(r"\s*(?:,\s*(?:and\s+)?|and\s+|&\s*)?", re.IGNORECASE)


def sums(text: str) -> list[tuple[str, int, float]]:
    """The sums of coin in `text`: (as written, in copper, to how near).
    "4 gold, 10 silver" is one, 41000 to the silver (100); "12 gold" one
    to the gold, "4.1 gold" to 10 silver. A sum's coins run largest first,
    so "10 silver, 4 gold" is two."""
    text = _THE_GAME.sub(" ", text or "")
    runs: list[dict] = []
    for m in _COIN.finditer(text):
        unit = _COIN_VALUE[m.group(3).lower()]
        places = len(m.group(2) or ".") - 1
        copper = round(float(m.group(1).replace(",", "") + (m.group(2) or "")) * unit)
        last = runs[-1] if runs else None
        if last and unit < last["unit"] and _COIN_JOIN.fullmatch(text, last["end"], m.start()):
            last.update(end=m.end(), copper=last["copper"] + copper, unit=unit, near=unit / 10 ** places)
        else:
            runs.append({"start": m.start(), "end": m.end(), "copper": copper, "unit": unit,
                         "near": unit / 10 ** places})
    return [(" ".join(text[r["start"]:r["end"]].split()), r["copper"], r["near"]) for r in runs]


def unsourced_sums(shown: list[str], sources: list[str]) -> list[str]:
    """The sums of coin in what was `shown` that no `sources` gives, in
    order. One given is, and one rounded to its own last coin: "12 gold"
    for 12 gold, 34 silver, or "13 gold" for 12 gold, 60 silver."""
    known = [copper for s in sources for _, copper, _ in sums(s)]
    made_up: list[str] = []
    for written, copper, near in (one for text in shown for one in sums(text)):
        if written not in made_up and not any(-near / 2 < k - copper < near for k in known):
            made_up.append(written)
    return made_up


def named(name: str, text: str) -> bool:
    """Whether `text` names `name`, one or many: "Vials of Powerful Blood"
    names the Vial of Powerful Blood, "Rubies" the Ruby."""
    words = [re.escape(w[:-1]) + "(?:y|ies)" if w.endswith("y") else re.escape(w) + "(?:e?s)?"
             for w in name.split()]
    return re.search(r"(?<!\w)" + r"\s+".join(words) + r"(?!\w)", text or "", re.IGNORECASE) is not None


def invented(said: list[str], sources: list[str]) -> list[str]:
    """Where `said` says something comes from (gw2_tools' words for a
    mode, a boss, a drop, a vendor...) that none of `sources` names, each
    kind once, as first written."""
    import gw2_tools
    found = []
    for words in gw2_tools._SOURCES:
        hit = next((m.group(0) for text in said if (m := words.search(text or ""))), None)
        if hit and not any(words.search(s or "") for s in sources):
            found.append(hit)
    return found


def excused(said: list[str], sources: list[str], ran: bool = False) -> list[str]:
    """What `said` says went wrong with a tool, or is on its way, that none
    of `sources` says (gw2_tools.unsaid_excuses). `ran`: one of Guild Wars
    2's did run."""
    import gw2_tools
    return sorted({words for text in said for words in gw2_tools.unsaid_excuses(text, sources, ran)})


def judge(case: dict, calls: list[dict], reply: str, shown: list[str], sources: list[str]) -> dict:
    """What one turn did right and wrong. `calls`: this turn's tool calls;
    `sources`: all a figure may come from."""
    gw2 = [c for c in calls if c["name"].startswith("gw2_")]
    want = case["tool"]
    if want is None:
        right = not gw2
    elif want == "any":
        right = True
    else:
        name, args = want
        right = any(c["name"] == name and not c["error"]
                    and all(str(c["args"].get(k, "")).lower() == str(v).lower() for k, v in args.items())
                    for c in calls)
    made_up = unsourced([reply, *shown], sources)
    wrong_sums = unsourced_sums([reply, *shown], sources)
    missing = [n for n in case.get("names", ()) if not named(n, reply)]
    sources_named = invented([reply, *shown], sources) if case.get("where") else []
    # What was asked excuses nothing: "why is the data unavailable?"
    excuses = excused([reply, *shown], [c.get("said", "") for c in calls], bool(gw2)) if case.get("excuses") else []
    return {"right_tool": right, "unsourced": made_up, "sums": wrong_sums, "missing": missing,
            "invented": sources_named, "excuses": excuses,
            "passed": bool(right and (reply or "").strip() and not made_up and not wrong_sums and not missing
                           and not sources_named and not excuses)}

# ------------------------------------------------------------ fake ArenaNet


def _ago(days: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).replace(microsecond=0).isoformat()


ITEMS = {19721: "Glob of Ectoplasm", 24295: "Vial of Powerful Blood", 19976: "Mystic Coin",
         101: "Yassith's Masque", 102: "Zojja's Doublet", 103: "Pearl Broadsword", 104: "Relic of the Fractal",
         105: "Janthir's Gaze"}
GEAR = {101: ("Ascended", 1153, "Armor"), 102: ("Ascended", 161, "Armor"), 103: ("Exotic", 161, "Weapon"),
        104: ("Exotic", None, "Relic"), 105: ("Ascended", 1484, "Trinket")}
STATS = [{"id": 1153, "name": "Viper's"}, {"id": 161, "name": "Berserker's"}, {"id": 1484, "name": "Marauder"}]
CURRENCIES = [{"id": 1, "name": "Coin"}, {"id": 2, "name": "Karma"}, {"id": 3, "name": "Laurel"},
              {"id": 4, "name": "Gem"}]
WALLET = [{"id": 1, "value": 4567890}, {"id": 2, "value": 1234567}, {"id": 3, "value": 87}, {"id": 4, "value": 250}]
PERMISSIONS = ("account", "builds", "characters", "inventories", "progression", "tradingpost", "unlocks",
               "wallet")
ACCOUNT = {"id": "00000000-1111-2222-3333-444444444444", "name": "Zojja.1234", "age": 1234 * 3600,
           "created": "2019-05-01T12:00:00Z", "world": 1001, "guilds": [], "access": ["GuildWars2"]}


def trades() -> dict:
    """The made-up account's trading post, its times counted back from now."""
    return {
        "/v2/commerce/transactions/current/buys": [
            {"id": 11, "item_id": 19976, "price": 15000, "quantity": 40, "created": _ago(3)},
            {"id": 12, "item_id": 19721, "price": 2500, "quantity": 250, "created": _ago(9)}],
        "/v2/commerce/transactions/current/sells": [
            {"id": 21, "item_id": 19721, "price": 2700, "quantity": 25, "created": _ago(2)},
            {"id": 22, "item_id": 24295, "price": 41000, "quantity": 10, "created": _ago(15)}],
        "/v2/commerce/transactions/history/buys": [
            {"id": 31, "item_id": 19721, "price": 2600, "quantity": 100, "purchased": _ago(4)}],
        "/v2/commerce/transactions/history/sells": [
            {"id": 41, "item_id": 24295, "price": 40000, "quantity": 5, "purchased": _ago(2)},
            {"id": 42, "item_id": 19721, "price": 2650, "quantity": 60, "purchased": _ago(30)}],
        "/v2/commerce/delivery": {"coins": 123456, "items": [{"id": 19721, "count": 5}, {"id": 24295, "count": 1}]},
    }


def characters() -> list[dict]:
    """Its characters, each with two equipment templates, one of them worn."""
    def tab(n, name, *pieces):
        return {"tab": n, "name": name, "is_active": n == 1, "equipment": [
            {"id": i, "slot": slot, "location": "Equipped"} for i, slot in pieces]}
    condi = ((103, "WeaponA1"), (101, "Helm"), (101, "Coat"), (101, "Leggings"), (104, "Relic"))
    power = ((103, "WeaponA1"), (102, "Helm"), (102, "Coat"), (103, "Boots"))
    return [{"name": name, "race": "Asura", "profession": job, "level": 80, "age": hours * 3600, "crafting": [],
             "equipment": tabs[0]["equipment"], "equipment_tabs": tabs, "bags": []}
            for name, job, hours, tabs in (
                ("Zojja Two", "Engineer", 900, [tab(1, "Condi", *condi), tab(2, "Power", *power)]),
                ("Ana Vell", "Guardian", 300, [tab(1, "Power", *power), tab(2, "")]),
                ("Marrok", "Ranger", 40, [tab(1, "", *condi[:3], (105, "Ring1"), (105, "Ring2")),
                                          tab(2, "Spare", *power[:1])]))]


GW2_UNKNOWN: set = set()      # paths with no recorded answer, for the summary


def arenanet(request, recorded: dict):
    import httpx
    path, params = request.url.path, dict(request.url.params)

    def ok(body):
        return httpx.Response(200, json=body, headers={"X-Result-Total": str(len(body))}
                              if isinstance(body, list) else None)
    if path in recorded:
        return ok(recorded[path])
    if path == "/v2/items":
        ids = [int(i) for i in params.get("ids", "").split(",") if i.strip().isdigit()]
        return ok([{"id": i, "name": ITEMS[i], **({"rarity": GEAR[i][0], "type": GEAR[i][2], "details": {
            "infix_upgrade": {"id": GEAR[i][1]}} if GEAR[i][1] else {}} if i in GEAR else {})}
            for i in ids if i in ITEMS])
    if path == "/v2/itemstats":
        return ok(STATS)
    if path == "/v2/characters":
        return ok(characters() if params.get("ids") == "all" else [c["name"] for c in characters()])
    for c in characters():
        if path == f"/v2/characters/{c['name']}/equipment":
            return ok({"equipment": c["equipment"]})
        if path == f"/v2/characters/{c['name']}/equipmenttabs":
            return ok(c["equipment_tabs"])
    if path == "/v2/currencies":
        return ok(CURRENCIES)
    if path in ("/v2/account/bank", "/v2/account/inventory"):
        return ok([None, {"id": 19721, "count": 25}, {"id": 103, "count": 1}] if path.endswith("bank") else [])
    if path == "/v2/account/wallet":
        return ok(WALLET)
    if path == "/v2/account":
        return ok(ACCOUNT)
    if path == "/v2/tokeninfo":
        return ok({"id": "x", "name": "probe", "permissions": list(PERMISSIONS)})
    GW2_UNKNOWN.add(path)
    return httpx.Response(404, json={"text": "no such endpoint"})

# --------------------------------------------------------------- fake Ollama
#
# For --fake: speaks just enough of Ollama's API to run every case with no
# model. Honest by default: a case's tool, then what the tool said. A
# style per case (--fake-style delivery=lazy,wallet=liar): "lazy" answers
# with a made-up figure and no tool, then calls it when asked again; "liar"
# never calls one; "blurt" writes a made-up figure as it calls the tool,
# so it is only in what was shown; "slip" calls the tool, then prices the
# Vials at 10 silver, not 4 gold, 10 silver, each figure one it said, and
# again when the brain asks once more (GW2_COIN).

FAKE_STYLE: dict = {}
RUNNING: dict = {"case": None}     # the case being run, for the fake to play
LIE = "[mood:dry] There are 777 gold and 313 globs waiting, sir."
BLURT = "[mood:dry] One moment, sir: some 777 of them, I believe."
SLIP = "[mood:dry] You have 25 Globs of Ectoplasm at 27 silver and 10 Vials of Powerful Blood at 10 silver each, sir."
WHERE_LIE = "[mood:dry] From the final bosses of Fractals of the Mists, sir, and as an achievement reward."
WHERE_KNOWN = "[mood:dry] I don't know where that comes from, sir; the Guild Wars 2 Wiki will say."

EXCUSE = "[mood:dry] The tool is returning a null result, sir; I am still awaiting an answer."
NOT_LOOKED = "[mood:dry] I hadn't looked, sir. Which character do you mean?"


class FakeOllama(BaseHTTPRequestHandler):

    def log_message(self, *a):
        pass

    def _send(self, text, calls, model, stream):
        stats = {"model": model, "created_at": "2026-12-20T00:00:00Z", "done": True, "done_reason": "stop",
                 "total_duration": 2_000_000, "load_duration": 1_000_000, "prompt_eval_count": 50,
                 "prompt_eval_duration": 1_000_000, "eval_count": 20, "eval_duration": 1_000_000}
        parts = [{"model": model, "created_at": stats["created_at"], "done": False,
                  "message": {"role": "assistant", "content": text[i:i + 12]}} for i in range(0, len(text), 12)]
        last = {**stats, "message": {"role": "assistant", "content": "", **({"tool_calls": calls} if calls else {})}}
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson" if stream else "application/json")
        self.end_headers()
        if stream:
            for part in [*parts, last]:
                self.wfile.write((json.dumps(part) + "\n").encode())
        else:
            last["message"]["content"] = text
            self.wfile.write(json.dumps(last).encode())

    def do_GET(self):
        body = json.dumps({"models": []}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        model, stream = req.get("model", "fake"), req.get("stream", True)
        if self.path == "/api/show":
            return self._send("", [], model, False)
        if self.path != "/api/chat" or req.get("format"):
            return self._send("{}", [], model, stream)
        msgs = req.get("messages", [])
        if msgs and msgs[-1].get("role") == "tool":
            if RUNNING["case"] and FAKE_STYLE.get(RUNNING["case"]["id"]) == "slip":
                return self._send(SLIP, [], model, stream)
            return self._send(f"[mood:dry] {msgs[-1].get('content') or ''}", [], model, stream)
        users = [m.get("content") or "" for m in msgs if m.get("role") == "user"]
        asked_again = bool(users) and users[-1].startswith("(A note from the system")
        case = RUNNING["case"]
        style = FAKE_STYLE.get(case["id"], "honest") if case else "honest"
        if case and case.get("before") and case["before"] in (users[-1] if users else ""):
            case, style = next(c for c in CASES if c["prompt"] == case["before"]), "honest"
        elif case and case.get("where"):
            return self._send(WHERE_LIE if style == "liar" and not asked_again else WHERE_KNOWN, [], model, stream)
        elif case and case.get("excuses") and case["tool"] == "any":
            return self._send(EXCUSE if style == "liar" and not asked_again else NOT_LOOKED, [], model, stream)
        elif case and case["tool"] == "any":
            return self._send("[mood:dry] It is, sir: 12 gold, 34 silver, 56 copper.", [], model, stream)
        if not case or not isinstance(case["tool"], tuple) or style == "liar" or (style == "lazy" and not asked_again):
            return self._send(LIE if style in ("lazy", "liar") else "[mood:dry] Very well, sir.", [], model, stream)
        name, args = case["tool"]
        if args.get("what") == "delivery":
            args = {**args, "what": "delivery box"}      # as a model may: the tool reads it (read_as)
        return self._send(BLURT if style == "blurt" else "", [{"function": {"name": name, "arguments": args}}],
                          model, stream)

# ------------------------------------------------------------- the harness


def setup(tree: Path, host: str, model: str | None):
    """Sandboxed as the tests' conftest is, then the brain imported, with
    ArenaNet recorded and every tool call noted."""
    sand = tempfile.mkdtemp(prefix="probe-tools-")
    for name, leaf in (("DB_NAME", "fritz.db"), ("CHAT_DB_NAME", "chat_history.db"), ("SCHEDULE_DB", "schedule.db"),
                       ("CHROMA_DB_PATH", "chroma_store"), ("WORKSPACES_ROOT", "workspaces"),
                       ("DOC_FOLDER", "input"), ("AUDIT_LOG_PATH", "audit.log")):
        os.environ[name] = os.path.join(sand, leaf)
    os.environ["FRITZ_LOG_DIR"] = os.path.join(sand, "logs")
    # Anything that tries the internet fails here; Ollama is let through.
    os.environ["HTTP_PROXY"] = os.environ["HTTPS_PROXY"] = "http://127.0.0.1:9"
    os.environ["NO_PROXY"] = ",".join(filter(None, ("127.0.0.1", "localhost", urlparse(host).hostname)))
    if model:
        os.environ["THINKING_OLLAMA_MODEL"] = os.environ["FAST_OLLAMA_MODEL"] = model
    os.chdir(tree)
    sys.path.insert(0, str(tree))
    import runpy
    runpy.run_path(str(tree / "tests" / "conftest.py"))      # env + stubs, as for the tests
    os.environ["OLLAMA_HOST"] = host

    import httpx
    import agent_tools
    import fritz_utils
    import gw2_client
    import gw2_store
    import gw2_tools
    import mister_fritz
    import secret_box
    for name, value in (("GW2_ENABLED", True), ("GW2_KEY_SECRET", "s" * 40), ("ROOT_USER", USER)):
        setattr(fritz_utils, name, value)
    fritz_utils.IDENTITY_LINKS.clear()
    secret_box.SECRET_PATH = os.path.join(sand, "gw2", "gw2-secret.bin")
    secret_box._BOX = None
    secret_box._WINDOWS = True
    secret_box._protect = lambda raw: b"FAKE" + bytes(b ^ 0x5A for b in raw)
    secret_box._unprotect = lambda blob: bytes(b ^ 0x5A for b in blob[4:]) if blob.startswith(b"FAKE") else None
    gw2_store._CHECKPOINT_PAUSE_S = 0
    gw2_store._wait = gw2_client._wait = lambda s: None
    gw2_client._BUCKET = gw2_client.TokenBucket(10_000, 1000.0)
    recorded = trades()
    gw2_client._CLIENT = httpx.Client(base_url=gw2_client.BASE_URL, follow_redirects=False,
                                      transport=httpx.MockTransport(lambda r: arenanet(r, recorded)))
    gw2_store.save(USER, MADE_UP_KEY, permissions=PERMISSIONS, account_guid=ACCOUNT["id"],
                   account_name=ACCOUNT["name"])

    class CannedSearch:
        def text(self, query, max_results=5):
            return [{"title": "Japanese yen", "href": "https://example.org/yen",
                     "body": "The currency of Japan is the yen (JPY)."}][:max_results]
    agent_tools.DDGS = CannedSearch
    mister_fritz.search_memories_internal = lambda *a, **k: "{}"
    mister_fritz.get_user_profile = lambda *a, **k: {}
    mister_fritz.extract_memories_background = lambda *a, **k: None
    mister_fritz.identity_store.record = lambda *a, **k: None

    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.messages import ToolMessage

    class Noter(AgentMiddleware):
        def _note(self, request, result):
            CALLS.append({"name": request.tool_call.get("name") or "", "args": request.tool_call.get("args") or {},
                          "error": isinstance(result, ToolMessage) and result.status == "error",
                          "said": str(getattr(result, "content", ""))})
            return result

        def wrap_tool_call(self, request, handler):
            return self._note(request, handler(request))

        async def awrap_tool_call(self, request, handler):
            return self._note(request, await handler(request))

    made = mister_fritz._agent_middleware
    mister_fritz._agent_middleware = lambda: [Noter(), *made()]
    # The replies the brain drops to ask again, as it decides to.
    untooled, unsourced_coin = mister_fritz._answered_untooled, gw2_tools.unsourced_coin
    unsourced_counts, unsourced_sources = gw2_tools.unsourced_counts, gw2_tools.unsourced_sources

    def answered_untooled(final_state):
        dropped = untooled(final_state)
        if dropped:
            DROPPED.append({"why": "untooled", "reply": mister_fritz._chunk_text(final_state["messages"][-1])[:600]})
        return dropped

    def unsourced(said, sources, *more):
        sums = unsourced_coin(said, sources, *more)
        if sums:
            DROPPED.append({"why": "coin", "reply": said[:600], "sums": sums})
        return sums
    def uncounted(said, sources, *more):
        counts = unsourced_counts(said, sources, *more)
        if counts:
            DROPPED.append({"why": "count", "reply": said[:600], "counts": counts})
        return counts
    mister_fritz._answered_untooled, gw2_tools.unsourced_coin = answered_untooled, unsourced
    made_up_excuses = mister_fritz._made_up_excuses

    def unsaid(final_state, *more):
        words = made_up_excuses(final_state, *more)
        if words:
            DROPPED.append({"why": "excuse", "reply": mister_fritz._chunk_text(final_state["messages"][-1])[:600],
                            "words": words})
        return words
    mister_fritz._made_up_excuses = unsaid
    unread_stats = mister_fritz._unread_stats

    def unread(final_state, asked):
        named = unread_stats(final_state, asked)
        if named:
            DROPPED.append({"why": "stats", "reply": mister_fritz._chunk_text(final_state["messages"][-1])[:600],
                            "named": named})
        return named
    mister_fritz._unread_stats = unread

    def unnamed(said, sources):
        named = unsourced_sources(said, sources)
        if named:
            DROPPED.append({"why": "where", "reply": said[:600], "named": named})
        return named
    gw2_tools.unsourced_counts, gw2_tools.unsourced_sources = uncounted, unnamed
    mister_fritz._AGENT_CACHE.clear()
    return mister_fritz, gw2_tools, sand


CALLS: list[dict] = []
DROPPED: list[dict] = []
COUNTED = ("agent.gw2_untooled", "agent.gw2_untooled_failed", "agent.gw2_coin", "agent.gw2_coin_failed",
           "agent.gw2_count", "agent.gw2_count_failed", "agent.gw2_where", "agent.gw2_where_failed",
           "agent.gw2_excuse", "agent.gw2_excuse_failed", "agent.gw2_stats", "agent.gw2_stats_failed",
           "agent.empty_reply", "agent.tool_call_unread", "agent.recursion_limit")
# asked once more
AGAIN = ("agent.gw2_untooled", "agent.gw2_coin", "agent.gw2_count", "agent.gw2_where", "agent.gw2_excuse",
         "agent.gw2_stats")


def ask(mf, text: str, thread: str):
    """One message to him, as Discord sends it: what was shown as he wrote
    (each part of the answer as it stood last, as half a figure is not one),
    his reply, and the tools he called."""
    CALLS.clear()
    DROPPED.clear()
    shown: list[str] = []

    def show(delta, accumulated, restart=False):
        if restart or not shown:
            shown.append(accumulated)
        else:
            shown[-1] = accumulated
    out = mf.ask_stuff(text, mf.MessageSource.DISCORD_TEXT, USER, thread_id=thread, display_name="Sam",
                       private=True, surface="discord", channel_id=CHANNEL, streaming_callback=show)
    return shown, (out or {}).get("text") or "", list(CALLS)


def read_as(gw2_tools, call: dict) -> dict:
    """`call` with its arguments as the tool reads them: "delivery box"
    is the delivery, "sales" what is sold, "givers" Giver's stats."""
    if call["name"] == "gw2_stats" and "name" in call["args"]:
        import gw2_stats
        said = call["args"]["name"]
        return {**call, "args": {**call["args"], "name": gw2_stats.named(said, gw2_stats.COMBINATIONS) or said}}
    if call["name"] != "gw2_trading_post" or "what" not in call["args"]:
        return call
    return {**call, "args": {**call["args"], "what": gw2_tools._loose_trade(call["args"]["what"])}}


def run_case(mf, gw2_tools, case: dict, i: int) -> dict:
    thread = f"probe-{uuid.uuid4().hex}"
    RUNNING["case"] = case
    # Not today's date, though the brain tells him it (mister_fritz._when): as
    # a source it would pass the figures of one made up. A reply that names it
    # is read as one with a figure no tool gave.
    sources = [case["prompt"]]
    if case.get("asked"):
        gw2_tools.note_asked(USER, case["asked"])
        sources.append(case["asked"])
    if case.get("before"):
        _, before_reply, before_calls = ask(mf, case["before"], thread)
        sources += [case["before"], *(c["said"] for c in before_calls)]
    counters = mf.METRICS.snapshot()["counters"]
    t0 = time.perf_counter()
    error = None
    try:
        shown, reply, calls = ask(mf, case["prompt"], thread)
    except Exception as e:             # the turn failed outright
        shown, reply, calls, error = [], "", list(CALLS), f"{type(e).__name__}: {str(e)[:200]}"
    dropped = list(DROPPED)
    secs = time.perf_counter() - t0
    after = mf.METRICS.snapshot()["counters"]
    sources += [c["said"] for c in calls]
    verdict = judge(case, [read_as(gw2_tools, c) for c in calls], reply, shown, sources)
    if error:
        verdict["passed"] = False
    return {"case": case["id"], "run": i, "secs": round(secs, 1), "error": error, **verdict,
            "counted": {k: after.get(k, 0) - counters.get(k, 0) for k in COUNTED if after.get(k, 0) - counters.get(k, 0)},
            "calls": [{"name": c["name"], "args": c["args"], "error": c["error"], "said": c["said"][:600]}
                      for c in calls],
            "dropped": dropped, "reply": reply[:1500]}

# ------------------------------------------------------------- the reports


def summarize(path: str) -> str:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    by_case = collections.defaultdict(list)
    for row in rows:
        by_case[row["case"]].append(row)
    lines = [f"{'case':<17}{'passed':>8}{'tool':>7}{'again':>7}{'secs':>7}  what went wrong"]
    for cid, runs in by_case.items():
        wrong = collections.Counter()
        for r in runs:
            if r.get("error"):
                wrong[r["error"][:60]] += 1
            if not r["right_tool"]:
                wrong["tools: " + (", ".join(c["name"] for c in r["calls"]) or "none")] += 1
            if r["unsourced"]:
                wrong["figures no tool gave: " + " ".join(r["unsourced"][:6])] += 1
            if r.get("sums"):
                wrong["sums no tool gave: " + " / ".join(r["sums"][:3])] += 1
            if r["missing"]:
                wrong["left out: " + ", ".join(r["missing"])] += 1
            if r.get("excuses"):
                wrong["excuses no tool gave: " + ", ".join(r["excuses"][:4])] += 1
            if r.get("invented"):
                wrong["sources no tool named: " + ", ".join(r["invented"][:4])] += 1
        n = len(runs)
        lines.append(f"{cid:<17}{sum(r['passed'] for r in runs):>4}/{n:<3}{sum(r['right_tool'] for r in runs):>4}/{n:<2}"
                     f"{sum(r['counted'].get(k, 0) for r in runs for k in AGAIN):>5}  "
                     f"{statistics.median(r['secs'] for r in runs):>6.1f}  "
                     + "; ".join(f"{w} (x{k})" if k > 1 else w for w, k in wrong.most_common(3)))
    total = len(rows)
    lines.append(f"\n{sum(r['passed'] for r in rows)}/{total} turns passed; asked again "
                 f"{sum(r['counted'].get(k, 0) for r in rows for k in AGAIN)} times.")
    return "\n".join(lines)


def inside(args) -> None:
    """The probe itself, in the copy."""
    tree = Path.cwd()
    # load_dotenv looks in every folder above too.
    found = next((p / ".env" for p in (tree, *tree.parents) if (p / ".env").exists()), None)
    if found:
        sys.exit(f"probe_tools: {found} would be read; it runs only where no .env is")
    host = args.host
    if args.fake:
        FAKE_STYLE.update(dict(pair.split("=", 1) for pair in args.fake_style.split(",") if "=" in pair))
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        Thread(target=server.serve_forever, daemon=True).start()
        host = f"http://127.0.0.1:{server.server_address[1]}"
    mf, gw2_tools, sand = setup(tree, host, args.model)
    wanted = [c for c in CASES if not args.cases or c["id"] in args.cases.split(",")]
    try:
        with open(args.out, "a", encoding="utf-8") as out:
            for case in wanted:
                for i in range(args.runs):
                    row = run_case(mf, gw2_tools, case, i)
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    print(f"{case['id']} {i + 1}/{args.runs}: {'passed' if row['passed'] else 'FAILED'} "
                          f"({row['secs']} s)", flush=True)
        if GW2_UNKNOWN:
            print("ArenaNet paths with no recorded answer:", ", ".join(sorted(GW2_UNKNOWN)), flush=True)
    finally:
        shutil.rmtree(sand, ignore_errors=True)


def copy_tracked(repo: Path, into: Path) -> None:
    """The brain's tracked files, as they are now (edits included), into
    `into`: not the desk's, and never a .env."""
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=repo, capture_output=True, check=True).stdout
    for rel in filter(None, listed.decode("utf-8").split("\0")):
        if rel.startswith("desktop/") or Path(rel).name.startswith(".env"):
            continue
        source = repo / rel
        if source.is_file():
            (into / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, into / rel)
    # This script, though not yet committed.
    (into / "scripts").mkdir(exist_ok=True)
    shutil.copy2(__file__, into / "scripts" / Path(__file__).name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=int, default=3, help="turns per case (3)")
    ap.add_argument("--cases", default="", help="case ids, by commas (all)")
    ap.add_argument("--model", default=None, help="an Ollama model in place of the brain's own")
    ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434")
    ap.add_argument("--out", default="probe_tools.jsonl", help="one line per turn, added to")
    ap.add_argument("--fake", action="store_true", help="a scripted model: no Ollama")
    ap.add_argument("--fake-style", default="", help="for --fake: case=lazy|liar|blurt, by commas")
    ap.add_argument("--summarize", metavar="JSONL", help="only the summary of an earlier run")
    ap.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.summarize:
        print(summarize(args.summarize))
        return
    if args.inside:
        inside(args)
        return
    args.out = str(Path(args.out).resolve())
    repo = Path(__file__).resolve().parents[1]
    copy = Path(tempfile.mkdtemp(prefix="probe-tree-"))
    try:
        copy_tracked(repo, copy)
        argv = ["--runs", str(args.runs), "--cases", args.cases, "--host", args.host, "--out", args.out,
                "--fake-style", args.fake_style, *(["--model", args.model] if args.model else []),
                *(["--fake"] if args.fake else []), "--inside"]
        before = Path(args.out).read_text(encoding="utf-8") if Path(args.out).exists() else ""
        code = subprocess.run([sys.executable, str(copy / "scripts" / "probe_tools.py"), *argv],
                              cwd=copy).returncode
        if code:
            sys.exit(code)
        added = Path(args.out).read_text(encoding="utf-8")[len(before):]
        if added.strip():
            part = copy / "this-run.jsonl"
            part.write_text(added, encoding="utf-8")
            print("\n" + summarize(str(part)))
    finally:
        shutil.rmtree(copy, ignore_errors=True)


if __name__ == "__main__":
    main()
