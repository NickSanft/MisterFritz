"""What the models cost this PC, from Ollama's own logs.

Ollama's model server (llama.cpp's llama-server) writes down how much of each
prompt it still held, how long it took over the rest, and what it keeps in the
PC's RAM to go back to. This adds that up for each model (plan 26, E0), so a
change meant to make Fritz lighter can be held to a figure:

    python scripts/ollama_costs.py                          every log Ollama kept
    python scripts/ollama_costs.py --since 2026-12-24T09:30 only what came after
    python scripts/ollama_costs.py --loads                  each load by itself too
    python scripts/ollama_costs.py server.log               a log somewhere else

For each model:

- loaded: how many times, and how long it took;
- prompts: their tokens, and how many of those had to be read. The rest were
  still held from a prompt before it;
- long ones: the prompts of which LONG tokens or more were read, which are
  what somebody waits for; and how many of them the server says it read again
  from the start, for want of anything to go back to;
- slow ones: those of them read at under a third of the model's usual speed in
  all of the logs, as the graphics card has slow spells and a model's first
  long prompt takes longer. They say nothing of Fritz, so the medians leave
  them out;
- prompt cache: how often a prompt was put by or looked for there, and the
  time that took, which is waited for as well;
- RAM: the most the checkpoints and the prompt cache held at one moment, and
  the most each may. By the server's own count: desktop/scripts/memory.ps1
  has what Windows says of the process.

It only reads, asks Ollama nothing, and prints counts, times and the models'
names: never a line of the log. Most lines there have no time of their own, so
a prompt's is the last one written before it, a minute off at the most while
Fritz runs. The lines are llama-server's and no promise of Ollama's: made for
0.40, and it says so where it finds none of them.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# A prompt is a long one if this many of its tokens were read: his own are
# 10,000 and more, and what picks memories out of a turn a few hundred.
LONG = 4_000
# Of the usual speed: under this, a prompt is a slow one.
SLOW = 1 / 3

_STAMP = re.compile(r"^time=(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)|^\[GIN\] (\d{4})/(\d\d)/(\d\d) - (\d\d:\d\d:\d\d)")
_LOADING = re.compile(r'msg="starting llama-server".*?--model .*?sha256-([0-9a-f]{12})[0-9a-f]*.*? -c (\d+)(?:.*? -np (\d+))?')
_LOADED = re.compile(r'msg="llama-server started in ([\d.]+) seconds"')
_HELD = re.compile(r"selected slot by LRU, n_tokens = (\d+)")
_COMMON = re.compile(r"checking sim = [\d.]+ \((\d+)/")
_ENDED = re.compile(r"task (\d+) \| stop processing: n_tokens = (\d+)")
_CLEARED = re.compile(r"task (\d+) \| clearing prompt with")
_PROMPT = re.compile(r"task (\d+) \| new prompt, n_ctx_slot = (\d+),.*task\.n_tokens = (\d+)")
_AFRESH = re.compile(r"task (\d+) \| forcing full prompt re-processing")
_DROPPED = re.compile(r"task (\d+) \| erasing old context checkpoint")
_CHECKPOINT = re.compile(r"task (\d+) \| created context checkpoint (\d+) of (\d+) .*size = ([\d.]+) MiB")
_CACHE = re.compile(r"cache state: \d+ prompts, ([\d.]+) MiB \(limits: ([\d.]+) MiB")
_CACHED = re.compile(r"prompt cache update took ([\d.]+) ms")
_READ = re.compile(r"task (\d+) \| prompt eval time = +([\d.]+) ms / +(\d+) tokens")
_WROTE = re.compile(r"task (\d+) \| +eval time = +([\d.]+) ms / +(\d+) tokens")


@dataclass
class Prompt:
    asked: int
    read: int = 0
    ms: float = 0.0
    afresh: bool = False


@dataclass
class Held:
    """RAM at one moment, in MiB."""
    total: float = 0.0
    checkpoints: float = 0.0
    cache: float = 0.0
    count: int = 0
    when: str = ""


@dataclass
class Load:
    """One llama-server process, from its start to the next with its model."""
    model: str                      # the first of its file's hash
    context: int
    began: datetime | None
    took_s: float = 0.0
    counted: bool = False           # it was loaded within the time asked for
    prompts: list[Prompt] = field(default_factory=list)
    speeds: list[float] = field(default_factory=list)       # of its long prompts, whenever they came
    wrote: int = 0
    wrote_ms: float = 0.0
    cached: int = 0
    cached_ms: float = 0.0
    most: Held = field(default_factory=Held)
    checkpoints_may: int = 0
    cache_may: float = 0.0
    # As it stands: its last task, the tokens of the prompt it holds, and the
    # size of each checkpoint and of the cache.
    task: int = -1
    holds: int = 0
    sizes: list[float] = field(default_factory=list)
    cache: float = 0.0

    @property
    def used(self) -> bool:
        return bool(self.counted or self.prompts)

    def checkpoint(self, nth: int, size: float) -> None:
        """Its `nth` is made: the oldest before it are there still, and any
        past them are gone. Some of those may never have been seen made (they
        came back with a prompt out of the cache): they are taken to be as
        large as this one."""
        kept = self.sizes[:nth - 1]
        self.sizes = [size] * (nth - 1 - len(kept)) + kept + [size]

    def look(self, when: datetime | None) -> None:
        held = sum(self.sizes)
        now = Held(held + self.cache, held, self.cache, len(self.sizes), f"{when:%d %b %H:%M}" if when else "")
        self.most = max(self.most, now, key=lambda h: h.total)


class Log:
    """The loads in one log, which Ollama begins anew each time it starts."""

    def __init__(self, since: datetime | None = None):
        self.since = since
        self.loads: list[Load] = []
        self.first: datetime | None = None
        self.last: datetime | None = None
        self._now: datetime | None = None
        self._running: list[Load] = []          # one a model, the newest at the end
        self._tasks: dict[int, tuple[Load, Prompt]] = {}
        self._before: dict[str, tuple] = {}     # what is said of a prompt before it is named

    @property
    def _counts(self) -> bool:
        return self.since is None or (self._now is not None and self._now >= self.since)

    def line(self, line: str) -> None:
        if stamp := _STAMP.match(line):
            self._now = datetime.fromisoformat(stamp[1] or f"{stamp[2]}-{stamp[3]}-{stamp[4]}T{stamp[5]}")
            if self._counts:
                self.first, self.last = self.first or self._now, self._now
        if "llama-server" in line:
            self._server(line)
        elif line.startswith(("slot", "srv")):
            self._work(line)

    def _server(self, line: str) -> None:
        if m := _LOADING.search(line):
            load = Load(m[1], int(m[2]) // int(m[3] or 1), self._now, counted=self._counts)
            self.loads.append(load)
            self._running = [other for other in self._running if other.model != load.model] + [load]
        elif (m := _LOADED.search(line)) and self.loads:
            self.loads[-1].took_s = float(m[1])         # said twice of a load

    def _work(self, line: str) -> None:
        if m := _HELD.search(line):
            self._before["held"] = (int(m[1]),)
        elif m := _COMMON.search(line):
            self._before["common"] = (int(m[1]),)
        elif m := _CACHE.search(line):
            self._before["cache"] = float(m[1]), float(m[2])
        elif m := _CACHED.search(line):
            self._before["cached"] = (float(m[1]),)
        elif m := _PROMPT.search(line):
            self._prompt(int(m[1]), int(m[2]), int(m[3]))
        elif m := _AFRESH.search(line):
            if task := self._tasks.get(int(m[1])):
                task[1].afresh = True
        elif m := _DROPPED.search(line):        # it has as many as it may: the oldest makes room
            if task := self._tasks.get(int(m[1])):
                del task[0].sizes[:1]
        elif m := _CHECKPOINT.search(line):
            if task := self._tasks.get(int(m[1])):
                task[0].checkpoints_may = int(m[3])
                task[0].checkpoint(int(m[2]), float(m[4]))
                if self._counts:
                    task[0].look(self._now)
        elif m := _READ.search(line):
            if task := self._tasks.get(int(m[1])):
                task[1].ms, task[1].read = float(m[2]), int(m[3])
                if task[1].read >= LONG and task[1].ms:
                    task[0].speeds.append(task[1].read / task[1].ms)
        elif m := _WROTE.search(line):
            if self._counts and (task := self._tasks.get(int(m[1]))):
                task[0].wrote_ms += float(m[2])
                task[0].wrote += int(m[3])
        elif (m := _ENDED.search(line)) and (task := self._tasks.get(int(m[1]))):
            task[0].holds = int(m[2])
        elif (m := _CLEARED.search(line)) and (task := self._tasks.get(int(m[1]))):
            task[0].holds = 0

    def _whose(self, task: int, context: int) -> Load | None:
        """The model a prompt is for. Its line has the context alone, and
        several models can have the same and be loaded together, each with
        tasks numbered from 0. So it is one that had not come to this task yet
        and holds what was just said of it: the newest, if there are two."""
        rest = [load for load in reversed(self._running) if load.context == context]
        early = [load for load in rest if load.task < task] or rest
        held, common = self._before.get("held"), self._before.get("common", (0,))
        fits = [load for load in early if (held is None or load.holds == held[0]) and load.holds >= common[0]]
        return next(iter(fits or early), None)

    def _prompt(self, task: int, context: int, asked: int) -> None:
        load, before = self._whose(task, context), self._before
        self._before = {}
        if load is None:
            return
        load.task = task
        prompt = Prompt(asked)
        self._tasks[task] = load, prompt
        if "cache" in before:
            load.cache, load.cache_may = before["cache"]
        if self._counts:
            load.prompts.append(prompt)
            if "cached" in before:
                load.cached += 1
                load.cached_ms += before["cached"][0]
            load.look(self._now)


def read_log(lines, since: datetime | None = None) -> Log:
    log = Log(since)
    for line in lines:
        log.line(line)
    return log


# ---------------------------------------------------------------- the report

def _gib(mib: float) -> str:
    return f"{mib / 1024:.1f}"


def _times(count: int) -> str:
    return "once" if count == 1 else f"{count:,} times"


def report(loads: list[Load], name: str, speeds: list[float] | None = None) -> list[str]:
    """What `loads`, all of one model, cost: a line for each thing. `speeds`
    are those of all its long prompts, by which one is slow: in a short time
    most can be."""
    out = [name]

    def say(what: str, words: str) -> None:
        out.append(f"  {what:<13} {words}")

    begun = [load for load in loads if load.counted and load.took_s]        # not one cut off
    if begun:
        say("loaded", f"{_times(len(begun))}, in {statistics.median(load.took_s for load in begun):.1f} s")
    prompts = [p for load in loads for p in load.prompts]
    timed = [p for p in prompts if p.ms]        # an embedder's aren't, nor one stopped while it was read
    if prompts and not timed:
        say("prompts", f"{len(prompts):,}, {sum(p.asked for p in prompts):,} tokens")
    if timed:
        asked, read = sum(p.asked for p in timed), sum(p.read for p in timed)
        say("prompts", f"{len(prompts):,}, {asked:,} tokens: {read:,} read, the rest ({1 - read / asked:.0%}) still held")
        say("reading", f"{sum(p.ms for p in timed) / 1000:,.0f} s")
    if long := [p for p in timed if p.read >= LONG]:
        speeds = sorted(speeds or [speed for load in loads for speed in load.speeds], reverse=True)
        usual = speeds[len(speeds) // 4]        # not the median: half of a few can be slow
        well = [p for p in long if p.read / p.ms >= usual * SLOW]
        slow = [p for p in long if p.read / p.ms < usual * SLOW]
        say("long ones", f"{len(long):,} with {LONG:,} tokens or more to read, {sum(p.afresh for p in long):,} of them from the start: "
                         f"{sum(p.ms for p in long) / 1000:,.0f} s in all")
        if well:
            say("each", f"{statistics.median(p.read for p in well):,.0f} tokens in {statistics.median(p.ms for p in well) / 1000:.2f} s, "
                        f"{statistics.median(p.read / p.ms for p in well) * 1000:,.0f} a second (medians)")
        if slow:
            say("slow ones", f"{len(slow):,} of them, in no median here: {sum(p.ms for p in slow) / 1000:,.0f} s")
    if wrote := sum(load.wrote for load in loads):
        say("writing", f"{sum(load.wrote_ms for load in loads) / 1000:,.0f} s, {wrote:,} tokens")
    if cached := sum(load.cached for load in loads):
        say("prompt cache", f"seen to {_times(cached)}, {sum(load.cached_ms for load in loads) / 1000:.1f} s")
    worst = max(loads, key=lambda load: load.most.total)
    if worst.most.total:
        most = worst.most
        checkpoints = f"{_gib(most.checkpoints)} in {most.count} checkpoints (of {worst.checkpoints_may}), " if most.count else ""
        say("RAM, at most", f"{_gib(most.total)} GiB at one moment ({most.when}): {checkpoints}"
                            f"{_gib(most.cache)} in the prompt cache (of {_gib(worst.cache_may)})")
    return out


def names(models: Path) -> dict[str, str]:
    """What Ollama calls each model file, by the first of its hash. One file
    can have several names: his own gemma4-fritz is gemma4:12b's."""
    found: dict[str, set[str]] = {}
    for path in models.glob("manifests*/**/*"):
        try:
            layers = json.loads(path.read_text(encoding="utf-8"))["layers"]
            digests = [layer["digest"] for layer in layers if layer["mediaType"].endswith("image.model")]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue        # a folder, or nothing of the kind
        *_, owner, model, tag = path.parts
        name = (model if owner == "library" else f"{owner}/{model}") + ("" if tag == "latest" else f":{tag}")
        for digest in digests:
            found.setdefault(digest.removeprefix("sha256:")[:12], set()).add(name)
    return {digest: ", ".join(sorted(called)) for digest, called in found.items()}


def logs_here() -> list[Path]:
    """The logs Ollama keeps, oldest first: server-5.log to server-1.log, and
    server.log, which it is writing."""
    if sys.platform == "win32":
        folder = Path(os.environ.get("LOCALAPPDATA", "")) / "Ollama"
    else:
        folder = Path.home() / ".ollama" / "logs"
    numbered = [(int(m[1] or 0), path) for path in folder.glob("server*.log")
                if (m := re.fullmatch(r"server(?:-(\d+))?\.log", path.name))]
    return [path for _, path in sorted(numbered, reverse=True)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="*", type=Path, help="the logs to read (default: those Ollama keeps)")
    parser.add_argument("--since", type=datetime.fromisoformat, metavar="WHEN",
                        help="count only what came after: 2026-12-24, or 2026-12-24T09:30")
    parser.add_argument("--loads", action="store_true", help="each time a model was loaded, by itself, too")
    args = parser.parse_args(argv)
    paths = args.logs or logs_here()
    if not paths:
        print("Ollama has no logs here. Name one: python scripts/ollama_costs.py server.log", file=sys.stderr)
        return 1
    read = []
    for path in paths:
        try:
            with open(path, encoding="utf-8", errors="replace") as lines:
                read.append(read_log(lines, args.since))
        except OSError as e:
            print(f"{path} can't be read: {e.strerror}", file=sys.stderr)
            return 1
    times = [when for log in read for when in (log.first, log.last) if when]
    loads = [load for log in read for load in log.loads if load.used]
    if not loads:
        print("No model was used in that time." if args.since and any(log.loads for log in read) else
              "Nothing in there is a line of llama-server's that this knows. This was made for Ollama 0.40.", file=sys.stderr)
        return 1
    print(f"Ollama's logs, {min(times):%d %b %Y %H:%M} to {max(times):%d %b %Y %H:%M}")
    called = names(Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models"))
    speeds: dict[tuple[str, int], list[float]] = {}
    for load in (load for log in read for load in log.loads):
        speeds.setdefault((load.model, load.context), []).extend(load.speeds)
    by_model: dict[tuple[str, int], list[Load]] = {}
    for load in loads:
        by_model.setdefault((load.model, load.context), []).append(load)
    # The one that took longest over its prompts first.
    for (model, context), theirs in sorted(by_model.items(), key=lambda kv: -sum(p.ms for load in kv[1] for p in load.prompts)):
        name = f"{called.get(model, model)}, with a context of {context:,} tokens"
        print("\n" + "\n".join(report(theirs, name, speeds[model, context])))
        if args.loads and len(theirs) > 1:
            for load in theirs:
                print("\n".join(f"    {line}" for line in report([load], f"{load.began:%d %b %H:%M}" if load.began else "?",
                                                                      speeds[model, context])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
