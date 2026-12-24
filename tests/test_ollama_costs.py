"""What scripts/ollama_costs.py makes of Ollama's logs (plan 26, E0).

The lines here are llama-server's own, of Ollama 0.40.25, with other numbers.
"""
import contextlib
import importlib.util
import io
import json
import pathlib
import sys
import tempfile
import unittest
from datetime import datetime
from unittest.mock import patch

REPO = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("ollama_costs", REPO / "scripts" / "ollama_costs.py")
costs = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"ollama_costs": costs}):      # dataclasses look their module up
    spec.loader.exec_module(costs)

GEMMA, LLAVA, EMBED = "a" * 64, "b" * 64, "c" * 64


def at(clock, day="23"):
    return f'[GIN] 2026/12/{day} - {clock} | 200 |       0s |       127.0.0.1 | GET      "/api/ps"'


def loading(model, context=32768, clock="10:00:00", took="4.27"):
    server = f"source=llama_server.go:1557 msg=\"llama-server started in {took} seconds\""
    return [
        f'time=2026-12-23T{clock}.416-06:00 level=INFO source=llama_server.go:580 msg="starting llama-server" '
        f'cmd="C:\\\\Ollama\\\\llama-server.exe --model C:\\\\models\\\\blobs\\\\sha256-{model} --port 62434 --host 127.0.0.1 '
        f'-c {context} -np 1 --log-verbosity 4 --spec-draft-model C:\\\\models\\\\blobs\\\\sha256-{"d" * 64} -b 1024"',
        # Once as it answers, and once more.
        f"time=2026-12-23T{clock}.900-06:00 level=INFO {server}",
        f"time=2026-12-23T{clock}.901-06:00 level=INFO {server}",
    ]


def prompt(task, asked, read=None, ms=1000.0, *, held=None, common=None, cache=None, afresh=False, checkpoints=(),
           wrote=(50, 500.0), context=32768):
    """The lines of one prompt, in the order they come."""
    out = []
    if common is not None:
        out.append(f"slot       select: id  0 | task -1 |  - checking sim = 0.500 ({common}/{asked}) > 0.100")
        out.append("slot       select: id  0 | task -1 | selected slot by LCP similarity, f_sim_best = 0.500 (> 0.100 thold), f_keep = 0.5")
    if held is not None:
        out.append(f"slot       select: id  0 | task -1 | selected slot by LRU, n_tokens = {held}, t_last = 12281693488")
    if cache is not None:
        out.append(f"srv        update:  - cache state: 9 prompts, {cache:.3f} MiB (limits: 8192.000 MiB, 32768 tokens, 43954 est)")
        out.append("srv  update_promp: prompt cache update took 250.00 ms")
    out.append(f"slot launch_slot_: id  0 | task {task} | processing task, is_child = 0")
    out.append(f"slot   operator(): id  0 | task {task} | new prompt, n_ctx_slot = {context}, n_keep = 4, task.n_tokens = {asked}")
    if afresh:
        out.append(f"slot   operator(): id  0 | task {task} | forcing full prompt re-processing due to lack of cache data (likely)")
    for nth, size in checkpoints:
        out.append(f"slot create_check: id  0 | task {task} | created context checkpoint {nth} of 32 (pos_min = 0, pos_max = 9, "
                   f"n_tokens = 10, size = {size:.3f} MiB)")
    if read is not None:
        out.append(f"slot print_timing: id  0 | task {task} | prompt eval time = {ms:10.2f} ms / {read:5d} tokens (    0.32 ms per token)")
        out.append(f"slot print_timing: id  0 | task {task} |        eval time = {wrote[1]:10.2f} ms / {wrote[0]:5d} tokens (   11.92 ms per token)")
    ended = asked + (wrote[0] if read is not None else 0)
    out.append(f"slot      release: id  0 | task {task} | stop processing: n_tokens = {ended}, truncated = 0")
    return out


def read(*parts, since=None):
    lines = [line for part in parts for line in ([part] if isinstance(part, str) else part)]
    return costs.read_log(lines, since)


def said(loads, name="him"):
    return "\n".join(costs.report(loads, name))


class WhatAPromptCost(unittest.TestCase):
    def test_what_was_held_and_what_was_read(self):
        log = read(loading(GEMMA), prompt(0, 12_000, 12_000, 4000, held=0, afresh=True), prompt(7, 12_500, 500, 200, common=12_000))
        load, = log.loads
        self.assertEqual([(p.asked, p.read, p.ms, p.afresh) for p in load.prompts], [(12_000, 12_000, 4000, True), (12_500, 500, 200, False)])
        words = said([load])
        self.assertIn("prompts       2, 24,500 tokens: 12,500 read, the rest (49%) still held", words)
        self.assertIn("loaded        once, in 4.3 s", words)
        self.assertIn("reading       4 s", words)
        self.assertIn("writing       1 s, 100 tokens", words)
        self.assertIn("long ones     1 with 4,000 tokens or more to read, 1 of them from the start: 4 s in all", words)
        self.assertIn("each          12,000 tokens in 4.00 s, 3,000 a second (medians)", words)
        self.assertNotIn("slow ones", words)

    def test_a_long_one_is_by_what_was_read_not_asked(self):
        log = read(loading(GEMMA), prompt(0, 3_999, 3_999, held=0), prompt(5, 12_000, 3_999, common=3_999))
        self.assertNotIn("long ones", said(log.loads))
        log = read(loading(GEMMA), prompt(0, 4_000, 4_000, held=0))
        self.assertIn("long ones     1 with", said(log.loads))

    def test_slow_ones_are_left_out_of_the_medians(self):
        usual = [prompt(n * 10, size, size, ms, held=0 if n == 0 else 9_050)
                 for n, (size, ms) in enumerate(((9_000, 3000), (9_000, 3600), (9_000, 2900), (9_100, 6000), (9_100, 8900)))]
        slow = [prompt(50 + n * 10, 12_000, 12_000, 40_000, held=9_050 if n == 0 else 12_050) for n in range(2)]
        # A short one's speed is none to go by.
        short = [prompt(70 + n * 10, 12_100, 100, 1, common=12_000) for n in range(9)]
        words = said(read(loading(GEMMA), *usual, *slow, *short).loads)
        # Half as fast isn't slow, nor is a third and a little.
        self.assertIn("each          9,000 tokens in 3.60 s, 2,500 a second (medians)", words)
        self.assertIn("slow ones     2 of them, in no median here: 80 s", words)

    def test_the_usual_speed_is_that_of_all_the_logs(self):
        well = [prompt(n * 10, 9_000, 9_000, 3000, held=0 if n == 0 else 9_050) for n in range(3)]
        slow = [prompt(40 + n * 10, 9_000, 9_000, 30_000, held=9_050) for n in range(5)]
        log = read(loading(GEMMA), *well, at("12:00:00"), *slow, since=datetime(2026, 12, 23, 11))
        words = said(log.loads)
        self.assertIn("long ones     5 with", words)
        self.assertIn("slow ones     5 of them, in no median here: 150 s", words)
        self.assertNotIn("each  ", words)

    def test_a_load_that_was_cut_off_is_not_one(self):
        cut = loading(GEMMA)[:1]
        self.assertIn("loaded        once, in 4.3 s", said(read(cut, loading(GEMMA)).loads))
        self.assertNotIn("loaded", said(read(cut).loads))

    def test_an_embedders_are_counted_with_no_times(self):
        words = said(read(loading(EMBED, 512), prompt(0, 21, context=512), prompt(2, 30, context=512)).loads)
        self.assertIn("prompts       2, 51 tokens", words)
        self.assertNotIn("read", words.replace("ready", ""))

    def test_the_time_spent_on_the_prompt_cache(self):
        words = said(read(loading(GEMMA), prompt(0, 100, 100, held=0, cache=0), prompt(3, 100, 1, common=100),
                          prompt(6, 90, 90, held=150, cache=900)).loads)
        self.assertIn("prompt cache  seen to 2 times, 0.5 s", words)


class WhoseItIs(unittest.TestCase):
    """The log doesn't say which model a prompt is for."""

    def test_two_with_one_context_loaded_together(self):
        """Gemma 4 stays as llava is loaded beside it, and goes on (20 December)."""
        log = read(loading(GEMMA), prompt(0, 1_816, 1_816, held=0), loading(LLAVA), prompt(0, 9, 9, held=0),
                   # Each has come to a task 0. Only one of them holds so much.
                   prompt(4, 1_816, 1, common=1_816), prompt(9, 5_000, 5_000, held=1_866), prompt(3, 40, 40, held=59))
        gemma, llava = log.loads
        self.assertEqual([p.asked for p in gemma.prompts], [1_816, 1_816, 5_000])
        self.assertEqual([p.asked for p in llava.prompts], [9, 40])

    def two(self, *prompts, first=100, second=100):
        """What each has of `prompts`, once the first loaded has come to task
        50 and the second to 10, and they hold so many tokens."""
        log = read(loading(GEMMA), prompt(0, 1, 1), prompt(50, first, first, wrote=(0, 0)), loading(LLAVA), prompt(0, 1, 1, held=0),
                   prompt(10, second, second, held=51, wrote=(0, 0)), *prompts)
        return [[p.asked for p in load.prompts[2:]] for load in log.loads]

    def test_a_task_it_has_been_past_is_not_its_own(self):
        newest_at_90 = prompt(90, 100, 100, held=100, wrote=(0, 0))
        for task in (60, 90):
            self.assertEqual(self.two(newest_at_90, prompt(task, 7, 7, held=100)), [[7], [100]])
        self.assertEqual(self.two(newest_at_90, prompt(91, 7, 7, held=100)), [[], [100, 7]])

    def test_it_is_the_one_that_holds_as_much(self):
        self.assertEqual(self.two(prompt(60, 7, 7, held=300), first=300), [[7], []])
        self.assertEqual(self.two(prompt(60, 7, 7, held=300), second=300), [[], [7]])

    def test_it_holds_what_they_have_in_common_at_least(self):
        self.assertEqual(self.two(prompt(60, 7, 7, common=300), first=300), [[7], []])
        self.assertEqual(self.two(prompt(60, 7, 7, common=300), first=299, second=300), [[], [7]])

    def test_of_two_that_would_do_the_newest(self):
        self.assertEqual(self.two(prompt(60, 7, 7, held=100)), [[], [7]])

    def test_what_was_said_of_one_prompt_is_not_said_of_the_next(self):
        self.assertEqual(self.two(prompt(60, 7, 7, held=300, wrote=(0, 0)), prompt(70, 8, 8, common=100), first=300), [[7], [8]])

    def test_where_none_would_do_it_is_somebodys(self):
        self.assertEqual(self.two(prompt(60, 7, 7, held=999)), [[], [7]])
        self.assertEqual(self.two(prompt(5, 7, 7, held=100)), [[], [7]])

    def test_a_context_it_does_not_have_is_not_its_own(self):
        log = read(loading(GEMMA), loading(EMBED, 512), prompt(0, 7, 7), prompt(0, 8, context=512), prompt(3, 9, 9, context=4096))
        self.assertEqual([[p.asked for p in load.prompts] for load in log.loads], [[7], [8]])

    def test_one_that_was_cleared_holds_nothing(self):
        cleared = "slot prompt_clear: id  0 | task 50 | clearing prompt with 100 tokens"
        log = read(loading(GEMMA), prompt(50, 100, 100, wrote=(0, 0)), cleared)
        self.assertEqual(log.loads[0].holds, 0)

    def test_the_embedders_tasks_are_numbered_the_same(self):
        log = read(loading(GEMMA), prompt(0, 100, 100, held=0), loading(EMBED, 512), prompt(0, 21, context=512),
                   prompt(2, 200, 100, common=100), prompt(2, 22, context=512))
        gemma, embed = log.loads
        self.assertEqual([(p.asked, p.read) for p in gemma.prompts], [(100, 100), (200, 100)])
        self.assertEqual([p.asked for p in embed.prompts], [21, 22])

    def test_loaded_again_it_begins_anew(self):
        log = read(loading(GEMMA), prompt(0, 100, 100, held=0, checkpoints=[(1, 300)]), loading(GEMMA, took="9.00"), prompt(0, 50, 50, held=0))
        first, second = log.loads
        self.assertEqual((first.took_s, second.took_s), (4.27, 9.0))
        self.assertEqual((len(first.prompts), len(second.prompts)), (1, 1))
        self.assertEqual(second.most.total, 0)
        # The first is gone, and no more of them are its.
        log = read(loading(GEMMA), prompt(0, 100, 100, wrote=(0, 0)), loading(GEMMA), prompt(0, 1, 1), prompt(3, 7, 7, held=100))
        self.assertEqual([len(load.prompts) for load in log.loads], [1, 2])
        self.assertIn("loaded        2 times, in 6.6 s", said([first, second]))

    def test_a_context_shared_by_several_slots(self):
        """OLLAMA_NUM_PARALLEL: -c is all of them, and a prompt's is one's."""
        lines = [line.replace("-np 1", "-np 4") for line in loading(GEMMA, 32768)]
        self.assertEqual(read(lines, prompt(0, 10, 10, context=8192)).loads[0].prompts[0].asked, 10)


class WhatItHolds(unittest.TestCase):
    def test_checkpoints_and_the_cache_at_one_moment(self):
        log = read(at("16:55:00"), loading(GEMMA, clock="16:55:10"),
                   prompt(0, 9_000, 9_000, held=0, cache=0, checkpoints=[(1, 256), (2, 320)]), at("17:01:07"),
                   prompt(5, 8_000, 8_000, held=9_050, cache=4096, checkpoints=[(1, 320)]), at("17:09:00"))
        most = log.loads[0].most
        # The old prompt's two are there still, as its copy is put by.
        self.assertEqual((most.checkpoints, most.cache, most.total, most.count, most.when), (576, 4096, 4672, 2, "23 Dec 17:01"))
        self.assertIn("RAM, at most  4.6 GiB at one moment (23 Dec 17:01): 0.6 in 2 checkpoints (of 32), 4.0 in the prompt cache (of 8.0)",
                      said(log.loads))

    def test_the_most_is_kept_as_it_falls(self):
        log = read(loading(GEMMA), prompt(0, 100, 100, held=0, cache=8000), prompt(4, 100, 100, held=150, cache=4793))
        self.assertEqual(log.loads[0].most.cache, 8000)

    def test_those_that_came_back_with_a_prompt_are_counted(self):
        log = read(loading(GEMMA), prompt(0, 100, 100, held=0, checkpoints=[(9, 320)]))
        self.assertEqual((log.loads[0].most.checkpoints, log.loads[0].most.count), (9 * 320, 9))

    def test_the_oldest_are_there_still_as_the_nth_is_made_again(self):
        load = costs.Load("him", 1, None)
        for nth, size in ((1, 100), (2, 200), (3, 300), (2, 50)):
            load.checkpoint(nth, size)
        self.assertEqual(load.sizes, [100, 50])
        load.checkpoint(1, 70)
        self.assertEqual(load.sizes, [70])

    def test_the_oldest_makes_room_where_it_has_as_many_as_it_may(self):
        made = prompt(0, 9_000, 9_000, held=0, checkpoints=[(1, 1), (2, 320), (3, 300), (3, 310)])
        fourth = next(i for i, line in enumerate(made) if "size = 310" in line)
        made.insert(fourth, "slot create_check: id  0 | task 0 | erasing old context checkpoint (pos_min = 0, pos_max = 9, n_tokens = 10, size = 1.000 MiB)")
        self.assertEqual(read(loading(GEMMA), made).loads[0].sizes, [320, 300, 310])

    def test_the_worst_of_its_loads(self):
        once = [prompt(0, 100, 100, held=0, cache=mib) for mib in (1024, 3072, 2048)]
        self.assertIn("at most  3.0 GiB", said(read(*(part for lines in once for part in (loading(GEMMA), lines))).loads))

    def test_a_model_with_no_checkpoints(self):
        words = said(read(loading(GEMMA), prompt(0, 100, 100, held=0, cache=1024)).loads)
        self.assertIn("GiB at one moment (23 Dec 10:00): 1.0 in the prompt cache (of 8.0)", words)
        self.assertNotIn("checkpoint", words)


class Since(unittest.TestCase):
    PARTS = (loading(GEMMA), at("10:01:00"), prompt(0, 9_000, 9_000, held=0, checkpoints=[(1, 320)]), at("12:00:00"),
             prompt(5, 100, 100, held=9_050, cache=2048))

    def test_only_what_came_after(self):
        log = read(*self.PARTS, since=datetime(2026, 12, 23, 12))
        load, = log.loads
        self.assertEqual([p.asked for p in load.prompts], [100])
        self.assertEqual((load.counted, load.wrote, load.cached), (False, 50, 1))
        self.assertNotIn("loaded", said([load]))
        self.assertEqual(log.first, datetime(2026, 12, 23, 12))
        # What it held already is held still.
        self.assertEqual(load.most.total, 2048 + 320)

    def test_one_not_used_since_is_no_part_of_it(self):
        self.assertFalse(read(*self.PARTS, since=datetime(2026, 12, 24)).loads[0].used)

    def test_all_of_it(self):
        log = read(*self.PARTS)
        self.assertEqual((len(log.loads[0].prompts), log.loads[0].wrote), (2, 100))
        self.assertEqual((log.first, log.last), (datetime(2026, 12, 23, 10), datetime(2026, 12, 23, 12)))

    def test_what_it_held_before_and_no_longer_is_not_the_most(self):
        log = read(loading(GEMMA), prompt(0, 9_000, 9_000, held=0, checkpoints=[(1, 320), (2, 320), (3, 320)]), at("12:00:00"),
                   prompt(5, 100, 100, held=9_050, checkpoints=[(1, 80)]), prompt(9, 100, 100, common=100), since=datetime(2026, 12, 23, 11))
        self.assertEqual(log.loads[0].most.total, 960)
        log = read(loading(GEMMA), prompt(0, 9_000, 9_000, held=0, checkpoints=[(1, 320), (2, 320), (1, 80)]), at("12:00:00"),
                   prompt(9, 100, 100, common=100), since=datetime(2026, 12, 23, 11))
        self.assertEqual(log.loads[0].most.total, 80)


class Run(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = pathlib.Path(folder.name)
        env = patch.dict("os.environ", {"OLLAMA_MODELS": str(self.tmp / "models"), "LOCALAPPDATA": str(self.tmp)})
        env.start()
        self.addCleanup(env.stop)
        for where in (patch.object(costs.sys, "platform", "win32"),):
            where.start()
            self.addCleanup(where.stop)
        (self.tmp / "Ollama").mkdir()

    def write(self, name, *parts):
        path = self.tmp / "Ollama" / name
        path.write_text("\n".join(line for part in parts for line in ([part] if isinstance(part, str) else part)), encoding="utf-8")
        return str(path)

    def called(self, name, digest, root="manifests-v2/ollama.com/library", kind="application/vnd.ollama.image.model"):
        path = self.tmp / "models" / root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.projector", "digest": "sha256:" + "e" * 64},
                                               {"mediaType": kind, "digest": f"sha256:{digest}"}]}), encoding="utf-8")

    def run_it(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = costs.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_every_log_and_each_model_by_its_names(self):
        self.called("gemma4-fritz/latest", GEMMA)
        self.called("gemma4/12b", GEMMA, root="manifests/registry.ollama.ai/library")
        self.called("gemma4-other/latest", GEMMA)
        self.called("a-gemma/latest", GEMMA)
        self.called("own/latest", LLAVA, root="manifests-v2/ollama.com/somebody")
        (self.tmp / "models" / "manifests" / "odd").write_text("[]")
        self.called("adapter/latest", GEMMA, kind="application/vnd.ollama.image.adapter")
        self.write("server-1.log", loading(LLAVA, clock="09:00:00"), prompt(0, 9, 9, 50, held=0))
        self.write("server.log", loading(GEMMA), prompt(0, 9_000, 9_000, 3000, held=0), loading(EMBED, 512), prompt(0, 7, context=512))
        self.write("app.log", "not one of them")
        code, out, err = self.run_it()
        self.assertEqual((code, err), (0, ""))
        heads = [line for line in out.splitlines() if ", with a context of" in line]
        # The costliest first; one Ollama has no name for by its file's.
        self.assertEqual(heads, ["a-gemma, gemma4-fritz, gemma4-other, gemma4:12b, with a context of 32,768 tokens",
                                 "somebody/own, with a context of 32,768 tokens", f"{EMBED[:12]}, with a context of 512 tokens"])
        self.assertTrue(out.startswith("Ollama's logs, 23 Dec 2026 09:00 to 23 Dec 2026 10:00\n"))

    def test_the_oldest_log_first(self):
        for name in ("server.log", "server-10.log", "server-2.log", "server-1.log", "server-x.log", "server-3.log.old", "server-3.log2.log"):
            self.write(name)
        self.assertEqual([path.name for path in costs.logs_here()], ["server-10.log", "server-2.log", "server-1.log", "server.log"])

    def test_each_load_by_itself(self):
        self.write("server.log", loading(GEMMA), prompt(0, 10, 10, held=0), loading(GEMMA, clock="11:30:00"), prompt(0, 20, 20, held=0))
        self.assertNotIn("11:30", self.run_it()[1].split("\n", 1)[1])
        out = self.run_it("--loads")[1]
        self.assertIn("    23 Dec 10:00\n      loaded        once", out)
        self.assertIn("    23 Dec 11:30\n      loaded        once", out)

    def test_a_slow_spell_is_told_by_the_other_logs(self):
        self.write("server-1.log", loading(GEMMA, clock="09:00:00"), prompt(0, 9_000, 9_000, 3000, held=0))
        self.write("server.log", loading(GEMMA), prompt(0, 9_000, 9_000, 30_000, held=0),
                   loading(GEMMA, clock="11:00:00"), prompt(0, 9_000, 9_000, 30_000, held=0))
        out = self.run_it("--since", "2026-12-23T09:30", "--loads")[1]
        self.assertIn("\n  slow ones     2 of them", out)
        self.assertEqual(out.count("      slow ones     1 of them"), 2)
        self.assertNotIn("each  ", out)

    def test_nothing_of_the_log_itself_is_shown(self):
        """At its most talkative (OLLAMA_DEBUG) Ollama logs the prompts."""
        self.write("server.log", loading(GEMMA), 'time=2026-12-23T10:00:05.000-06:00 level=DEBUG msg="chat request" prompt="my secret"',
                   "slot | my secret prompt", prompt(0, 10, 10, held=0))
        code, out, err = self.run_it("--loads")
        self.assertEqual(code, 0)
        self.assertNotIn("secret", out + err)

    def test_what_it_cannot_do_it_says(self):
        code, out, err = self.run_it()
        self.assertEqual((code, out), (1, ""))
        self.assertIn("no logs here", err)
        old = self.write("server.log", 'time=2026-12-23T10:00:05.000-06:00 level=INFO msg="starting runner"')
        code, out, err = self.run_it()
        self.assertEqual((code, out), (1, ""))
        self.assertIn("made for Ollama 0.40", err)
        self.write("server.log", loading(GEMMA), prompt(0, 10, 10, held=0))
        code, out, err = self.run_it("--since", "2026-12-24")
        self.assertEqual((code, out, err), (1, "", "No model was used in that time.\n"))
        self.assertEqual(self.run_it("--since", "2026-12-23T09:00", old)[0], 0)
        self.assertEqual(self.run_it(str(self.tmp / "none.log"))[0], 1)


if __name__ == "__main__":
    unittest.main()
