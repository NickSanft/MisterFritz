/**
 * What he does and when (plans/18-fritz-model.md, M4 to M6): the director
 * by itself, then each act's file on his own body, seen as the page sees him.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { ACTS, ACT_NAMES, WATCHED_S, Director, GREET_EVENT, HABITS, HABIT_S, SPARE, workOf, type ActName, type Standing } from "./acts";
import { MOOD_NAME_VALUES, TOOL_ACT_VALUES, type MoodName } from "../shared/protocol";
import { clipFor, clipsFor, readClip } from "./clipFiles";
import { HEADROOM, MARGIN, frameSpan, roomBeside } from "./framing";
import { FOV } from "./stage";
import { asVrm0, fritzBytes, glbOf, glbParts, placeholderBytes, standInForImages } from "./testModels";
import type { VrmActor } from "./VrmActor";
import { loadAs } from "./wear";
import fixture from "./wire.fixture.json";

const FRAME = 1 / 30;
const DEG = 180 / Math.PI;
const STILL: Standing = { listening: false, work: null, turn: "t1", mood: null, busy: false, alone: false, motion: 1, room: 1, playing: false };
const HELD: Partial<Standing> = { listening: true, busy: true };
const at = (work: ActName): Partial<Standing> => ({ work, busy: true });
const feels = (mood: MoodName): Partial<Standing> => ({ mood, busy: true });
const ALONE: Partial<Standing> = { alone: true };
const MOODS = ["pleased", "alarmed", "weary"] as const;
/** Chance, the same at every run. */
function chance(seed = 7): () => number {
  return () => (seed = (seed * 16807) % 2147483647) / 2147483647;
}
const design = (name: string) =>
  JSON.parse(readFileSync(fileURLToPath(new URL(`../../model/design/${name}.json`, import.meta.url)), "utf8"));
/** An act's clip as its file is made: one that mirrors another is that one's
 * keys and what it brings out (fritz_clips.py). */
const clipData = (act: ActName) => {
  const { clips } = design("clips");
  return clips[act].mirrors ? clips[clips[act].mirrors] : clips[act];
};

describe("when he does what", () => {
  /** A director, and a page that plays what it says: a bow for `onceS`, or a
   * look at his watch. */
  function page(onceS = 1, random?: () => number) {
    const director = new Director(random);
    let left = 0;
    const said: (ActName | null)[] = [];
    const run = (seconds: number, now: Partial<Standing> = {}) => {
      for (let i = 0; i < Math.round(seconds / FRAME); i++) {
        const act = director.tick(FRAME, { ...STILL, playing: left > 0, ...now });
        left = Math.max(0, left - FRAME);
        if (act === undefined) continue;
        said.push(act);
        left = act === null ? 0.25 : ACTS[act].loop ? Infinity : onceS;
      }
      return said.splice(0);
    };
    return { director, run };
  }

  it("does nothing unasked", () => {
    expect(page().run(60)).toEqual([]);
  });

  it("says what he is at", () => {
    const { director, run } = page(1);
    expect(director.current).toBeNull();
    run(FRAME * 2, { work: "snap", turn: "t1" });
    expect(director.current).toBe("snap");
    run(2, { work: "snap", turn: "t1" });
    expect(director.current, "over by itself").toBeNull();
  });

  it("bows when he is to, once, and only after the wait", () => {
    const { director, run } = page();
    director.greet(0.6);
    expect(run(0.5)).toEqual([]);
    expect(run(0.2)).toEqual(["bow"]);
    expect(run(5)).toEqual([]);
    director.greet();
    expect(run(FRAME)).toEqual(["bow"]);
  });

  it("bows at once, and once, when his prompt opens before his first bow", () => {
    const { director, run } = page();
    director.greet(0.6);
    run(0.2);
    director.greet();
    expect(run(FRAME)).toEqual(["bow"]);
    expect(run(5)).toEqual([]);
  });

  it("leaves a bow out, and for good, over another and during a turn", () => {
    const { director, run } = page();
    director.greet();
    run(0.5);
    director.greet();
    expect(run(5)).toEqual([]);
    director.greet();
    expect(run(1, { busy: true })).toEqual([]);
    expect(run(5)).toEqual([]);
  });

  it("listens while push-to-talk is held, and no longer", () => {
    const { run } = page();
    expect(run(8, HELD)).toEqual(["listen"]);
    expect(run(3, { busy: true })).toEqual([null]);
    expect(run(1, HELD)).toEqual(["listen"]);
  });

  it("leaves off bowing to listen, and doesn't bow while he does", () => {
    const { director, run } = page();
    director.greet();
    expect(run(0.5)).toEqual(["bow"]);
    expect(run(1, HELD)).toEqual(["listen"]);
    director.greet();
    expect(run(1, HELD)).toEqual([]);
    expect(run(1)).toEqual([null]);
  });

  it("bows even as he leaves off listening", () => {
    const { director, run } = page();
    run(1, HELD);
    expect(run(FRAME)).toEqual([null]);
    director.greet();
    expect(run(FRAME, { playing: true })).toEqual(["bow"]);
  });

  it("starts listening again on another model", () => {
    const { run } = page();
    run(1, HELD);
    expect(run(FRAME, { ...HELD, playing: false })).toEqual(["listen"]);
  });

  it("does neither with no motion, and stops at once", () => {
    const { director, run } = page();
    director.greet();
    expect(run(1, { motion: 0 })).toEqual([]);
    expect(run(1, { ...HELD, motion: 0 })).toEqual([]);
    expect(run(1, { ...HELD, motion: 0.6 })).toEqual(["listen"]);
    expect(run(1, { ...HELD, motion: 0 })).toEqual([null]);
    run(1);
    director.greet();
    expect(run(0.5)).toEqual(["bow"]);
    expect(run(0.5, { motion: 0 })).toEqual([null]);
  });

  it("reads, or writes, for as long as a tool has him, and goes from one to the other", () => {
    const { run } = page();
    expect(run(8, at("read"))).toEqual(["read"]);
    expect(run(3, at("write"))).toEqual(["write"]);
    expect(run(3, { busy: true })).toEqual([null]);
    expect(run(3)).toEqual([]);
  });

  it("is seen at it, however soon the tool is done", () => {
    for (const act of ["read", "write"] as const) {
      const { run } = page();
      const { least } = ACTS[act];
      expect(least).toBeGreaterThan(ACTS[act].from);
      expect(run(0.2, at(act))).toEqual([act]);
      expect(run(least - 0.4)).toEqual([]);
      expect(run(0.4)).toEqual([null]);
      // Another tool's begins at once, and has its own time.
      const other = act === "read" ? "write" : "read";
      run(1, at(act));
      expect(run(0.1, at(other))).toEqual([other]);
      expect(run(least - 0.3)).toEqual([]);
      expect(run(0.4)).toEqual([null]);
    }
  });

  it("leaves his work to listen, at once, and bows only when he has none", () => {
    const { director, run } = page();
    run(1, at("read"));
    expect(run(1, { ...HELD, work: "read" })).toEqual(["listen"]);
    expect(run(1, at("read"))).toEqual(["read"]);
    director.greet();
    expect(run(1, at("read"))).toEqual([]);
    expect(run(5)).toEqual([null]);
    director.greet();
    expect(run(0.3)).toEqual(["bow"]);
    expect(run(1, at("write"))).toEqual(["write"]);
    director.greet();
    expect(run(0.5), "still at his work, the tool done").toEqual([]);
    expect(run(3), "and no bow after it").toEqual([null]);
  });

  it("looks at his watch once a turn, and sees it away though the tool is done", () => {
    const { run } = page(5);
    expect(run(0.1, at("watch"))).toEqual(["watch"]);
    expect(run(6, { busy: true }), "to its end").toEqual([]);
    expect(run(20, at("watch")), "the same turn").toEqual([]);
    expect(run(8, { ...at("watch"), turn: "t2" }), "another").toEqual(["watch"]);
    expect(run(8, { ...at("watch"), turn: "reminder-1", busy: false }), "a reminder").toEqual(["watch"]);
    expect(run(8, { ...at("read"), turn: "t3" }), "other work in a turn").toEqual(["read"]);
    expect(run(8, { ...at("watch"), turn: "t3" }), "and his watch after it").toEqual(["watch"]);
  });

  it("leaves his watch to listen or for other work, and doesn't take it out again for that", () => {
    for (const [other, act] of [[HELD, "listen"], [at("read"), "read"]] as const) {
      const { run } = page(5);
      run(1, at("watch"));
      expect(run(3, other)).toEqual([act]);
      expect(run(8, at("watch"))).toEqual([null]);
    }
  });

  it("doesn't bow over his watch, nor after it, and looks at it later if he can't now", () => {
    const { director, run } = page(2);
    run(0.5, at("watch"));
    director.greet();
    expect(run(8, at("watch"))).toEqual([]);
    expect(run(1, { ...at("watch"), turn: "t2", room: 0.2 })).toEqual([]);
    expect(run(1, { ...at("watch"), turn: "t2", ...HELD })).toEqual(["listen"]);
    expect(run(1, { ...at("watch"), turn: "t2" })).toEqual(["watch"]);
  });

  it("leaves it at once with no motion, or no room", () => {
    for (const now of [{ motion: 0 }, { room: 0.3 }]) {
      const { run } = page();
      run(0.5, at("write"));
      expect(run(0.5, { ...at("write"), ...now })).toEqual([null]);
      expect(run(0.5, at("write"))).toEqual(["write"]);
    }
  });

  it("does each such act once a turn, whichever of them comes first", () => {
    for (const [first, second] of [["watch", "snap"], ["snap", "watch"]] as const) {
      const { run } = page();
      expect(run(0.5, at(first))).toEqual([first]);
      expect(run(0.5, at(second))).toEqual([second]);
      expect(run(0.5, at(first))).toEqual([]);
      expect(run(0.5, { ...at(first), turn: "t2" })).toEqual([first]);
    }
  });

  it("takes a third of a second at least to bring in, or put away, what is lit", () => {
    for (const act of ACT_NAMES) if (clipData(act).shows) expect(ACTS[act].fade, act).toBeGreaterThan(1 / 3);
  });

  it("knows its work by the brain's names for it, and any other is none", () => {
    expect(TOOL_ACT_VALUES.map(workOf)).toEqual(["read", "write", "watch", "conjure", "snap", null]);
    for (const other of [null, undefined, "", "bow", "listen", "Read", "dance", "constructor"]) expect(workOf(other), String(other)).toBeNull();
  });

  it.each(ACT_NAMES)("doesn't %s where his window is too narrow for it", (act) => {
    const just = ACTS[act].reach + SPARE;
    const habit = HABITS.includes(act) && act !== "watch", mood = MOODS.find((m) => m === act);
    const now = act === "listen" ? HELD : act === "bow" ? {} : habit ? ALONE : mood ? feels(mood) : at(act);
    for (const [room, does] of [[just, true], [just - 0.001, false]] as const) {
      const { director, run } = page(1, chance());
      if (act === "bow") director.greet();
      // An hour, for a habit: long enough for each of them to come round.
      expect(run(habit ? 3600 : 0.5, { ...now, room }).includes(act), `${room}`).toBe(does);
    }
  });

  it.each(MOODS)("shows that he is %s once a turn, as soon as the answer does", (mood) => {
    const { run } = page(2);
    expect(run(0.5, { busy: true })).toEqual([]);
    expect(run(8, feels(mood))).toEqual([mood]);
    expect(run(3, { mood }), "the turn over, his bubble still up").toEqual([]);
    expect(run(3, { mood, turn: "t2" })).toEqual([mood]);
  });

  it("makes nothing of being dry, or of no mood", () => {
    expect(MOOD_NAME_VALUES.filter((m) => !MOODS.some((mood) => mood === m))).toEqual(["dry"]);
    expect(page().run(5, feels("dry"))).toEqual([]);
  });

  it("goes from his work to his mood, once he has been seen at it, and from one mood to another once it is done", () => {
    const { run } = page(2);
    run(0.5, at("read"));
    expect(run(ACTS.read.least - 0.6, feels("pleased"))).toEqual([]);
    expect(run(0.2, feels("pleased")), "with nothing between").toEqual(["pleased"]);
    expect(run(1, feels("weary"))).toEqual([]);
    expect(run(1.5, feels("weary"))).toEqual(["weary"]);
    expect(run(1, { ...at("write"), mood: "weary" }), "more work in the same turn").toEqual(["write"]);
    expect(run(5, feels("weary")), "which had cut that short").toEqual(["weary"]);
    expect(run(1, { ...at("write"), mood: "weary" })).toEqual(["write"]);
    expect(run(5, feels("weary")), "and not once it is done").toEqual([null]);
  });

  it("leaves a mood with the turn it was for, for another's, or for none", () => {
    const { run } = page(4);
    expect(run(1, feels("weary"))).toEqual(["weary"]);
    expect(run(0.1, { ...feels("pleased"), turn: "t2" })).toEqual(["pleased"]);
    expect(run(0.5, { busy: true, turn: "t3" }), "he has been asked something else").toEqual([null]);
    expect(run(1, feels("alarmed"))).toEqual(["alarmed"]);
    expect(run(1), "but sees it out though his bubble goes").toEqual([]);
  });

  it("sees his watch away before he shows a mood, and shows none if his bubble has gone by then", () => {
    for (const [then, does] of [["alarmed", ["alarmed"]], [null, []]] as const) {
      const { run } = page(5);
      run(0.5, at("watch"));
      expect(run(4, feels("alarmed"))).toEqual([]);
      expect(run(3, { mood: then })).toEqual(does);
    }
  });

  it("leaves a mood to listen, and shows it with any motion but none", () => {
    const { run } = page(3);
    expect(run(1, { ...feels("alarmed"), motion: 0 })).toEqual([]);
    expect(run(1, { ...feels("alarmed"), motion: 0.6 })).toEqual(["alarmed"]);
    expect(run(1, { ...HELD, mood: "alarmed" })).toEqual(["listen"]);
    expect(run(2, { mood: "alarmed" })).toEqual([null]);
  });

  it("has a habit or other once he has been left alone, for 40 s at the least and 120 at the most", () => {
    expect(HABIT_S).toEqual({ least: 40, most: 120 });
    for (const [drawn, after] of [[0, 40], [0.5, 80], [0.9999, 120]] as const) {
      const { run } = page(3, () => drawn);
      expect(run(after - 0.1, ALONE)).toEqual([]);
      expect(run(0.2, ALONE)).toHaveLength(1);
      expect(run(3 + after - 0.5, ALONE), "and as long again after it").toEqual([]);
      expect(run(1, ALONE)).toHaveLength(1);
    }
  });

  it("has each of them in time, and never the same twice running", () => {
    const { run } = page(4, chance());
    const seen = run(3600, ALONE);
    expect(seen.length).toBeGreaterThan(3600 / 124 - 1);
    expect(seen.length).toBeLessThan(3600 / 44 + 1);
    expect(new Set(seen)).toEqual(new Set(HABITS));
    expect(seen.filter((act, n) => act === seen[n + 1])).toEqual([]);
    for (const act of HABITS) expect(seen.filter((a) => a === act).length, act).toBeGreaterThan(3);
  });

  it("has them at rich motion only, and begins counting anew whenever he is wanted", () => {
    const { run } = page(3, () => 0);
    expect(run(300, { ...ALONE, motion: 0.6 })).toEqual([]);
    expect(run(39, ALONE)).toEqual([]);
    expect(run(0.1, { busy: true })).toEqual([]);
    expect(run(39, ALONE)).toEqual([]);
    expect(run(1.1, ALONE)).toHaveLength(1);
    expect(run(0.2, { ...ALONE, motion: 0.6 }), "and leaves off when there is to be less").toEqual([null]);
  });

  it("leaves a habit as soon as he is wanted, for whatever he is wanted for", () => {
    const first = HABITS[0]!;
    const cases: [Partial<Standing>, (ActName | null)[]][] =
      [[{ busy: true }, [null]], [{}, [null]], [HELD, ["listen"]], [at("read"), ["read"]], [feels("weary"), ["weary"]], [{ ...ALONE, motion: 0 }, [null]]];
    for (const [now, does] of cases) {
      const { run } = page(5, () => 0);
      expect(run(41, ALONE)).toEqual([first]);
      expect(run(0.2, now)).toEqual(does);
    }
    const { director, run } = page(5, () => 0);
    run(41, ALONE);
    director.greet();
    expect(run(0.2, ALONE), "his prompt opens").toEqual(["bow"]);
    director.greet();
    expect(run(0.2, ALONE), "but not over that bow").toEqual([]);
  });

  it("goes on looking at his watch when it turns out he is to", () => {
    const { run } = page(5, () => 0.99);
    expect(run(121, ALONE)).toEqual(["watch"]);
    expect(run(1, at("watch"))).toEqual([]);
    expect(run(1, { busy: true }), "to its end now").toEqual([]);
    expect(run(8, at("watch")), "and that was this turn's").toEqual([]);
    expect(run(260, ALONE), "a habit of his again, in time").toEqual(["glyphs", "watch"]);
    expect(run(1, at("watch")), "which changes nothing about the turn").toEqual([]);
  });

  it("looks at it anew when he was shutting it already", () => {
    for (const [after, does] of [[WATCHED_S - 0.1, []], [WATCHED_S + 0.1, ["watch"]]] as const) {
      const { run } = page(5.6, () => 0.99);
      expect(run(120, ALONE)).toEqual(["watch"]);
      run(after - 0.8, ALONE);
      expect(run(1, at("watch")), `${after} s in`).toEqual(does);
    }
    const [opens, , shuts] = design("clips").clips.watch.shows.watch_open.map(([t]: number[]) => t);
    expect([opens < WATCHED_S, WATCHED_S <= shuts, shuts - WATCHED_S < 0.1]).toEqual([true, true, true]);
  });

  it("has no habit while there is no room for one", () => {
    const { run } = page(1, () => 0);
    expect(run(100, { ...ALONE, room: 0.1 })).toEqual([]);
    const director = new Director(() => 0);
    const said = Array.from({ length: 50 * 30 }, () => director.tick(FRAME, { ...STILL, ...ALONE, room: 0.1, playing: true }));
    expect(said.filter((act) => act !== undefined), "nor half of one, while the last is still going").toEqual([]);
    const only = ACTS.glyphs.reach + SPARE;
    expect(HABITS.filter((act) => ACTS[act].reach + SPARE <= only)).toEqual(["glyphs"]);
    expect(run(125, { ...ALONE, room: only }), "the only one there is room for, over and over").toEqual(["glyphs", "glyphs", "glyphs"]);
  });

  it("waits as long for the next when one couldn't be played", () => {
    const director = new Director(() => 0);
    const begun: number[] = [];
    for (let i = 0; i * FRAME < 130; i++) if (director.tick(FRAME, { ...STILL, ...ALONE })) begun.push(Math.round(i * FRAME));
    expect(begun).toEqual([40, 80, 120]);
  });

  it("hears of his prompt by the shell's name for it", () => {
    expect(GREET_EVENT).toBe(fixture.events.greet);
  });
});

/** The page's own part, which no test runs: read as it is written. */
describe("his page", () => {
  const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
  const of = (from: string, to: string) => main.slice(main.indexOf(from), main.indexOf(to, main.indexOf(from)));

  it("asks what he is to do at every frame, before he is moved", () => {
    const tick = of("const loop = new PacedLoop(", "}, FPS);");
    expect(tick).toMatch(/\n    direct\(dt, actor\);\n  }\n  actor\?\.update\(dt\);/);
    const direct = of("function direct(", "\n}\n");
    for (const said of [
      "if (!seen && isUp(status)) {\n    seen = true;\n    director.greet(FIRST_BOW_S);",
      "listening: listening(),", "work: hop.gesture ?? work ?? (tour.active ? tour.act : bubbleClock.standing ? turn.act : null),", "turn: rehearsal ? rehearsed : (tour.turn ?? turn.turnId),", "motion: motionFactor,",
      "mood: tour.active ? null : mood(),", "const busy = !turn.ended || speech.busy || tour.active;", "    busy,\n    alone: !busy && !quiet && !bubbleClock.standing && !arranging(),",
      "room: roomBeside(window.innerWidth, window.innerHeight),", "playing: a.playing,",
      "if (act !== undefined) a.play(act && { clip: clips[act], ...ACTS[act] });",
    ]) expect(direct).toContain(said);
    expect(main).toContain('const listening = (): boolean => turn.phase === "listening" && !turn.ended;');
  });

  it("has him greet only while he is drawn, so no bow is kept for later", () => {
    expect(main).toContain("await listen(GREET_EVENT, () => {\n    if (loop.running) director.greet();\n  });");
  });

  it("shows a reminder only as its own turn, from the tick, for long enough, and says nothing of it", () => {
    // Heard, queued to show from the tick, and kept for What he said as it came.
    expect(main).toContain('companion.on("reminder", (frame) => {\n  // One his brain sends again, not having heard that it was shown.\n  if (!reminders.hear(frame.schedule_id, frame.text, quiet, frame.once)) return;\n  // Kept as it came, shown or not (R3).\n  void said.send(reminderReport(frame.text));\n});');
    const tick = of("const loop = new PacedLoop(", "}, FPS);");
    expect(tick).toContain(
      "  const due = reminders.tick(dt, { turnId: turn.turnId, ended: turn.ended, speaking: speech.busy && !tour.active, standing: bubbleClock.standing, away, quiet });\n" +
      '  if (due) {\n    stopTour("reminder");\n    apply({ kind: "reminder", ...due });\n  }\n' +
      "  for (const id of reminders.read()) companion.shown(id);\n");
    expect(tick.indexOf("reminders.tick")).toBeLessThan(tick.indexOf("direct(dt, actor)"));
    expect(of("function apply(", "\n}\n")).toContain("if (turn.ended && (!was.ended || turn.turnId !== was.turnId || turn.behind !== was.behind)) {\n    const chars = ");
    expect(of("function apply(", "\n}\n")).toContain("bubbleClock.end(chars, isReminder(turn.turnId) ? REMINDER_HOLD_MS : 0);");
  });

  it("gives him his clips once he is there, and only to the model they fit", () => {
    const load = of("async function loadActor(", "\n}\n");
    expect(load).not.toContain("await clipsFor");
    expect(load).toMatch(/actor = next;\n.*\n  clips = null;\n  void clipsFor\(next\.vrm, ACT_NAMES\)\.then\(\n    \(its\) => void \(actor === next && \(clips = its\)\),/);
  });
});

const file = (act: string): ArrayBuffer => {
  const b = readFileSync(fileURLToPath(new URL(`../../public/anims/${act}.vrma`, import.meta.url)));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
};
/** His window's size as it comes. */
const WINDOW = { width: 340, height: 640 };
const ROOM = roomBeside(WINDOW.width, WINDOW.height);

/** Every corner of him, as he is now, on the page: x from his middle and y
 * down from its top, both as shares of the page's height. */
function* corners(a: VrmActor): Generator<[number, number]> {
  const { bottom, top } = a.bounds();
  const { centerY, distance } = frameSpan(bottom, top, FOV, MARGIN, HEADROOM);
  const half = Math.tan(FOV / 2 / DEG);
  const p = new THREE.Vector3();
  a.vrm.scene.updateMatrixWorld(true);
  const meshes: THREE.SkinnedMesh[] = [];
  a.vrm.scene.traverse((o) => void ((o as THREE.SkinnedMesh).isSkinnedMesh && meshes.push(o as THREE.SkinnedMesh)));
  for (const m of meshes) {
    m.skeleton.update();
    const { count } = m.geometry.getAttribute("position");
    for (let i = 0; i < count; i++) {
      m.getVertexPosition(i, p).applyMatrix4(m.matrixWorld);
      const deep = 2 * half * (distance - p.z);
      yield [p.x / deep, 0.5 - (p.y - centerY) / deep];
    }
  }
}
/** How far he gets to either side, in his own height, and how high. */
function extent(a: VrmActor): { side: number; top: number } {
  let side = 0, top = 1;
  for (const [x, y] of corners(a)) {
    side = Math.max(side, Math.abs(x));
    top = Math.min(top, y);
  }
  return { side: side * ((1 + 2 * MARGIN) / (1 - HEADROOM)), top };
}

/** In degrees, by the sine: exact for a small one. */
function apart(a: THREE.Quaternion, b: THREE.Quaternion): number {
  const { x, y, z } = a.clone().conjugate().multiply(b);
  return 2 * Math.asin(Math.min(1, Math.hypot(x, y, z))) * DEG;
}
const bones = (a: VrmActor) => Object.keys(a.vrm.humanoid.humanBones) as (keyof typeof a.vrm.humanoid.humanBones)[];
const turns = (a: VrmActor) =>
  new Map(bones(a).map((b) => [b, a.vrm.humanoid.getNormalizedBoneNode(b)!.quaternion.clone()] as const));

describe.each(ACT_NAMES)("his %s, on his own body", (act) => {
  const { loop, from, fade, reach } = ACTS[act];
  const him = () => {
    standInForImages();
    return loadAs(fritzBytes(), "fritz", () => 0.5);
  };

  it("stays in his window, below his bubble, as far out as acts.ts says", async () => {
    const a = await him();
    const clip = clipFor(await readClip(file(act)), a.vrm, act);
    a.update(FRAME);
    a.play({ clip, ...ACTS[act] });
    let side = 0, top = 1;
    // Once round, and a little more. The way there and back count too: an
    // arm swings out as it goes up.
    const once = Math.round(clip.duration * 30) + 10;
    for (let i = 0; i < once + 30; i++) {
      if (loop && i === once) a.play(null); // a bow ends by itself
      a.update(FRAME);
      if (i % 2) continue;
      const now = extent(a);
      side = Math.max(side, now.side);
      top = Math.min(top, now.top);
    }
    expect(a.playing).toBe(false);
    // Out of it at any moment, to stand or to do something else: from a pose
    // to another, an arm may go out further than in either.
    // A habit he takes up only from where he stands.
    const others = ACT_NAMES.filter((other) => other !== act && (other === "watch" || !HABITS.includes(other)));
    const next = new Map<ActName | null, THREE.AnimationClip | null>([[null, null]]);
    for (const other of others) next.set(other, clipFor(await readClip(file(other)), a.vrm, other));
    for (const [other, its] of next) {
      const most = Math.max(reach, other ? ACTS[other].reach : 0);
      for (let left = 0.25; left < clip.duration; left += 0.25) {
        a.play(null);
        for (let i = 0; i < 20; i++) a.update(FRAME);
        a.play({ clip, ...ACTS[act] });
        for (let i = 0; i < left * 30; i++) a.update(FRAME);
        a.play(its && { clip: its, ...ACTS[other!] });
        for (let i = 0; i < 30 * Math.max(fade, other ? ACTS[other].fade : 0); i++) {
          a.update(FRAME);
          if (i % 2) continue;
          const now = extent(a);
          expect(now.side, `to ${other ?? "stand"}, ${left} s in`).toBeLessThanOrEqual(most);
          if (other === null) side = Math.max(side, now.side);
          top = Math.min(top, now.top);
        }
      }
    }
    expect(side).toBeLessThanOrEqual(reach);
    expect(side).toBeGreaterThan(reach - 0.01);
    expect(reach + SPARE).toBeLessThan(ROOM);
    expect(top).toBeGreaterThan(HEADROOM);
  }, 120_000);

  it("turns his bones, shows what he works with, and leaves what is his own to move", async () => {
    const a = await him();
    const was = a.vrm.scene.children.length;
    const clip = clipFor(await readClip(file(act)), a.vrm, act);
    const turned = bones(a).map((b) => `${a.vrm.humanoid.getNormalizedBoneNode(b)!.name}.quaternion`);
    const shown = Object.values(a.vrm.expressionManager!.customExpressionMap).map((e) => `${e.name}.weight`);
    const tracks = clip.tracks.map((t) => t.name);
    expect(tracks.filter((t) => !turned.includes(t) && !shown.includes(t))).toEqual([]);
    expect(tracks.filter((t) => shown.includes(t))).toHaveLength(Object.keys(clipData(act).shows ?? {}).length);
    expect(a.vrm.scene.children, "nothing hung on him").toHaveLength(was);
    expect(clip.duration).toBeGreaterThan(2 * fade - 1e-6);
    expect(clip.duration).toBeLessThanOrEqual(loop ? 8 : act === "watch" ? 6 : act === "bow" ? 3 : 4.5);
  });

  it(loop ? "goes round with no jump" : "begins and ends as he stands", async () => {
    const a = await him();
    const stands = turns(a);
    const clip = clipFor(await readClip(file(act)), a.vrm, act);
    for (const t of clip.tracks) {
      const of = (t as unknown as { createInterpolant(result?: undefined): THREE.Interpolant }).createInterpolant();
      const [first, last] = [from, clip.duration].map((s) => [...of.evaluate(s)]);
      const name = bones(a).find((b) => a.vrm.humanoid.getNormalizedBoneNode(b)!.name === t.name.split(".")[0]);
      if (name === undefined) {
        // The page he has turned lies on the others; where it lay, so does another.
        if (t.name !== `${a.vrm.expressionManager!.getExpression("page_turn")?.name}.weight`) expect(last, t.name).toEqual(first);
        continue;
      }
      const [was, is] = [first, last].map((q) => new THREE.Quaternion().fromArray(q!));
      expect(apart(is!, was!), name).toBeLessThan(0.01);
      if (!loop) expect(apart(was!, stands.get(name)!), name).toBeLessThan(0.01);
    }
  });
});

/** A point hung on one of his bones in his T-pose, and where it is now:
 * what he works with is hung that way (design/props.json). */
function hungOn(a: VrmActor, mesh: string): THREE.Matrix4 {
  const m = a.vrm.scene.getObjectByName(mesh) as THREE.SkinnedMesh;
  const i = m.skeleton.bones.findIndex((b) => b.name === design("props")[{ Tome: "tome", Quill: "quill", Writing: "line", Watch: "watch", Chain: "chain", Sigil: "sigil", Hands: "hands", HandsSent: "hands" }[mesh]!].bone);
  return m.skeleton.bones[i]!.matrixWorld.clone().multiply(m.skeleton.boneInverses[i]!);
}
const point = ([x, y, z]: number[]) => new THREE.Vector3(x, y, z);
/** Where a prop hangs on its bone in his T-pose. */
const hangs = ({ at, turn }: { at: number[]; turn: number[] }) => new THREE.Matrix4()
  .compose(point(at), new THREE.Quaternion().setFromEuler(new THREE.Euler(...(turn as [number, number, number]))), new THREE.Vector3(1, 1, 1));

/** Him at it, moved on frame by frame. */
async function working(act: ActName) {
  standInForImages();
  const a = await loadAs(fritzBytes(), "fritz", () => 0.5);
  a.update(FRAME);
  const clip = clipFor(await readClip(file(act)), a.vrm, act);
  a.play({ clip, ...ACTS[act] });
  const each = (seconds: number, see: (t: number) => void) => {
    for (let i = 1; i <= Math.round(seconds * 30); i++) {
      a.update(FRAME);
      a.vrm.scene.updateMatrixWorld(true);
      see(i * FRAME);
    }
  };
  return { a, clip, each, shown: (name: string) => a.expressionValue(name) };
}

describe("his work, on his own body", () => {
  it("brings out a tome in his left hand, then opens it, and puts it away with the clip", async () => {
    const { a, each, shown } = await working("read");
    const seen: [number, number][] = [];
    each(ACTS.read.from, () => seen.push([shown("prop_tome"), shown("tome_open")]));
    expect(seen[0]).toEqual([0, 0]);
    expect(seen.some(([out, open]) => out > 0.5 && open < 0.1), "out, and still shut").toBe(true);
    expect(seen.at(-1)).toEqual([1, 1]);
    a.play(null);
    each(ACTS.read.fade + 0.1, () => {});
    for (const [name, e] of Object.entries(a.vrm.expressionManager!.customExpressionMap)) expect(e.weight, name).toBe(0);
  });

  it("turns a page with his right hand, which goes round the tome and never through it", async () => {
    const { a, clip, each, shown } = await working("read");
    const { cover, pages, lean } = design("props").tome;
    const body = a.vrm.scene.getObjectByName("Body") as THREE.Group;
    const parts = (body.isGroup ? body.children : [body]) as THREE.SkinnedMesh[];
    const placed = hangs(design("props").tome);
    // His right hand's points, each wholly or mostly a finger's or his palm's.
    const hand = parts.flatMap((m) => {
      const [joint, share] = [m.geometry.getAttribute("skinIndex"), m.geometry.getAttribute("skinWeight")];
      const his = m.skeleton.bones.map((b) => /^right(Hand|Thumb|Index|Middle|Ring|Little)/.test(b.name));
      return Array.from({ length: joint!.count }, (_, v) => v)
        .filter((v) => [0, 1, 2, 3].reduce((n, k) => n + (his[joint!.getComponent(v, k)] ? share!.getComponent(v, k) : 0), 0) > 0.5)
        .map((v) => [m, v] as const);
    });
    expect(hand.length).toBeGreaterThan(300);
    const up = lean / DEG;
    const p = new THREE.Vector3();
    let nearest = Infinity;
    each(clip.duration, (t) => {
      if (t < ACTS.read.from) return;
      const toTome = hungOn(a, "Tome").multiply(placed).invert();
      for (const m of parts) m.skeleton.update();
      for (const [m, v] of hand) {
        m.getVertexPosition(v, p).applyMatrix4(m.matrixWorld).applyMatrix4(toTome);
        const along = Math.abs(p.x) - pages.thick;
        const out = along * Math.cos(up) + p.z * Math.sin(up);
        const over = p.z * Math.cos(up) - along * Math.sin(up);
        const inside = out < cover.wide && Math.abs(p.y) < cover.tall / 2 && over > -cover.thick && over < pages.thick;
        if (inside) throw new Error(`his hand is in the tome ${t.toFixed(2)} s in`);
      }
      // As the page stands, his fingers are at it: it stands over the spine.
      if (shown("page_lift") > 0.98) {
        for (const [m, v] of hand) {
          m.getVertexPosition(v, p).applyMatrix4(m.matrixWorld).applyMatrix4(toTome);
          if (p.z > 0 && p.z < pages.wide && Math.abs(p.y) < pages.tall / 2) nearest = Math.min(nearest, Math.abs(p.x));
        }
      }
    });
    expect(nearest, "to the page he turns, in metres").toBeLessThan(0.02);
  }, 60_000);

  it("writes each glyph where his quill's nib is, one after another, and they go", async () => {
    const { a, clip, each, shown } = await working("write");
    const { quill, line } = design("props");
    const names = (line.marks as unknown[]).map((_, n) => `line_${n + 1}`);
    const opened: string[] = [];
    let most = 0;
    each(clip.duration + 0.4, (t) => {
      const nib = point(quill.at).applyMatrix4(hungOn(a, "Quill"));
      names.forEach((name, n) => {
        if (t > clip.duration || shown(name) === 0 || opened.includes(name)) return;
        opened.push(name);
        const mark = point(line.marks[n][1]).applyMatrix4(hungOn(a, "Writing"));
        expect(nib.distanceTo(mark), `${name}, ${t.toFixed(2)} s in`).toBeLessThan(line.size / 2 + 0.015);
      });
      most = Math.max(most, names.filter((name) => shown(name) > 0.9).length);
    });
    expect(opened).toEqual(names);
    expect(most, "a whole line of them at once").toBe(names.length);
    expect(shown("prop_quill")).toBe(1);
    expect(names.slice(1).map(shown), "a new line begun").toEqual(names.slice(1).map(() => 0));
  });
});

describe("his watch, on his own body", () => {
  it("comes out of his vest's pocket, opens as he holds it up, and goes back shut", async () => {
    const { a, clip, each, shown } = await working("watch");
    const { watch, chain } = design("props");
    const placed = hangs(watch), pocket = point(chain.inside);
    const seen: { t: number; out: number; open: number; far: number }[] = [];
    each(clip.duration + 0.3, (t: number) => {
      const middle = new THREE.Vector3().applyMatrix4(hungOn(a, "Watch").multiply(placed));
      const far = middle.distanceTo(pocket.clone().applyMatrix4(hungOn(a, "Chain")));
      seen.push({ t, out: shown("prop_watch"), open: shown("watch_open"), far });
    });
    for (const { t, out, open, far } of seen) {
      if (out > 0.1 && out < 1) expect(far, `coming or going ${t.toFixed(2)} s in`).toBeLessThan(0.1);
      if (open > 0) expect([out, far > 0.28], `open ${t.toFixed(2)} s in`).toEqual([1, true]);
    }
    expect(seen.filter((s) => s.open === 1).length / 30, "seconds he looks").toBeGreaterThan(1.4);
    expect(a.playing).toBe(false);
    for (const [name, e] of Object.entries(a.vrm.expressionManager!.customExpressionMap)) expect(e.weight, name).toBe(0);
  });

  it("is on its chain the whole while, which goes up and down with his hand", async () => {
    const { a, clip, each, shown } = await working("watch");
    const { watch, chain } = design("props");
    // Its ring, as fritz_props.py puts it: past the crown at its nine.
    const ring = new THREE.Vector3(-watch.radius * (1.16 + 0.8 * watch.ring), 0, -watch.thick / 2).applyMatrix4(hangs(watch));
    const [first, half, last] = chain.ring.map(point) as [THREE.Vector3, THREE.Vector3, THREE.Vector3];
    let held = 0, most = 0;
    each(clip.duration, (t) => {
      if (shown("prop_chain") < 1) return;
      const end = first.clone().addScaledVector(last.clone().sub(first), shown("chain_drawn"))
        .addScaledVector(half.clone().sub(first.clone().add(last).multiplyScalar(0.5)), shown("chain_swing"));
      const gap = end.applyMatrix4(hungOn(a, "Chain")).distanceTo(ring.clone().applyMatrix4(hungOn(a, "Watch")));
      if (shown("watch_open") > 0) {
        held += 1;
        expect(gap, `${t.toFixed(2)} s in`).toBeLessThan(shown("chain_drawn") === 1 ? 0.008 : 0.03);
      }
      most = Math.max(most, gap);
    });
    expect(held).toBeGreaterThan(60);
    expect(most, "on the way, in metres").toBeLessThan(0.03);
  });

  it("has its dial toward his face, and its lid toward whoever faces him", async () => {
    const { a, each, shown } = await working("watch");
    const { watch } = design("props");
    const placed = hangs(watch);
    let looked = 0;
    each(3, () => {
      if (shown("watch_open") < 1) return;
      looked += 1;
      const now = hungOn(a, "Watch").multiply(placed);
      const middle = new THREE.Vector3().applyMatrix4(now);
      const face = a.vrm.humanoid.getNormalizedBoneNode("head")!.getWorldPosition(new THREE.Vector3()).add(point([0, 0.07, 0.09]));
      const [up, out] = [[0, 1, 0], [0, 0, 1]].map((d) => point(d).transformDirection(now)) as [THREE.Vector3, THREE.Vector3];
      expect(out.angleTo(face.sub(middle)) * DEG).toBeLessThan(25);
      // Its lid's outside, as many degrees round its hinge as it is open.
      const opens = watch.lid.opens / DEG;
      const lid = out.clone().multiplyScalar(Math.cos(opens)).addScaledVector(up, Math.sin(opens));
      expect(lid.angleTo(point([0, 0, 1])) * DEG).toBeLessThan(20);
    });
    expect(looked).toBeGreaterThan(20);
  });
});

/** A mesh's point, where it is drawn now. */
function drawnAt(a: VrmActor, mesh: string, v: number): THREE.Vector3 {
  const m = a.vrm.scene.getObjectByName(mesh) as THREE.SkinnedMesh;
  m.skeleton.update();
  return m.getVertexPosition(v, new THREE.Vector3()).applyMatrix4(m.matrixWorld);
}
const countOf = (a: VrmActor, mesh: string) => (a.vrm.scene.getObjectByName(mesh) as THREE.SkinnedMesh).geometry.getAttribute("position").count;
const all = (n: number) => Array.from({ length: n }, (_, v) => v);

describe("his moods and his habits, on his own body", () => {
  /** Where each of these bones is, at every frame of it. */
  async function places<B extends string>(act: ActName, names: readonly B[]) {
    const { a, clip, each } = await working(act);
    const seen: ({ t: number } & Record<B, THREE.Vector3>)[] = [];
    const at = (b: B) => a.vrm.humanoid.getRawBoneNode(b as Parameters<typeof a.vrm.humanoid.getRawBoneNode>[0])!.getWorldPosition(new THREE.Vector3());
    each(clip.duration, (t) => void seen.push({ t, ...(Object.fromEntries(names.map((b) => [b, at(b)])) as Record<B, THREE.Vector3>) }));
    return seen;
  }
  const standing = async () => (await places("glyphs", ["head", "leftShoulder", "leftUpperArm", "rightUpperArm", "leftHand", "chest"]))[0]!;

  it("bows a little, pleased, with a hand on his breast", async () => {
    const seen = await places("pleased", ["head", "chest", "rightHand", "rightMiddleDistal"]);
    const bowed = seen.filter((s) => s.t > 0.9 && s.t < 1.3);
    const still = await standing();
    for (const { head, chest, rightHand, rightMiddleDistal } of bowed) {
      const [wrist, tip] = [rightHand, rightMiddleDistal].map((p) => p.clone().sub(chest)) as [THREE.Vector3, THREE.Vector3];
      expect(tip.x, "over to his left").toBeGreaterThan(0.05);
      for (const p of [wrist, tip]) expect([p.y > -0.02, p.y < 0.2, p.z > 0.08, p.z < 0.2], "on it, not in it").toEqual([true, true, true, true]);
      expect(head.z - still.head.z).toBeGreaterThan(0.05);
      expect(still.head.y - head.y, "less than a bow").toBeLessThan(0.06);
    }
  });

  it("starts back, alarmed, at once, with both hands up and open", async () => {
    const seen = await places("alarmed", ["head", "chest", "leftHand", "rightHand", "leftLowerArm", "leftMiddleDistal", "rightMiddleDistal"]);
    const still = await standing();
    const back = seen.findIndex((s) => still.head.z - s.head.z > 0.1);
    expect(seen[back]!.t).toBeLessThan(0.4);
    const up = seen.find((s) => s.t > 0.45)!;
    for (const [hand, tip] of [[up.leftHand, up.leftMiddleDistal], [up.rightHand, up.rightMiddleDistal]] as const) {
      expect(hand.y).toBeGreaterThan(up.chest.y);
      expect(tip.y - hand.y, "straight up").toBeGreaterThan(0.17);
      expect(hand.z).toBeGreaterThan(up.chest.z + 0.05);
    }
  });

  it("draws himself up and lets his shoulders drop, weary, and his head with them", async () => {
    const seen = await places("weary", ["head", "leftUpperArm", "rightUpperArm"]);
    const still = await standing();
    const breath = seen.find((s) => s.t > 0.74)!, drop = seen.find((s) => s.t > 2)!;
    for (const arm of ["leftUpperArm", "rightUpperArm"] as const) {
      expect(breath[arm].y - still[arm].y).toBeGreaterThan(0.01);
      expect(still[arm].y - drop[arm].y).toBeGreaterThan(0.03);
    }
    expect(still.head.y - drop.head.y).toBeGreaterThan(0.025);
    expect(drop.head.z - still.head.z).toBeGreaterThan(0.1);
  });

  it("takes hold of his left cuff, and draws it toward his hand, twice", async () => {
    const seen = await places("cuff", ["leftHand", "leftLowerArm", "rightIndexDistal", "rightThumbDistal"]);
    // How far up his sleeve from his wrist he has it, in metres.
    const held = seen.filter((s) => s.t > 1 && s.t < 2.3).map(({ leftHand, leftLowerArm, rightIndexDistal, rightThumbDistal }) => {
      const grip = rightIndexDistal.clone().add(rightThumbDistal).multiplyScalar(0.5).sub(leftHand);
      const along = leftLowerArm.clone().sub(leftHand).normalize();
      expect(grip.length()).toBeLessThan(0.075);
      return grip.dot(along);
    });
    const tugs = held.filter((v, n) => n > 0 && n < held.length - 1 && v < held[n - 1]! && v <= held[n + 1]! && Math.max(...held) - v > 0.01);
    expect(tugs).toHaveLength(2);
    expect(Math.min(...held), "on the sleeve, off his glove").toBeGreaterThan(0.005);
  });

  it("takes hold of his cravat at its knot, with his chin up", async () => {
    const seen = await places("cravat", ["neck", "head", "leftIndexDistal", "leftThumbDistal"]);
    for (const { neck, leftIndexDistal, leftThumbDistal } of seen.filter((s) => s.t > 1 && s.t < 2.4)) {
      const grip = leftIndexDistal.clone().add(leftThumbDistal).multiplyScalar(0.5).sub(neck);
      expect([Math.abs(grip.x) < 0.04, Math.abs(grip.y - 0.03) < 0.04, grip.z > 0.07, grip.z < 0.13], `${grip.toArray().map((v) => v.toFixed(3))}`).toEqual([true, true, true, true]);
    }
    const tilt = design("clips").clips.cravat.moves.flatMap((m: { poses: Record<string, Record<string, number[]>> }) => Object.values(m.poses)).map((p: Record<string, number[]>) => p.head?.[0]).filter((x: number | undefined) => x !== undefined);
    expect(Math.max(...tilt)).toBeLessThan(0);
  });

  it("has his glyphs change places, and back, with his head to one side", async () => {
    const { clip, each, shown } = await working("glyphs");
    const seen: number[] = [];
    each(clip.duration + 0.1, () => seen.push(shown("glyph_swap")));
    expect(seen[0]).toBe(0);
    expect(seen.filter((v) => v > 0.999).length / 30, "seconds changed").toBeGreaterThan(0.7);
    expect(seen.at(-1)).toBe(0);
  });
});

describe("his second hands, on his own body", () => {
  it("trace a sigil with a finger each, from its top to where they meet, and his face flares as it is whole", async () => {
    const { a, clip, each, shown } = await working("conjure");
    const { sigil } = design("props");
    const steps = (sigil.marks as string[]).map((_, n) => `sigil_${n + 1}`), whole = `sigil_${steps.length + 1}`;
    let tips: number[] | null = null;
    const off: number[] = [];
    let last = -1, flared = false;
    each(clip.duration, (t) => {
      const to = hungOn(a, "Sigil");
      const middle = point(sigil.at).applyMatrix4(to), top = point(sigil.at).add(point([0, sigil.radius, 0])).applyMatrix4(to);
      if (shown("hands_trace") === 1 && shown("hands_apart") === 0 && tips === null) {
        // Each one's fingertip: what of it is nearest to the top of the ring.
        tips = [1, -1].map((side) => all(countOf(a, "Hands"))
          .map((v) => [drawnAt(a, "Hands", v), v] as const).filter(([p]) => (p.x - middle.x) * side > 0)
          .reduce((best, now) => (now[0].distanceTo(top) < best[0].distanceTo(top) ? now : best))[1]);
        for (const v of tips) expect(drawnAt(a, "Hands", v).distanceTo(top), "at its top to begin").toBeLessThan(0.02);
      }
      const open = steps.reduce((n, name) => n + shown(name), 0) / steps.length;
      if (tips === null || open <= last || open === 0) return;
      last = open;
      for (const [i, v] of tips.entries()) {
        const [x, y] = [drawnAt(a, "Hands", v)].flatMap((p) => [(p.x - middle.x) * (i ? -1 : 1), p.y - middle.y]);
        expect(Math.hypot(x!, y!), `on the ring, ${t.toFixed(2)} s in`).toBeGreaterThan(sigil.radius - 0.02);
        expect(Math.hypot(x!, y!), `on the ring, ${t.toFixed(2)} s in`).toBeLessThan(sigil.radius + 0.02);
        off.push(Math.atan2(x!, y!) * DEG - 180 * open);
      }
      expect(shown("sigil_ground"), "on dark ground").toBeGreaterThan(0);
      if (shown(whole) > 0) expect(open, "his own mark last").toBe(1);
      if (shown("glyph_flare") > 0) expect(open, "nor does his face flare before").toBe(1);
    });
    expect(off.length).toBeGreaterThan(150);
    expect(Math.max(...off.map(Math.abs)), "from the end of what is drawn, in degrees").toBeLessThan(16);
    expect(last).toBe(1);
    each(clip.duration, () => { if (shown(whole) === 1 && shown("glyph_flare") === 1) flared = true; });
    expect(flared).toBe(true);
  });

  it("stay clear of him and his own hands while he conjures", async () => {
    const { a, clip, each, shown } = await working("conjure");
    const body = a.vrm.scene.getObjectByName("Body") as THREE.Group;
    const parts = (body.isGroup ? body.children : [body]) as THREE.SkinnedMesh[];
    let nearest = Infinity;
    each(clip.duration, (t) => {
      if (shown("hands_trace") < 1 || Math.round(t * 30) % 5) return;
      const ghost = all(countOf(a, "Hands")).filter((v) => v % 3 === 0).map((v) => drawnAt(a, "Hands", v));
      for (const m of parts) {
        m.skeleton.update();
        for (let v = 0; v < m.geometry.getAttribute("position").count; v += 3) {
          const p = m.getVertexPosition(v, new THREE.Vector3()).applyMatrix4(m.matrixWorld);
          for (const g of ghost) nearest = Math.min(nearest, g.distanceTo(p));
        }
      }
    });
    expect(nearest, "in metres").toBeGreaterThan(0.02);
  }, 60_000);

  it("go off at a snap of his fingers, and come back, and are gone", async () => {
    const { a, clip, each, shown } = await working("snap");
    /** A finger's tip: what of it is furthest from its last joint. */
    const tip = (bone: string) => {
      const body = a.vrm.scene.getObjectByName("Body") as THREE.Group;
      let best: [THREE.SkinnedMesh, number] | null = null, most = 0;
      for (const m of (body.isGroup ? body.children : [body]) as THREE.SkinnedMesh[]) {
        const i = m.skeleton.bones.findIndex((b) => b.name === bone);
        const joint = new THREE.Vector3().setFromMatrixPosition(m.skeleton.boneInverses[i]!.clone().invert());
        const { position, skinIndex, skinWeight } = m.geometry.attributes as Record<string, THREE.BufferAttribute>;
        for (let v = 0; v < position!.count; v++) {
          const share = [0, 1, 2, 3].reduce((n, k) => n + (skinIndex!.getComponent(v, k) === i ? skinWeight!.getComponent(v, k) : 0), 0);
          const far = joint.distanceTo(new THREE.Vector3().fromBufferAttribute(position!, v));
          if (share > 0.9 && far > most) [best, most] = [[m, v], far];
        }
      }
      const [m, v] = best!;
      return () => (m.skeleton.update(), m.getVertexPosition(v, new THREE.Vector3()).applyMatrix4(m.matrixWorld));
    };
    const [middle, thumb] = ["rightMiddleDistal", "rightThumbDistal"].map(tip) as [() => THREE.Vector3, () => THREE.Vector3];
    const seen: { t: number; gap: number; out: number; gone: number; left: number; wide: number; high: number }[] = [];
    each(clip.duration + 0.3, (t) => {
      const at = all(countOf(a, "HandsSent")).map((v) => drawnAt(a, "HandsSent", v));
      const left = new THREE.Box3().setFromPoints(at.filter((p) => p.x > 0)).getSize(new THREE.Vector3()).length();
      seen.push({
        t, gap: middle().distanceTo(thumb()), out: shown("hands_go"), gone: shown("hands_gone"), left,
        wide: Math.max(...at.map((p) => Math.abs(p.x))), high: thumb().y,
      });
    });
    const pinched = seen.filter((s) => s.gap < 0.025);
    const snap = pinched.at(-1)!.t;
    expect(pinched.length, "held a moment first").toBeGreaterThan(3);
    expect(Math.max(...pinched.map((s) => s.high))).toBeGreaterThan(1.35);
    const after = seen.find((s) => s.t > snap && s.gap > 0.05)!;
    expect(after.t - snap, "and quick").toBeLessThan(0.11);
    expect(seen.filter((s) => s.out > 0)[0]!.t, "not before he has").toBeGreaterThan(snap);
    const gone = seen.findIndex((s) => s.gone === 1), back = seen.findIndex((s, i) => i > gone && s.out === 1 && s.gone === 0);
    expect(gone).toBeGreaterThan(0);
    // Not so much as a speck of them hangs there.
    for (const s of seen.filter((s) => s.gone === 1)) expect(s.left, `${s.t.toFixed(2)} s in`).toBeLessThan(1e-6);
    expect(back, "and back again").toBeGreaterThan(gone);
    expect(Math.max(...seen.slice(0, gone).map((s) => s.wide)), "out past his sides").toBeGreaterThan(0.45);
    expect(a.playing).toBe(false);
    for (const [name, e] of Object.entries(a.vrm.expressionManager!.customExpressionMap)) expect(e.weight, name).toBe(0);
  });
});

describe("a clip's file on other models", () => {
  it("turns a VRM 0.x model the same way on the page", async () => {
    const animation = await readClip(file("bow"));
    const [one, two] = await Promise.all([placeholderBytes(), asVrm0(placeholderBytes())].map((b) => loadAs(b, "placeholder", () => 0.5)));
    const places = [one!, two!].map((a) => {
      const mixer = new THREE.AnimationMixer(a.vrm.scene);
      mixer.clipAction(clipFor(animation, a.vrm, "bow")).play();
      mixer.setTime(1);
      a.vrm.humanoid.update();
      a.vrm.scene.updateMatrixWorld(true);
      return (["head", "rightHand", "leftHand"] as const).map((b) => a.vrm.humanoid.getRawBoneNode(b)!.getWorldPosition(new THREE.Vector3()));
    });
    places[0]!.forEach((p, i) => expect(p.distanceTo(places[1]![i]!)).toBeLessThan(1e-3));
    // And it is a bow: his head forward of his feet, his hand at his middle.
    expect(places[0]![0]!.z).toBeGreaterThan(0.15);
    expect(Math.abs(places[0]![1]!.x)).toBeLessThan(0.2);
  });

  it("mimes his work on one that has nothing to work with", async () => {
    const a = await loadAs(placeholderBytes(), "placeholder", () => 0.5);
    const clip = clipFor(await readClip(file("read")), a.vrm, "read");
    expect(clip.tracks.filter((t) => !t.name.endsWith(".quaternion"))).toEqual([]);
    expect(clip.tracks.length).toBeGreaterThan(5);
  });

  it("is refused by one whose bones have no names, which it would twist", async () => {
    const { json, bin } = glbParts(placeholderBytes());
    for (const node of json.nodes) delete node.name;
    const a = await loadAs(glbOf({ json, bin }), "placeholder");
    const animation = await readClip(file("bow"));
    expect(() => clipFor(animation, a.vrm, "bow")).toThrow(/no names/);
  });

  it("is read from where the app serves it, every one or none", async () => {
    const a = await loadAs(placeholderBytes(), "placeholder");
    const asked: string[] = [];
    const serve = (lost: string) => vi.fn(async (url: string) => {
      asked.push(url);
      return url.includes(lost) ? new Response("", { status: 404 }) : new Response(file(/(\w+)\.vrma$/.exec(url)![1]!));
    });
    vi.stubGlobal("fetch", serve("none of them"));
    try {
      const clips = await clipsFor(a.vrm, ACT_NAMES);
      expect(asked).toEqual(["bow", "listen", "read", "write", "watch", "conjure", "snap", "lay_left", "lay_right", "pleased", "alarmed", "weary", "cuff", "cravat", "glyphs"].map((name) => `/anims/${name}.vrma`));
      expect(Object.entries(clips).map(([n, c]) => [n, c.name])).toEqual(ACT_NAMES.map((n) => [n, n]));
      vi.stubGlobal("fetch", serve("listen"));
      await expect(clipsFor(a.vrm, ACT_NAMES)).rejects.toThrow("/anims/listen.vrma: 404");
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("is refused when there is no animation in it", async () => {
    const { json, bin } = glbParts(file("bow"));
    delete json.extensions;
    delete json.extensionsUsed;
    await expect(readClip(glbOf({ json, bin }))).rejects.toThrow(/no VRM animation/);
  });
});
