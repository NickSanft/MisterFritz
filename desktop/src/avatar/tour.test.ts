/**
 * His page's side of the tour (plans/20-demo-tour.md, T2): a step
 * performed on a fake clock.
 */
import { describe, expect, it } from "vitest";
import { TOUR, WHYS, bubbleLines, fill, stepSeconds, wordsSeconds } from "../shared/tour";
import type { ActName } from "./acts";
import { TOUR_PREFIX, Tour, parseStep, tourTurn, type StepMessage, type TourKeys } from "./tour";
import { isLocal } from "./state";
import fixture from "./wire.fixture.json";

const SECONDS: Partial<Record<ActName, number>> = { bow: 2, listen: 1, read: 7, pleased: 2.5, alarmed: 2.5, weary: 4, watch: 5, cuff: 3.5, snap: 4 };
const actSeconds = (a: ActName): number => SECONDS[a] ?? 3;
const KEYS: TourKeys = { prompt: "Ctrl+Alt+F", ptt: "Ctrl+Alt+V" };
const tour = (): Tour => new Tour({ actSeconds, daypart: () => "evening" });
const index = (id: string): number => TOUR.steps.findIndex((s) => s.id === id);
/** Step `id` as turn `turn`, every card of its on show unless `more` says. */
const msg = (id: string, turn: number, more: Partial<StepMessage> = {}): StepMessage => ({
  step: index(id), turn, paused: false, spoken: true, keys: KEYS, cards: [...(TOUR.steps[index(id)]?.cards ?? [])], unseen: null, ...more,
});

/** Run `t` on until it tells a step done, `dt` at a time: the turn and when. */
function runToDone(t: Tour, dt = 0.1, away = () => false, limit = 120): { turn: number; at: number } | null {
  for (let at = dt; at <= limit; at += dt) {
    const done = t.tick(dt, away());
    if (done !== null) return { turn: done, at };
  }
  return null;
}

describe("a step from the shell", () => {
  it("is read strictly", () => {
    const keys = { prompt: "Ctrl+Alt+F", ptt: null };
    expect(parseStep({ step: 0, turn: 1, paused: false, spoken: true, keys, cards: [], unseen: null })).toEqual({ step: 0, turn: 1, paused: false, spoken: true, keys, cards: [], unseen: null });
    expect(parseStep({ step: 12, turn: 99, paused: true, spoken: false, keys: KEYS, cards: [], unseen: null, more: 1 })).toEqual({ step: 12, turn: 99, paused: true, spoken: false, keys: KEYS, cards: [], unseen: null });
    // The shell's own sample (tour_host.rs) reads as it is.
    expect(parseStep(fixture.tourStepSample)).toEqual(fixture.tourStepSample);
    const study = index("study");
    expect(parseStep({ step: study, turn: 1, paused: false, spoken: true, keys, cards: ["inbox", "clock"], unseen: null })?.cards).toEqual(["inbox", "clock"]);
    // Why none of them is on show.
    for (const why of WHYS) expect(parseStep({ step: study, turn: 1, paused: false, spoken: true, keys, cards: [], unseen: why })?.unseen).toBe(why);
    for (const bad of [
      null, 3, "x", {},
      { step: 0, turn: 1, paused: false, spoken: true, cards: [] }, // no keys
      { step: 0, turn: 1, paused: false, spoken: true, keys: null, cards: [] },
      { step: 0, turn: 1, paused: false, spoken: true, keys: { prompt: "Ctrl+Alt+F" }, cards: [] },
      { step: 0, turn: 1, paused: false, spoken: true, keys: { prompt: 3, ptt: null }, cards: [] },
      { step: 0, turn: 1, paused: false, spoken: true, keys: { prompt: null, ptt: false }, cards: [] },
      { step: 13, turn: 1, paused: false, spoken: true, keys: KEYS, cards: [] }, // the script has 13
      { step: -1, turn: 1, paused: false, spoken: true, keys: KEYS, cards: [] },
      { step: 0.5, turn: 1, paused: false, spoken: true, keys: KEYS, cards: [] },
      { step: 0, turn: 0, paused: false, spoken: true, keys: KEYS, cards: [] }, // turns count from 1
      { step: 0, turn: 1, paused: "no", spoken: true, keys: KEYS, cards: [] },
      { step: 0, turn: 1, paused: false, keys: KEYS, cards: [] },
      // Its cards: there, and only the step's own, each once.
      { step: study, turn: 1, paused: false, spoken: true, keys: KEYS },
      { step: study, turn: 1, paused: false, spoken: true, keys: KEYS, cards: "clock" },
      { step: study, turn: 1, paused: false, spoken: true, keys: KEYS, cards: [3] },
      { step: study, turn: 1, paused: false, spoken: true, keys: KEYS, cards: ["clock", "portal"] },
      { step: study, turn: 1, paused: false, spoken: true, keys: KEYS, cards: ["clock", "clock"] },
      { step: 0, turn: 1, paused: false, spoken: true, keys: KEYS, cards: ["clock"], unseen: null },
      ...[undefined, true, "Covered", "gone", 0].map((unseen) => ({ step: study, turn: 1, paused: false, spoken: true, keys: KEYS, cards: [], unseen })),
    ]) {
      expect(parseStep(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  it("is his own turn, never the brain's", () => {
    expect(tourTurn(7)).toBe("tour-7");
    expect(TOUR_PREFIX).toBe("tour-");
    expect(isLocal(tourTurn(1))).toBe(true);
  });
});

describe("a step performed", () => {
  it("says its line, filled, in his bubble and aloud", () => {
    const t = tour();
    expect(t.active).toBe(false);
    expect(t.turn).toBeNull();
    const b = t.perform(msg("talk", 3));
    expect(b).toEqual({
      turnId: "tour-3",
      bubble: "Press Ctrl+Alt+F to write to me, or hold Ctrl+Alt+V and simply speak.",
      say: "Press Ctrl+Alt+F to write to me, or hold Ctrl+Alt+V and simply speak.",
    });
    expect(t.active).toBe(true);
    expect(t.turn).toBe("tour-3");
    // The time of day comes from his page's clock.
    expect(t.perform(msg("hello", 4)).bubble).toMatch(/^Good evening\. /);
  });

  it("isn't said aloud unless the step says so", () => {
    const b = tour().perform(msg("read", 1, { spoken: false }));
    expect(b.bubble).toBe("Put a document in my folder and I'll read it for you.");
    expect(b.say).toBeNull();
  });

  it("shows its example under the line, and never says it", () => {
    const b = tour().perform(msg("time", 1));
    expect(b.bubble).toBe("Shall I remind you of something? I'm never late.\nStretch your legs, 3:00 PM.");
    expect(b.say).toBe("Shall I remind you of something? I'm never late.");
    expect(bubbleLines(b.bubble!)).toBeLessThanOrEqual(3);
  });

  it("shows nothing in his bubble for a step with no line", () => {
    for (const id of ["study", "upClose"]) {
      expect(tour().perform(msg(id, 1))).toEqual({ turnId: "tour-1", bubble: null, say: null });
    }
  });

  it("plays its acts one after another, the last held to its end", () => {
    const t = tour();
    t.perform(msg("moods", 1));
    const seen: (ActName | null)[] = [];
    let done = null;
    for (let i = 0; i < 200 && done === null; i++) {
      seen.push(t.act);
      done = t.tick(0.1, false);
    }
    // 2.5 s alarmed, 4 s weary, then pleased (2.5 s) held to the end.
    expect(seen.slice(0, 25).every((a) => a === "alarmed")).toBe(true);
    expect(seen.slice(26, 65).every((a) => a === "weary")).toBe(true);
    expect(seen.slice(66).every((a) => a === "pleased")).toBe(true);
    expect(seen.length).toBeGreaterThan(90); // 9 s of acts, then the pause
    // A step of no acts has none.
    const u = tour();
    u.perform(msg("study", 2));
    expect(u.act).toBeNull();
    expect(u.mood).toBeNull();
  });

  it("holds a looped act while he speaks", () => {
    const t = tour();
    t.perform(msg("talk", 1)); // listen, 1 s; his words take longer
    t.tick(3, false);
    expect(t.act).toBe("listen");
  });

  it("shows an act named for a mood in his face", () => {
    const t = tour();
    t.perform(msg("moods", 1));
    expect(t.mood).toBe("alarmed");
    t.tick(2.5, false); // alarmed's 2.5 s are up
    expect(t.mood).toBe("weary");
    t.tick(0.5, false);
    expect(t.mood).toBe("weary");
    t.tick(5, false);
    expect(t.mood).toBe("pleased");
    t.perform(msg("face", 2));
    expect(t.mood).toBe("pleased");
    t.perform(msg("read", 3));
    expect(t.mood).toBeNull();
  });

  it("visits its card while it is on", () => {
    const t = tour();
    t.perform(msg("hop", 1));
    expect(t.place).toBe("desk");
    t.perform(msg("read", 2));
    expect(t.place).toBeNull();
    t.halt();
    expect(t.place).toBeNull();
  });
});

describe("the study", () => {
  const RING = TOUR.ringS;

  it("rings each card on show in turn, then none, and tells the shell each change once", () => {
    const t = tour();
    expect(t.shows).toBeNull();
    expect(t.showsNow()).toBeNull();
    t.perform(msg("study", 4, { cards: ["clock", "desk"] }));
    // How long it lasts, with the first of it.
    const lastsMs = 1000 * (2 * RING + TOUR.pauseS);
    expect(t.shows).toEqual({ card: "clock", fallback: null, lastsMs });
    expect(t.showsNow()).toEqual({ turn: 4, card: "clock", fallback: null, lastsMs });
    expect(t.showsNow()).toBeNull();
    t.tick(RING - 0.01, false);
    expect(t.showsNow()).toBeNull();
    t.tick(0.02, false);
    expect(t.showsNow()).toEqual({ turn: 4, card: "desk", fallback: null, lastsMs });
    t.tick(RING, false);
    expect(t.showsNow()).toEqual({ turn: 4, card: null, fallback: null, lastsMs });
    expect(t.showsNow()).toBeNull();
    // Two cards' time, then the pause.
    const left = runToDone(t);
    expect(left?.turn).toBe(4);
    expect(left!.at).toBeCloseTo(TOUR.pauseS - 0.01, 1);
  });

  it("stands still on its card while paused", () => {
    const t = tour();
    t.perform(msg("study", 1, { cards: ["weather", "agenda"] }));
    t.showsNow();
    t.pause();
    t.tick(RING * 5, false);
    expect(t.shows?.card).toBe("weather");
    expect(t.showsNow()).toBeNull();
    t.resume();
    t.tick(RING, false);
    expect(t.showsNow()?.card).toBe("agenda");
  });

  it("falls back with no card on show, for as long as why takes to read, and to try again", () => {
    const study = TOUR.steps[index("study")]!;
    // The shell not saying why: anything.
    for (const unseen of ["covered", "off", "undrawn", "other", null] as const) {
      const t = tour();
      const why = unseen ?? "other";
      t.perform(msg("study", 2, { cards: [], unseen }));
      const want = wordsSeconds(study.fallbackCaptions![why]!) + (why === "covered" || why === "other" ? TOUR.tryS : 0) + TOUR.pauseS;
      expect(want).toBeGreaterThan(TOUR.pauseS + 3);
      const shows = { card: null, fallback: why, lastsMs: Math.round(want * 1000) };
      expect(t.shows).toEqual(shows);
      expect(t.showsNow()).toEqual({ turn: 2, ...shows });
      const at = runToDone(t)!.at;
      expect(at).toBeGreaterThanOrEqual(want - 1e-9);
      expect(at).toBeLessThan(want + 0.1 + 1e-9);
    }
  });

  it("begins again for a turn handed out anew, and says how long one with no cards lasts, once", () => {
    const t = tour();
    t.perform(msg("study", 1));
    expect(t.showsNow()?.card).toBe("clock");
    t.perform(msg("study", 2));
    expect(t.showsNow()).toMatchObject({ turn: 2, card: "clock", fallback: null });
    t.perform(msg("talk", 3));
    expect(t.showsNow()).toEqual({ turn: 3, card: null, fallback: null, lastsMs: expect.any(Number) });
    const lasts = t.shows!.lastsMs;
    expect(t.showsNow()).toBeNull();
    const done = runToDone(t)!.at * 1000;
    expect(lasts).toBeGreaterThan(done - 101);
    expect(lasts).toBeLessThanOrEqual(done + 1);
    t.halt();
    expect(t.showsNow()).toBeNull();
  });
});

describe("with no motion", () => {
  it("does none of his acts, so they take no time, but shows a mood's in his face", () => {
    let motion = 0;
    const t = new Tour({ actSeconds, daypart: () => "evening", motion: () => motion });
    // Each step: its words, its cards and its own length, and a mood's
    // time; some are the shorter for it.
    const said = (s: (typeof TOUR.steps)[number]) => (s.line === null ? null : fill(s.line, { daypart: "evening", keys: KEYS }));
    const moods = (a: string) => (["pleased", "alarmed", "weary"].includes(a) ? actSeconds(a as ActName) : 0);
    const all = (a: string) => actSeconds(a as ActName);
    let n = 0;
    for (const s of TOUR.steps) {
      t.perform(msg(s.id, ++n));
      const at = runToDone(t)!.at;
      const want = stepSeconds(s, said(s), moods);
      expect(at, s.id).toBeGreaterThanOrEqual(want - 1e-9);
      expect(at, s.id).toBeLessThan(want + 0.1 + 1e-9);
    }
    expect(TOUR.steps.filter((s) => stepSeconds(s, said(s), moods) < stepSeconds(s, said(s), all)).map((s) => s.id)).toEqual(expect.arrayContaining(["read", "time"]));
    const read = TOUR.steps[index("read")]!;
    // Moods: each in his face for as long as it would be.
    t.perform(msg("moods", ++n));
    expect(t.mood).toBe("alarmed");
    t.tick(actSeconds("alarmed") + 0.05, false);
    expect(t.mood).toBe("weary");
    expect(t.act).toBe("weary");
    // The motion changed half way through a step: as it was when it began.
    t.perform(msg("read", ++n));
    motion = 0.6;
    t.tick(0.5, false);
    // The last act held, as ever; the step no longer for it.
    expect(t.act).toBe("read");
    expect(runToDone(t)!.at + 0.5).toBeLessThan(stepSeconds(TOUR.steps[index("read")]!, said(TOUR.steps[index("read")]!), moods) + 0.1 + 0.5 + 1e-9);
    motion = 0;
    // With motion again, his acts take their time.
    motion = 0.6;
    t.perform(msg("read", ++n));
    motion = 0;
    expect(t.act, "still reading").toBe("read");
    expect(runToDone(t)!.at).toBeGreaterThanOrEqual(stepSeconds(read, said(read), all) - 1e-9);
  });
});

describe("the hop falling back", () => {
  it("falls back once refused, and lasts long enough to read why", () => {
    const t = tour();
    const hop = TOUR.steps[index("hop")]!;
    t.perform(msg("hop", 6));
    const first = t.showsNow();
    expect(first).toMatchObject({ turn: 6, card: null, fallback: null });
    t.tick(1, false);
    t.fallBack("covered");
    const now = t.showsNow();
    expect(now).toMatchObject({ turn: 6, card: null, fallback: "covered" });
    expect(now!.lastsMs, "longer, and told so").toBeGreaterThan(first!.lastsMs);
    // Said again, each frame: once, for the first reason.
    t.fallBack("covered");
    t.fallBack("room");
    expect(t.showsNow()).toBeNull();
    // As long as the step would be, or long enough from then to read it.
    const said = hop.line === null ? null : fill(hop.line, { daypart: "evening", keys: KEYS });
    const want = Math.max(stepSeconds(hop, said, (a) => actSeconds(a as ActName)), 1 + wordsSeconds(hop.fallbackCaptions!.covered!) + TOUR.tryS + TOUR.pauseS);
    const done = runToDone(t);
    expect(done!.at + 1).toBeGreaterThanOrEqual(want - 1e-9);
    expect(done!.at + 1).toBeLessThan(want + 0.1 + 1e-9);
  });

  it("is no shorter for a reason soon read", () => {
    const t = tour();
    t.perform(msg("hop", 6));
    const { lastsMs } = t.showsNow()!;
    t.fallBack("model");
    expect(t.showsNow()).toMatchObject({ fallback: "model", lastsMs });
  });

  it("lasts long enough to read a caption longer than the step", () => {
    const t = tour();
    t.perform(msg("hop", 2));
    const long = { ...TOUR.steps[index("hop")]!, fallbackCaptions: { other: Array(60).fill("word").join(" ") } };
    // A step of the script as it might be: performed, then its caption read.
    (t as unknown as { on: { step: typeof long } }).on.step = long;
    // A reason without a line of its own: the one for any.
    t.fallBack("room");
    const done = runToDone(t);
    expect(done!.at).toBeGreaterThanOrEqual(60 / TOUR.wordsPerSecond + TOUR.pauseS - 1e-9);
  });

  it("counts the time to read it from when it falls back", () => {
    const t = tour();
    const hop = TOUR.steps[index("hop")]!;
    t.perform(msg("hop", 3));
    // Refused late in the step, as an answer can come up to ASK_S after.
    t.tick(9, false);
    t.fallBack("model");
    const read = wordsSeconds(hop.fallbackCaptions!.model!) + TOUR.pauseS;
    const done = runToDone(t);
    expect(done!.at).toBeGreaterThanOrEqual(read - 1e-9);
    expect(done!.at).toBeLessThan(read + 0.1 + 1e-9);
  });

  it("is nothing for a step with no fallback, or with none on", () => {
    const t = tour();
    t.fallBack("covered");
    expect(t.shows).toBeNull();
    t.perform(msg("talk", 1));
    const lasts = t.shows!.lastsMs;
    t.fallBack("covered");
    expect(t.shows).toEqual({ card: null, fallback: null, lastsMs: lasts });
  });
});

describe("a step done", () => {
  it("is told once, when its time is up", () => {
    for (const s of TOUR.steps) {
      const t = tour();
      const b = t.perform({ step: TOUR.steps.indexOf(s), turn: 5, paused: false, spoken: true, keys: KEYS, cards: s.cards ?? [], unseen: null });
      const want = stepSeconds(s, b.say, (a) => actSeconds(a as ActName));
      const done = runToDone(t);
      expect(done?.turn, s.id).toBe(5);
      expect(done!.at, s.id).toBeGreaterThanOrEqual(want - 1e-9);
      expect(done!.at, s.id).toBeLessThan(want + 0.1 + 1e-9);
      // Once.
      expect(runToDone(t), s.id).toBeNull();
      expect(t.active, s.id).toBe(true); // until the shell hands over the next
    }
  });

  it("waits for him to be home from a hop", () => {
    const t = tour();
    t.perform(msg("hop", 2));
    let away = true;
    const done = runToDone(t, 0.1, () => {
      return away;
    }, 20);
    expect(done).toBeNull();
    away = false;
    expect(t.tick(0.1, away)).toBe(2);
  });

  it("stands still while paused, a step handed over held included", () => {
    const t = tour();
    t.perform(msg("read", 1, { paused: true }));
    expect(t.holding).toBe(true);
    expect(runToDone(t, 1, () => false, 60)).toBeNull();
    t.resume();
    expect(t.holding).toBe(false);
    const done = runToDone(t, 0.1);
    expect(done?.turn).toBe(1);
    expect(done!.at).toBeGreaterThan(8.9); // read: 7 s of act, and the pause
    // Paused part-way, it picks up where it was.
    const u = tour();
    u.perform(msg("read", 2));
    u.tick(5, false);
    u.pause();
    expect(u.tick(100, false)).toBeNull();
    u.resume();
    expect(u.tick(3.9, false)).toBeNull();
    expect(u.tick(0.2, false)).toBe(2);
  });

  it("begins again for a turn handed out anew", () => {
    const t = tour();
    t.perform(msg("read", 1));
    t.tick(8, false);
    t.perform(msg("read", 2)); // Back to it
    expect(t.tick(8, false)).toBeNull();
    expect(t.tick(1.1, false)).toBe(2);
    // Done, and played again: told again.
    t.perform(msg("read", 3));
    expect(t.tick(8, false)).toBeNull();
    expect(t.tick(1.1, false)).toBe(3);
  });

  it("is never told once the tour has left off", () => {
    const t = tour();
    t.perform(msg("read", 1));
    t.halt();
    expect(t.active).toBe(false);
    expect(t.turn).toBeNull();
    expect(t.act).toBeNull();
    expect(t.tick(100, false)).toBeNull();
    // Nor paused with nothing on.
    t.pause();
    expect(t.holding).toBe(false);
  });

  it("takes no time from a bad clock", () => {
    const t = tour();
    t.perform(msg("read", 1));
    for (const dt of [Number.NaN, -5, Number.POSITIVE_INFINITY]) expect(t.tick(dt, false)).toBeNull();
    expect(t.act).toBe("read");
  });

  it("times an act it can't play as none", () => {
    const t = new Tour({ actSeconds: () => Number.NaN, daypart: () => "evening" });
    const b = t.perform(msg("read", 1));
    const done = runToDone(t);
    // His words alone, and the pause.
    const want = stepSeconds(TOUR.steps[index("read")]!, b.say, () => 0);
    expect(done!.at).toBeGreaterThanOrEqual(want - 1e-9);
    expect(done!.at).toBeLessThan(want + 0.11);
    expect(t.act).toBe("read");
    const u = new Tour({ actSeconds: () => -5, daypart: () => "evening" });
    u.perform(msg("moods", 1));
    expect(u.act).toBe("pleased"); // none has any time: the last, held
    expect(runToDone(u)!.at).toBeGreaterThanOrEqual(stepSeconds(TOUR.steps[index("moods")]!, "I have moods. Mostly composed.", () => 0) - 1e-9);
  });
});
