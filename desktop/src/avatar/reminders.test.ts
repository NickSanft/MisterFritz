/**
 * When a reminder shows (reminders.ts): after the turn in flight and the
 * bubble that is up, again if it was taken away at once, and with the time it
 * came if that is a while ago.
 */
import { describe, expect, it } from "vitest";
import { holdMs } from "../shared/motion";
import type { WordsStay } from "../shared/settings";
import { BubbleClock } from "./bubble";
import { LATE_MS, REMINDER_HOLD_MS, REMINDER_PREFIX, Reminders, SEEN_S, WAITS_S, clockTime, type Shown } from "./reminders";

const FRAME = 1 / 15;
const IDLE: Shown = { turnId: null, ended: true, speaking: false, standing: false };

/** A page that shows what it is given, its bubble up for `holds` seconds. */
function page(holds = 5) {
  let wall = Date.parse("2026-12-17T15:00:00");
  const reminders = new Reminders(() => wall);
  let view: Shown = IDLE, up = 0;
  const given: string[] = [];
  const run = (seconds: number, now: Partial<Shown> = {}) => {
    for (let i = 0; i < Math.round(seconds / FRAME); i++) {
      wall += FRAME * 1000;
      up -= FRAME;
      const due = reminders.tick(FRAME, { ...view, standing: up > 0, ...now });
      if (!due) continue;
      view = { ...IDLE, turnId: `${REMINDER_PREFIX}${due.id}` };
      up = holds;
      given.push(due.late === null ? due.text : `${due.text} (${due.late})`);
    }
    return given.splice(0);
  };
  return {
    run,
    /** Each from a schedule of its own, unless told. */
    hear: (text: string, schedule = text) => reminders.hear(schedule, text),
    /** The owner's turn, or push-to-talk: the view is another's. */
    asks: (turnId: string) => void (view = { ...IDLE, turnId }),
    passes: (ms: number) => void (wall += ms),
  };
}

describe("a reminder", () => {
  it("shows at once when nothing else does, and once", () => {
    const { hear, run } = page();
    expect(run(1)).toEqual([]);
    hear("Tea.");
    expect(run(FRAME)).toEqual(["Tea."]);
    expect(run(60)).toEqual([]);
  });

  it("waits for the turn in flight, his voice, and the bubble that is up", () => {
    const { hear, run } = page();
    hear("Tea.");
    expect(run(40, { turnId: "t1", ended: false, standing: true })).toEqual([]);
    expect(run(40, { turnId: "t1", ended: false })).toEqual([]);
    expect(run(15, { turnId: "t1", speaking: true })).toEqual([]);
    expect(run(20, { turnId: "t1", standing: true }), "still to be read").toEqual([]);
    expect(run(FRAME, { turnId: "t1" })).toEqual(["Tea."]);
  });

  it("doesn't wait for ever on a bubble that the cursor holds up", () => {
    const { hear, run } = page();
    hear("Tea.");
    run(5, { turnId: "t1", ended: false, standing: true });
    expect(run(WAITS_S - 10, { turnId: "t1", standing: true })).toEqual([]);
    // Another turn's bubble is waited for anew.
    run(FRAME, { turnId: "t2", ended: false, standing: true });
    expect(run(WAITS_S - 1, { turnId: "t2", standing: true })).toEqual([]);
    // Over two minutes on: it says when it came.
    expect(run(1.1, { turnId: "t2", standing: true })).toEqual([expect.stringMatching(/^Tea\. \(.+\)$/)]);
    // Longer than any bubble stays up by itself, at Longer too: a long
    // reply's, and a reminder's.
    for (const least of [0, REMINDER_HOLD_MS]) {
      expect(WAITS_S * 1000, String(least)).toBeGreaterThan(holdMs(100_000, "longer", least));
    }
  });

  it("shows one after another, each for as long as its bubble is up", () => {
    const { hear, run } = page(5);
    for (const text of ["Tea.", "The post.", "Bed."]) hear(text);
    expect(run(4.8)).toEqual(["Tea."]);
    expect(run(0.4)).toEqual(["The post."]);
    expect(run(4.4)).toEqual([]);
    expect(run(60)).toEqual(["Bed."]);
  });

  it("is given again if it was taken away before it could be read, before any other", () => {
    const { hear, run, asks } = page();
    hear("Tea.");
    hear("The post.");
    expect(run(SEEN_S - 0.5)).toEqual(["Tea."]);
    asks("t1");
    expect(run(3, { ended: false, standing: true })).toEqual([]);
    expect(run(FRAME)).toEqual(["Tea."]);
    expect(run(SEEN_S + 0.5)).toEqual([]);
    asks("t2");
    expect(run(3, { ended: false, standing: true })).toEqual([]);
    expect(run(60), "seen, so not again").toEqual(["The post."]);
  });

  it("counts anew how long it was up, each time it is given", () => {
    const { hear, run, asks } = page();
    hear("Tea.");
    for (let i = 0; i < 4; i++) {
      expect(run(SEEN_S * 0.6, { standing: false }), String(i)).toEqual(["Tea."]);
      asks(`t${i}`);
    }
  });

  it("is a turn of its own each time it is given", () => {
    const reminders = new Reminders(() => 0);
    reminders.hear("a", "Tea.");
    expect(reminders.tick(FRAME, IDLE)).toEqual({ id: 1, text: "Tea.", late: null });
    expect(reminders.tick(FRAME, { ...IDLE, turnId: "reminder-1", standing: true })).toBeNull();
    expect(reminders.tick(FRAME, { ...IDLE, turnId: "t1" })).toEqual({ id: 2, text: "Tea.", late: null });
  });

  it("says when it came if its bubble was up while he was away, and stays up again", () => {
    const { hear, run, passes } = page();
    hear("Tea.");
    expect(run(2)).toEqual(["Tea."]);
    passes(LATE_MS - 5000);
    expect(run(FRAME), "back soon").toEqual([]);
    passes(2 * 3600_000);
    const [said] = run(FRAME);
    expect(said).toMatch(/^Tea\. \(.*3.*00.*\)$/);
    expect(run(4), "once").toEqual([]);
    passes(24 * 3600_000);
    expect(run(FRAME)[0], "the next day").toMatch(/Thursday/);
    run(10);
    passes(24 * 3600_000);
    expect(run(5), "its bubble has gone").toEqual([]);
  });

  it("says it once, under a cursor left on him", () => {
    const { hear, run } = page();
    hear("Tea.");
    expect(run(1)).toEqual(["Tea."]);
    expect(run(600, { standing: true })).toEqual([expect.stringMatching(/^Tea\. \(/)]);
  });

  it("gives only the newest of one schedule's", () => {
    const { hear, run, asks } = page();
    for (const text of ["Stretch, 1.", "Stretch, 2."]) hear(text, "half-hourly");
    hear("Tea.");
    hear("Stretch, 3.", "half-hourly");
    expect(run(20)).toEqual(["Tea.", "Stretch, 3."]);
    // One taken away at once isn't given again after a newer one.
    hear("Stretch, 4.", "half-hourly");
    expect(run(1)).toEqual(["Stretch, 4."]);
    hear("Stretch, 5.", "half-hourly");
    asks("t1");
    run(1, { ended: false });
    expect(run(20)).toEqual(["Stretch, 5."]);
  });

  it("says when it came if it had to wait, and not otherwise", () => {
    const { hear, run, passes } = page();
    hear("Tea.");
    passes(LATE_MS - 1000);
    expect(run(FRAME)).toEqual(["Tea."]);
    run(10);
    hear("The post.");
    passes(3 * 3600_000);
    const [said] = run(FRAME);
    expect(said).toMatch(/^The post\. \(.*3.*\d\d.*\)$/);
  });

  it("is none with nothing in it", () => {
    const { hear, run } = page();
    hear(" \n");
    expect(run(5)).toEqual([]);
  });

  it("gives the day too once that is past", () => {
    const at = new Date(2026, 11, 16, 15, 5).getTime();
    const today = clockTime(at, new Date(2026, 11, 16, 23, 59).getTime());
    expect(today).toMatch(/\b(3|15)\D05/);
    const later = clockTime(at, new Date(2026, 11, 17, 0, 1).getTime());
    expect(later).toContain(new Date(at).toLocaleString([], { weekday: "long" }));
    expect(today).not.toContain(new Date(at).toLocaleString([], { weekday: "long" }));
  });
});

describe("its bubble", () => {
  /** Seconds a bubble stays up once its turn is over. */
  const stays = (chars: number, least?: number) => {
    const c = new BubbleClock();
    c.show();
    c.end(chars, least);
    let s = 0;
    for (; c.showing && s < 100; s += FRAME) c.tick(FRAME * 1000, false, 1);
    return s;
  };

  it("stays up for half a minute, however short, and any bubble for the longer of the two", () => {
    expect(stays(20, REMINDER_HOLD_MS)).toBeGreaterThan(30);
    expect(stays(20)).toBeLessThan(8);
    expect(stays(400, 10_000)).toBeCloseTo(stays(400), 5);
  });

  /** His words stay (plan 22, R14): three times as long at Longer, the
   * least too; until cleared, held up. */
  it("stays three times as long at Longer, and until cleared at Until I clear them", () => {
    const held = (stay: WordsStay) => {
      const c = new BubbleClock();
      c.show();
      c.end(20, REMINDER_HOLD_MS);
      let s = 0;
      for (; c.showing && s < 200; s += FRAME) c.tick(FRAME * 1000, false, 1, stay);
      return s;
    };
    expect(held("briefly")).toBeLessThan(32);
    expect(held("longer")).toBeGreaterThan(90);
    expect(held("longer")).toBeLessThan(92);
    expect(held("untilCleared")).toBeGreaterThanOrEqual(200);
  });
});
