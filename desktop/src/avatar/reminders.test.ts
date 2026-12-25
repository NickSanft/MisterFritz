/**
 * When a reminder shows (reminders.ts): after the turn in flight and the
 * bubble that is up, again if it was taken away at once, and with the time it
 * came if that is a while ago.
 */
import { describe, expect, it } from "vitest";
import { holdMs } from "../shared/motion";
import type { WordsStay } from "../shared/settings";
import { BubbleClock } from "./bubble";
import { GAP_MS, LATE_MS, REMINDER_HOLD_MS, REMINDER_PREFIX, Reminders, SEEN_S, WAITS_S, clockTime, type Shown } from "./reminders";

const FRAME = 1 / 15;
const IDLE: Shown = { turnId: null, ended: true, speaking: false, standing: false, away: false, quiet: false };

/** A page that shows what it is given, its bubble up for `holds` seconds,
 * with room for `room` lines. */
function page(holds = 5, room = Infinity) {
  let wall = Date.parse("2026-12-17T15:00:00");
  let measured = 0;
  const reminders = new Reminders(() => wall, ({ text }) => (measured++, text.split("\n").length <= room));
  let view: Shown = IDLE, up = 0;
  const given: string[] = [];
  const counts: number[] = [];
  const mores: number[] = [];
  const quieted: boolean[] = [];
  const agains: boolean[] = [];
  const run = (seconds: number, now: Partial<Shown> = {}) => {
    for (let i = 0; i < Math.round(seconds / FRAME); i++) {
      wall += FRAME * 1000;
      // A reminder's bubble holds while the owner is away (main.ts).
      if (!(now.away && view.turnId?.startsWith(REMINDER_PREFIX))) up -= FRAME;
      const due = reminders.tick(FRAME, { ...view, standing: up > 0, ...now });
      if (!due) continue;
      view = { ...IDLE, turnId: `${REMINDER_PREFIX}${due.id}` };
      up = holds;
      given.push(due.late === null ? due.text : `${due.text} (${due.late})`);
      counts.push(due.count);
      mores.push(due.more);
      quieted.push(due.quiet);
      agains.push(due.again ?? false);
    }
    return given.splice(0);
  };
  return {
    run,
    /** How many each given since last asked gathered. */
    counts: () => counts.splice(0),
    /** How many each had no room for; and how often the room was asked for. */
    mores: () => mores.splice(0),
    measured: () => measured,
    /** Each from a schedule of its own, unless told. */
    hear: (text: string, schedule = text) => reminders.hear(schedule, text),
    /** One set at the desk; and those read since last asked. */
    hearOnce: (text: string, quiet = false) => reminders.hear(text, text, quiet, true),
    read: () => reminders.read(),
    /** One that fires while he is quiet and isn't drawn: no tick sees it. */
    hearsQuiet: (text: string) => reminders.hear(text, text, true),
    /** Whether each given since last asked waited for his quiet to end. */
    quieted: () => quieted.splice(0),
    /** Whether each given since last asked had been read already. */
    agains: () => agains.splice(0),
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
    expect(reminders.tick(FRAME, IDLE)).toEqual({ id: 1, text: "Tea.", late: null, count: 1, more: 0, quiet: false });
    expect(reminders.tick(FRAME, { ...IDLE, turnId: "reminder-1", standing: true })).toBeNull();
    expect(reminders.tick(FRAME, { ...IDLE, turnId: "t1" })).toEqual({ id: 2, text: "Tea.", late: null, count: 1, more: 0, quiet: false });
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

  /** Plan 22, R13: reminders that survive an empty chair. */
  it("holds while the owner is away, and those that come wait to be gathered with it", () => {
    const { hear, run, counts } = page();
    hear("Tea.");
    expect(run(1)).toEqual(["Tea."]);
    expect(run(600, { away: true }), "held, and nothing more to give").toEqual([]);
    hear("The post.");
    expect(run(60, { away: true }), "the post waits for the owner").toEqual([]);
    hear("Bed.");
    hear("Stretch, 1.", "stretch");
    hear("Stretch, 2.", "stretch");
    expect(run(300, { away: true })).toEqual([]);
    counts();
    const [all] = run(FRAME);
    expect(counts()).toEqual([4]);
    const lines = all!.split("\n");
    expect(lines.map((l) => l.replace(/^.+?: /, "")), "oldest first, the newest of a schedule's").toEqual(["Tea.", "The post.", "Bed.", "Stretch, 2."]);
    expect(lines.every((l) => /^\S.*\d\d.*: /.test(l)), "each says when it came").toBe(true);
    expect(run(4), "once").toEqual([]);
    expect(run(60), "and it goes").toEqual([]);
    // Back at the keyboard, two at once come one after another again.
    hear("Lunch.");
    hear("The papers.");
    expect(run(4.8)).toEqual(["Lunch."]);
    expect(run(1)).toEqual(["The papers."]);
    expect(counts()).toEqual([1, 1]);
  });

  /** Plan 22, R16. */
  it("waits while he is to be quiet, to be gathered as it ends", () => {
    const { hear, run, counts, quieted } = page();
    hear("Tea.");
    expect(run(200, { quiet: true }), "longer than any waits for a bubble").toEqual([]);
    hear("Stretch, 1.", "stretch");
    hear("Stretch, 2.", "stretch");
    expect(run(60, { quiet: true, away: true }), "nor while the owner is away").toEqual([]);
    expect(run(FRAME)).toEqual([expect.stringMatching(/^\S.*: Tea\.\n\S.*: Stretch, 2\.$/)]);
    expect([counts(), quieted()]).toEqual([[2], [true]]);
    // Over, two at once come one after another again.
    expect(run(10)).toEqual([]);
    hear("Lunch.");
    hear("The papers.");
    expect(run(4.8)).toEqual(["Lunch."]);
    expect(run(1)).toEqual(["The papers."]);
    expect([counts(), quieted()]).toEqual([[1, 1], [false, false]]);
  });

  it("alone, says when it came once his quiet is over, if that was a while ago", () => {
    const { hear, run, quieted } = page();
    hear("Tea.");
    expect(run(30, { quiet: true })).toEqual([]);
    expect(run(FRAME)).toEqual(["Tea."]);
    expect(run(10)).toEqual([]);
    hear("Bed.");
    expect(run(LATE_MS / 1000 + 5, { quiet: true })).toEqual([]);
    expect(run(FRAME)).toEqual([expect.stringMatching(/^Bed\. \(.+\)$/)]);
    expect(quieted()).toEqual([true, true]);
  });

  it("leaves one that is up as his quiet begins to go in its time, and gives it again after only if it wasn't read", () => {
    const { hear, run, asks } = page();
    hear("Tea.");
    expect(run(FRAME)).toEqual(["Tea."]);
    expect(run(60, { quiet: true }), "read, and gone").toEqual([]);
    asks("t0");
    expect(run(10), "read while he was quiet").toEqual([]);
    hear("Bed.");
    expect(run(FRAME)).toEqual(["Bed."]);
    asks("t1");
    expect(run(20, { quiet: true, ended: false }), "taken away at once: it waits").toEqual([]);
    expect(run(20, { quiet: true })).toEqual([]);
    expect(run(FRAME)).toEqual(["Bed."]);
  });

  it("says a held up one again, for when it came, only once his quiet is over", () => {
    const { hear, run } = page(10_000);
    hear("Tea.");
    expect(run(FRAME)).toEqual(["Tea."]);
    expect(run(LATE_MS / 1000 + 60, { quiet: true })).toEqual([]);
    expect(run(FRAME)).toEqual([expect.stringMatching(/^Tea\. \(.+\)$/)]);
  });

  it("waits anew for a bubble that is up as his quiet ends", () => {
    const { hear, run } = page();
    hear("Tea.");
    expect(run(WAITS_S - 5, { turnId: "t1", standing: true })).toEqual([]);
    expect(run(60, { turnId: "t1", standing: true, quiet: true })).toEqual([]);
    expect(run(WAITS_S - 5, { turnId: "t1", standing: true }), "still to be read").toEqual([]);
    expect(run(10, { turnId: "t1", standing: true })).toEqual([expect.stringMatching(/^Tea\. \(.+\)$/)]);
  });

  it("gathers those that came while he was quiet and wasn't drawn, and says it was his quiet", () => {
    const { hear, hearsQuiet, run, counts, quieted, passes, asks } = page();
    hear("Tea.");
    passes(1000);
    hearsQuiet("The post.");
    passes(GAP_MS + 1000);
    expect(run(FRAME)).toEqual([expect.stringMatching(/Tea\.\n.+The post\.$/)]);
    // Taken away at once, it is given again as it was.
    asks("t1");
    expect(run(6)).toEqual([expect.stringMatching(/Tea\.\n.+The post\.$/)]);
    expect([counts(), quieted()]).toEqual([[2, 2], [true, true]]);
  });

  it("says it was his quiet still, of those given as it ended with nobody there to read them", () => {
    const { hear, run, counts, quieted } = page();
    hear("Tea.");
    hear("The post.");
    expect(run(30, { quiet: true })).toEqual([]);
    expect(run(60, { away: true }), "given, and held unread").toHaveLength(1);
    hear("Bed.");
    expect(run(60, { away: true })).toEqual([]);
    expect(run(FRAME)).toEqual([expect.stringMatching(/Tea\.\n.+The post\.\n.+Bed\.$/)]);
    expect([counts(), quieted()]).toEqual([[2, 3], [true, true]]);
    // Read before the owner went, they aren't given again: Bed alone is for that.
    hear("Lunch.");
    hear("The papers.");
    expect(run(10, { quiet: true })).toEqual([]);
    expect(run(SEEN_S + 1)).toHaveLength(1);
    hear("Supper.");
    expect(run(60, { away: true })).toEqual([]);
    expect(run(FRAME)).toEqual(["Supper."]);
    expect([counts(), quieted()]).toEqual([[2, 1], [true, false]]);
  });

  it("says those an owner who was away missed are for that, once his quiet has had none", () => {
    const { hear, run, counts, quieted } = page();
    run(30, { quiet: true });
    hear("Tea.");
    expect(run(FRAME, { away: true })).toEqual(["Tea."]);
    hear("The post.");
    hear("Bed.");
    expect(run(30, { away: true })).toEqual([]);
    expect(run(FRAME)).toHaveLength(1);
    expect([counts(), quieted()]).toEqual([[1, 3], [false, false]]);
  });

  it("gathers with the one held up only the newest of its schedule's", () => {
    const { hear, run, counts } = page();
    hear("Stretch, 1.", "stretch");
    expect(run(FRAME, { away: true })).toEqual(["Stretch, 1."]);
    hear("Stretch, 2.", "stretch");
    hear("Tea.");
    expect(run(60, { away: true })).toEqual([]);
    const [all] = run(FRAME);
    expect(all!.split("\n").map((l) => l.replace(/^.+?: /, ""))).toEqual(["Stretch, 2.", "Tea."]);
    expect(counts()).toEqual([1, 2]);
  });

  it("gives one gathered as the owner came back gathered again, if it was taken away at once", () => {
    const { hear, run, asks, counts, passes, quieted } = page();
    hear("Tea.");
    expect(run(FRAME, { away: true })).toEqual(["Tea."]);
    passes(10_000);
    hear("The post.");
    expect(run(50, { away: true })).toEqual([]);
    expect(run(FRAME)).toEqual([expect.stringMatching(/Tea\.\n.+The post\.$/)]);
    asks("t1");
    expect(run(3, { ended: false, standing: true })).toEqual([]);
    expect(run(5), "not two minutes old, and still gathered").toEqual([expect.stringMatching(/Tea\.\n.+The post\.$/)]);
    expect(counts()).toEqual([1, 2, 2]);
    expect(quieted(), "for that still").toEqual([false, false, false]);
  });

  it("given only to say when it came is one read already, or not", () => {
    const { hear, run, agains, passes } = page(10_000);
    hear("Tea.");
    run(SEEN_S + 1);
    passes(LATE_MS);
    run(FRAME);
    // The next day, though it had hardly been up since.
    passes(24 * 3600_000);
    run(FRAME);
    expect(agains(), "read").toEqual([false, true, true]);
    const other = page(10_000);
    other.hear("Tea.");
    other.run(900, { away: true });
    other.run(FRAME);
    expect(other.agains(), "given to an empty chair").toEqual([false, false]);
  });

  it("is given at once to an empty chair, then held until the owner is back", () => {
    const { hear, run, counts, passes } = page();
    hear("Tea.");
    expect(run(FRAME, { away: true })).toEqual(["Tea."]);
    expect(run(900, { away: true })).toEqual([]);
    expect(counts()).toEqual([1]);
    passes(1000);
    expect(run(FRAME), "back: said again with when it came").toEqual([expect.stringMatching(/^Tea\. \(.+\)$/)]);
    expect(run(4.8)).toEqual([]);
    expect(run(10), "then it goes as ever").toEqual([]);
  });

  it("gathers nothing later for one held up alone while the owner was away a little", () => {
    const { hear, run, counts } = page();
    hear("Tea.");
    expect(run(FRAME, { away: true })).toEqual(["Tea."]);
    expect(run(30, { away: true })).toEqual([]);
    expect(run(10), "back within two minutes: not said again, and it goes").toEqual([]);
    hear("Lunch.");
    hear("The papers.");
    expect(run(4.8)).toEqual(["Lunch."]);
    expect(run(1)).toEqual(["The papers."]);
    expect(counts()).toEqual([1, 1, 1]);
  });

  it("gathers those that waited for another bubble while the owner was away", () => {
    const { hear, run, asks, counts } = page();
    asks("t1");
    hear("Tea.");
    hear("The post.");
    expect(run(30, { standing: true, away: true }), "a reply up, its bubble not held").toEqual([]);
    expect(run(FRAME, { away: true })).toEqual([expect.stringMatching(/Tea\.\n.+The post\.$/)]);
    expect(counts()).toEqual([2]);
  });

  it("gathers those that came while he wasn't drawn: hidden, locked, the display off", () => {
    const { hear, run, passes, counts } = page();
    expect(run(1)).toEqual([]);
    hear("Tea.");
    hear("The post.");
    passes(GAP_MS);
    expect(run(FRAME)).toEqual([expect.stringMatching(/^.+: Tea\.\n.+: The post\.$/)]);
    expect(counts()).toEqual([2]);
    // Ten seconds with no tick: the loop runs many times a second while he
    // is drawn. A pause shorter than that gathers nothing.
    expect(GAP_MS).toBe(10_000);
    const short = page();
    short.run(1);
    short.hear("Tea.");
    short.hear("The post.");
    short.passes(GAP_MS - 2000);
    expect(short.run(FRAME)).toEqual(["Tea."]);
    expect(short.counts()).toEqual([1]);
    // A page that starts with him hidden doesn't tick until he is shown.
    const hidden = page();
    hidden.hear("Tea.");
    hidden.hear("The post.");
    hidden.passes(GAP_MS);
    expect(hidden.run(FRAME)).toEqual([expect.stringMatching(/^.+: Tea\.\n.+: The post\.$/)]);
  });

  it("gathers with the one held over a lock those that came under it, leaving it out if it was read", () => {
    const { hear, run, passes, counts } = page();
    hear("Tea.");
    expect(run(FRAME)).toEqual(["Tea."]);
    expect(run(SEEN_S + 1), "read").toEqual([]);
    passes(20 * 60_000);
    hear("The post.");
    hear("Bed.");
    expect(run(FRAME), "one bubble as the owner unlocks").toEqual([expect.stringMatching(/^.+: The post\.\n.+: Bed\.$/)]);
    expect(counts()).toEqual([1, 2]);
    // Not read before the lock: it comes with them.
    const second = page();
    second.hear("Tea.");
    expect(second.run(1)).toEqual(["Tea."]);
    second.passes(20 * 60_000);
    second.hear("The post.");
    expect(second.run(FRAME)).toEqual([expect.stringMatching(/Tea\.\n.+The post\.$/)]);
  });

  it("gives one that came while the owner was away alone, not with one they'd read before they went", () => {
    const { hear, run, counts } = page();
    hear("Tea.");
    expect(run(FRAME)).toEqual(["Tea."]);
    expect(run(SEEN_S + 1)).toEqual([]);
    hear("The post.");
    expect(run(90, { away: true })).toEqual([]);
    expect(run(FRAME)).toEqual(["The post."]);
    expect(counts()).toEqual([1, 1]);
  });

  it("gathers nothing that waited out a long answer the owner sat through", () => {
    const { hear, run, asks, counts } = page();
    asks("t1");
    hear("Tea.");
    hear("The post.");
    expect(run(180, { ended: false })).toEqual([]);
    expect(run(FRAME)).toEqual([expect.stringMatching(/^Tea\. \(.+\)$/)]);
    expect(run(5)).toEqual([expect.stringMatching(/^The post\. \(.+\)$/)]);
    expect(counts()).toEqual([1, 1]);
  });

  it("gives a gathered one again, gathered, if it was taken away before it could be read", () => {
    const { hear, run, asks, counts } = page();
    hear("Tea.");
    hear("The post.");
    expect(run(FRAME, { away: true }), "both, as they came while away").toHaveLength(1);
    expect(run(30, { away: true })).toEqual([]);
    expect(counts()).toEqual([2]);
    asks("t1");
    expect(run(3, { ended: false, standing: true })).toEqual([]);
    expect(run(5), "once his reply's bubble has gone").toEqual([expect.stringMatching(/Tea\.\n.+The post\.$/)]);
    expect(counts()).toEqual([2]);
  });

  it("isn't read while the owner is away, so taken away as they come back it is given again", () => {
    const { hear, run, asks } = page();
    hear("Tea.");
    expect(run(FRAME, { away: true })).toEqual(["Tea."]);
    expect(run(600, { away: true })).toEqual([]);
    asks("t1");
    expect(run(3, { ended: false, standing: true })).toEqual([]);
    expect(run(5), "once his reply's bubble has gone").toEqual([expect.stringMatching(/^Tea\. \(/)]);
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

/** Gathered in one bubble, all but the last few ran off its top (no. 36). */
describe("gathered, more than his bubble has room for", () => {
  /** `n` that came while the owner was away, a second apart. */
  const missed = (n: number, room: number, holds = 5) => {
    const p = page(holds, room);
    for (let i = 1; i <= n; i++) {
      p.hearOnce(`R${i}.`);
      p.run(1, { away: true, turnId: "t1", ended: false, standing: true });
    }
    return p;
  };
  const words = (given: string[]) => given.map((text) => text.split("\n").map((line) => line.replace(/^.+?M: /, "")));

  it("the oldest come first, and the rest once that bubble is gone, gathered still", () => {
    const { run, counts, mores, quieted } = missed(7, 3);
    expect(words(run(FRAME))).toEqual([["R1.", "R2.", "R3."]]);
    expect(run(4), "one bubble at a time").toEqual([]);
    expect(words(run(1.1))).toEqual([["R4.", "R5.", "R6."]]);
    // The last by itself says when it came as one alone does.
    expect(run(60)).toEqual(["R7."]);
    expect([counts(), mores(), quieted()]).toEqual([[3, 3, 1], [4, 1, 0], [false, false, false]]);
  });

  it("one at the least, however little room there is", () => {
    const { run, mores } = missed(3, 0);
    expect(run(20)).toEqual(["R1.", "R2.", "R3."]);
    expect(mores()).toEqual([2, 1, 0]);
  });

  it("only those shown count as read", () => {
    const { run, read } = missed(4, 3);
    run(4);
    expect(read()).toEqual(["R1.", "R2.", "R3."]);
    run(10);
    expect(read()).toEqual(["R4."]);
  });

  it("taken away before they could be read, they come again, before the rest", () => {
    const { run, asks } = missed(5, 3);
    run(1);
    asks("t2");
    expect(words(run(5))).toEqual([["R1.", "R2.", "R3."]]);
    expect(words(run(5))).toEqual([["R4.", "R5."]]);
  });

  it("those that come meanwhile are behind the rest, and none takes the place of the one that is up", () => {
    const { run, hearOnce } = missed(5, 3, 30);
    expect(run(5)).toHaveLength(1);
    hearOnce("New.");
    expect(run(5, { away: true })).toEqual([]);
    expect(run(20), "back, his own still up").toEqual([]);
    expect(words(run(10))).toEqual([["R4.", "R5.", "New."]]);
  });

  it("says why they waited, of each bubble", () => {
    const { run, hearsQuiet, quieted } = page(5, 2);
    for (const text of ["R1.", "R2.", "R3.", "R4."]) hearsQuiet(text);
    expect(words(run(12))).toEqual([["R1.", "R2."], ["R3.", "R4."]]);
    expect(quieted()).toEqual([true, true]);
  });

  it("one held up alone while the owner was away again says when it came, the rest behind it still", () => {
    const { run, counts, mores, agains } = missed(3, 0, 60);
    expect(run(5)).toEqual(["R1."]);
    expect(run(LATE_MS / 1000 + 5, { away: true })).toEqual([]);
    expect(run(FRAME)).toEqual([expect.stringMatching(/^R1\. \(3:00\sPM\)$/)]);
    expect([counts(), mores(), agains()]).toEqual([[1, 1], [2, 2], [false, true]]);
    expect(run(61)).toEqual([expect.stringMatching(/^R2\. \(/)]);
  });

  it("those cleared before they had been up long count as read, the rest come at once", () => {
    const { run, read, mores } = missed(5, 3);
    run(2);
    expect(read()).toEqual([]);
    // Never mind, or Esc: his bubble goes.
    expect(words(run(FRAME, { standing: false }))).toEqual([["R4.", "R5."]]);
    expect(read()).toEqual(["R1.", "R2.", "R3."]);
    run(4);
    expect([read(), mores()]).toEqual([["R4.", "R5."], [2, 0]]);
  });

  it("another in the place of the one held up isn't one said again", () => {
    const { run, hear, agains } = page(60, 0);
    for (const [text, schedule] of [["Stand up, 1.", "stand"], ["Pills.", "pills"]] as const) {
      hear(text, schedule);
      run(1, { away: true, turnId: "t1", ended: false, standing: true });
    }
    expect(run(5)).toEqual(["Stand up, 1."]);
    hear("Stand up, 2.", "stand");
    expect(run(LATE_MS / 1000 + 5, { away: true })).toEqual([]);
    expect(run(FRAME)).toEqual([expect.stringMatching(/^Pills\. \(/)]);
    expect(agains()).toEqual([false, false]);
  });

  it("asks for the room only as they are given, and no more than it has to", () => {
    const { run, measured } = missed(40, 3);
    expect(measured()).toBe(0);
    run(4);
    // All of them, then two, three and four.
    expect(measured()).toBe(4);
  });
});

describe("one set at the desk, which his brain keeps until it was shown", () => {
  it("is told of once it has been up long enough to read, and once", () => {
    const { hear, hearOnce, run, read } = page();
    expect(hearOnce("Tea.")).toBe(true);
    expect(run(FRAME)).toEqual(["Tea."]);
    run(SEEN_S - 1);
    expect(read()).toEqual([]);
    run(1.5);
    expect(read()).toEqual(["Tea."]);
    run(60);
    expect(read()).toEqual([]);
    hear("Discord's.");
    run(60);
    expect(read(), "one of a schedule's is not his to tell").toEqual([]);
  });

  it("isn't while he is quiet, or you are away, or you talked over it", () => {
    const { hearOnce, run, read, asks } = page(30);
    hearOnce("Tea.", true);
    run(60, { quiet: true });
    expect(read()).toEqual([]);
    run(1);
    asks("t1");
    run(20, { ended: false });
    expect(read(), "up a second").toEqual([]);
    run(20, { away: true });
    expect(read(), "up, and nobody there").toEqual([]);
    run(4);
    expect(read()).toEqual(["Tea."]);
  });

  it("tells of each it gathered", () => {
    const { hearOnce, hear, run, read } = page(30);
    hearOnce("Tea.", true);
    hear("Discord's.");
    hearOnce("Post.", true);
    run(1, { quiet: true });
    expect(run(10)).toHaveLength(1);
    expect(read()).toEqual(["Tea.", "Post."]);
  });

  it("sent again, isn't given again: one that waits, one up, or one read", () => {
    const { hearOnce, run, read } = page(30);
    hearOnce("Tea.", true);
    run(1, { quiet: true });
    expect(hearOnce("Tea."), "waiting").toBe(false);
    expect(run(1)).toHaveLength(1);
    expect(hearOnce("Tea."), "up").toBe(false);
    run(5);
    expect(read()).toEqual(["Tea."]);
    // His brain never heard it: told again.
    expect(hearOnce("Tea."), "read").toBe(false);
    expect(read()).toEqual(["Tea."]);
    expect(run(60)).toEqual([]);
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
