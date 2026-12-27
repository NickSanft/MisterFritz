/**
 * His words for a screen reader (announce.ts; plan 22, R34): what is told as
 * a turn ends, once, and what isn't; and the shell's command.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";
import { ANNOUNCE_CMD, announce, announceArgs, announcementFor, Teller, TOLD_MAX, type Announcement, type Told } from "./announce";
import { BEHIND, FULL, NOTHING_TO_SAY, THE_REST, TOO_QUIET } from "./BubbleView";
import { reportsFor } from "./said";
import { INITIAL, LOST_APOLOGY, reduce, type TurnEvent, type TurnView } from "./state";
import type { ServerFrame } from "../shared/protocol";
import fixture from "./wire.fixture.json";

const f = (frame: Record<string, unknown>): TurnEvent => ({ kind: "frame", frame: frame as unknown as ServerFrame });
const asked = (turnId: string, text?: string): TurnEvent => ({ kind: "asked", turnId, text });
const token = (turn_id: string, delta: string): TurnEvent => f({ type: "token", turn_id, delta, restart: false });
const done = (turn_id: string, text: string, images: string[] = []): TurnEvent => f({ type: "done", turn_id, text, interrupted: false, images });

/** Everything told as `events` come, as main.ts does it. */
function play(events: TurnEvent[], more: Partial<Told> = {}): { told: Announcement[]; view: TurnView } {
  let view: TurnView = INITIAL;
  const told: Announcement[] = [];
  for (const e of events) {
    const next = reduce(view, e);
    if (next === view) continue;
    const a = announcementFor(view, next, e, { aloud: false, reported: reportsFor(view, next, e).length > 0, ...more });
    if (a !== null) told.push(a);
    view = next;
  }
  return { told, view };
}
const words = (events: TurnEvent[], more?: Partial<Told>): string[] => play(events, more).told.map((a) => a.words);

describe("what a screen reader is told", () => {
  it("is his answer once, whole, as it ends, without Markdown's marks", () => {
    const { told } = play([
      asked("t1", "Where?"), f({ type: "progress", turn_id: "t1", text: "Looking" }), token("t1", "**Par"), token("t1", "is**, sir."),
      done("t1", "**Paris**, sir."), f({ type: "state", turn_id: "t1", state: "idle" }), { kind: "kept", turnId: "t1", kept: 0 },
    ]);
    expect(told).toEqual([{ words: "Fritz: Paris, sir.", logged: true }]);
    expect(words([asked("t1", "Hm?"), done("t1", "")])).toEqual([`Fritz: ${NOTHING_TO_SAY}`]);
  });

  it("is his apology too, after what he had said", () => {
    expect(words([asked("t1", "Go on"), token("t1", "Well, "), f({ type: "error", turn_id: "t1", code: "x", text: "Forgive me (ref `ab`)." })]))
      .toEqual(["Fritz: Well, Forgive me (ref ab)."]);
    expect(words([asked("t1", "Hello"), { kind: "lost" }])).toEqual([`Fritz: ${LOST_APOLOGY}`]);
  });

  it("is that pictures came, once, though they are kept later", () => {
    const events = [asked("t1", "Draw"), done("t1", "Here, sir.", ["a", "b"]), { kind: "kept", turnId: "t1", kept: 2 } as TurnEvent];
    expect(words(events)).toEqual(["Fritz: 2 pictures came with this. Here, sir."]);
  });

  it("is that his note is behind a window, with his answer or, come after it, by itself (R28)", () => {
    const behind: TurnEvent = { kind: "behind", turnId: "t1" };
    const over = done("t1", "Noted, sir.");
    expect(play([asked("t1", "Note it"), behind, over]).told).toEqual([{ words: `Fritz: ${BEHIND}. Noted, sir.`, logged: true }]);
    expect(play([asked("t1", "Note it"), over, behind, behind]).told).toEqual([
      { words: "Fritz: Noted, sir.", logged: true },
      { words: `Fritz: ${BEHIND}.`, logged: false },
    ]);
    // He says the answer aloud, not the line.
    expect(words([asked("t1"), behind, over], { aloud: true })).toEqual([`Fritz: ${BEHIND}.`]);
    // Nor is it told in place of the answer, if his voice then fails him.
    const told: string[] = [];
    const teller = new Teller((a) => told.push(a.words));
    let view = reduce(INITIAL, asked("t1"));
    for (const e of [over, behind]) {
      const next = reduce(view, e);
      teller.moved(view, next, e, { aloud: true, reported: true });
      view = next;
    }
    expect(told).toEqual([`Fritz: ${BEHIND}.`]);
    teller.unsaid("t1");
    expect(told).toEqual([`Fritz: ${BEHIND}.`, "Fritz: Noted, sir."]);
  });

  it("is a note, a tip, and a press nothing came of, which What he said hasn't", () => {
    expect(play([{ kind: "unheard", why: "One at a time, sir." }]).told).toEqual([{ words: "Fritz: One at a time, sir.", logged: true }]);
    expect(play([{ kind: "tip", text: "Double-click me, sir." }]).told).toEqual([{ words: "Fritz: Double-click me, sir.", logged: true }]);
    expect(play([{ kind: "listening", press: 3 }, { kind: "unheard", why: "I heard nothing.", press: 3 }]).told)
      .toEqual([{ words: "Fritz: I heard nothing.", logged: false }]);
  });

  it("is that a clip was thrown away, or was too quiet or too long, with his answer", () => {
    expect(play([{ kind: "listening", press: 3 }, { kind: "unheard", why: "Forgotten, sir.", press: 3, thrown: true }]).told)
      .toEqual([{ words: "Fritz: Forgotten, sir.", logged: false }]);
    const clip = (full: boolean, heard: "well" | "faint"): TurnEvent => ({ kind: "asked", turnId: "t1", clip: { full, heard } });
    expect(words([clip(true, "well"), done("t1", "Quite so.")])).toEqual([`Fritz: ${FULL}. Quite so.`]);
    const silent = f({ type: "error", turn_id: "t1", code: "stt_failed", text: "I heard nothing at all, sir.", silent: true });
    expect(words([clip(false, "faint"), silent])).toEqual([`Fritz: ${TOO_QUIET.faint}. I heard nothing at all, sir.`]);
  });

  it("is a reminder as it is shown; one given late, or with others, was in What he said before", () => {
    const given = (more: object): TurnEvent => ({ kind: "reminder", id: 1, text: "Tea, sir.", late: null, count: 1, more: 0, quiet: false, ...more });
    expect(play([given({})]).told).toEqual([{ words: "A reminder from Fritz: Tea, sir.", logged: true }]);
    expect(play([given({ late: "3:05 PM" })]).told).toEqual([{ words: "Fritz: A reminder from 3:05 PM. Tea, sir.", logged: false }]);
    expect(play([given({ count: 2, text: "3:05 PM: Tea.\n3:35 PM: Stretch." })]).told)
      .toEqual([{ words: "Fritz: While you were away. 3:05 PM: Tea.\n3:35 PM: Stretch.", logged: false }]);
    // Each one, the second straight after the first.
    expect(words([given({}), given({ id: 2, text: "Stretch." })])).toEqual(["A reminder from Fritz: Tea, sir.", "A reminder from Fritz: Stretch."]);
  });

  it("isn't a reminder again as its bubble, still up, says when it came", () => {
    const given = (more: object): TurnEvent => ({ kind: "reminder", id: 1, text: "Tea, sir.", late: null, count: 1, more: 0, quiet: false, ...more });
    expect(words([given({}), given({ id: 2, late: "3:05 PM", again: true })])).toEqual(["A reminder from Fritz: Tea, sir."]);
  });

  it("is why he won't hear more while he answers, once, and not while he listens", () => {
    const why: TurnEvent = { kind: "unheard", why: "My microphone is off, sir." };
    expect(play([asked("t1", "Go on"), token("t1", "Once"), why, why, done("t1", "Once upon a time.")]).told).toEqual([
      { words: "Fritz: My microphone is off, sir.", logged: false },
      { words: "Fritz: Once upon a time.", logged: true },
    ]);
    expect(words([{ kind: "listening", press: 3 }, why])).toEqual([]);
  });

  it("isn't what he says aloud, but what goes with it is", () => {
    const aloud = { aloud: true };
    expect(words([asked("t1"), done("t1", "Paris, sir.")], aloud)).toEqual([]);
    expect(words([asked("t1"), done("t1", "Here.", ["a"])], aloud)).toEqual(["Fritz: 1 picture came with this."]);
    expect(words([asked("t1"), token("t1", "Well"), { kind: "lost" }], aloud)).toEqual([`Fritz: ${LOST_APOLOGY}`]);
  });

  it("isn't a turn not over, one Never mind ended or a new one took the place of, or the tour", () => {
    expect(words([asked("t1", "Go on"), token("t1", "Once upon a time")])).toEqual([]);
    expect(words([asked("t1", "Go on"), token("t1", "Once"), { kind: "dismissed" }])).toEqual([]);
    expect(words([asked("t1", "Go on"), token("t1", "Once"), asked("t2", "Stop")])).toEqual([]);
    expect(words([{ kind: "tour", turnId: "tour-1", text: "Good evening." }])).toEqual([]);
  });

  it("is cut after a word when it is long, and says where the rest is", () => {
    const long = "sixteen letters. ".repeat(200).trim();
    const [told] = words([asked("t1", "All of it"), done("t1", long)]);
    expect(told.startsWith("Fritz: sixteen letters. sixteen")).toBe(true);
    expect(told.endsWith(`… ${THE_REST}`)).toBe(true);
    const kept = told.slice("Fritz: ".length, -`… ${THE_REST}`.length);
    expect(long.startsWith(kept) && [" ", undefined].includes(long[kept.length])).toBe(true);
    expect(kept.length).toBeGreaterThan(TOLD_MAX - 20);
    expect([...kept].length).toBeLessThanOrEqual(TOLD_MAX);
    const fits = "x".repeat(TOLD_MAX);
    expect(words([asked("t1", "?"), done("t1", fits)])).toEqual([`Fritz: ${fits}`]);
    // No word to cut after, nor half a character left.
    expect(words([asked("t1", "?"), done("t1", "🎩".repeat(TOLD_MAX + 1))])).toEqual([`Fritz: ${"🎩".repeat(TOLD_MAX)}… ${THE_REST}`]);
  });
});

describe("what he says aloud", () => {
  const steps = (aloud: boolean) => {
    const told: string[] = [];
    const teller = new Teller((a) => told.push(a.words));
    let view: TurnView = INITIAL;
    const go = (e: TurnEvent): void => {
      const next = reduce(view, e);
      teller.moved(view, next, e, { aloud, reported: true });
      view = next;
    };
    return { told, teller, go };
  };

  it("is told once, whole, if his voice fails him, and only the answer it failed", () => {
    const { told, teller, go } = steps(true);
    go(asked("t1"));
    go(done("t1", "Paris, sir."));
    expect(told).toEqual([]);
    teller.unsaid("t0");
    teller.unsaid(null);
    expect(told).toEqual([]);
    // The turn's own later frames leave it owed.
    go(f({ type: "state", turn_id: "t1", state: "idle" }));
    teller.unsaid("t1");
    teller.unsaid("t1");
    expect(told).toEqual(["Fritz: Paris, sir."]);
    // One before it ended is told as it ends; one a new turn has taken the
    // place of isn't told at all.
    go(asked("t2"));
    teller.unsaid("t2");
    go(done("t2", "Rome, sir."));
    go(asked("t3"));
    teller.unsaid("t2");
    expect(told).toHaveLength(1);
  });

  it("isn't told again when it was told as it ended", () => {
    const { told, teller, go } = steps(false);
    go(asked("t1"));
    go(done("t1", "Paris, sir."));
    teller.unsaid("t1");
    expect(told).toEqual(["Fritz: Paris, sir."]);
  });

  it("goes for the tour's lines too: told, unless he says them and his voice holds", () => {
    const { told, teller } = steps(false);
    teller.line("tour-1", "Press **Ctrl+Alt+F**, sir.", false);
    expect(told).toEqual(["Fritz: Press Ctrl+Alt+F, sir."]);
    teller.unsaid("tour-1");
    teller.line("tour-2", "And so on.", true);
    expect(told).toHaveLength(1);
    teller.unsaid("tour-2");
    expect(told).toEqual(["Fritz: Press Ctrl+Alt+F, sir.", "Fritz: And so on."]);
    teller.line("tour-3", "One.", true);
    teller.line("tour-4", "Two.", false);
    teller.unsaid("tour-3");
    expect(told).toHaveLength(3);
  });
});

describe("telling it", () => {
  it("is the shell's command; one it couldn't tell is let go, his words not in the log", async () => {
    expect(ANNOUNCE_CMD).toBe(fixture.commands.avatarAnnounce.name);
    expect(Object.keys(announceArgs("x", true))).toEqual(fixture.commands.avatarAnnounce.args);
    const call = vi.fn(async () => undefined);
    await announce({ words: "Fritz: Paris.", logged: false }, call as never);
    expect(call).toHaveBeenCalledExactlyOnceWith("avatar_announce", { words: "Fritz: Paris.", logged: false });
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    await announce({ words: "Fritz: Paris.", logged: false }, vi.fn(async () => Promise.reject(new Error("no window"))) as never);
    expect(warn).toHaveBeenCalledOnce();
    expect(JSON.stringify(warn.mock.calls)).not.toContain("Paris");
    warn.mockRestore();
  });

  it("is done by the page as each turn moves on, after What he said has it", () => {
    const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
    expect(main).toContain(`  const reports = reportsFor(was, turn, e);
  for (const r of reports) void said.send(r);
  // And told to a screen reader, unless he says it aloud (R34).
  const why = status?.parked === true ? whyNot(was, turn, e) : null;
  // A reply cut short is told as any, and waits for him with its apology.
  const begun = turn.reply !== "";
  if (why === null || begun) teller.moved(was, turn, e, { aloud: speech.says(turn.turnId), reported: reports.length > 0 });
`);
    expect(main).toContain("const teller = new Teller(announce);");
    expect(main).toContain("unsaid: (id) => teller.unsaid(id) });");
    // An answer cut short by the link, not by the owner; not one that ends
    // with it, whose apology is told.
    expect(main).toContain(`  const saying = turn.ended && speech.busy;
  if (wasOnline && s.link !== "online") {
    speech.stop();
    apply({ kind: "lost" });
    if (saying) teller.unsaid(turn.turnId);
`);
    // The tour's line, once it is known whether he has a voice.
    expect(main).toContain(`    if (begun.bubble !== null && tour.turn === begun.turnId) teller.line(begun.turnId, begun.bubble, aloud);
  };
  if (say === null) return line(false);
  void voiceReady().then((ready) => {
    line(ready);
`);
  });
});
