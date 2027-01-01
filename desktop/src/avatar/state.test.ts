/**
 * The turn the bubble shows: the brain's frames in the orders
 * companion_api.py sends them (a turn's tokens, then one done or error, then
 * idle; a barge-in's cancelled turn ending after the new one is asked).
 */
import { describe, expect, it } from "vitest";
import type { ServerFrame } from "../shared/protocol";
import {
  INITIAL,
  INTERRUPTED_MARK,
  LOST_APOLOGY,
  NOTE_PREFIX,
  PRESS_PREFIX,
  apologyText,
  cancelFirst,
  isLocal,
  isReminder,
  pressOf,
  reduce,
  type TurnEvent,
  type TurnView,
} from "./state";

const asked = (turnId: string): TurnEvent => ({ kind: "asked", turnId });
const f = (frame: ServerFrame): TurnEvent => ({ kind: "frame", frame });
const state = (turn_id: string, s: "thinking" | "idle" | "speaking" = "thinking") => f({ type: "state", turn_id, state: s });
const token = (turn_id: string, delta: string, restart = false) => f({ type: "token", turn_id, delta, restart });
const progress = (turn_id: string, text: string, act?: string | null, card?: string | null) =>
  f({ type: "progress", turn_id, text, act, ...(card === undefined ? {} : { card }) });
const done = (turn_id: string, text: string, more: { images?: string[]; interrupted?: boolean } = {}) =>
  f({ type: "done", turn_id, text, images: more.images ?? [], interrupted: more.interrupted ?? false });
const error = (turn_id: string | null, text: string, code: "busy" | "turn_failed" | "bad_frame" = "turn_failed") =>
  f({ type: "error", turn_id, code, text });

function run(...events: TurnEvent[]): TurnView {
  return events.reduce(reduce, INITIAL);
}

describe("the turn the bubble shows", () => {
  it("starts with nothing, and asking shows the new turn thinking", () => {
    expect(INITIAL.turnId).toBeNull();
    expect(INITIAL.ended).toBe(true);
    const v = run(asked("t1"));
    expect(v).toMatchObject({ turnId: "t1", phase: "thinking", reply: "", progress: null, apology: null, ended: false });
    expect(cancelFirst(INITIAL)).toBeNull();
    expect(cancelFirst(v)).toBe("t1");
  });

  /** Never mind (plan 22, R15): the brain's turn ends where it stands, its
   * words so far kept for the bubble's going; nothing else is touched. */
  it("ends the brain's turn shown on Never mind, and leaves any other as it is", () => {
    const dismissed: TurnEvent = { kind: "dismissed" };
    const on = run(asked("t1"), state("t1"), token("t1", "Let me see"), progress("t1", "Looking it up", "search"));
    expect(on.progress).not.toBeNull();
    const v = reduce(on, dismissed);
    expect(v).toMatchObject({ turnId: "t1", reply: "Let me see", progress: null, act: null, phase: "idle", ended: true });
    expect(v.revision).toBe(on.revision + 1);
    expect(cancelFirst(v)).toBeNull();
    // Over already, or nothing shown: nothing to do.
    expect(reduce(v, dismissed)).toBe(v);
    expect(reduce(INITIAL, dismissed)).toBe(INITIAL);
    const over = run(asked("t2"), done("t2", "Good evening."));
    expect(reduce(over, dismissed)).toBe(over);
    // A listening turn is its press's to end.
    const press = run({ kind: "listening", press: 3 });
    expect(press.ended).toBe(false);
    expect(reduce(press, dismissed)).toBe(press);
  });

  it("keeps what the brain heard for the shown turn, until the next", () => {
    const stt = (turn_id: string, text: string) => f({ type: "stt", turn_id, text });
    let v = run(asked("t1"), state("t1"));
    expect(v.heard).toBeNull();
    const before = v.revision;
    v = reduce(v, stt("t1", "what time is it"));
    expect(v.heard).toBe("what time is it");
    expect(v.revision, "the bubble shows it").toBe(before + 1);
    expect(reduce(v, stt("t2", "another turn's"))).toBe(v);
    v = reduce(v, done("t1", "Half past nine, sir."));
    expect(v.heard, "kept with the reply").toBe("what time is it");
    expect(reduce(v, stt("t1", "late"))).toBe(v);
    expect(run(asked("t1"), stt("t1", "x"), asked("t2")).heard).toBeNull();
    expect(run(asked("t1"), stt("t1", "x"), { kind: "listening", press: 2 }).heard).toBeNull();
    expect(INITIAL.heard).toBeNull();
  });

  it("keeps his mood for the shown turn, the newest standing, until the next", () => {
    const mood = (turn_id: string, m: "dry" | "pleased" | "alarmed" | "weary") => f({ type: "mood", turn_id, mood: m });
    expect(INITIAL.mood).toBeNull();
    let v = run(asked("t1"), state("t1"));
    expect(v.mood).toBeNull();
    const before = v.revision;
    v = reduce(v, mood("t1", "alarmed"));
    expect(v.mood).toBe("alarmed");
    expect(v.revision, "the bubble doesn't show it").toBe(before);
    expect(reduce(v, mood("t1", "alarmed")), "the same again changes nothing").toBe(v);
    expect(reduce(v, mood("t2", "weary")), "another turn's").toBe(v);
    v = reduce(v, token("t1", "Let me look."));
    v = reduce(v, mood("t1", "pleased"));
    expect(v.mood, "a later part's").toBe("pleased");
    v = reduce(v, done("t1", "Found it, sir."));
    expect(v.mood, "kept with the reply").toBe("pleased");
    expect(reduce(v, mood("t1", "dry")), "not after its end").toBe(v);
    expect(run(asked("t1"), mood("t1", "weary"), asked("t2")).mood).toBeNull();
    expect(run(asked("t1"), mood("t1", "weary"), { kind: "listening", press: 2 }).mood).toBeNull();
    const ended = run(asked("t1"), mood("t1", "weary"), done("t1", "x"));
    expect(reduce(ended, { kind: "unheard", why: "Nothing heard." }).mood).toBeNull();
  });

  it("keeps the card a tool places something on until the next turn, and doesn't show it", () => {
    expect(INITIAL.place).toBeNull();
    let v = run(asked("t1"), state("t1"), progress("t1", "Consulting the library.", "read"));
    const { revision } = v;
    v = reduce(v, progress("t1", "Leaving a note on the desk.", "place", "desk"));
    expect([v.place, v.act]).toEqual(["desk", "read"]);
    expect(v.revision, "the notice is new; the card isn't shown").toBe(revision + 1);
    expect(reduce(v, progress("t1", "Leaving a note on the desk.", "place", "desk")), "the same again").toBe(v);
    const moved = reduce(v, progress("t1", "Leaving a note on the desk.", "place", "clock"));
    expect([moved.place, moved.revision], "another card under the same words: kept, not shown").toEqual(["clock", v.revision]);
    // Another tool's notice, his words, the turn's end: it stays.
    for (const later of [progress("t1", "One moment.", "write"), progress("t1", "x", null), token("t1", "Done, sir."),
      done("t1", "Done, sir."), state("t1", "idle")]) {
      v = reduce(v, later);
      expect(v.place).toBe("desk");
    }
    expect(reduce(v, asked("t2")).place, "a new turn").toBeNull();
    // Only a place, and only with a card.
    for (const [act, card] of [["place", null], ["place", ""], ["place", undefined], ["write", "desk"], [undefined, "desk"]] as const) {
      expect(run(asked("t1"), progress("t1", "x", act, card)).place, `${act} ${card}`).toBeNull();
    }
    const two = run(asked("t1"), progress("t1", "x", "place", "desk"), progress("t1", "y", "place", "clock"));
    expect(two.place, "the newest").toBe("clock");
    expect(reduce(two, progress("t2", "x", "place", "desk")), "another turn's").toBe(two);
  });

  it("keeps what he does for a tool until his next words, or the turn's end", () => {
    const reads = [asked("t1"), state("t1"), progress("t1", "Consulting the library.", "read")];
    expect(INITIAL.act).toBeNull();
    let v = run(...reads);
    expect(v.act).toBe("read");
    expect(reduce(v, state("t1", "thinking")), "still at it").toBe(v);
    const { revision } = v;
    v = reduce(v, progress("t1", "Consulting the library.", "write"));
    expect([v.act, v.revision], "another tool's, under the same words: the bubble doesn't show it").toEqual(["write", revision]);
    // Their notices come together, before the first tool is run.
    for (const other of [null, undefined, "place", "juggle"]) {
      expect(reduce(v, progress("t1", "One moment.", other)).act, `a tool's that has no clip: ${other}`).toBe("write");
      expect(run(asked("t1"), progress("t1", "One moment.", other)).act, `${other}, alone`).toBeNull();
    }
    expect(reduce(v, progress("t2", "x", "read")), "another turn's").toBe(v);
    for (const over of [
      token("t1", "It is"), token("t1", ""), token("t1", "Well", true), done("t1", "It is."), error("t1", "Forgive me."),
      asked("t2"), { kind: "lost" }, { kind: "listening", press: 4 },
    ] as TurnEvent[]) expect(reduce(run(...reads), over).act, JSON.stringify(over)).toBeNull();
    expect(reduce(run(...reads), { kind: "unheard", why: "Nothing heard." }).act, "a notice over it").toBe("read");
    expect(run(...reads, token("t1", "Let me see."), progress("t1", "Looking again.", "read")).act).toBe("read");
  });

  it("keeps one notice of a doc he goes through, however far he is", () => {
    const line = "📝 Going through your doc.";
    const v = run(asked("t1"), progress("t1", line), ...[1, 2, 3].map((n) => progress("t1", `${line} (part ${n} of 9)`)), progress("t1", "Looking (part 2 of 3) up."));
    expect(v.notices).toEqual([line, "Looking (part 2 of 3) up."]);
    expect(reduce(v, progress("t1", `${line} (part 4 of 9)`)).progress, "the bubble says it").toBe(`${line} (part 4 of 9)`);
  });

  it("gives a reminder as a turn of the page's own, over as it begins, with a look at his watch", () => {
    const reminder = (id: number, late: string | null = null): TurnEvent => ({ kind: "reminder", id, text: "Time for tea, sir.", late, count: 1, more: 0, quiet: false });
    const before = run(asked("t1"), progress("t1", "x", "read"), done("t1", "It is done.", { interrupted: true, images: ["a"] }));
    const v = reduce(before, reminder(1, "3:00 PM"));
    expect(v).toEqual({ ...INITIAL, turnId: "reminder-1", reply: "Time for tea, sir.", late: "3:00 PM", gathered: 1, quieted: false, act: "watch", revision: before.revision + 1 });
    expect([v.ended, v.phase]).toEqual([true, "idle"]);
    expect([isLocal(v.turnId), isReminder(v.turnId), cancelFirst(v), pressOf(v.turnId)]).toEqual([true, true, null, null]);
    expect(["t1", "ptt-1", "note-2", null].map(isReminder)).toEqual([false, false, false, false]);
    expect(reduce(v, reminder(2)), "the next").toMatchObject({ turnId: "reminder-2", late: null });
    // Gathered while the owner was away (R13): how many, for its note.
    expect(reduce(v, { kind: "reminder", id: 3, text: "3:00 PM: Tea.\n3:05 PM: Bed.", late: null, count: 2, more: 0, quiet: false }).gathered).toBe(2);
    // No room for all of them: how many are to come (no. 36).
    expect(reduce(v, { kind: "reminder", id: 3, text: "Tea.", late: null, count: 1, more: 4, quiet: false })).toMatchObject({ gathered: 1, more: 4 });
    // Those that waited for his quiet to end (plan 22, R16) say so.
    expect(reduce(v, { kind: "reminder", id: 3, text: "3:00 PM: Tea.\n3:05 PM: Bed.", late: null, count: 2, more: 0, quiet: true })).toMatchObject({ gathered: 2, quieted: true });
    expect(reduce(v, asked("t9")), "a turn of the owner's gathers none").toMatchObject({ gathered: 0, quieted: false });
    // What comes late for the turn before it isn't its own, and it goes as any turn does.
    for (const e of [token("t1", "x"), done("t1", "x"), { kind: "lost" }] as TurnEvent[]) expect(reduce(v, e)).toBe(v);
    for (const e of [asked("t2"), { kind: "listening", press: 3 }, { kind: "unheard", why: "Nothing heard." }] as TurnEvent[]) {
      const after = reduce(v, e);
      expect([after.reply, after.late, after.act], JSON.stringify(e)).toEqual(["", null, null]);
    }
  });

  it("gives none over a turn that is still on", () => {
    for (const on of [run(asked("t1"), token("t1", "Good")), run({ kind: "listening", press: 1 })]) {
      expect(reduce(on, { kind: "reminder", id: 1, text: "Tea.", late: null, count: 1, more: 0, quiet: false })).toBe(on);
      expect(reduce(on, { kind: "tour", turnId: "tour-1", text: "Good evening." })).toBe(on);
    }
  });

  it("gives a step of the tour as a turn of the page's own, over as it begins", () => {
    const step = (n: number, text: string): TurnEvent => ({ kind: "tour", turnId: `tour-${n}`, text });
    const before = run(asked("t1"), progress("t1", "x", "read"), done("t1", "It is done."));
    const v = reduce(before, step(1, "Good evening."));
    expect(v).toEqual({ ...INITIAL, turnId: "tour-1", reply: "Good evening.", revision: before.revision + 1 });
    expect([v.ended, v.phase, v.act, v.mood]).toEqual([true, "idle", null, null]);
    expect([isLocal(v.turnId), isReminder(v.turnId), cancelFirst(v), pressOf(v.turnId)]).toEqual([true, false, null, null]);
    const next = reduce(v, step(2, "No face to speak of."));
    expect(next).toMatchObject({ turnId: "tour-2", reply: "No face to speak of.", revision: v.revision + 1 });
    // Nothing late of the brain's is its own; a reminder or a turn takes its place.
    for (const e of [token("t1", "x"), done("t1", "x"), { kind: "lost" }] as TurnEvent[]) expect(reduce(v, e)).toBe(v);
    expect(reduce(v, { kind: "reminder", id: 4, text: "Tea.", late: null, count: 1, more: 0, quiet: false }).turnId).toBe("reminder-4");
    expect(reduce(v, asked("t2")).reply).toBe("");
  });

  it("streams tokens, and a restart replaces what came before", () => {
    let v = run(asked("t1"), state("t1"), token("t1", "Good "), token("t1", "eve"));
    expect(v.reply).toBe("Good eve");
    v = reduce(v, token("t1", "Let me look.", true));
    expect(v.reply).toBe("Let me look.");
    v = reduce(v, token("t1", " Ah."));
    expect(v.reply).toBe("Let me look. Ah.");
  });

  it("ends on done's text, which supersedes the tokens, and goes idle", () => {
    const v = run(asked("t1"), token("t1", "Good evenin"), progress("t1", "🌐 Looking"), done("t1", "Good evening, sir."), state("t1", "idle"));
    expect(v).toMatchObject({ reply: "Good evening, sir.", progress: null, phase: "idle", ended: true, interrupted: false });
    expect(cancelFirst(v)).toBeNull();
  });

  it("takes the interrupted mark off, and says so", () => {
    let v = run(asked("t1"), token("t1", "Well, sir"), done("t1", `Well, sir${INTERRUPTED_MARK}`, { interrupted: true }));
    expect(v.reply).toBe("Well, sir");
    expect(v.interrupted).toBe(true);
    // Cut off before a word: the mark alone, as the brain trims it.
    v = run(asked("t2"), done("t2", "[interrupted]", { interrupted: true }));
    expect(v.reply).toBe("");
    expect(v.interrupted).toBe(true);
    // A reply that merely ends so, not interrupted, is left as it is.
    v = run(asked("t3"), done("t3", `Quote: ${INTERRUPTED_MARK}`));
    expect(v.reply).toBe(`Quote: ${INTERRUPTED_MARK}`);
  });

  it("counts the pictures and keeps none of them", () => {
    const big = `data:image/png;base64,${"A".repeat(10_000)}`;
    const v = run(asked("t1"), done("t1", "Here.", { images: [big, big] }));
    expect(v.pictures).toBe(2);
    expect(JSON.stringify(v)).not.toContain("base64");
  });

  /** Plan 22, R33: how many the shell kept, for the note: its own turn's
   * only, never more than came, and anew for each turn. */
  it("keeps how many of its pictures the shell kept", () => {
    const v = run(asked("t1"), done("t1", "Here.", { images: ["a", "b"] }));
    expect(v.kept).toBeNull();
    const kept = reduce(v, { kind: "kept", turnId: "t1", kept: 2 });
    expect(kept.kept).toBe(2);
    expect(kept.revision, "the note changes").toBe(v.revision + 1);
    expect(reduce(v, { kind: "kept", turnId: "t1", kept: 9 }).kept, "no more than came").toBe(2);
    expect(reduce(v, { kind: "kept", turnId: "t1", kept: -1 }).kept).toBe(0);
    expect(reduce(v, { kind: "kept", turnId: "t0", kept: 1 }), "another turn's").toBe(v);
    const none = run(asked("t2"), done("t2", "No pictures."));
    expect(reduce(none, { kind: "kept", turnId: "t2", kept: 0 }), "a turn with none").toBe(none);
    expect(reduce(kept, asked("t3")).kept, "a new turn").toBeNull();
  });

  /** Plan 22, R28: the note this turn left is behind a window. */
  it("keeps that the note he left is behind a window, for its own turn", () => {
    const v = run(asked("t1"), token("t1", "Noted, sir."));
    expect(v.behind).toBe(false);
    const behind = reduce(v, { kind: "behind", turnId: "t1" });
    expect([behind.behind, behind.revision]).toEqual([true, v.revision + 1]);
    expect(reduce(behind, { kind: "behind", turnId: "t1" }), "once").toBe(behind);
    expect(reduce(v, { kind: "behind", turnId: "t0" }), "another turn's").toBe(v);
    const ended = reduce(v, done("t1", "Noted, sir."));
    expect(reduce(ended, { kind: "behind", turnId: "t1" }).behind, "the turn over").toBe(true);
    expect(reduce(behind, done("t1", "Noted, sir.")).behind).toBe(true);
    expect(reduce(behind, asked("t2")).behind, "a new turn").toBe(false);
  });

  it("ends a failed turn with his apology, its backticks taken off, the reply so far kept", () => {
    const v = run(asked("t1"), token("t1", "Let me see"), progress("t1", "🔎"),
      error("t1", "I'm afraid something went wrong, sir. (ref `ab12cd34`)"), state("t1", "idle"));
    expect(v).toMatchObject({
      reply: "Let me see", apology: "I'm afraid something went wrong, sir. (ref ab12cd34)",
      progress: null, phase: "idle", ended: true,
    });
    expect(apologyText("`a` and `b`")).toBe("a and b");
  });

  it("ends a turn the brain was too busy for (an error, and no idle after it)", () => {
    const v = run(asked("t1"), error("t1", "One moment, sir.", "busy"));
    expect(v).toMatchObject({ apology: "One moment, sir.", phase: "idle", ended: true });
  });

  it("doesn't show an error for no turn", () => {
    const before = run(asked("t1"), token("t1", "Hm"));
    expect(reduce(before, error(null, "I keep no widgets at this desk as yet, sir.", "bad_frame"))).toBe(before);
  });

  it("ignores every other turn's frames", () => {
    const before = run(asked("t1"), token("t1", "Mine"));
    for (const e of [token("t0", "late"), progress("t0", "x"), done("t0", "old"), error("t0", "old"), state("t0", "idle")]) {
      expect(reduce(before, e)).toBe(before);
    }
    // Frames with no turn at all.
    expect(reduce(before, f({ type: "ping", t: 1 }))).toBe(before);
    expect(reduce(before, f({ type: "welcome", protocol: 1, identity: "d", display_name: "D", server_caps: [], thread_id: "x" }))).toBe(before);
  });

  /** The page cancels the shown turn and asks anew; the brain ends the old
   * one (its last tokens, done and idle) before the new one starts. */
  it("after a barge-in, shows only the new turn", () => {
    let v = run(asked("t1"), state("t1"), token("t1", "A long answer"));
    expect(cancelFirst(v)).toBe("t1");
    v = reduce(v, asked("t2"));
    expect(v).toMatchObject({ turnId: "t2", reply: "", phase: "thinking", ended: false });
    for (const late of [token("t1", " that goes on"), done("t1", "A long answer that goes on [interrupted]", { interrupted: true }), state("t1", "idle")]) {
      v = reduce(v, late);
    }
    expect(v).toMatchObject({ turnId: "t2", reply: "", phase: "thinking", ended: false });
    v = [state("t2"), token("t2", "Yes, sir?"), done("t2", "Yes, sir?"), state("t2", "idle")].reduce(reduce, v);
    expect(v).toMatchObject({ turnId: "t2", reply: "Yes, sir?", phase: "idle", ended: true });
  });

  /** A say still waiting behind a cancelled turn, cancelled itself: the
   * brain ends it empty and interrupted. */
  it("ends a cancelled waiting turn empty and interrupted", () => {
    const v = run(asked("t2"), done("t2", "", { interrupted: true }), state("t2", "idle"));
    expect(v).toMatchObject({ reply: "", interrupted: true, phase: "idle", ended: true });
  });

  it("shows only the latest progress, once, and clears it at the end", () => {
    let v = run(asked("t1"), progress("t1", "🌐 Making enquiries further afield."));
    expect(v.progress).toBe("🌐 Making enquiries further afield.");
    const same = reduce(v, progress("t1", "🌐 Making enquiries further afield."));
    expect(same, "a repeat changes nothing").toBe(v);
    v = reduce(v, progress("t1", "📅 Checking the calendar."));
    expect(v.progress).toBe("📅 Checking the calendar.");
    expect(reduce(v, done("t1", "Done.")).progress).toBeNull();
  });

  it("follows the turn's phase", () => {
    let v = run(asked("t1"));
    expect(v.phase).toBe("thinking");
    v = reduce(v, state("t1", "speaking"));
    expect(v.phase).toBe("speaking");
    v = reduce(v, done("t1", "x"));
    expect(v.phase).toBe("idle");
    expect(reduce(run(asked("t2")), error("t2", "no")).phase).toBe("idle");
  });

  it("apologises for a link lost mid-turn, and only mid-turn", () => {
    const v = run(asked("t1"), token("t1", "Let me"), { kind: "lost" });
    expect(v).toMatchObject({ reply: "Let me", apology: LOST_APOLOGY, phase: "idle", ended: true });
    const over = run(asked("t1"), done("t1", "Done."));
    expect(reduce(over, { kind: "lost" })).toBe(over);
    expect(reduce(INITIAL, { kind: "lost" })).toBe(INITIAL);
    expect(LOST_APOLOGY).toMatch(/sir/);
  });

  it("takes nothing more for a turn once it has ended, but its phase", () => {
    const v = run(asked("t1"), done("t1", "Done."));
    for (const e of [token("t1", "more"), progress("t1", "x"), error("t1", "late"), done("t1", "again")]) {
      expect(reduce(v, e)).toBe(v);
    }
  });

  /** The page writes and measures only on a new revision. */
  it("moves the revision on a change the bubble shows, and only then", () => {
    let v = run(asked("t1"));
    let r = v.revision;
    v = reduce(v, state("t1", "thinking"));
    expect(v.revision, "a phase isn't shown in the bubble").toBe(r);
    v = reduce(v, state("t1", "speaking"));
    expect(v.revision).toBe(r);
    v = reduce(v, token("t1", "Hi"));
    expect(v.revision).toBe(++r);
    v = reduce(v, token("t1", ""));
    expect(v.revision, "an empty token changes nothing").toBe(r);
    v = reduce(v, progress("t1", "x"));
    expect(v.revision).toBe(++r);
    v = reduce(v, done("t1", "Hi"));
    expect(v.revision, "the progress went, and it ended").toBe(++r);
    v = reduce(v, asked("t2"));
    expect(v.revision).toBe(++r);
  });
});

describe("push-to-talk's turns", () => {
  const listening: TurnEvent = { kind: "listening", press: 1 };
  const unheard = (why: string, press?: number): TurnEvent => ({ kind: "unheard", why, press });

  it("listening is a turn of its own, under its press's local id no frame carries", () => {
    const v = run(listening);
    expect(v).toMatchObject({ turnId: `${PRESS_PREFIX}1`, phase: "listening", reply: "", apology: null, ended: false });
    expect(isLocal(v.turnId)).toBe(true);
    expect(pressOf(v.turnId)).toBe(1);
    expect(isLocal("7f3c2a10-4b5e-4f6a-9c8d-0e1f2a3b4c5d")).toBe(false);
    expect(pressOf("7f3c2a10-4b5e-4f6a-9c8d-0e1f2a3b4c5d")).toBeNull();
    expect(isLocal(`${NOTE_PREFIX}3`)).toBe(true);
    expect(pressOf(`${NOTE_PREFIX}3`)).toBeNull();
    expect(isLocal(null)).toBe(false);
    // A brain frame for any turn leaves it be.
    expect(reduce(v, token("7f3c2a10-4b5e-4f6a-9c8d-0e1f2a3b4c5d", "hi"))).toBe(v);
    // The next press is a new turn, so the bubble comes up for it.
    const again = reduce(v, { kind: "listening", press: 2 });
    expect(again.turnId).toBe(`${PRESS_PREFIX}2`);
    expect(again.revision).toBeGreaterThan(v.revision);
  });

  it("another press's outcome never ends the press listening now", () => {
    const v = run(listening, { kind: "listening", press: 2 });
    expect(reduce(v, unheard("That was too short for me to hear.", 1))).toBe(v);
    const own = reduce(v, unheard("That was too short for me to hear.", 2));
    expect(own).toMatchObject({ turnId: `${PRESS_PREFIX}2`, apology: "That was too short for me to hear.", ended: true });
  });

  it("a link lost while listening leaves the turn to its clip", () => {
    const v = run(listening);
    expect(reduce(v, { kind: "lost" })).toBe(v);
    const after = run(listening, { kind: "lost" }, unheard("I'm not connected to my brain just now.", 1));
    expect(after).toMatchObject({
      turnId: v.turnId, phase: "idle", apology: "I'm not connected to my brain just now.", ended: true,
    });
  });

  it("the clip sent, the brain's turn takes its place", () => {
    const v = run(listening, asked("t1"), state("t1"), token("t1", "Good evening."));
    expect(v).toMatchObject({ turnId: "t1", phase: "thinking", reply: "Good evening.", ended: false });
  });

  it("a refusal, a newer press's, never ends the press listening: its notice until its own outcome", () => {
    const v = run(listening);
    const refused = reduce(v, unheard("I'm not connected to my brain just now."));
    expect(refused).toMatchObject({ turnId: v.turnId, phase: "listening", progress: "I'm not connected to my brain just now.", ended: false });
    const own = reduce(refused, unheard("I'm not connected to my brain just now.", 1));
    expect(own).toMatchObject({ turnId: v.turnId, apology: "I'm not connected to my brain just now.", progress: null, ended: true });
  });

  it("unheard ends a listening turn with why", () => {
    const v = run(listening, unheard("That was too short for me to hear.", 1));
    expect(v).toMatchObject({ phase: "idle", apology: "That was too short for me to hear.", ended: true });
    expect(isLocal(v.turnId)).toBe(true);
  });

  /** Esc while he listens (plan 22, R32). */
  it("thrown away, ends its own listening turn with a word and no apology, and is nothing to another turn", () => {
    const thrown = (press?: number): TurnEvent => ({ kind: "unheard", why: "Forgotten, sir.", press, thrown: true });
    const v = run(listening, thrown(1));
    expect(v).toMatchObject({ turnId: `${PRESS_PREFIX}1`, reply: "Forgotten, sir.", apology: null, phase: "idle", ended: true });
    expect(v.revision).toBeGreaterThan(run(listening).revision);
    for (const other of [run(listening, { kind: "listening", press: 2 }), run(asked("t1"), token("t1", "Good")), run(asked("t1"), done("t1", "Quite.")), v, INITIAL]) {
      expect(reduce(other, thrown(1))).toBe(other);
    }
    expect(reduce(run(listening), thrown()), "of no press").toEqual(run(listening));
    const over = run(listening, { kind: "unheard", why: "The microphone went away while it was in use.", press: 1 });
    expect(reduce(over, thrown(1)), "nothing to one that is over").toBe(over);
  });

  it("the turn a clip asks keeps what the clip was like, and whether the brain heard nothing in it", () => {
    const clip = { full: true, heard: "faint" as const };
    const v = run(listening, { kind: "asked", turnId: "t1", clip });
    expect(v).toMatchObject({ clip, silent: false });
    const error = (silent?: boolean) => f({ type: "error", turn_id: "t1", code: "stt_failed", text: "I heard nothing at all, sir.", silent });
    expect(reduce(v, error(true))).toMatchObject({ clip, silent: true, ended: true });
    expect(reduce(v, error(false)).silent, "its transcriber failed").toBe(false);
    expect(reduce(v, error()).silent, "a brain from before it says").toBe(false);
    expect(reduce(v, { kind: "lost" }).silent).toBe(false);
    expect(run(listening, { kind: "asked", turnId: "t1", clip }, asked("t2")).clip, "a typed one has none").toBeNull();
  });

  it("unheard with nothing showing shows why on its own", () => {
    const v = run(unheard("My brain can't hear yet: type to me instead."));
    expect(v).toMatchObject({ phase: "idle", apology: "My brain can't hear yet: type to me instead.", ended: true });
    expect(isLocal(v.turnId)).toBe(true);
    // After a turn that ended, too: a new local turn, so the bubble comes up.
    const after = run(asked("t1"), done("t1", "Quite."), unheard("x"));
    expect(after).toMatchObject({ apology: "x", ended: true, reply: "" });
    expect(after.turnId).not.toBe("t1");
  });

  it("unheard over a reply the brain is still giving is its notice, the reply kept", () => {
    const giving = run(asked("t1"), token("t1", "Well, sir"));
    const v = reduce(giving, unheard("My brain can't hear yet: type to me instead."));
    expect(v).toMatchObject({
      turnId: "t1", reply: "Well, sir", progress: "My brain can't hear yet: type to me instead.", ended: false,
    });
    expect(v.revision).toBeGreaterThan(giving.revision);
    expect(reduce(v, unheard("My brain can't hear yet: type to me instead."))).toBe(v);
    expect(reduce(v, done("t1", "Well, sir."))).toMatchObject({ progress: null, ended: true, reply: "Well, sir." });
  });

  it("listening is a barge-in: the reply running is the one to cancel", () => {
    const giving = run(asked("t1"), token("t1", "Well"));
    expect(cancelFirst(giving)).toBe("t1");
    const v = reduce(giving, listening);
    // A listening turn is the page's own: nothing to cancel at the brain.
    expect(cancelFirst(v)).toBeNull();
    expect(reduce(v, done("t1", "Well, sir."))).toBe(v);
  });
});
