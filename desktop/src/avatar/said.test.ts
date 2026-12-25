/**
 * What he said, his page's half (R3): what it reports to the shell as each
 * turn moves on, and how it sends it.
 */
import { describe, expect, it, vi } from "vitest";
import type { ServerFrame } from "../shared/protocol";
import fixture from "./wire.fixture.json";
import { reminderReport, reportsFor, SAID_CMD, saidArgs, SaidSender, type Report } from "./said";
import { INITIAL, LOST_APOLOGY, NOTICES_KEPT, reduce, type TurnEvent, type TurnView } from "./state";

const f = (frame: ServerFrame): TurnEvent => ({ kind: "frame", frame });
const asked = (turnId: string, text?: string): TurnEvent => ({ kind: "asked", turnId, ...(text === undefined ? {} : { text }) });
const token = (turn_id: string, delta: string) => f({ type: "token", turn_id, delta, restart: false });
const progress = (turn_id: string, text: string) => f({ type: "progress", turn_id, text, act: null });
const done = (turn_id: string, text: string, more: { images?: string[]; interrupted?: boolean } = {}) =>
  f({ type: "done", turn_id, text, images: more.images ?? [], interrupted: more.interrupted ?? false });

/** Every event in turn, and everything reported on the way. */
function play(events: TurnEvent[], from: TurnView = INITIAL): { view: TurnView; said: Report[] } {
  let view = from;
  const said: Report[] = [];
  for (const e of events) {
    const next = reduce(view, e);
    said.push(...reportsFor(view, next, e));
    view = next;
  }
  return { view, said };
}

const turn = (more: Partial<Report>): Report => ({ kind: "turn", asked: null, reply: "", apology: null, notices: [], cut: false, pictures: 0, ...more });

describe("the wire", () => {
  it("is the shell's: its command, its argument, the report's words", () => {
    expect(SAID_CMD).toBe(fixture.commands.avatarSaid.name);
    const sample = fixture.saidReportSample as unknown as Report;
    expect(Object.keys(saidArgs(sample))).toEqual(fixture.commands.avatarSaid.args);
    expect(Object.keys(turn({})).sort()).toEqual(Object.keys(sample).sort());
    expect(Object.keys(reminderReport("x")).sort()).toEqual(Object.keys(sample).sort());
    for (const kind of ["turn", "note", "reminder"]) expect(fixture.saidKinds).toContain(kind);
  });
});

describe("what his page reports", () => {
  it("is one entry for a turn as it ends: what was asked, his answer, his tools' notices and pictures", () => {
    const { said } = play([
      asked("t1", "What's on today?"),
      progress("t1", "Looking at your calendar"),
      progress("t1", "Looking at your calendar"),
      progress("t1", "Reading your inbox"),
      progress("t1", "Looking at your calendar"),
      token("t1", "Two things"),
      token("t1", ", sir."),
      done("t1", "Two things, sir.", { images: ["a.png"] }),
    ]);
    expect(said).toEqual([
      turn({ asked: "What's on today?", reply: "Two things, sir.", notices: ["Looking at your calendar", "Reading your inbox"], pictures: 1 }),
    ]);
    // How many were kept (R33) changes the note, not what he said.
    const after = play([asked("t2"), done("t2", "One.", { images: ["a.png"] }), { kind: "kept", turnId: "t2", kept: 1 }]);
    expect(after.view.kept).toBe(1);
    expect(after.said).toHaveLength(1);
    // Nor that his note is behind a window (R28).
    const hidden = play([asked("t3"), done("t3", "Noted."), { kind: "behind", turnId: "t3" }]);
    expect(hidden.view.behind).toBe(true);
    expect(hidden.said).toHaveLength(1);
  });

  it("says nothing until it ends, nor twice", () => {
    const { view, said } = play([asked("t1", "hi"), token("t1", "Hel")]);
    expect(said).toEqual([]);
    const after = play([done("t1", "Hello."), f({ type: "state", turn_id: "t1", state: "idle" })], view);
    expect(after.said).toHaveLength(1);
    expect(reportsFor(after.view, after.view, { kind: "lost" })).toEqual([]);
  });

  it("keeps a turn cut off by a new question, as far as it got", () => {
    const { said } = play([asked("t1", "Tell me a story"), token("t1", "Once upon"), asked("t2", "Never mind that"), done("t2", "Very good, sir.")]);
    expect(said).toEqual([
      turn({ asked: "Tell me a story", reply: "Once upon", cut: true }),
      turn({ asked: "Never mind that", reply: "Very good, sir." }),
    ]);
    // A press that barges in cuts it off too.
    const pressed = play([asked("t1", "Tell me a story"), token("t1", "Once"), { kind: "listening", press: 1 }]);
    expect(pressed.said).toEqual([turn({ asked: "Tell me a story", reply: "Once", cut: true })]);
  });

  it("marks one Never mind'd, interrupted or lost as cut off", () => {
    expect(play([asked("t1", "hi"), token("t1", "Hel"), { kind: "dismissed" }]).said).toEqual([turn({ asked: "hi", reply: "Hel", cut: true })]);
    expect(play([asked("t1", "hi"), done("t1", "Hel", { interrupted: true })]).said[0].cut).toBe(true);
    expect(play([asked("t1", "hi"), token("t1", "Hel"), { kind: "lost" }]).said).toEqual([turn({ asked: "hi", reply: "Hel", apology: LOST_APOLOGY, cut: true })]);
    // Failed: its apology, not cut off.
    const failed = play([asked("t1", "hi"), f({ type: "error", turn_id: "t1", code: "turn_failed", text: "I couldn't, sir (ref `ab12`)." })]);
    expect(failed.said).toEqual([turn({ asked: "hi", apology: "I couldn't, sir (ref ab12).", cut: false })]);
  });

  it("asks of a spoken turn what the brain heard", () => {
    const { said } = play([asked("t1"), f({ type: "stt", turn_id: "t1", text: "what time is it" }), done("t1", "Half past three, sir.")]);
    expect(said).toEqual([turn({ asked: "what time is it", reply: "Half past three, sir." })]);
  });

  it("keeps a note in his voice, and nothing of the tour, a reminder shown, or a press that heard nothing", () => {
    expect(play([{ kind: "unheard", why: "I'm being arranged, sir." }]).said).toEqual([
      { kind: "note", asked: null, reply: "", apology: "I'm being arranged, sir.", notices: [], cut: false, pictures: 0 },
    ]);
    expect(play([{ kind: "tour", turnId: "tour-1", text: "Good evening." }]).said).toEqual([]);
    expect(play([{ kind: "reminder", id: 1, text: "Tea, sir.", late: null, count: 1, more: 0, quiet: false }]).said).toEqual([]);
    expect(play([{ kind: "listening", press: 3 }, { kind: "unheard", why: "I didn't catch that.", press: 3 }]).said).toEqual([]);
    // A turn with nothing in it, Never mind'd at once, isn't kept.
    expect(play([asked("t1"), { kind: "dismissed" }]).said).toEqual([]);
    // Nor a clip the brain heard nothing in, nor one the link was lost on.
    expect(play([asked("t1"), f({ type: "error", turn_id: "t1", code: "stt_failed", text: "I heard nothing at all, sir." })]).said).toEqual([]);
    expect(play([asked("t1"), { kind: "lost" }]).said).toEqual([]);
    // A typed question he couldn't answer is kept, with its apology.
    expect(play([asked("t1", "hi"), f({ type: "error", turn_id: "t1", code: "turn_failed", text: "Forgive me." })]).said).toHaveLength(1);
  });

  it("keeps the first eight notices, each once", () => {
    const events = [asked("t1", "do it all"), ...Array.from({ length: 12 }, (_, i) => progress("t1", `step ${i}`)), progress("t1", "  "), done("t1", "Done, sir.")];
    const { said } = play(events);
    expect(said[0].notices).toHaveLength(NOTICES_KEPT);
    expect(said[0].notices[0]).toBe("step 0");
  });

  it("reports a reminder as it came", () => {
    expect(reminderReport("Stretch, sir.")).toEqual({ kind: "reminder", asked: null, reply: "Stretch, sir.", apology: null, notices: [], cut: false, pictures: 0 });
  });
});

describe("sending", () => {
  it("goes one at a time, in order, and a refusal stops none after it", async () => {
    const order: string[] = [];
    let release: () => void = () => undefined;
    const call = vi.fn((cmd: string, args: Record<string, unknown>) => {
      const r = (args as { said: Report }).said;
      order.push(`${cmd} ${r.reply}`);
      if (r.reply === "first") return new Promise((resolve) => (release = () => resolve(undefined)));
      if (r.reply === "refused") return Promise.reject(new Error("there was nothing in it to keep"));
      return Promise.resolve();
    });
    const s = new SaidSender(call);
    void s.send(reminderReport("first"));
    void s.send(reminderReport("refused"));
    const last = s.send(reminderReport("third"));
    await Promise.resolve();
    expect(order).toEqual(["avatar_said first"]);
    release();
    await last;
    expect(order).toEqual(["avatar_said first", "avatar_said refused", "avatar_said third"]);
  });
});
