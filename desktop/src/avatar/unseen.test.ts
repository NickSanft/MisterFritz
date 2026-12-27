/**
 * What he says aloud while his bubble can't be seen (unseen.ts), and the
 * page's half of it, read from its source (main.ts runs only in his window).
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { INITIAL, isLocal, reduce, type TurnEvent, type TurnView } from "./state";
import { WHY_TURN, whyNot } from "./unseen";

const why = "I'm not connected to my brain just now.";
/** What is said aloud as `events` come. */
const said = (from: TurnView, ...events: TurnEvent[]): (string | null)[] => {
  let v = from;
  return events.map((e) => {
    const was = v;
    v = reduce(v, e);
    return whyNot(was, v, e);
  });
};
const failed = (text: string, silent = false): TurnEvent =>
  ({ kind: "frame", frame: { type: "error", turn_id: "t", code: "stt_failed", text, silent } }) as TurnEvent;

describe("why talking to him came to nothing", () => {
  it("is a press refused, or one nothing came of", () => {
    expect(said(INITIAL, { kind: "unheard", why })).toEqual([why]);
    expect(said(INITIAL, { kind: "listening", press: 2 }, { kind: "unheard", why, press: 2 })).toEqual([null, why]);
    // The same one again is a new note, said again.
    expect(said(INITIAL, { kind: "unheard", why }, { kind: "unheard", why })).toEqual([why, why]);
  });

  it("is a question asked aloud that failed, or was lost", () => {
    const asked: TurnEvent = { kind: "asked", turnId: "t", clip: { full: false, heard: "well" } } as TurnEvent;
    expect(said(INITIAL, asked, failed("I couldn't make that out, sir."))).toEqual([null, "I couldn't make that out, sir."]);
    const [, lost] = said(INITIAL, asked, { kind: "lost" });
    expect(lost).toMatch(/lost my connection/);
    // Once: what comes after it ends is nothing new.
    expect(said(INITIAL, asked, failed("No."), failed("No."))).toEqual([null, "No.", null]);
  });

  it("is nothing else", () => {
    // A typed question's failure waits for him, as its answer would.
    expect(said(INITIAL, { kind: "asked", turnId: "t", text: "hm" }, failed("No."))).toEqual([null, null]);
    // Thrown away: that was asked for.
    expect(said(INITIAL, { kind: "listening", press: 2 }, { kind: "unheard", why: "Forgotten, sir.", press: 2, thrown: true })).toEqual([null, null]);
    // A notice over a reply still coming, or over a newer press.
    expect(said(INITIAL, { kind: "asked", turnId: "t", text: "hm" }, { kind: "unheard", why })).toEqual([null, null]);
    expect(said(INITIAL, { kind: "listening", press: 3 }, { kind: "unheard", why, press: 2 })).toEqual([null, null]);
    expect(said(INITIAL, { kind: "tip", text: "Double-click me." })).toEqual([null]);
    expect(said(INITIAL, { kind: "reminder", id: 1, text: "Tea.", late: null, count: 1, more: 0, quiet: false })).toEqual([null]);
  });

  it("is a turn of his voice's own", () => {
    expect(isLocal(`note-4${WHY_TURN}`)).toBe(true);
    expect(`t${WHY_TURN}`).not.toBe("t");
  });
});

describe("the page, with him hidden", () => {
  const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
  const body = (start: string) => main.slice(main.indexOf(start), main.indexOf("\n}\n", main.indexOf(start)));

  it("says it aloud in place of his bubble, and tells a screen reader once", () => {
    const apply = body("function apply(e: TurnEvent): void {");
    expect(apply).toContain("const why = status?.parked === true ? whyNot(was, turn, e) : null;\n");
    expect(apply).toContain('const begun = turn.reply !== "";\n  if (why === null || begun) teller.moved(');
    // The bubble first shown, then put away: no note waits for his return.
    expect(apply.endsWith('\n  if (why === null) return;\n  sayWhy(why, begun);\n  // It is about a press nobody will remember by the time he is shown.\n  if (e.kind === "unheard") putAway();')).toBe(true);
    expect(apply.indexOf("bubbleClock.end(")).toBeLessThan(apply.indexOf("putAway();"));
    expect(body("function putAway(): void {")).toContain("bubbleClock.reset();\n  paintBubble(0);");
    const say = body("function sayWhy(why: string, begun: boolean): void {");
    const order = [
      "void voiceReady().then((ready) => {",
      // Not over a press or a question made since, not even to a screen reader.
      "if (turn.turnId !== id) return;",
      "if (!begun) teller.line(as, why, ready);",
      "if (!ready) return;",
      'speech.hear({ type: "speak", turn_id: as, seq: 0, text: why, final: true });',
      // What there was of a reply waits for his return.
      "if (!begun && status?.parked === true) putAway();",
    ].map((s) => say.indexOf(s));
    expect(order.every((i) => i > 0), JSON.stringify(order)).toBe(true);
    expect([...order].sort((a, b) => a - b)).toEqual(order);
  });
});
