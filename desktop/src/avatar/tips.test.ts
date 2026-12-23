/**
 * What he tells once (plan 22, R7 and R31): the shell's offer read, his
 * words for each, when one may show, and the page showing it and saying so.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";
import whatsNew from "../shared/whats-new.json";
import fixture from "./wire.fixture.json";
import { reportsFor } from "./said";
import { INITIAL, NOTE_PREFIX, reduce, type TurnView } from "./state";
import { TIPPED_CMD, TIPS, TIP_EVENT, mayTip, parseTip, sendTipped, tipWords, tippedArgs, type Now } from "./tips";

const invoke = vi.hoisted(() => vi.fn(async () => {}));
vi.mock("@tauri-apps/api/core", () => ({ invoke }));

describe("a tip", () => {
  it("is offered and answered by the shell's names", async () => {
    expect(TIP_EVENT).toBe(fixture.events.tip);
    expect([...TIPS]).toEqual(fixture.tips);
    expect(parseTip(fixture.tipSample)).toEqual({ tip: "click", key: "Ctrl+Alt+F" });
    expect(TIPPED_CMD).toBe(fixture.commands.avatarTipped.name);
    expect(Object.keys(tippedArgs("hide", false))).toEqual(fixture.commands.avatarTipped.args);
    await sendTipped("hide", false);
    expect(invoke).toHaveBeenCalledWith("avatar_tipped", { tip: "hide", shown: false });
  });

  it("is nothing for anything else the shell might send", () => {
    for (const bad of [null, undefined, "click", {}, { tip: "wave" }, { tip: "toString" }, { key: "F9" }, []]) expect(parseTip(bad), JSON.stringify(bad)).toBeNull();
    for (const key of [null, undefined, "", 7]) expect(parseTip({ tip: "hide", key })).toEqual({ tip: "hide", key: null });
  });

  it("names the key as its keycaps have it, or none where there is none", () => {
    expect(tipWords({ tip: "click", key: "Ctrl+Alt+F" })).toBe("Double-click me, sir, or press Ctrl+Alt+F, to ask me something. A right-click brings my menu.");
    expect(tipWords({ tip: "click", key: null })).toBe("Double-click me, sir, to ask me something. A right-click brings my menu.");
    expect(tipWords({ tip: "hide", key: "Super+F9" })).toBe("Very good, sir. Win+F9 brings me back, as does my icon by the clock.");
    expect(tipWords({ tip: "hide", key: null })).toBe("Very good, sir. My icon by the clock brings me back.");
  });

  it("says what he has become, what is new first in it, and where the rest is", () => {
    const told = { tip: "updated", key: null } as const;
    const news = { version: "0.8.0", notes: ["He updates himself.", "His cards line up."] };
    expect(tipWords(told, news)).toBe("I am 0.8.0 now, sir. New: “He updates himself.” The rest is in Settings, under About.");
    expect(tipWords(told, { ...news, notes: ["He updates himself."] })).toBe("I am 0.8.0 now, sir. New: “He updates himself.” It is in Settings, under About.");
    // This version's, which has to be read in his bubble.
    const words = tipWords(told);
    expect(words).toContain(`I am ${whatsNew.version} now, sir. New: “${whatsNew.notes[0]}” `);
    expect(words.length).toBeLessThan(260);
  });

  it("may show only with nothing else of his there, and never while he is quiet", () => {
    const free: Now = { ended: true, speaking: false, standing: false, touring: false, quiet: false, hidden: false };
    expect(mayTip(free)).toBe(true);
    for (const but of [{ ended: false }, { speaking: true }, { standing: true }, { touring: true }, { quiet: true }, { hidden: true }]) {
      expect(mayTip({ ...free, ...but }), JSON.stringify(but)).toBe(false);
    }
  });

  it("is a note of the page's own, over as it begins, kept in What he said", () => {
    const v = reduce(INITIAL, { kind: "tip", text: "Double-click me, sir." });
    expect(v).toEqual({ ...INITIAL, turnId: `${NOTE_PREFIX}1`, reply: "Double-click me, sir.", revision: 1 });
    expect(v.ended).toBe(true);
    expect(reportsFor(INITIAL, v, { kind: "tip", text: "Double-click me, sir." })).toEqual([
      { kind: "note", asked: null, reply: "Double-click me, sir.", apology: null, notices: [], cut: false, pictures: 0 },
    ]);
    // Never over one still on; a new one after the last, whatever it was.
    const on: TurnView = { ...INITIAL, turnId: "t", ended: false, revision: 4 };
    expect(reduce(on, { kind: "tip", text: "x" })).toBe(on);
    expect(reduce({ ...on, ended: true, reply: "Four." }, { kind: "tip", text: "x" })).toMatchObject({ turnId: `${NOTE_PREFIX}5`, reply: "x", asked: null });
  });

  it("is shown, or not, and the shell told which", () => {
    const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
    const at = main.slice(main.indexOf("listen<unknown>(TIP_EVENT"));
    const body = at.slice(0, at.indexOf("\n});"));
    expect(body).toContain('if (tip === null) return;\n');
    expect(body).toContain("mayTip({ ended: turn.ended, speaking: speech.busy, standing: bubbleClock.standing, touring: tour.active || tourLeaving, quiet, hidden: status?.parked === true });");
    expect(body).toContain('if (may) {\n    apply({ kind: "tip", text: tipWords(tip) });\n    if (tip.tip === "hide") goodbye = turn.turnId;\n  }\n  sendTipped(tip.tip, may).catch(');
    // The goodbye goes with him, or he'd come back still saying it.
    const told = main.slice(main.indexOf("function onStatus("), main.indexOf("function draw("));
    expect(told).toContain("if (next.parked && goodbye !== null) {\n    if (turn.turnId === goodbye) {\n      bubbleClock.reset();\n      paintBubble(0);\n    }\n    goodbye = null;\n  }");
    expect(told.indexOf("paintBubble(0)")).toBeLessThan(told.indexOf("\n  draw();"));
  });
});
