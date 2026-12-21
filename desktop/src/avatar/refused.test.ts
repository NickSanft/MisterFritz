/**
 * Waits and refusals that say something (plan 22, R17): a refused prompt as
 * a note in his voice (the shell's names for the refusals, his words for
 * each, the page applying them), and the page's clock for the thinking
 * line that counts (BubbleView.test.ts has the line itself).
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import fixture from "./wire.fixture.json";
import { REFUSAL_WORDS, REFUSED_EVENT, refusalWords } from "./refused";

describe("a refused prompt", () => {
  it("is heard by the shell's names, as the shell sends them", () => {
    expect(REFUSED_EVENT).toBe(fixture.events.refused);
    expect(Object.keys(REFUSAL_WORDS).sort()).toEqual(fixture.refusedWhy);
  });

  it("is his words for each, short enough for his bubble, in his voice", () => {
    // The tray's Lock Fritz in place always ends Arrange; Esc only while his
    // window has the keyboard, which his menu or another app may have taken.
    expect(refusalWords("arranging")).toBe("I'm being arranged, sir. Lock me in place from the tray; then do ask.");
    expect(refusalWords("not_given")).toBe("Windows kept the keyboard where it was, sir. Do try again.");
    expect(refusalWords("not_ready")).toBe("One moment, sir: I'm not quite ready to be asked.");
    for (const words of Object.values(REFUSAL_WORDS)) {
      expect(words.length, words).toBeLessThanOrEqual(80);
      expect(words, words).toContain("sir");
    }
  });

  it("is nothing for anything else the shell might send", () => {
    for (const bad of ["", "blocked", "toString", "__proto__", "constructor", null, undefined, 1, {}, ["arranging"]]) {
      expect(refusalWords(bad), String(bad)).toBeNull();
    }
  });

  it("is shown as a note, the way a refusal of push-to-talk is", () => {
    const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
    expect(main).toContain(
      'void listen<unknown>(REFUSED_EVENT, (e) => {\n  const why = refusalWords(e.payload);\n  if (why !== null) apply({ kind: "unheard", why });\n});',
    );
  });
});

describe("the thinking line's clock", () => {
  it("counts from when the turn began to wait: asked, or push-to-talk let go", () => {
    const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
    const apply = main.slice(main.indexOf("function apply(e: TurnEvent): void {"));
    expect(apply.slice(0, apply.indexOf("\n}\n"))).toContain(
      'if (turn.turnId !== was.turnId || (was.phase === "listening" && turn.phase !== "listening")) waitingSince = performance.now();',
    );
    expect(main).toContain("waitingSince === null ? null : now - waitingSince);");
  });
});
