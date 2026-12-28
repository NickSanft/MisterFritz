/**
 * The tour panel's wire and colours: the commands it calls, by the names
 * and keys the shell has (wire.fixture.json), the status it reads, and text
 * that is AA on its panel in every mood and theme.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import { COMBOS, contrast, token } from "../shared/testContrast";
import { TOUR, WHYS } from "../shared/tour";
import { CMD, PANEL_EVENT, args, newer, parsePanelStatus, type PanelStatus } from "./api";
import { PRESSES } from "./view";

const CSS = readFileSync(fileURLToPath(new URL("./panel.css", import.meta.url)), "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
const MAIN_TSX = readFileSync(fileURLToPath(new URL("./main.tsx", import.meta.url)), "utf8");

const sample = fixture.tourPanelSample as unknown as PanelStatus;
const at = (seq: number, more: Partial<PanelStatus> = {}): PanelStatus => ({ ...sample, seq, ...more });
const STUDY = TOUR.steps.findIndex((s) => s.id === "study");

describe("the panel's wire", () => {
  it("calls the commands the shell registers, with the arguments it takes", () => {
    const c = fixture.commands;
    expect(CMD.status).toBe(c.tourStatus.name);
    expect(c.tourStatus.args).toEqual([]);
    expect(CMD.press).toBe(c.tourPress.name);
    expect(Object.keys(args.press("next"))).toEqual(c.tourPress.args);
    expect(args.press("next")).toEqual({ what: "next", step: null });
    expect(args.press("go", 0)).toEqual({ what: "go", step: 0 });
    expect(CMD.sound).toBe(c.tourSound.name);
    expect(Object.keys(args.sound(false))).toEqual(c.tourSound.args);
    // Every press it makes is one the shell knows.
    expect([...PRESSES]).toEqual(fixture.tourPresses);
    expect(PANEL_EVENT).toBe(fixture.events.tourStatus);
  });

  it("reads the shell's status strictly", () => {
    expect(parsePanelStatus(sample)).toEqual(sample);
    expect(parsePanelStatus(at(0, { phase: "step", step: 0 }))).toEqual(at(0, { phase: "step", step: 0 }));
    expect(parsePanelStatus(at(9, { phase: "step", step: 12, paused: true, spoken: true }))).toEqual(at(9, { phase: "step", step: 12, paused: true, spoken: true }));
    // The study's card rung, and a step that falls back.
    const rung = at(3, { phase: "step", step: STUDY, turn: 9, card: "inbox", fallback: null, lastsMs: 17000 });
    expect(parsePanelStatus(rung)).toEqual(rung);
    for (const fallback of WHYS) {
      const fell = at(3, { phase: "step", step: STUDY + 1, card: null, fallback });
      expect(parsePanelStatus(fell)).toEqual(fell);
    }
    // His places on, as the tour began.
    for (const placesOn of [[], ["gw2", "web"], ["discord", "web", "gw2", "google"]]) {
      expect(parsePanelStatus(at(2, { placesOn }))?.placesOn).toEqual(placesOn);
    }
    for (const bad of [
      null,
      [],
      "idle",
      { ...sample, seq: -1 },
      { ...sample, seq: 1.5 },
      { ...sample, steps: "13" },
      { ...sample, phase: "playing" },
      { ...sample, phase: "step", step: null },
      { ...sample, phase: "idle", step: 2 },
      { ...sample, phase: "step", step: 13 },
      { ...sample, phase: "step", step: -1 },
      { ...sample, paused: "no" },
      { ...sample, spoken: undefined },
      // A card and a fallback are a step's, its own card.
      ...[undefined, 1, true, "covered"].map((fallback) => ({ ...sample, fallback })),
      ...[undefined, false, "Covered", "gone"].map((fallback) => ({ ...sample, phase: "step", step: STUDY, fallback })),
      ...[undefined, null, -1, 0.5, "9"].flatMap((n) => [{ ...sample, turn: n }, { ...sample, lastsMs: n }]),
      { ...sample, card: "clock" },
      { ...sample, phase: "step", step: STUDY, card: "portal" },
      { ...sample, phase: "step", step: STUDY, card: 3 },
      { ...sample, phase: "step", step: STUDY, card: undefined },
      { ...sample, phase: "step", step: 0, card: "clock" },
      // Places: none known, or the script's, each once.
      { ...sample, placesOn: undefined },
      { ...sample, placesOn: "gw2" },
      { ...sample, placesOn: ["nowhere"] },
      { ...sample, placesOn: [3] },
      { ...sample, placesOn: ["gw2", "gw2"] },
    ]) {
      expect(parsePanelStatus(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  it("keeps the newest it has heard", () => {
    expect(newer(null, at(1))).toEqual(at(1));
    expect(newer(at(3), at(4))).toEqual(at(4));
    // An answer as new as the last event is the same news.
    expect(newer(at(4), at(4, { spoken: true }))).toEqual(at(4, { spoken: true }));
    expect(newer(at(5), at(4))).toEqual(at(5));
    expect(newer(at(5), null)).toEqual(at(5));
    expect(newer(null, null)).toBeNull();
  });

  /** Listening before asking, so a change between the two isn't missed;
   * asking again each time it gets the keyboard. */
  it("listens, then asks, and asks again with the keyboard", () => {
    const listening = MAIN_TSX.indexOf("await listen<unknown>(PANEL_EVENT, (e) => take(parsePanelStatus(e.payload)));");
    const asks = MAIN_TSX.indexOf("void ask();");
    expect(listening).toBeGreaterThan(0);
    expect(asks).toBeGreaterThan(listening);
    expect(MAIN_TSX).toContain('window.addEventListener("focus", () => void ask());');
    expect(MAIN_TSX).toContain("const take = (s: PanelStatus | null) => setNow((have) => newer(have, s));");
  });
});

describe("the panel's colours", () => {
  it("are AA (4.5:1) on its panel in every mood and theme", () => {
    expect(CSS).toMatch(/\.tour \{[^}]*background:\s*var\(--surface-1\)/);
    for (const [name, selectors] of Object.entries(COMBOS)) {
      const panel = token("--surface-1", selectors);
      for (const text of ["--text-hi", "--text-mid"]) {
        expect(contrast(token(text, selectors), panel), `${text} on ${name}`).toBeGreaterThanOrEqual(4.5);
        // Back's and Pause's words and their keys, and Stop's under the pointer.
        for (const button of ["--surface-2", "--surface-3", "--surface-4"]) {
          expect(contrast(token(text, selectors), token(button, selectors)), `${text} on a button of ${button}, ${name}`).toBeGreaterThanOrEqual(4.5);
        }
      }
    }
  });

  it("never use the dimmer text tokens", () => {
    expect(CSS).not.toMatch(/--text-lo\b/);
    expect(CSS).not.toMatch(/--text-dim\b/);
    for (const used of CSS.matchAll(/(?<![-\w])color:\s*var\((--text-[\w-]+)\)/g)) {
      expect(["--text-hi", "--text-mid"], used[0]).toContain(used[1]);
    }
  });

  it("show where the panel ends, and which step is on, in high contrast too", () => {
    expect(CSS).toMatch(/@media \(forced-colors: active\)[\s\S]*\.tour \{\s*border-color: CanvasText;/);
    expect(CSS).toMatch(/@media \(forced-colors: active\)[\s\S]*\.tour-dot\.now::before \{\s*background: Highlight;/);
    expect(CSS).toMatch(/@media \(forced-colors: active\)[\s\S]*\.tour-line-done \{\s*background: Highlight;/);
  });

  /** A control's outline and the line are told from the panel by 3:1
   * (WCAG 1.4.11), and a dot is a control now. */
  it("draw a dot and the line at 3:1 on the panel", () => {
    expect(CSS).toMatch(/\.tour-dot::before \{[^}]*border: 1px solid var\(--text-mid\);/);
    expect(CSS).toMatch(/\.tour-line-done \{[^}]*background: var\(--accent-ink\);/);
    for (const [name, selectors] of Object.entries(COMBOS)) {
      const panel = token("--surface-1", selectors);
      for (const mark of ["--text-mid", "--accent-ink"]) expect(contrast(token(mark, selectors), panel), `${mark} on ${name}`).toBeGreaterThanOrEqual(3);
    }
  });

  /** WCAG 2.5.8, in the panel's own width. */
  it("give each dot 24 px to click, all of them in a row that fits", () => {
    const dot = /\.tour-dot \{[^}]*\}/.exec(CSS)![0];
    expect(dot).toMatch(/width: 24px;\s*height: 24px;/);
    const conf = JSON.parse(readFileSync(fileURLToPath(new URL("../../src-tauri/tauri.conf.json", import.meta.url)), "utf8")) as { app: { windows: { label: string; width: number }[] } };
    const wide = conf.app.windows.find((w) => w.label === "tour")!.width;
    expect(CSS).toMatch(/\.tour \{[^}]*padding: 13px 18px 12px;/);
    expect(24 * TOUR.steps.length).toBeLessThanOrEqual(wide - 2 * 18);
    expect(/\.tour-again \{[^}]*\}/.exec(CSS)![0]).toContain("  height: 24px;");
  });

  /** Plan 28, F21, and S12: Settings' own buttons, in its own colours, on a
   * plate as his cards are. */
  it("has no skin of its own for its buttons, and the cards' edge", () => {
    expect(/\.tour-buttons button \{[^}]*\}/.exec(CSS)![0]).not.toMatch(/background|border|color|cursor/);
    expect(/\.tour-again \{[^}]*\}/.exec(CSS)![0]).not.toMatch(/background|border|color|cursor/);
    expect(CSS).toMatch(/\.tour \{[^}]*border: 1px solid var\(--card-edge\);/);
    // His layer over the lifted ones, for the words on every accent (inks.test.ts), and after them.
    const order = ["divora/components.css", "shared/fritz.css", "./panel.css"].map((f) => MAIN_TSX.indexOf(`${f}"`));
    expect(order).toEqual([...order].sort((a, b) => a - b));
    expect(order[0]).toBeGreaterThan(0);
    // A key's name in --text-mid would be lost on Next's fill.
    expect(CSS).toMatch(/\.btn-primary \.tour-key \{\s*color: inherit;/);
  });
});
