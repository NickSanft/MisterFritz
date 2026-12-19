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
import { TOUR } from "../shared/tour";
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
    const rung = at(3, { phase: "step", step: STUDY, card: "inbox", fallback: false });
    expect(parsePanelStatus(rung)).toEqual(rung);
    const fell = at(3, { phase: "step", step: STUDY + 1, card: null, fallback: true });
    expect(parsePanelStatus(fell)).toEqual(fell);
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
      { ...sample, fallback: undefined },
      { ...sample, fallback: 1 },
      { ...sample, fallback: true },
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
      const button = token("--surface-2", selectors);
      for (const text of ["--text-hi", "--text-mid"]) {
        expect(contrast(token(text, selectors), panel), `${text} on ${name}`).toBeGreaterThanOrEqual(4.5);
        expect(contrast(token(text, selectors), button), `${text} on a button, ${name}`).toBeGreaterThanOrEqual(4.5);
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
    expect(CSS).toMatch(/@media \(forced-colors: active\)[\s\S]*\.tour-dot\.now \{\s*background: Highlight;/);
  });
});
