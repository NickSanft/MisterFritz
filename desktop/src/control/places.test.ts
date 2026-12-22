/** Where Settings can be gone to (plan 22, R10). */
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { ANCHORS, SECTIONS } from "./api";
import { GROUPS, mentions, NAMED, reading, sectionOf, WITHIN } from "./places";

const DESKTOP = fileURLToPath(new URL("../..", import.meta.url));
const filesUnder = (dir: string, ends: RegExp): string[] =>
  readdirSync(dir).flatMap((f) => {
    const at = join(dir, f);
    return statSync(at).isDirectory() ? filesUnder(at, ends) : ends.test(f) ? [at] : [];
  });

describe("Settings' places", () => {
  it("has every section in one group, in the page's order", () => {
    expect(GROUPS.flatMap((g) => g.sections)).toEqual([...SECTIONS]);
    expect(GROUPS.map((g) => g.name)).toEqual(["Him", "His brain", "The desk", "Connections", "The app"]);
    expect(new Set(SECTIONS.map((s) => NAMED[s].name)).size, "each its own name").toBe(SECTIONS.length);
    expect(new Set(SECTIONS.map((s) => NAMED[s].sigil)).size, "each its own sigil: a narrow window has no more").toBe(SECTIONS.length);
  });

  it("has each place within a section", () => {
    for (const s of SECTIONS) expect(sectionOf(s)).toBe(s);
    expect(ANCHORS.map(sectionOf)).toEqual(["fritz", "fritz", "about"]);
    expect(Object.keys(WITHIN)).toEqual([...ANCHORS]);
  });

  it("finds the places a line names, and keeps every word of it", () => {
    expect(mentions("Nothing here.")).toEqual(["Nothing here."]);
    expect(mentions("")).toEqual([]);
    expect(mentions("Settings › Documents & data takes it.")).toEqual([{ to: "data", said: "Settings › Documents & data" }, " takes it."]);
    // Two that start alike.
    expect(mentions("Settings › About you, not Settings › About.")).toEqual([
      { to: "you", said: "Settings › About you" }, ", not ", { to: "about", said: "Settings › About" }, ".",
    ]);
    expect(mentions("Later: Settings › Fritz › Give a tour, or Settings › Voice.")).toEqual([
      "Later: ", { to: "fritz-tour", said: "Settings › Fritz › Give a tour" }, ", or ", { to: "voice", said: "Settings › Voice" }, ".",
    ]);
    // A place the window hasn't, in a section it has: the section.
    expect(mentions("Settings › Brain › Nowhere")).toEqual([{ to: "brain", said: "Settings › Brain" }, " › Nowhere"]);
    for (const s of SECTIONS) expect(mentions(`Settings › ${NAMED[s].name}`)).toEqual([{ to: s, said: `Settings › ${NAMED[s].name}` }]);
    for (const a of ANCHORS) {
      const said = `Settings › ${NAMED[sectionOf(a)].name} › ${WITHIN[a]}`;
      expect(mentions(`(${said})`)).toEqual(["(", { to: a, said }, ")"]);
    }
    // Windows' own Settings, another word that starts alike, and a bare name.
    for (const not of ["Settings › Privacy & security", "Settings › Voices", "Settings › Model-like", "Voice", "Settings > Voice"]) {
      expect(mentions(not), not).toEqual([not]);
    }
  });

  /** A section renamed leaves no line behind that sends the owner to one
   * that isn't there: in the pages, the shell, or what is written of them. */
  it("has every section that anything says it has", () => {
    const files = [...filesUnder(join(DESKTOP, "src"), /\.(ts|tsx|css)$/), ...filesUnder(join(DESKTOP, "src-tauri", "src"), /\.rs$/), join(DESKTOP, "README.md")]
      .filter((f) => !/places(\.test)?\.ts$/.test(f));
    let seen = 0;
    const astray: string[] = [];
    for (const file of files) {
      // One that a line's end parts, in a comment, is one still.
      const text = readFileSync(file, "utf8").replace(/\s*\r?\n\s*(\/\/[\/!]?|\*(?!\/))?\s*/g, " ");
      for (const [, rest] of text.matchAll(/Settings › (?=(.{1,40}))/g)) {
        // Windows' own Settings: the microphone's, the clock's, and where apps are
        // taken out; and "…", any of them.
        if (/^(Privacy & security|Time & language|Apps › Installed apps|…)/.test(rest)) continue;
        seen += 1;
        if (typeof mentions(`Settings › ${rest}`)[0] === "string") astray.push(`${file}: ${rest}`);
      }
    }
    expect(astray).toEqual([]);
    expect(seen).toBeGreaterThan(100);
  });

  it("is reading the last section to have come within the upper third, a line that comes down as the page ends", () => {
    // 600 px of view: its upper third ends at 200.
    expect(reading([24, 500, 900], 600, 5000)).toBe(0);
    expect(reading([-300, 201, 900], 600, 5000)).toBe(0);
    expect(reading([-300, 200, 900], 600, 5000)).toBe(1);
    expect(reading([-900, -400, 150], 600, 5000)).toBe(2);
    expect(reading([300, 900], 600, 5000), "above the first").toBe(0);
    // 400 px left, and the line starts down; with none left it is the foot.
    expect(reading([-300, 201, 900], 600, 400)).toBe(0);
    expect(reading([-300, 201, 900], 600, 399)).toBe(1);
    expect(reading([-900, 10, 599], 600, 0)).toBe(2);
    // One that isn't on the page is never the one read.
    expect(reading([-300, Infinity, 900], 600, 0)).toBe(0);
  });

  /** A maximised window: the last two together are shorter than it, and
   * neither ever comes near its top. */
  it("comes to every section as the page is scrolled, however tall the window", () => {
    const starts = [0, 900, 1800, 3000, 3400];
    const page = 3780;
    for (const height of [476, 596, 1390, 2100]) {
      const been: number[] = [];
      for (let top = 0; top <= page - height; top += 1) {
        const at = reading(starts.map((s) => s - top), height, page - height - top);
        if (been.at(-1) !== at) been.push(at);
      }
      expect(been, String(height)).toEqual([0, 1, 2, 3, 4]);
    }
  });
});
