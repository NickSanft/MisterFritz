/**
 * What moves in the control window, held to its rule (plan 28, F16; the rule
 * itself heads src/control/motion.css): one sheet for it and one module, how
 * long each kind may take, and nothing at Functional or for a key pressed.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
// @ts-expect-error: plain ESM scripts, no types
import { cssViolations } from "../scripts/check-no-css-animation.mjs";
// @ts-expect-error: plain ESM scripts, no types
import { targets, violations } from "../scripts/check-paced.mjs";
// @ts-expect-error: plain ESM scripts, no types
import { reached } from "../scripts/reach.mjs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const page = path.join(root, "control.html");
const rel = (f: string) => path.relative(root, f).replace(/\\/g, "/");
const read = (f: string) => readFileSync(path.join(root, f), "utf8").replace(/\r\n/g, "\n");
const SHEET = "src/control/motion.css";
const CODE = "src/control/moving.ts";
const MOTION = read(SHEET);

/** What goes on by itself while it lasts, by its rule. */
const LASTS = [".hotkey-capture.is-capturing"];
/** The ceremonies, by the names their animations have. */
const CEREMONIES = ["circle-drawn", "colours-spread", "circle-closes"];
/** What a change may touch. `left` is a switch's knob, which travels. */
const MAY_CHANGE = ["background-color", "border-color", "color", "box-shadow", "opacity", "left", "stroke", "fill"];

/** Each rule's selectors and body, comments left out. */
const rules = [...MOTION.replace(/\/\*[\s\S]*?\*\//g, "").matchAll(/([^{}]+)\{([^{}]*)\}/g)].map((m) => ({
  sels: m[1].split(",").map((s) => s.trim()),
  body: m[2],
}));
/** The values `prop` is given, by which rules, but where one takes all
 * motion away. */
const given = (prop: string) =>
  rules.flatMap((r) => [...r.body.matchAll(new RegExp(`(?:^|[;\\s])${prop}:\\s*([^;]+);`, "g"))].map((m) => ({ sels: r.sels, value: m[1].trim() })))
    .filter((g) => !g.value.includes("!important"));
/** `a, b` at the top level of a value: a comma in brackets is their own. */
const parts = (value: string) => value.split(/,(?![^(]*\))/).map((p) => p.trim().replace(/\s+/g, " "));
const SCALED = /calc\((\d+)ms \* var\(--motion\)\)/g;

describe("what moves in the control window", () => {
  it("is all in one sheet and one module", () => {
    const { css, missing } = reached(page, { root }) as { css: string[]; missing: string[] };
    expect(missing).toEqual([]);
    expect(css.map(rel)).toContain(SHEET);
    for (const file of css.map(rel).filter((f) => f !== SHEET)) expect(cssViolations(read(file)), file).toEqual([]);
    const code = (targets(page) as string[]).map(rel);
    expect(code).toContain(CODE);
    for (const file of code.filter((f) => f !== CODE)) {
      expect(violations(read(file), file.endsWith(".html"), /\.[jt]sx$/.test(file)), file).toEqual([]);
    }
  });

  it("comes last of its sheets, so nothing outweighs it", () => {
    const sheets = [...read("src/control/main.tsx").matchAll(/^import "([^"]+\.css)";$/gm)].map((m) => m[1]);
    expect(sheets.at(-1)).toBe("./motion.css");
  });

  it("changes in 300 ms at most, scaled by his motion, and names what changes", () => {
    const changes = given("transition");
    expect(changes.length).toBeGreaterThan(0);
    for (const { sels, value } of changes) {
      for (const change of parts(value)) {
        const said = `${sels.join(", ")}: ${change}`;
        const [what] = change.split(" ");
        expect(MAY_CHANGE, said).toContain(what);
        const times = [...change.matchAll(SCALED)].map((m) => Number(m[1]));
        expect(times, `${said} (one time, scaled)`).toHaveLength(1);
        expect(times[0], said).toBeLessThanOrEqual(300);
        // No other time beside it: a delay is as long to wait.
        expect(change.replace(SCALED, ""), said).not.toMatch(/\d(?:ms|s)\b/);
      }
    }
    for (const part of ["transition-duration", "transition-delay", "transition-property"]) expect(given(part), part).toEqual([]);
  });

  it("has three ceremonies, of 900 ms at most, and one thing that goes on by itself", () => {
    const names = [...MOTION.matchAll(/@keyframes ([\w-]+)/g)].map((m) => m[1]);
    for (const { sels, value } of given("animation")) {
      const said = `${sels.join(", ")}: ${value}`;
      if (sels.every((s) => LASTS.includes(s))) {
        expect(value, said).toMatch(/\binfinite$/);
        continue;
      }
      expect(value, said).not.toContain("infinite");
      for (const one of parts(value)) {
        if (one === "none") continue;
        expect(CEREMONIES, said).toContain(one.split(" ")[0]);
        const times = [...one.matchAll(SCALED)].map((m) => Number(m[1]));
        expect(times.length, said).toBeGreaterThan(0);
        // Its delay with it.
        expect(times.reduce((a, b) => a + b, 0), said).toBeLessThanOrEqual(900);
        expect(one.replace(SCALED, ""), said).not.toMatch(/\d(?:ms|s)\b/);
      }
    }
    for (const part of ["animation-duration", "animation-delay", "animation-name", "animation-iteration-count"]) expect(given(part), part).toEqual([]);
    expect(names.filter((n) => n !== "listening" && !CEREMONIES.includes(n))).toEqual([]);
  });

  it("waits no longer for a ceremony than one may take", () => {
    expect(read(CODE)).toContain("export const CEREMONY_MS = 900;");
  });

  it("has none left at Functional, a change of colours too, nor for a key pressed", () => {
    const body = (sel: string) => rules.filter((r) => r.sels.includes(sel)).map((r) => r.body).join("\n");
    const still = ':root[data-motion="functional"]';
    for (const sel of [`${still} *`, `${still} *::before`, `${still} *::after`]) {
      for (const part of ["animation-duration: 0.001ms !important;", "animation-delay: 0ms !important;", "animation-iteration-count: 1 !important;", "transition-duration: 0.001ms !important;"]) {
        expect(body(sel), sel).toContain(part);
      }
    }
    // They hang off the root itself, where `*` never reaches.
    for (const part of ["group", "image-pair", "old", "new"]) {
      const sel = `${still}::view-transition-${part}(*)`;
      expect(body(sel), sel).toContain("animation-duration: 0.001ms !important;");
      expect(body(sel), sel).toContain("animation-delay: 0ms !important;");
    }
    for (const sel of [":root[data-keys] *", ":root[data-keys] *::before", ":root[data-keys] *::after"]) {
      expect(body(sel), sel).toContain("transition-duration: 0s !important;");
    }
  });
});
