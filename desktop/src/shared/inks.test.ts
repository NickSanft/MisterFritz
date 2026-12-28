/**
 * His inks (inks.css, plan 22, R20): what is drawn in the accent, or in a
 * colour that means something, reads in every mood, theme and accent; and
 * every page has them, and uses them where the lifted colours don't read.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { COMBOS, LOOKS, along, contrast, over, token } from "./testContrast";
// @ts-expect-error: plain ESM scripts, no types
import { blankCss, filesUnder } from "../../scripts/check-css-vars.mjs";

const SRC = fileURLToPath(new URL("..", import.meta.url));
const read = (file: string) => readFileSync(file, "utf8").replace(/\r\n/g, "\n");
const rel = (file: string) => path.relative(SRC, file).replace(/\\/g, "/");
const sheets = (filesUnder(SRC, [".css"]) as string[]).map((f) => ({ name: rel(f), css: blankCss(read(f)) as string }));
const sheet = (name: string) => sheets.find((s) => s.name === name)!.css;
/** Each rule's selectors and body. */
const rules = (css: string) =>
  [...css.matchAll(/([^{}]+)\{([^{}]*)\}/g)].map((m) => ({ sels: m[1].split(",").map((s) => s.trim()), body: m[2] }));
const FRITZ = sheet("shared/fritz.css").split("@media (forced-colors: active)")[0];
const his = (sel: string) => rules(FRITZ).filter((r) => r.sels.includes(sel)).map((r) => r.body).join("\n");
/** What a mark can be on; --surface-4 is a button's under the pointer, and
 * the middle of the stage he is turned round on. */
const MARKED = ["--bg", "--surface-0", "--surface-1", "--surface-2", "--surface-3"];
/** What a button can stand on. */
const PANELS = ["--bg", "--surface-0", "--surface-1", "--surface-2"];

describe("his inks", () => {
  it("know all eighteen looks, and each accent's own colours", () => {
    expect(Object.keys(LOOKS)).toHaveLength(Object.keys(COMBOS).length * 3);
    expect(token("--indigo", LOOKS["dusk dark, ember"])).toBe("#F2A857");
    expect(token("--indigo", LOOKS["ink light, abyssal"])).toBe("#4ABDE0");
    expect(token("--accent-ink", LOOKS["ink light, abyssal"])).toBe("#1B6A8B");
    expect(token("--accent-ink", LOOKS["ink dark, abyssal"])).toBe("#4ABDE0");
    expect(token("--warning", LOOKS["ink light, brand"]), "over the ink mood's own, which weighs the same").toBe("#855A08");
  });

  it("are on every page, right after the tokens they go over", () => {
    const pages = (filesUnder(SRC, [".ts", ".tsx"]) as string[]).filter((f) => !f.includes(".test.") && read(f).includes('import "../divora/tokens.css"'));
    expect(pages.map(rel).sort()).toEqual([
      "avatar/main.ts", "control/main.tsx", "prompt/main.tsx", "said/main.tsx", "tour/main.tsx", "wallpaper/main.ts",
    ]);
    for (const f of pages) expect(read(f), rel(f)).toContain('import "../divora/tokens.css";\nimport "../shared/inks.css";\n');
  });

  it("give a filled button words that read all along it: 4.5:1 or more", () => {
    let lifted = 0;
    for (const [name, look] of Object.entries(LOOKS)) {
      const fill = along(token("--accent-fill", look));
      const worst = Math.min(...fill.map((c) => contrast(token("--on-accent", look), c)));
      expect(worst, name).toBeGreaterThanOrEqual(4.5);
      // Its own accent's: the house's alone is changed, in its middle.
      const [from, , to] = token("--grad", look).match(/#[0-9A-F]{6}/g)!;
      if (name.endsWith("brand")) expect([fill[0], fill[fill.length - 1]].map((c) => c.toUpperCase()), name).toEqual([from, to]);
      else expect(token("--accent-fill", look), name).toBe(token("--grad", look));
      if (Math.min(...along(token("--grad", look)).map((c) => contrast("#ffffff", c))) < 4.5) lifted += 1;
    }
    expect(lifted, "white on the lifted gradient fails in every one, which is why").toBe(18);
    for (const sel of [".btn-primary", ".seg-btn.is-on.is-accent"]) {
      expect(his(sel), sel).toContain("color: var(--on-accent);");
      expect(his(sel), sel).toContain("background: var(--accent-fill);");
    }
    expect(his(".btn-primary:hover"), "no brighter under the pointer").toContain("filter: none;");
    expect(his(".toggle.is-on")).toContain("background: var(--accent-fill);");
    expect(his(".toggle.is-on .toggle-knob")).toContain("background: var(--on-accent);");
  });

  it("mark in the accent at 3:1 or more, on whatever is marked", () => {
    for (const [name, look] of Object.entries(LOOKS)) {
      for (const s of MARKED) {
        expect(contrast(token("--accent-ink", look), token(s, look)), `${s}, ${name}`).toBeGreaterThanOrEqual(3);
      }
      // The accent as he wears it, where that reads: not one shade deeper.
      if (!/light, (abyssal|ember)/.test(name)) expect(token("--accent-ink", look), name).toBe(token("--indigo", look));
    }
    for (const sel of [".toggle.is-on", ".btn-secondary:focus-visible", ".hotkey-capture.is-capturing"]) {
      expect(his(sel), sel).toContain("border-color: var(--accent-ink);");
    }
    expect(his(".icon-btn.is-active")).toContain("color: var(--accent-ink);");
    // Not faded as it listens: the ring round it is what moves.
    const motion = sheet("control/motion.css");
    expect(motion).toMatch(/\n\.hotkey-capture\.is-capturing \{\s*animation: listening /);
    const moves = motion.slice(motion.indexOf("@keyframes listening {"), motion.indexOf("\n}\n", motion.indexOf("@keyframes listening {")));
    expect(moves.match(/[\w-]+(?=:)/g)).toEqual(["box-shadow", "box-shadow"]);
    // The step the tour is at is told by its shape, not its colour alone.
    expect(sheet("tour/panel.css")).toMatch(/\.tour-dot\.now::before \{\s*width: 18px;/);
  });

  it("say well, take care and gone wrong at 3:1 or more, and in words at 4.5:1", () => {
    for (const [name, look] of Object.entries(LOOKS)) {
      for (const t of ["--success", "--warning", "--danger"]) {
        for (const s of [...MARKED, "--surface-4"]) {
          expect(contrast(token(t, look), token(s, look)), `${t} on ${s}, ${name}`).toBeGreaterThanOrEqual(3);
        }
      }
      for (const s of PANELS) {
        expect(contrast(token("--danger", look), over(token("--danger-bg", look), token(s, look))), `Forget on ${s}, ${name}`)
          .toBeGreaterThanOrEqual(4.5);
      }
    }
    expect(his(".btn-danger:hover"), "no stronger under the pointer").toContain("background: var(--danger-bg);");
    // The edge of a card over another in Settings › Layout, on the copy and
    // on its own chip.
    expect(sheet("control/control.css")).toMatch(/\n\.layout-chip\.over \{\n\s+border-color: var\(--warning\);\n\s+border-style: dashed;\n\}/);
    for (const [name, look] of Object.entries(LOOKS)) {
      const bg = token("--bg", look);
      for (const s of [bg, over(token("--accent-bg", look), bg)]) {
        expect(contrast(token("--warning", look), s), `a card over another, ${name}`).toBeGreaterThanOrEqual(3);
      }
    }
  });

  it("glow in the accent, about as much in each as in the house's", () => {
    const strength = (name: string, look: string[], s: string): number =>
      contrast(over(token(name, look), token(s, look)), token(s, look));
    for (const combo of Object.keys(COMBOS)) {
      const house = LOOKS[`${combo}, brand`];
      for (const accent of ["abyssal", "ember"]) {
        const look = LOOKS[`${combo}, ${accent}`];
        for (const s of ["--bg", "--surface-0", "--surface-1", "--surface-2"]) {
          for (const [glow, least, most] of [["--line-glow", 0.98, 1.3], ["--accent-bg", 0.98, 1.1], ["--card-edge", 0.98, 1.2], ["--btn-glow", 0.98, 1.2], ["--btn-glow-over", 0.98, 1.25]] as const) {
            const k = strength(glow, look, s) / strength(glow, house, s);
            expect(k, `${glow} on ${s}, ${combo}, ${accent}`).toBeGreaterThanOrEqual(least);
            expect(k, `${glow} on ${s}, ${combo}, ${accent}`).toBeLessThanOrEqual(most);
          }
        }
        // In the accent's own hue, and nothing of the house's.
        const [r, g, b] = [1, 3, 5].map((i) => parseInt(token("--accent-ink", look).slice(i, i + 2), 16));
        for (const glow of ["--line-glow", "--accent-bg", "--card-edge", "--btn-glow", "--btn-glow-over"]) {
          expect(token(glow, look), `${glow}, ${combo}, ${accent}`).toMatch(new RegExp(`^rgba\\(${r}, ${g}, ${b}, `));
        }
      }
      // The house's own are as they were lifted.
      expect(token("--line-glow", house)).toBe(`rgba(124, 92, 246, 0.4${combo.endsWith("light") ? 5 : 0})`);
      expect(token("--card-edge", house)).toBe(token("--gold-line", house));
    }
    expect(his(".btn-primary")).toContain("box-shadow: 0 2px 14px var(--btn-glow);");
    expect(his(".btn-primary:hover")).toContain("box-shadow: 0 4px 22px var(--btn-glow-over);");
    expect(sheet("wallpaper/widgets/widgets.css")).toContain("border: 1px solid var(--card-edge);");
  });

  it("is read on a card at 4.5:1, his gold too, whatever of the scene is behind it, and its edges seen at 3:1", () => {
    const css = sheet("wallpaper/widgets/widgets.css");
    const [, glass] = /--card-fill: (\d+)%;/.exec(css)!;
    // From the one surface to the other, across the card.
    expect(css).toMatch(/background: linear-gradient\(\s*160deg,\s*color-mix\(in srgb, var\(--surface-2\) var\(--card-fill\), transparent\),\s*color-mix\(in srgb, var\(--surface-1\) var\(--card-fill\), transparent\)\s*\);/);
    expect(css).toMatch(/@media \(prefers-reduced-transparency: reduce\) \{\s*\.widget \{\s*--card-fill: 100%;/);
    // What moves behind isn't blurred: that would be done again each time.
    expect(css).not.toContain("backdrop-filter");
    for (const [name, look] of Object.entries(LOOKS)) {
      for (const s of ["--surface-1", "--surface-2"]) {
        const [r, g, b] = [1, 3, 5].map((i) => parseInt(token(s, look).slice(i, i + 2), 16));
        for (const behind of ["#000000", "#ffffff"]) {
          const card = over(`rgba(${r}, ${g}, ${b}, ${Number(glass) / 100})`, behind);
          for (const ink of ["--text-hi", "--text-mid", "--gold"]) expect(contrast(token(ink, look), card), `${ink}, ${behind} behind, ${name}`).toBeGreaterThanOrEqual(4.5);
        }
        for (const edge of ["--gold-line", "--card-edge"]) expect(contrast(over(token(edge, look), token(s, look)), token(s, look)), `${edge} on ${s}, ${name}`).toBeGreaterThanOrEqual(3);
      }
    }
  });

  it("read on his seal's wax and on his calling card, at 4.5:1 or more (plan 28, F12)", () => {
    const css = sheet("wallpaper/widgets/widgets.css");
    expect(css).toMatch(/\n\.widget\.large \.desk-note \{[^}]*border: 1px solid var\(--gold-line\);[^}]*background: var\(--note-paper\);/);
    expect(css).toMatch(/\n\.seal-figure \{\s*fill: var\(--wax-figure\);/);
    expect(sheet("control/control.css")).toMatch(/\n\.note \{[^}]*border: 1px solid var\(--gold-line\);[^}]*background: var\(--note-paper\);\n {2}color: var\(--text-hi\);/);
    const lum = (c: string): number => contrast(c, "#000000");
    for (const [name, look] of Object.entries(LOOKS)) {
      expect(contrast(token("--wax-figure", look), token("--wax-face", look)), name).toBeGreaterThanOrEqual(4.5);
      const paper = token("--note-paper", look);
      for (const ink of ["--text-hi", "--text-mid"]) expect(contrast(token(ink, look), paper), `${ink}, ${name}`).toBeGreaterThanOrEqual(4.5);
      expect(contrast(over(token("--gold-line", look), paper), paper), `its edge, ${name}`).toBeGreaterThanOrEqual(3);
      // In Settings, the mark on a note about something wrong (F21).
      for (const mark of ["--warning", "--danger"]) expect(contrast(token(mark, look), paper), `${mark}, ${name}`).toBeGreaterThanOrEqual(3);
      // Never the brightest thing there: darker than the card it lies on.
      for (const s of ["--surface-1", "--surface-2"]) expect(lum(paper), name).toBeLessThan(lum(token(s, look)));
    }
  });

  it("are the only place that writes the house violet out, but for the lifted files", () => {
    const violet = /124,\s*92,\s*246|#7c5cf6|#6d5bf0/i;
    expect(sheets.filter((s) => violet.test(s.css)).map((s) => s.name).sort()).toEqual(["divora/components.css", "divora/tokens.css", "shared/inks.css"]);
    // The components' own: each gone over in fritz.css.
    const lifted = rules(sheet("divora/components.css")).filter((r) => violet.test(r.body)).flatMap((r) => r.sels);
    expect(lifted).toEqual([".btn-primary", ".btn-primary:hover", ".btn-primary:focus-visible", ".btn-secondary:focus-visible"]);
    for (const sel of lifted) expect(his(sel), sel).toContain("box-shadow: ");
  });

  it("are legible in his mark, on the disc that is dark on either theme", () => {
    for (const [name, look] of Object.entries(LOOKS)) {
      const ink = token("--core-ink", look);
      for (const s of ["--surface-0", "--surface-1"]) {
        const disc = ink.startsWith("#") ? ink : over(ink, token(s, look));
        expect(contrast(token("--mark-ink", look), disc), `${name}, ${s}`).toBeGreaterThanOrEqual(3);
      }
    }
  });

  it("are what every sheet draws the accent in, but where it only decorates", () => {
    const raw = /var\(--(?:indigo|indigo-deep|pink|pink-deep|grad)\)/;
    const found = sheets.filter((s) => !s.name.startsWith("divora/") && s.name !== "shared/inks.css")
      .flatMap((s) => rules(s.css).filter((r) => raw.test(r.body)).map((r) => `${s.name} ${r.sels.join(", ")}`));
    expect(found).toEqual(["prompt/prompt.css .prompt-rule"]);
    // The lifted components' own: each is gone over in fritz.css, or is
    // of a kind nothing of his uses.
    const lifted = rules(sheet("divora/components.css")).filter((r) => raw.test(r.body) || /#fff\b/.test(r.body)).flatMap((r) => r.sels);
    expect(lifted).toEqual([
      ".btn-primary", ".btn-secondary:focus-visible", ".btn-danger.btn-solid", ".icon-btn.is-active", ".toggle.is-on",
      ".toggle.is-on .toggle-knob", ".seg-btn.is-on.is-accent", ".hotkey-capture.is-capturing",
    ]);
    for (const sel of lifted) if (sel !== ".btn-danger.btn-solid") expect(his(sel), sel).not.toBe("");
    const code = (filesUnder(SRC, [".ts", ".tsx"]) as string[]).filter((f) => !f.includes(".test.") && !rel(f).startsWith("divora/")).map(read).join("\n");
    expect(code).not.toContain("btn-solid");
    expect(code, "a switch in a tone").not.toMatch(/\stone=/);
    expect(code, "nor in a style written from code").not.toMatch(raw);
  });
});
