import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { DRIFT_S, glowAt } from "./backdrop";
import { NODE_R, circleReach, drawCircle, type CircleFrame } from "./circle";
import { OPEN, PORTAL_S, RING_REACH, drawPortal, ringAt } from "./portal";
import { BACKDROP_S, CIRCLE_S, Repaint } from "./repaint";
import { SCENE_FPS } from "./scene";

const here = path.dirname(fileURLToPath(import.meta.url));

/** The frames `dt` seconds apart, from scene time 0, whose `what` is drawn. */
function drawnOf(r: Repaint, what: "backdrop" | "circle", dts: number[], travelling = false, factor = 1): number {
  let t = 0;
  return dts.filter((dt) => r.next((t += dt * factor), dt, travelling)[what]).length;
}

describe("how much of the scene a frame draws", () => {
  it("draws the light again every few seconds of its own time, however fast the loop runs", () => {
    expect(BACKDROP_S).toBe(5);
    // A minute and a little at the scene's rate, and at the faster one.
    expect(drawnOf(new Repaint(), "backdrop", Array(609).fill(0.1))).toBe(13);
    expect(drawnOf(new Repaint(), "backdrop", Array(1829).fill(1 / 30))).toBe(13);
    // Slower by the motion level, so by the same small steps of the light.
    expect(drawnOf(new Repaint(), "backdrop", Array(609).fill(0.1), false, 0.5)).toBe(7);
    // On his way or not.
    expect(drawnOf(new Repaint(), "backdrop", Array(609).fill(0.1), true)).toBe(13);
  });

  it("moves the light by little between two of them", () => {
    let far = 0;
    for (let t = 0; t < DRIFT_S.x; t += 1) {
      const [a, b] = [glowAt(t), glowAt(t + BACKDROP_S)];
      far = Math.max(far, Math.hypot(a.x - b.x, a.y - b.y));
    }
    expect(far, "of the page").toBeLessThan(0.022);
  });

  it("draws the light at once, once told what is on the page may be wrong, and never again while it rests", () => {
    const r = new Repaint();
    expect(r.next(0, 0, false).backdrop).toBe(true);
    for (let i = 0; i < 50; i++) expect(r.next(0, 0, false).backdrop).toBe(false);
    r.reset();
    expect(r.next(0, 0, false).backdrop).toBe(true);
    expect(r.next(0, 0, false).backdrop).toBe(false);
    expect(r.next(0.1, 0.1, false).backdrop).toBe(false);
    r.reset();
    expect(r.next(0.2, 0.1, false).backdrop).toBe(true);
    // Five seconds from that one.
    expect(r.next(5.1, 0.1, false).backdrop).toBe(false);
    expect(r.next(5.2, 0.1, false).backdrop).toBe(true);
    // A scene time put back is not how the page shows it either.
    expect(r.next(0, 0.1, false).backdrop).toBe(true);
  });

  it("draws the circle at the scene's own rate, however fast the loop runs", () => {
    expect(CIRCLE_S).toBeCloseTo(1 / SCENE_FPS, 12);
    expect(drawnOf(new Repaint(), "circle", Array(30).fill(1 / SCENE_FPS))).toBe(30);
    const fast = new Repaint();
    expect(Array.from({ length: 7 }, (_, i) => fast.next(i / 30, 1 / 30, false).circle)).toEqual([true, false, false, true, false, false, true]);
    expect(drawnOf(new Repaint(), "circle", Array(90).fill(1 / 30))).toBe(30);
    // The paced loop's frames don't fall evenly: still ten a second.
    const uneven = Array.from({ length: 90 }, (_, i) => (i % 2 ? 0.0364 : 0.0303));
    const drawn = drawnOf(new Repaint(), "circle", uneven);
    expect(drawn).toBeGreaterThanOrEqual(29);
    expect(drawn).toBeLessThanOrEqual(31);
  });

  it("draws the circle in a frame out of turn, one with a bad time, and every one while it is on its way", () => {
    for (const dt of [0, Number.NaN, -1, Number.POSITIVE_INFINITY]) {
      const r = new Repaint();
      r.next(0, 0, false);
      expect(r.next(0, dt, false).circle, String(dt)).toBe(true);
    }
    const r = new Repaint();
    r.next(0, 0, false);
    for (let i = 0; i < 6; i++) expect(r.next(0, 1 / 30, true).circle).toBe(true);
    // And the last of those starts the count again.
    expect(r.next(0, 1 / 30, false).circle).toBe(false);
  });
});

/** A context that measures how far from (`x`, `y`) its lines go: their
 * middles, the widest line, and the most blur. */
function measure(x: number, y: number): { c: CanvasRenderingContext2D; far: () => number; wide: () => number; blur: () => number } {
  let [far, wide, blur] = [0, 0, 0];
  let [ox, oy] = [0, 0];
  const saved: [number, number][] = [];
  const to = (px: number, py: number, r = 0): void => {
    far = Math.max(far, Math.hypot(ox + px - x, oy + py - y) + r);
  };
  const c = new Proxy({} as Record<string, unknown>, {
    get: (_t, k: string) => {
      if (k === "moveTo" || k === "lineTo" || k === "arc") return to;
      if (k === "createRadialGradient") return () => ({ addColorStop() {} });
      if (k === "save") return () => void saved.push([ox, oy]);
      if (k === "restore") return () => void ([ox, oy] = saved.pop()!);
      if (k === "translate") return (dx: number, dy: number) => void ([ox, oy] = [ox + dx, oy + dy]);
      return () => undefined;
    },
    set: (_t, k: string, v: number) => {
      if (k === "lineWidth") wide = Math.max(wide, v);
      if (k === "shadowBlur") blur = Math.max(blur, v);
      return true;
    },
  });
  return { c: c as unknown as CanvasRenderingContext2D, far: () => far, wide: () => wide, blur: () => blur };
}

const INK = { line: "a", lineStrong: "b", glow: "c", accent: "d", dim: "e" };

describe("the small canvases are large enough", () => {
  it("for the circle: its nodes' far edges, and their lines", () => {
    const nodes = (["clock", "agenda", "inbox", "weather", "desk"] as const).map((name, i) => ({ name, angle: i - 2, lit: i % 2 === 0 }));
    for (const r of [120, 397, 560]) {
      const f: CircleFrame = { x: 300, y: 200, r, presence: 1, spin: 1, spark: 0.5, nodes };
      const m = measure(f.x, f.y);
      drawCircle(m.c, f, INK, () => null);
      expect(m.far()).toBeGreaterThanOrEqual(r + NODE_R - 1e-9);
      expect(m.blur()).toBe(0);
      expect(circleReach(r)).toBeGreaterThanOrEqual(m.far() + m.wide() / 2 + 1);
    }
  });

  it("for the ring, from its first frame to its last: its lines, their width and their glow", () => {
    const at = { x: 600, y: 300, size: 400 };
    for (let t = 0; t < PORTAL_S; t += 0.05) {
      const ring = ringAt(at, t, 2)!;
      expect(ring.open).toBeCloseTo(200 * OPEN[1], 9);
      expect(ring.open).toBeGreaterThanOrEqual(ring.r - 1e-9);
      if (ring.alpha === 0) continue;
      const m = measure(ring.x, ring.y);
      drawPortal(m.c, ring, INK);
      expect(m.far()).toBeGreaterThan(0);
      // A blur of `shadowBlur` reaches about one and a half times as far
      // (three of its standard deviations, half of `shadowBlur` each), in
      // device pixels, which are never larger than CSS pixels here.
      expect(m.blur()).toBeGreaterThan(0);
      expect(ring.open + RING_REACH).toBeGreaterThanOrEqual(m.far() + m.wide() / 2 + 1.5 * m.blur());
    }
  });
});

describe("the scene's frame", () => {
  const main = readFileSync(path.join(here, "main.ts"), "utf8").replace(/\r\n/g, "\n");
  const html = readFileSync(path.join(here, "../../wallpaper.html"), "utf8");
  const frame = main.slice(main.indexOf("const run = new SceneRun("), main.indexOf("}, loop, stirring);"));
  const part = (from: string, to: string): string => {
    const at = main.indexOf(from);
    expect(at, from).toBeGreaterThan(-1);
    return main.slice(at, main.indexOf(to, at));
  };

  it("asks once a frame, and draws the light only where it is told to", () => {
    expect(frame.match(/repaint\.next\(/g)).toHaveLength(1);
    expect(frame).toContain("const again = repaint.next(t, dt, follow.travelling);\n  if (again.backdrop) drawBackdrop(ctx, ramp, t);\n  if (again.circle) {");
    // Nothing else of the frame's touches the large canvas.
    expect(frame.match(/\bctx\b/g)).toHaveLength(2);
    expect(frame).toMatch(/if \(!ctx \|\| /);
    expect(main.match(/drawBackdrop\(/g)).toHaveLength(2);
    expect(frame).toContain("loop.setFps(follow.travelling || ring ? MOVING_FPS : SCENE_FPS);");
  });

  it("lays the grain over the light", () => {
    const back = part("function drawBackdrop(", "\n}\n");
    const order = ["c.save();", "paint(c, size.width, size.height, colours, glowAt(t));", "if (grainOn && grain && pattern) {", "c.globalCompositeOperation = grain.blend;", "c.globalAlpha = grain.opacity;", "c.fillRect(0, 0, size.width, size.height);", "c.restore();"];
    const at = order.map((s) => back.indexOf(s));
    for (const [i, s] of order.entries()) expect(at[i], s).toBeGreaterThan(i ? at[i - 1]! : -1);
  });

  it("gives the circle and the ring their own canvases, over the light and under the cards", () => {
    const order = ['<canvas id="backdrop"></canvas>', '<canvas id="circle" width="0" height="0"></canvas>', '<canvas id="ring" width="0" height="0"></canvas>', '<div id="widgets"></div>'];
    const at = order.map((s) => html.indexOf(s));
    for (const [i, s] of order.entries()) expect(at[i], s).toBeGreaterThan(i ? at[i - 1]! : -1);
    expect(html).toMatch(/#circle,\s*#ring \{[^}]*position: fixed;[^}]*visibility: hidden;[^}]*\}/);
    // Clear ones: the large one alone is without an alpha.
    expect(main).toContain("const circle = new Overlay(circleCanvas, circleCanvas.getContext(\"2d\"));\nconst flare = new Overlay(ringCanvas, ringCanvas.getContext(\"2d\"));");
    expect(main.match(/alpha: false/g)).toHaveLength(1);
    expect(frame).toContain("    if (ink && follow.presence > 0) drawStudyCircle(ink, t, looping);\n    else circle.clear();\n");
    expect(frame).toContain("    flare.draw(ring.x, ring.y, ring.open + RING_REACH, dpr, (c) => drawPortal(c, ring, k));\n  } else {\n    flare.clear();\n  }");
    expect(part("function drawStudyCircle(", "\n}\n")).toContain("circle.draw(x, y, circleReach(r), dpr, (c) => drawCircle(c, {");
  });

  it("draws the light again after anything that clears it or changes its colours", () => {
    const fit = part("function fit(): void {", "/** A move to a monitor");
    expect(fit.indexOf("repaint.reset();")).toBeGreaterThan(fit.indexOf("canvas.height = "));
    expect(fit.indexOf("repaint.reset();")).toBeLessThan(fit.indexOf("drawAgain();"));
    const theme = part("await watchTheme(", "let displayEvents");
    expect(theme.indexOf("repaint.reset();")).toBeGreaterThan(theme.indexOf("grainOn = "));
    expect(theme.indexOf("repaint.reset();")).toBeLessThan(theme.indexOf("run.setTheme("));
    expect(main).toContain("if (on && !displayOn) {\n      snapNext = true;\n      repaint.reset();\n    }");
    // A node, a thread or a card is none of the light's.
    expect(part("function redrawSoon(): void {", "\n}\n")).not.toContain("repaint");
  });

  it("draws each canvas again once a GPU reset has given back its context", () => {
    expect(main).toContain('  canvas.addEventListener("contextrestored", () => {\n    lost = false;\n    fit();\n  });');
    expect(main).toContain("for (const [small, on] of [[circleCanvas, circle], [ringCanvas, flare]] as const) {");
    expect(main).toContain('small.addEventListener("contextlost", () => on.setLost(true));');
    expect(main).toContain('small.addEventListener("contextrestored", () => {\n      on.setLost(false);\n      drawAgain();\n    });');
    // Under a cover as well (a maximised window, mostly): the page keeps
    // that frame for the moment the cover goes.
    expect(main).toContain('function drawAgain(): void {\n  if (run.placed() !== "covered") run.redraw();\n}');
  });
});
