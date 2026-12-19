import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { drawPortal } from "./portal";
import { RING_REACH, Repaint, WHOLE_S, WHOLE_SHARE, onPage, ringBox, type Rect } from "./repaint";
import { SCENE_FPS } from "./scene";

const here = path.dirname(fileURLToPath(import.meta.url));
const VIEW = { width: 1920, height: 1200 };
const A: Rect = { left: 100, top: 100, right: 300, bottom: 300 };
const B: Rect = { left: 120, top: 110, right: 330, bottom: 320 };

/** `frames` frames `dt` apart with `ring` flaring: how many were whole. */
function wholeOf(r: Repaint, dts: number[], ring: Rect | null = A): number {
  return dts.filter((dt) => r.next(dt, ring, VIEW, 2, false) === null).length;
}

describe("how much of the scene a frame draws", () => {
  it("draws it whole at the scene's own rate, however fast the loop runs", () => {
    expect(WHOLE_S).toBeCloseTo(1 / SCENE_FPS, 12);
    // At the scene's rate, every frame.
    const calm = new Repaint();
    expect(wholeOf(calm, Array(30).fill(1 / SCENE_FPS))).toBe(30);
    // At 30 a second while the ring flares, one in three, the rest patches.
    const fast = new Repaint();
    expect(fast.next(1 / 30, A, VIEW, 2, false)).toBeNull();
    expect(fast.next(1 / 30, A, VIEW, 2, false)).toEqual([A]);
    expect(fast.next(1 / 30, A, VIEW, 2, false)).toEqual([A]);
    expect(fast.next(1 / 30, A, VIEW, 2, false)).toBeNull();
    expect(wholeOf(new Repaint(), Array(90).fill(1 / 30))).toBe(30);
    // The paced loop's frames don't fall evenly: still ten a second.
    const uneven = Array.from({ length: 90 }, (_, i) => (i % 2 ? 0.0364 : 0.0303));
    const whole = wholeOf(new Repaint(), uneven);
    expect(whole).toBeGreaterThanOrEqual(29);
    expect(whole).toBeLessThanOrEqual(31);
  });

  it("draws whole a frame out of turn, a bad frame time, and every frame while the circle is on its way", () => {
    for (const dt of [0, Number.NaN, -1, Number.POSITIVE_INFINITY]) {
      const r = new Repaint();
      r.next(0, A, VIEW, 2, false);
      expect(r.next(dt, A, VIEW, 2, false), String(dt)).toBeNull();
    }
    const r = new Repaint();
    r.next(0, A, VIEW, 2, false);
    for (let i = 0; i < 6; i++) expect(r.next(1 / 30, A, VIEW, 2, true)).toBeNull();
    // And its whole frame starts the count again.
    expect(r.next(1 / 30, A, VIEW, 2, false)).toEqual([A]);
  });

  it("draws the ring's patch now and where it was, so the old ring is drawn over once it has moved on or gone", () => {
    const r = new Repaint();
    expect(r.next(0, null, VIEW, 2, false)).toBeNull();
    expect(r.next(0.01, A, VIEW, 2, false)).toEqual([A]);
    expect(r.next(0.01, B, VIEW, 2, false)).toEqual([B, A]);
    expect(r.next(0.01, null, VIEW, 2, false)).toEqual([B]);
    // No ring now or just gone: there is nothing to patch, so whole.
    expect(r.next(0.01, null, VIEW, 2, false)).toBeNull();
    expect(r.next(0.01, null, VIEW, 2, false)).toBeNull();
    // A whole frame is drawn over anyway, and counts as drawn.
    r.next(0, A, VIEW, 2, false);
    expect(r.next(0.01, null, VIEW, 2, false)).toEqual([A]);
  });

  it("draws the next frame whole once told the canvas was cleared, or may be out of date", () => {
    const r = new Repaint();
    r.next(0, A, VIEW, 2, false);
    expect(r.next(1 / 30, A, VIEW, 2, false)).toEqual([A]);
    r.reset();
    expect(r.next(1 / 30, A, VIEW, 2, false)).toBeNull();
    // And patches again after it.
    expect(r.next(1 / 30, A, VIEW, 2, false)).toEqual([A]);
  });

  it("keeps each patch on the page, out to whole device pixels", () => {
    const view = { width: 1000, height: 800 };
    expect(onPage({ left: 10.3, top: 20.6, right: 50.1, bottom: 60.9 }, view, 2)).toEqual({ left: 10, top: 20.5, right: 50.5, bottom: 61 });
    const third = onPage({ left: 10.5, top: 0, right: 20.1, bottom: 30 }, view, 1.5)!;
    expect(third.left * 1.5).toBeCloseTo(Math.round(third.left * 1.5), 9);
    expect(third.right * 1.5).toBeCloseTo(Math.round(third.right * 1.5), 9);
    expect(third.left).toBeLessThanOrEqual(10.5);
    expect(third.right).toBeGreaterThanOrEqual(20.1);
    expect(onPage({ left: -40, top: -40, right: 30, bottom: 30 }, view, 2)).toEqual({ left: 0, top: 0, right: 30, bottom: 30 });
    expect(onPage({ left: 990, top: 790, right: 1100, bottom: 900 }, view, 2)).toEqual({ left: 990, top: 790, right: 1000, bottom: 800 });
    expect(onPage({ left: 1200, top: 0, right: 1300, bottom: 10 }, view, 2)).toBeNull();
    expect(onPage({ left: 10, top: 10, right: 10, bottom: 20 }, view, 2)).toBeNull();
    // A bad scale counts as one.
    expect(onPage({ left: 10.5, top: 0, right: 20.5, bottom: 10 }, view, Number.NaN)).toEqual({ left: 10, top: 0, right: 21, bottom: 10 });
    // One off the page is left out.
    const r = new Repaint();
    r.next(0, A, view, 2, false);
    expect(r.next(0.01, { left: 2000, top: 0, right: 2100, bottom: 50 }, view, 2, false)).toEqual([A]);
  });

  it("draws whole when the patches would be half the page or more", () => {
    const band = (VIEW.height * WHOLE_SHARE) / 2;
    const upper = { left: 0, top: 0, right: VIEW.width, bottom: band };
    const lower = { left: 0, top: band, right: VIEW.width, bottom: 2 * band };
    const r = new Repaint();
    r.next(0, upper, VIEW, 1, false);
    // The ring's patch now and its last: half the page together.
    expect(r.next(0.01, lower, VIEW, 1, false)).toBeNull();
    // The same patch twice is drawn once, and counted once.
    const twice = new Repaint();
    twice.next(0, upper, VIEW, 1, false);
    expect(twice.next(0.01, upper, VIEW, 1, false)).toEqual([upper]);
    // One patch half the page, counted once: whole.
    const half = { left: 0, top: 0, right: VIEW.width, bottom: 2 * band };
    const big = new Repaint();
    big.next(0, half, VIEW, 1, false);
    expect(big.next(0.01, half, VIEW, 1, false)).toBeNull();
    const small = new Repaint();
    small.next(0, A, VIEW, 1, false);
    expect(small.next(0.01, B, VIEW, 1, false)).toEqual([B, A]);
  });

  it("counts where the ring now and as it was overlap once", () => {
    // Each a third of the page and more, the two overlapping but for a
    // sliver: two-thirds counted twice, not half the page drawn.
    const side = Math.sqrt(VIEW.width * VIEW.height * 0.4);
    const was = { left: 100, top: 10, right: 100 + side, bottom: 10 + side };
    const now = { left: 104, top: 12, right: 104 + side, bottom: 12 + side };
    const r = new Repaint();
    r.next(0, was, VIEW, 1, false);
    expect(r.next(0.01, now, VIEW, 1, false)).toEqual([now, was]);
    // Apart, the same two are drawn whole.
    const apart = new Repaint();
    apart.next(0, was, VIEW, 1, false);
    const away = { left: VIEW.width - side, top: VIEW.height - side, right: VIEW.width, bottom: VIEW.height };
    expect(apart.next(0.01, away, VIEW, 1, false)).toBeNull();
    // Side by side, or one above the other, with a gap: nothing shared, so
    // just under half the page is drawn as patches.
    const third = VIEW.width / 3;
    const left = { left: 0, top: 0, right: third, bottom: VIEW.height * 0.7 };
    const right = { left: 2 * third, top: 0, right: VIEW.width, bottom: VIEW.height * 0.7 };
    const across = new Repaint();
    across.next(0, left, VIEW, 1, false);
    expect(across.next(0.01, right, VIEW, 1, false)).toEqual([right, left]);
    const upper = { left: 0, top: 0, right: VIEW.width * 0.7, bottom: VIEW.height / 3 };
    const lower = { left: 0, top: (2 * VIEW.height) / 3, right: VIEW.width * 0.7, bottom: VIEW.height };
    const down = new Repaint();
    down.next(0, upper, VIEW, 1, false);
    expect(down.next(0.01, lower, VIEW, 1, false)).toEqual([lower, upper]);
  });
});

describe("the ring's patch", () => {
  it("is its radius and its reach about its middle", () => {
    expect(ringBox({ x: 500, y: 400, r: 100 })).toEqual({
      left: 500 - 100 - RING_REACH, top: 400 - 100 - RING_REACH, right: 500 + 100 + RING_REACH, bottom: 400 + 100 + RING_REACH,
    });
    expect(ringBox({ x: 0, y: 0, r: -5 })).toEqual({ left: -RING_REACH, top: -RING_REACH, right: RING_REACH, bottom: RING_REACH });
  });

  it("holds all the ring draws: its lines within its radius, and their width and glow within the reach", () => {
    let widest = 0;
    let blur = 0;
    let furthest = 0;
    const ring = { x: 300, y: 200, r: 90, alpha: 0.8, turn: 0.1 };
    const reach = (x: number, y: number) => {
      furthest = Math.max(furthest, Math.hypot(x - ring.x, y - ring.y));
    };
    const c = {
      save() {}, restore() {}, beginPath() {}, stroke() {},
      set lineWidth(v: number) { widest = Math.max(widest, v); },
      set shadowBlur(v: number) { blur = Math.max(blur, v); },
      set globalAlpha(_: number) {}, set strokeStyle(_: string) {}, set shadowColor(_: string) {},
      moveTo: reach,
      lineTo: reach,
      arc(x: number, y: number, r: number) { furthest = Math.max(furthest, Math.hypot(x - ring.x, y - ring.y) + r); },
    };
    drawPortal(c as unknown as CanvasRenderingContext2D, ring, { line: "a", lineStrong: "b", glow: "c", accent: "d", dim: "e" });
    expect(furthest).toBeGreaterThan(0);
    expect(furthest).toBeLessThanOrEqual(ring.r + 1e-9);
    // A blur of `shadowBlur` reaches about one and a half times as far (three
    // of its standard deviations, half of `shadowBlur` each), in device
    // pixels, which are never larger than CSS pixels here.
    expect(blur).toBeGreaterThan(0);
    expect(RING_REACH).toBeGreaterThanOrEqual(widest / 2 + 1.5 * blur);
  });
});

describe("the scene's frame", () => {
  const main = readFileSync(path.join(here, "main.ts"), "utf8").replace(/\r\n/g, "\n");
  const frame = main.slice(main.indexOf("const run = new SceneRun("), main.indexOf("}, loop);"));

  it("asks once a frame, and keeps what a whole frame drew", () => {
    expect(frame).toContain("const clip = repaint.next(dt, ring && ringBox(ring), size, dpr, follow.travelling);");
    expect(frame).toContain("if (clip === null) {\n    drawn = { t, now: performance.now(), x: follow.x, y: follow.y, size: follow.size, presence: follow.presence };\n  } else {\n    patches += 1;\n  }");
    expect(frame).toContain("loop.setFps(follow.travelling || flaring ? MOVING_FPS : SCENE_FPS);");
  });

  it("is drawn whole after anything that clears the canvas or changes what the circle shows", () => {
    const fit = main.slice(main.indexOf("function fit(): void {"), main.indexOf("/** A move to a monitor"));
    expect(fit.indexOf("repaint.reset();")).toBeGreaterThan(fit.indexOf("canvas.height = "));
    expect(fit.indexOf("repaint.reset();")).toBeLessThan(fit.indexOf("run.redraw();"));
    const theme = main.slice(main.indexOf("await watchTheme("), main.indexOf("let displayEvents"));
    expect(theme.indexOf("repaint.reset();")).toBeGreaterThan(-1);
    expect(theme.indexOf("repaint.reset();")).toBeLessThan(theme.indexOf("run.setTheme("));
    expect(main).toContain("if (on && !displayOn) {\n      snapNext = true;\n      repaint.reset();\n    }");
    // Every event that changes the nodes, their threads or the cards asks
    // for this, whether or not the loop runs.
    const soon = main.slice(main.indexOf("function redrawSoon(): void {"));
    expect(soon.indexOf("repaint.reset();")).toBeLessThan(soon.indexOf("if (run.now === \"loop\" || soon !== null) return;"));
    expect(soon.indexOf("repaint.reset();")).toBeGreaterThan(-1);
  });

  it("clips to the patches, and draws all but the ring as the whole frame did", () => {
    const order = [
      "if (clip === null || clip.length > 0) {",
      "ctx.save();",
      "for (const p of clip) ctx.rect(p.left, p.top, p.right - p.left, p.bottom - p.top);",
      "ctx.clip();",
      "paint(ctx, size.width, size.height, ramp, glowAt(drawn.t));",
      "if (ink && drawn.presence > 0) drawStudyCircle(ctx, ink, drawn, looping);",
      "if (ink && ring) drawPortal(ctx, ring, ink);",
      "ctx.fillRect(0, 0, size.width, size.height);",
      "ctx.restore();",
    ];
    const at = order.map((s) => frame.indexOf(s));
    for (const [i, s] of order.entries()) expect(at[i], s).toBeGreaterThan(-1);
    for (let i = 1; i < at.length; i++) expect(at[i]!, order[i]).toBeGreaterThan(at[i - 1]!);
    // Nothing is drawn outside the clip's save and restore.
    const outside = frame.slice(0, at[1]) + frame.slice(at[at.length - 1]! + "ctx.restore();".length);
    expect(outside).not.toMatch(/\bctx\.(fill|stroke|draw|paint|clear)/);
    expect(outside).not.toMatch(/\b(paint|drawStudyCircle|drawPortal)\(/);
    // The circle is drawn from the whole frame alone, never from where it is now.
    const draw = main.slice(main.indexOf("function drawStudyCircle"), main.indexOf("/** Draw a still scene again soon"));
    expect(draw).toContain("at: Drawn");
    expect(draw).not.toContain("follow.");
    expect(draw).not.toContain("performance.now()");
    // Its time is the whole frame's too.
    expect(draw).not.toMatch(/(?<![.\w])t \/ SP/);
    expect(draw).toContain("spin: (at.t / SPIN_S) * Math.PI * 2,");
    expect(draw).toContain("spark: looping ? at.t / SPARK_S : null,");
    expect(draw).not.toContain("run.time");
  });
});
