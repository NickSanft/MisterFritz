import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it, vi } from "vitest";
import { FakeClock } from "../shared/testClock";
import { NODE_R, circleReach, drawCircle, threadOf, type CircleFrame } from "./circle";
import { DueList, DueLoop, GAP_MS, round, steady, type Box, type Layer } from "./due";
import { OPEN, PORTAL_S, RING_REACH, drawPortal, ringAt } from "./portal";
import { SPARK_REACH, drawSpark, sparkAt } from "./spark";

const here = path.dirname(fileURLToPath(import.meta.url));

/** A layer due every `every` ms from `at`, that notes when it was drawn. */
function layer(box: Box, every: number, more: Partial<Layer> & { at?: number } = {}): Layer & { at: number; drawn: number } {
  const l: Layer & { at: number; drawn: number } = {
    at: 0,
    drawn: 0,
    due: () => l.at,
    box: () => box,
    draw: () => {
      l.drawn += 1;
      l.at += every;
    },
    ...more,
  };
  return l;
}

const PAGE = { left: 0, top: 0, right: 1000, bottom: 500 };
const LEFT = { left: 0, top: 0, right: 100, bottom: 100 };
const NEAR = { left: 100, top: 0, right: 200, bottom: 100 };
const FAR = { left: 900, top: 400, right: 1000, bottom: 500 };
const INSIDE = { left: 40, top: 40, right: 50, bottom: 50 };

describe("the scene's due list", () => {
  it("draws nothing before anything is due, and says how long that is", () => {
    const [a, b] = [layer(LEFT, 100, { at: 300 }), layer(FAR, 100, { at: 250 })];
    const list = new DueList([a, b]);
    expect(list.tick(0)).toBe(0);
    expect(list.wait(0)).toBe(250);
    expect(list.wait(249)).toBe(1);
    expect(list.wait(400)).toBe(0);
    expect([a.drawn, b.drawn]).toEqual([0, 0]);
    expect(new DueList([layer(LEFT, 1, { at: Number.POSITIVE_INFINITY })]).wait(5)).toBe(Number.POSITIVE_INFINITY);
  });

  it("draws the one that has waited longest, and what is far from it in a tick of its own", () => {
    const [a, b] = [layer(LEFT, 1000, { at: 20 }), layer(FAR, 1000, { at: 10 })];
    const list = new DueList([a, b]);
    expect(list.tick(30)).toBe(1);
    expect([a.drawn, b.drawn]).toEqual([0, 1]);
    // Not so soon that the screen would show the two in one frame.
    expect(list.wait(30)).toBe(GAP_MS);
    expect(GAP_MS).toBeGreaterThan(1000 / 60);
    expect(list.tick(30 + GAP_MS)).toBe(1);
    expect([a.drawn, b.drawn]).toEqual([1, 1]);
    expect(list.wait(50)).toBe(960);
  });

  it("draws at once what costs no more so: one inside another, one beside it, and any with the whole page", () => {
    for (const [one, other] of [[LEFT, INSIDE], [INSIDE, LEFT], [LEFT, NEAR], [PAGE, FAR], [LEFT, PAGE]] as const) {
      const [a, b] = [layer(one, 100), layer(other, 100)];
      expect(new DueList([a, b]).tick(0), JSON.stringify([one, other])).toBe(2);
    }
    expect(round(LEFT, FAR)).toEqual(PAGE);
    // Three: the box grows as each joins it.
    const three = [layer(LEFT, 100), layer(NEAR, 100, { at: 1 }), layer({ ...NEAR, left: 200, right: 300 }, 100, { at: 2 })];
    expect(new DueList(three).tick(5)).toBe(3);
  });

  it("draws them in their order, whichever waited longer", () => {
    const order: string[] = [];
    const under = layer(PAGE, 100, { at: 5, draw: () => void order.push("under") });
    const over = layer(LEFT, 100, { at: 1, draw: () => void order.push("over") });
    new DueList([under, over]).tick(10);
    expect(order).toEqual(["under", "over"]);
  });

  it("draws one a little early with another, and never for itself", () => {
    const [a, b] = [layer(INSIDE, 100), layer(LEFT, 1000, { at: 60, early: 50 })];
    const list = new DueList([a, b]);
    expect(list.tick(5), "too soon yet").toBe(1);
    a.at = Number.POSITIVE_INFINITY;
    expect(list.tick(20), "alone").toBe(0);
    a.at = 20;
    expect(list.tick(20)).toBe(2);
    expect(b.drawn).toBe(1);
  });

  it("draws all of it out of turn, but what keeps until it is due", () => {
    const [light, circle] = [layer(PAGE, 60_000, { keeps: true, at: -1 }), layer(LEFT, 1000, { at: Number.POSITIVE_INFINITY })];
    const list = new DueList([light, circle]);
    list.all(0);
    list.all(1);
    expect([light.drawn, circle.drawn]).toEqual([1, 2]);
    expect(list.wait(1)).toBeGreaterThanOrEqual(GAP_MS);
    list.all(60_000);
    expect([light.drawn, circle.drawn]).toEqual([2, 3]);
  });
});

describe("when a layer counts as drawn", () => {
  it("is when it was due, if it was only late, so that lateness never adds up", () => {
    expect(steady(100, 30, 130)).toBe(130);
    expect(steady(100, 30, 143)).toBe(130);
    let [at, now] = [0, 0];
    for (let i = 0; i < 90; i++) {
      now = Math.max(now, at + 1000 / 30) + 13;
      at = steady(at, 1000 / 30, now);
    }
    expect(now).toBeLessThan(3020);
  });

  it("is now, drawn early, or late by a whole step, and the first time", () => {
    expect(steady(100, 30, 120)).toBe(120);
    expect(steady(100, 30, 160)).toBe(160);
    expect(steady(100, 30, 99_999)).toBe(99_999);
    expect(steady(100, Number.POSITIVE_INFINITY, 7000)).toBe(7000);
    expect(steady(Number.NEGATIVE_INFINITY, 30, 5)).toBe(5);
    expect(steady(Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY, 5)).toBe(5);
  });
});

describe("the scene's timer", () => {
  afterEach(() => vi.restoreAllMocks());

  const loopOf = (wait: () => number, tick: (dt: number) => void = () => undefined) => {
    const clock = new FakeClock();
    const ticks: [number, number][] = [];
    const loop: DueLoop = new DueLoop((dt) => {
      ticks.push([clock.t, dt]);
      tick(dt);
    }, wait, clock);
    return { clock, ticks, loop };
  };

  it("sleeps for as long as it is told, and says how long that was", () => {
    let wait = 250;
    const { clock, ticks, loop } = loopOf(() => wait);
    expect(loop.running).toBe(false);
    loop.start();
    loop.start();
    clock.advance(500);
    expect(ticks, "its first says nothing has passed").toEqual([[0, 0], [250, 0.25], [500, 0.25]]);
    wait = 60_000;
    clock.advance(250);
    clock.advance(59_000);
    expect(ticks).toHaveLength(4);
    expect(clock.pending).toBe(1);
  });

  it("looks again when woken, sooner or later, and never at once twice", () => {
    let wait = 60_000;
    const { clock, ticks, loop } = loopOf(() => wait);
    loop.wake();
    expect(clock.pending, "not running").toBe(0);
    loop.start();
    clock.advance(10_000);
    wait = 5;
    loop.wake();
    loop.wake();
    expect(clock.pending).toBe(1);
    wait = 60_000;
    clock.advance(5);
    expect(ticks).toEqual([[0, 0], [10_005, 10.005]]);
  });

  it("sleeps on while nothing is due, until it is woken", () => {
    let wait = Number.POSITIVE_INFINITY;
    const { clock, ticks, loop } = loopOf(() => wait);
    loop.start();
    clock.advance(1000);
    expect([loop.running, clock.pending, ticks.length]).toEqual([true, 0, 1]);
    wait = 0;
    loop.wake();
    wait = Number.POSITIVE_INFINITY;
    clock.advance(0);
    expect(ticks).toHaveLength(2);
    // Longer than a timer can be set for is as long as it can.
    wait = 1e12;
    loop.wake();
    expect(clock.delays.at(-1)).toBe(2 ** 31 - 1);
  });

  it("stops at once, in a tick too, and starts afresh", () => {
    const { clock, ticks, loop } = loopOf(() => 100, () => {
      if (ticks.length === 3) loop.stop();
    });
    loop.start();
    clock.advance(1000);
    expect([ticks.length, loop.running, clock.pending]).toEqual([3, false, 0]);
    loop.start();
    clock.advance(0);
    expect(ticks.at(-1)).toEqual([1000, 0]);
    loop.stop();
    clock.advance(1000);
    expect(ticks).toHaveLength(4);
  });

  it("goes on after a frame that failed", () => {
    const said = vi.spyOn(console, "error").mockImplementation(() => undefined);
    const { clock, ticks, loop } = loopOf(() => 100, () => {
      throw new Error("no");
    });
    loop.start();
    clock.advance(300);
    expect(ticks).toHaveLength(4);
    expect(said).toHaveBeenCalledTimes(4);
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
    const nodes = (["clock", "agenda", "inbox", "weather", "desk"] as const).map((name, i) => ({ name, angle: i - 2, lit: i % 2 === 0, sigil: name }));
    for (const r of [120, 397, 560]) {
      const f: CircleFrame = { x: 300, y: 200, r, presence: 1, spin: 1, nodes };
      const m = measure(f.x, f.y);
      drawCircle(m.c, f, INK, () => null);
      expect(m.far()).toBeGreaterThanOrEqual(r + NODE_R - 1e-9);
      expect(m.blur()).toBe(0);
      expect(circleReach(r)).toBeGreaterThanOrEqual(m.far() + m.wide() / 2 + 1);
    }
  });

  it("for the spark, wherever it is on its thread", () => {
    for (const r of [120, 397, 560]) for (const angle of [-2, 0, 1.3]) for (const along of [0.01, 0.5, 0.99]) {
      const thread = threadOf({ x: 300, y: 200, r }, angle);
      const at = sparkAt(thread, along);
      const m = measure(at.x, at.y);
      drawSpark(m.c, thread, along, 1, "d");
      expect(m.far()).toBeGreaterThan(5);
      expect(SPARK_REACH).toBeGreaterThanOrEqual(m.far() + 0.5);
      expect(m.wide()).toBeLessThan(4);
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

describe("the scene's page", () => {
  const main = readFileSync(path.join(here, "main.ts"), "utf8").replace(/\r\n/g, "\n");
  const html = readFileSync(path.join(here, "../../wallpaper.html"), "utf8");
  const part = (from: string, to: string): string => {
    const at = main.indexOf(from);
    expect(at, from).toBeGreaterThan(-1);
    return main.slice(at, main.indexOf(to, at));
  };

  // What it does as it runs is page.test.tsx's.
  it("lays the grain over the light", () => {
    const back = part("function drawBackdrop(", "\n}\n");
    expect(back).toContain("  paint(c, size.width, size.height, colours, glowAt(Date.now() / 1000));\n  grainOver(c);");
    // Over the study's picture too (study/room.ts).
    expect(main).toContain("  over: grainOver,");
    const over = part("function grainOver(", "\n}\n");
    const order = ["c.save();", "if (grainOn && grain && pattern) {", "c.globalCompositeOperation = grain.blend;", "c.globalAlpha = grain.opacity;", "c.fillRect(0, 0, size.width, size.height);", "c.restore();"];
    const at = order.map((s) => over.indexOf(s));
    for (const [i, s] of order.entries()) expect(at[i], s).toBeGreaterThan(i ? at[i - 1]! : -1);
  });

  it("gives what moves a canvas each, over the light and under the cards", () => {
    const small = (id: string): string => `<canvas id="${id}" width="0" height="0"></canvas>`;
    const order = ['<canvas id="backdrop"></canvas>', ...["ghost", "aura"].map(small), '<div id="study"></div>', ...["circle", "bead", "spark", "ring"].map(small), '<div id="widgets"></div>'];
    const at = order.map((s) => html.indexOf(s));
    for (const [i, s] of order.entries()) expect(at[i], s).toBeGreaterThan(i ? at[i - 1]! : -1);
    expect(html).toMatch(/#ghost,\s*#aura,\s*#study canvas,\s*#circle,\s*#bead,\s*#spark,\s*#ring \{[^}]*position: fixed;[^}]*visibility: hidden;[^}]*\}/);
    // Clear ones: the large one alone is without an alpha.
    expect(main.match(/alpha: false/g)).toHaveLength(1);
    expect(main).toContain("const quiet = new DueList([light, aura.layer, circling, sparks, summons]);\nconst study = new DueList([...(room?.layers ?? []), aura.layer, summons]);");
    // Nothing but the light touches the large canvas.
    expect(main.match(/drawBackdrop\(/g)).toHaveLength(2);
  });

  it("draws each canvas again once a GPU reset has given back its context", () => {
    expect(main).toContain("for (const [small, on] of [[auraCanvas, lit], [circleCanvas, circle], [beadCanvas, bead], [sparkCanvas, streak], [ringCanvas, flare]] as const) {");
    expect(main).toContain('small.addEventListener("contextlost", () => on.setLost(true));');
    expect(main).toContain('small.addEventListener("contextrestored", () => {\n      on.setLost(false);\n      drawAgain();\n    });');
    // Under a cover as well (a maximised window, mostly): the page keeps
    // that frame for the moment the cover goes.
    expect(main).toContain('function drawAgain(): void {\n  if (run.placed() !== "covered") run.redraw();\n}');
  });
});
