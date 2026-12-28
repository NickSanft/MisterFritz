import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { WIDGET_NAMES } from "../shared/protocol";
import { CARDS_AT_FIRST } from "../shared/settings";
import { LOOKS, token } from "../shared/testContrast";
import { SKY_PATHS } from "../shared/weather";
import { WIDGETS } from "./widgets/layout";
import {
  CARD_CLEARANCE, GLYPH_PATHS, NODES, NODES_APART, NODE_R, ONCE_HEARD, SPIN_S, TICKS, drawCircle, inkOf, makeGlyphs, nodeAngles,
  nodeArc, nodeAt, nodesFit, nodesShown, openArc, radiusFor,
  spinWait, threadLong, threadOf, type CircleFrame, type CirclePainter, type Ink,
} from "./circle";
import type { Box } from "./due";

const here = path.dirname(fileURLToPath(import.meta.url));
const TAU = Math.PI * 2;

describe("the circle's ink", () => {
  const style = (t: Record<string, string>) => ({ getPropertyValue: (n: string) => t[n] ?? "" });
  const TOKENS = { "--line": " a", "--line-strong": "b", "--line-glow": "c", "--accent-ink": "d ", "--text-dim": "e" };

  it("is the page's own tokens", () => {
    expect(inkOf(style(TOKENS))).toEqual({ line: "a", lineStrong: "b", glow: "c", accent: "d", dim: "e" });
  });

  it("isn't there until every token is", () => {
    for (const k of Object.keys(TOKENS)) {
      expect(inkOf(style(Object.fromEntries(Object.entries(TOKENS).filter(([n]) => n !== k)))), k).toBeNull();
    }
  });

  it("names tokens the page has, in every look, and is in its accent", () => {
    const [house, sea] = [LOOKS["dusk dark, brand"], LOOKS["dusk dark, abyssal"]].map((look) =>
      inkOf({ getPropertyValue: (n: string) => token(n, look!) })!);
    expect(house!.accent).toBe("#6D5BF0");
    expect([sea!.accent, sea!.glow]).toEqual(["#4ABDE0", "rgba(74, 189, 224, 0.33)"]);
    for (const look of Object.values(LOOKS)) expect(inkOf({ getPropertyValue: (n: string) => token(n, look) })).not.toBeNull();
  });
});

describe("the ring", () => {
  it("is a little more than half his height, within bounds", () => {
    expect(radiusFor(640)).toBeCloseTo(396.8, 6);
    expect(radiusFor(10)).toBe(120);
    expect(radiusFor(100_000)).toBe(560);
    expect(radiusFor(Number.NaN)).toBe(120);
  });

  it("is open all the way round in the middle of a page", () => {
    expect(openArc(960, 540, 300, 1920, 1080)).toEqual([-Math.PI, Math.PI]);
  });

  it("opens up and to the left of him in the bottom right corner", () => {
    // Where he stands at first: near the bottom right of the screen.
    const arc = openArc(1750, 900, 400, 1920, 1080)!;
    expect(arc).not.toBeNull();
    const mid = (arc[0] + arc[1]) / 2;
    const dir = { x: Math.cos(mid), y: Math.sin(mid) };
    expect(dir.x).toBeLessThan(0);
    expect(dir.y).toBeLessThan(0);
    for (const a of nodeAngles(NODES.length, arc)) {
      const p = nodeAt({ x: 1750, y: 900, r: 400 }, a);
      expect(p.x).toBeGreaterThanOrEqual(24);
      expect(p.x).toBeLessThanOrEqual(1920 - 24);
      expect(p.y).toBeGreaterThanOrEqual(24);
      expect(p.y).toBeLessThanOrEqual(1080 - 24);
    }
  });

  it("finds the longest open stretch even across the angle where it wraps", () => {
    // Off the left edge: the open part runs through angle 0.
    const arc = openArc(100, 540, 300, 1920, 1080)!;
    expect(arc[0]).toBeLessThan(0 + TAU);
    expect(arc[1] - arc[0]).toBeGreaterThan(Math.PI / 2);
    const mid = (arc[0] + arc[1]) / 2;
    expect(Math.cos(mid)).toBeGreaterThan(0.9);
  });

  it("keeps the nodes a margin in from the page's edge", () => {
    // Its leftmost point is 10 px in: on the page, but too near the edge.
    expect(openArc(310, 540, 300, 1920, 1080)).not.toEqual([-Math.PI, Math.PI]);
    expect(openArc(330, 540, 300, 1920, 1080)).toEqual([-Math.PI, Math.PI]);
  });

  it("is nowhere when none of it is on the page", () => {
    expect(openArc(-5000, -5000, 200, 1920, 1080)).toBeNull();
  });
});

describe("the nodes", () => {
  it("are the brain's widgets, each one the scene draws", () => {
    for (const name of NODES) expect(WIDGET_NAMES).toContain(name);
    // Those there are at first: the three that aren't have none (plan 28, F14).
    expect([...NODES].sort()).toEqual(WIDGETS.filter((n) => CARDS_AT_FIRST[n]).sort());
  });

  it("are the owner's agenda and inbox only once the brain has fed them", () => {
    expect([...ONCE_HEARD].sort()).toEqual(["agenda", "inbox"]);
    expect(nodesShown(() => false)).toEqual(["clock", "weather", "desk"]);
    expect(nodesShown(() => true)).toEqual([...NODES]);
    expect(nodesShown((n) => n === "inbox")).toEqual(["clock", "inbox", "weather", "desk"]);
    // The scene draws those alone, spread over the ring as if no others
    // were (the page itself isn't run here).
    const main = readFileSync(path.join(here, "main.ts"), "utf8").replace(/\r\n/g, "\n");
    const draw = main.slice(main.indexOf("function drawStudyCircle"));
    expect(main).toContain("nodesShown((n) => fresh.known(n)).filter((n) => cards[n])\n    .map((name) => ({ name, lit: fresh.lit(name, performance.now(), online), sigil: name === \"weather\" ? sky : name }));");
    expect(draw).toContain("const nodes = nodesNow();");
    expect(draw).toContain("const angles = nodeAngles(nodes.length, arc);");
    // The orrery's are asked for where they are to go themselves.
    expect(main).toContain("nodeArc(x, y, r * MARKS, size.width, size.height, cardsNow, nodes.length, spread)");
    expect(main).toContain("const angles = spread(nodes.length, arc);");
    expect(draw).toContain("nodes: nodes.map((n, i) => ({ ...n, angle: angles[i]! })),");
    // On a stretch clear of the cards drawn now, for as many as are shown,
    // and drawn again as the cards come and move.
    expect(draw).toContain("nodeArc(x, y, r, size.width, size.height, widgets.boxes(), nodes.length)");
    expect(main).toMatch(/const widgets = mountWidgets\([^;]*, \(\) => \{\n    both\([^;]*;\n    redrawSoon\(\);\n  \}\);/);
  });

  it("spread evenly, centred on the open stretch, at their gap when there is room", () => {
    const a = nodeAngles(3, [0, 2]);
    expect(a[1]).toBeCloseTo(1, 9);
    expect(a[1]! - a[0]!).toBeCloseTo(0.42, 9);
    expect(a[2]! - a[1]!).toBeCloseTo(0.42, 9);
  });

  it("squeeze into a short stretch", () => {
    const a = nodeAngles(3, [0, 0.3]);
    expect(a[0]).toBeCloseTo(0, 9);
    expect(a[2]).toBeCloseTo(0.3, 9);
  });

  it("gather above him and to his left on a whole ring", () => {
    const a = nodeAngles(3, [-Math.PI, Math.PI]);
    const mid = a[1]!;
    expect(Math.cos(mid)).toBeLessThan(0);
    expect(Math.sin(mid)).toBeLessThan(0);
    expect(nodeAngles(0, [0, 1])).toEqual([]);
    expect(nodeAngles(1, [0, 1])).toEqual([0.5]);
  });
});

/** A painter that records what is drawn, with the style it was drawn in. */
function recorder() {
  const ops: { op: string; path?: unknown; alpha: number; stroke: unknown; fill: unknown; dash: number[]; width: number; cap: string; join: string }[] = [];
  const stack: { alpha: number; stroke: unknown; fill: unknown; width: number; cap: CanvasLineCap; join: CanvasLineJoin }[] = [];
  let dash: number[] = [];
  const c: CirclePainter & { ops: typeof ops } = {
    ops,
    globalAlpha: 1,
    lineCap: "butt",
    lineJoin: "miter",
    strokeStyle: "",
    fillStyle: "",
    lineWidth: 1,
    save() {
      stack.push({ alpha: this.globalAlpha, stroke: this.strokeStyle, fill: this.fillStyle, width: this.lineWidth,
                   cap: this.lineCap, join: this.lineJoin });
    },
    restore() {
      const s = stack.pop()!;
      Object.assign(this, { globalAlpha: s.alpha, strokeStyle: s.stroke, fillStyle: s.fill, lineWidth: s.width,
                            lineCap: s.cap, lineJoin: s.join });
    },
    beginPath() {},
    moveTo() {},
    lineTo() {},
    arc() {},
    stroke(path?: unknown) {
      ops.push({ op: "stroke", path, alpha: this.globalAlpha, stroke: this.strokeStyle, fill: this.fillStyle, dash,
                 width: this.lineWidth, cap: this.lineCap, join: this.lineJoin });
    },
    fill() {
      ops.push({ op: "fill", alpha: this.globalAlpha, stroke: this.strokeStyle, fill: this.fillStyle, dash,
                 width: this.lineWidth, cap: this.lineCap, join: this.lineJoin });
    },
    setLineDash(d) {
      dash = d;
    },
    translate() {},
    scale() {},
    createRadialGradient() {
      return { addColorStop() {} } as unknown as CanvasGradient;
    },
  };
  return c;
}

const INK: Ink = { line: "line", lineStrong: "strong", glow: "glow", accent: "accent", dim: "dim" };
const frame = (more: Partial<CircleFrame> = {}): CircleFrame => ({
  x: 500, y: 400, r: 300, presence: 1, spin: 0,
  nodes: [
    { name: "clock", angle: -2, lit: true, sigil: "clock" },
    { name: "weather", angle: -1.6, lit: false, sigil: "skyRain" },
    { name: "desk", angle: -1.2, lit: true, sigil: "desk" },
  ],
  ...more,
});

describe("drawing the circle", () => {
  it("draws nothing at all while it is gone", () => {
    const c = recorder();
    drawCircle(c, frame({ presence: 0 }), INK, () => null);
    drawCircle(c, frame({ presence: Number.NaN }), INK, () => null);
    drawCircle(c, frame({ r: 0 }), INK, () => null);
    expect(c.ops).toEqual([]);
  });

  it("lights a fresh widget's thread, and dashes a stale one's, faintly", () => {
    const c = recorder();
    drawCircle(c, frame(), INK, () => null);
    const threads = c.ops.filter((o) => o.op === "stroke"
      && ((o.stroke === "glow" && o.width === 1.25) || (o.stroke === "line" && o.dash.length)));
    expect(threads.map((o) => o.stroke)).toEqual(["glow", "line", "glow"]);
    expect(threads[1]!.dash).toEqual([2, 6]);
    expect(threads[0]!.dash).toEqual([]);
    // Faint: nothing drawn at full strength.
    expect(Math.max(...c.ops.map((o) => o.alpha))).toBeLessThan(1);
    // The lit nodes in their threads' light, a little under it; the stale one dim.
    const rings = c.ops.filter((o) => o.op === "stroke" && o.width === 1 && (o.stroke === "glow" || o.stroke === "dim")
      && !o.dash.length);
    expect(rings.map((o) => o.stroke)).toEqual(["glow", "dim", "glow"]);
    for (const r of rings) expect(r.alpha).toBeLessThan(threads[0]!.alpha);
    // It leaves the context as it found it.
    expect(c.globalAlpha).toBe(1);
  });

  it("fades as a whole", () => {
    const full = recorder();
    drawCircle(full, frame(), INK, () => null);
    const half = recorder();
    drawCircle(half, frame({ presence: 0.5 }), INK, () => null);
    expect(half.ops.length).toBe(full.ops.length);
    half.ops.forEach((o, i) => expect(o.alpha).toBeCloseTo(full.ops[i]!.alpha / 2, 9));
  });

  it("turns by a pixel at a time, whatever its size", () => {
    for (const r of [120, 285, 560]) {
      expect((spinWait(r) / SPIN_S) * TAU * r).toBeCloseTo(1, 9);
      // For the widest too, that is far less often than what moves is drawn.
      expect(spinWait(r)).toBeGreaterThan(0.25);
    }
  });

  it("has its threads from off the core to a node's edge", () => {
    for (const r of [120, 285, 560]) {
      const { from, to } = threadOf({ x: 500, y: 400, r }, 0.7);
      expect(Math.hypot(from.x - 500, from.y - 400)).toBeCloseTo(0.14 * r, 9);
      expect(Math.hypot(to.x - 500, to.y - 400)).toBeCloseTo(r - NODE_R, 9);
      expect(threadLong(r)).toBeCloseTo(Math.hypot(to.x - from.x, to.y - from.y), 9);
    }
  });

  it("draws each node's sigil, filled where it has a fill", () => {
    const c = recorder();
    const made: string[] = [];
    const glyphs = makeGlyphs((d) => {
      made.push(d);
      return d as unknown as Path2D;
    });
    drawCircle(c, frame(), INK, glyphs);
    expect(made).toHaveLength(16); // four strokes, the desk's flame, the calendar's day, the weather's ten
    const sigilStrokes = c.ops.filter((o) => o.op === "stroke" && o.width === 1.5);
    expect(sigilStrokes).toHaveLength(3);
    // The weather's by what it is.
    expect(sigilStrokes.map((o) => o.path)).toEqual([GLYPH_PATHS.clock.stroke.join(" "), SKY_PATHS.skyRain.join(" "), GLYPH_PATHS.desk.stroke.join(" ")]);
    for (const o of sigilStrokes) expect([o.cap, o.join]).toEqual(["round", "round"]);
    expect(c.ops.filter((o) => o.op === "fill" && o.width === 1.5)).toHaveLength(1);
    // Nothing of the sigils' style is left behind for the rest.
    expect([c.lineCap, c.lineJoin]).toEqual(["butt", "miter"]);
    expect(TICKS).toBeGreaterThan(24);
    expect(NODE_R).toBeGreaterThan(6);
  });
});

describe("the sigils", () => {
  it("are Sigil.tsx's own clock, calendar, inbox and desk, path for path", () => {
    const sigils = readFileSync(path.join(here, "..", "divora", "sigils", "Sigil.tsx"), "utf8");
    for (const d of [GLYPH_PATHS.clock.stroke[1]!, GLYPH_PATHS.desk.stroke[0]!,
                     GLYPH_PATHS.desk.fill[0]!, GLYPH_PATHS.agenda.stroke[1]!, ...GLYPH_PATHS.inbox.stroke]) {
      expect(sigils).toContain(`d="${d}"`);
    }
    // The calendar's page and its day, written as paths.
    expect(sigils).toContain('<rect x="4" y="5.5" width="16" height="14.5" rx="2.5" />');
    expect(GLYPH_PATHS.agenda.stroke[0]).toBe(
      "M6.5 5.5 H17.5 A2.5 2.5 0 0 1 20 8 V17.5 A2.5 2.5 0 0 1 17.5 20 H6.5 A2.5 2.5 0 0 1 4 17.5 V8 A2.5 2.5 0 0 1 6.5 5.5 Z");
    expect(sigils).toContain('<circle cx="12" cy="15" r="1.4" fill="currentColor" stroke="none" />');
    expect(GLYPH_PATHS.agenda.fill).toEqual(["M13.4 15 A1.4 1.4 0 1 1 10.6 15 A1.4 1.4 0 1 1 13.4 15 Z"]);
    // The rest's circle and rectangle, written as paths.
    expect(sigils).toContain('<circle cx="12" cy="12" r="8" />');
    expect(GLYPH_PATHS.clock.stroke[0]).toBe("M20 12 A8 8 0 1 1 4 12 A8 8 0 1 1 20 12 Z");
    expect(sigils).toContain('<rect x="13.5" y="8.5" width="3" height="5" rx="0.6" />');
    expect(GLYPH_PATHS.desk.stroke[1]).toContain("A0.6 0.6");
    expect(sigils).toContain('stroke-linecap="round" stroke-linejoin="round"');
  });
});

describe("the nodes, clear of the cards", () => {
  /** Whether a node centred at `p` keeps CARD_CLEARANCE from every card. */
  const clearOf = (p: { x: number; y: number }, cards: Box[]) =>
    cards.every((b) => p.x <= b.left - CARD_CLEARANCE || p.x >= b.right + CARD_CLEARANCE
      || p.y <= b.top - CARD_CLEARANCE || p.y >= b.bottom + CARD_CLEARANCE);
  const at = (cx: number, cy: number, r: number, arc: [number, number], n: number) =>
    nodeAngles(n, arc).map((a) => nodeAt({ x: cx, y: cy, r }, a));

  it("keep a card's clearance from it, and no more", () => {
    expect(CARD_CLEARANCE).toBe(NODE_R + 6);
    // The ring's top is at (960, 240): a card just above it, then just over.
    const above = (bottom: number): Box[] => [{ left: 900, top: 100, right: 1020, bottom }];
    expect(openArc(960, 540, 300, 1920, 1080, 24, above(240 - CARD_CLEARANCE - 2))).toEqual([-Math.PI, Math.PI]);
    expect(openArc(960, 540, 300, 1920, 1080, 24, above(240 - CARD_CLEARANCE + 2))).not.toEqual([-Math.PI, Math.PI]);
    // Its other three points: (1260, 540), (960, 840) and (660, 540).
    const off = (d: number) => CARD_CLEARANCE + d;
    const sides = (d: number): Box[][] => [
      [{ left: 1260 + off(d), top: 500, right: 1400, bottom: 580 }],
      [{ left: 900, top: 840 + off(d), right: 1020, bottom: 1000 }],
      [{ left: 500, top: 500, right: 660 - off(d), bottom: 580 }],
    ];
    for (const cards of sides(2)) expect(openArc(960, 540, 300, 1920, 1080, 24, cards), JSON.stringify(cards)).toEqual([-Math.PI, Math.PI]);
    for (const cards of sides(-2)) expect(openArc(960, 540, 300, 1920, 1080, 24, cards), JSON.stringify(cards)).not.toEqual([-Math.PI, Math.PI]);
    // (inside the ring, below where its curve comes within the clearance)
    expect(openArc(960, 540, 300, 1920, 1080, 24, [{ left: 900, top: 270, right: 1020, bottom: 400 }]))
      .toEqual([-Math.PI, Math.PI]);
  });

  it("go on the longest stretch clear of the cards, and every one is clear", () => {
    // 1366x768 at 125% (1093x614): him at his first spot, the cards beside.
    const cards: Box[] = [
      { left: 33, top: 18, right: 300, bottom: 130 },
      { left: 33, top: 135, right: 300, bottom: 250 },
      { left: 33, top: 307, right: 333, bottom: 450 },
      { left: 328, top: 18, right: 628, bottom: 175 },
      { left: 328, top: 233, right: 628, bottom: 338 },
    ];
    const [cx, cy, r] = [890, 420, 300];
    const arc = nodeArc(cx, cy, r, 1093, 614, cards, 5)!;
    expect(arc).not.toEqual(openArc(cx, cy, r, 1093, 614));
    for (const p of at(cx, cy, r, arc, 5)) {
      expect(clearOf(p, cards), JSON.stringify(p)).toBe(true);
      expect(p.x).toBeGreaterThanOrEqual(24);
      expect(p.y).toBeGreaterThanOrEqual(24);
      expect(p.x).toBeLessThanOrEqual(1093 - 24);
      expect(p.y).toBeLessThanOrEqual(614 - 24);
    }
    // The page's own stretch put some of them under a card.
    expect(at(cx, cy, r, openArc(cx, cy, r, 1093, 614)!, 5).every((p) => clearOf(p, cards))).toBe(false);
  });

  it("stay where they are while every one is clear of the cards", () => {
    // The whole ring on the page: the nodes gather above him and to his
    // left. A card at his left, near no node though it nears the ring.
    const page = openArc(960, 540, 300, 1920, 1080)!;
    const card: Box = { left: 400, top: 480, right: 644, bottom: 600 };
    expect(openArc(960, 540, 300, 1920, 1080, 24, [card])).not.toEqual(page);
    expect(at(960, 540, 300, page, 5).every((p) => clearOf(p, [card]))).toBe(true);
    expect(nodeArc(960, 540, 300, 1920, 1080, [card], 5)).toEqual(page);
    // One over where a node sits moves them all clear of it.
    const over = at(960, 540, 300, page, 5)[2]!;
    const on: Box = { left: over.x - 20, top: over.y - 20, right: over.x + 20, bottom: over.y + 20 };
    const moved = nodeArc(960, 540, 300, 1920, 1080, [card, on], 5)!;
    expect(moved).not.toEqual(page);
    expect(at(960, 540, 300, moved, 5).every((p) => clearOf(p, [card, on]))).toBe(true);
  });

  it("go where they went before when there are no cards", () => {
    for (const [cx, cy] of [[960, 540], [1750, 900], [100, 540]] as const) {
      expect(nodeArc(cx, cy, 300, 1920, 1080, [], 5)).toEqual(openArc(cx, cy, 300, 1920, 1080));
    }
    expect(nodeArc(-5000, -5000, 200, 1920, 1080, [{ left: 0, top: 0, right: 10, bottom: 10 }], 5)).toBeNull();
  });

  it("go on the page's stretch, under the cards, when the clear one can't hold them apart", () => {
    // Cards everywhere but a slot about the ring's rightmost point.
    const cards: Box[] = [
      { left: 0, top: 0, right: 1920, bottom: 500 },
      { left: 0, top: 580, right: 1920, bottom: 1080 },
      { left: 0, top: 0, right: 1200, bottom: 1080 },
    ];
    const page = openArc(960, 540, 300, 1920, 1080)!;
    const right = (arc: [number, number]) => Math.cos((arc[0] + arc[1]) / 2) > 0.99 && arc[1] - arc[0] < 0.2;
    expect(right(nodeArc(960, 540, 300, 1920, 1080, cards, 1)!)).toBe(true);
    expect(right(nodeArc(960, 540, 300, 1920, 1080, cards, 2)!)).toBe(true);
    expect(nodeArc(960, 540, 300, 1920, 1080, cards, 3)).toEqual(page);
    expect(nodeArc(960, 540, 300, 1920, 1080, cards, 5)).toEqual(page);
    // None of the ring clear: the page's stretch too.
    expect(nodeArc(960, 540, 300, 1920, 1080, [{ left: 0, top: 0, right: 1920, bottom: 1080 }], 5)).toEqual(page);
  });

  it("fit when no two come nearer than their edges and a little more", () => {
    expect(NODES_APART).toBe(4);
    // Two on a ring of 300: 0.087 rad apart is 26.09 px between centres,
    // 0.086 is 25.79; two radii and the room between are 26.
    expect(nodesFit(2, [0, 0.087], 300)).toBe(true);
    expect(nodesFit(2, [0, 0.086], 300)).toBe(false);
    expect(nodesFit(1, [0, 0], 120)).toBe(true);
    expect(nodesFit(0, [0, 0], 120)).toBe(true);
    expect(nodesFit(5, [-Math.PI, Math.PI], 120)).toBe(true);
    expect(nodesFit(5, [0, 0.42 * 4], 120)).toBe(true);
    expect(nodesFit(5, [0, 0.3], 300)).toBe(false);
  });
});
