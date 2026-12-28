/**
 * The study circle (plan 14, PR 12): the desk's spell circle, drawn behind
 * the icons around Fritz. His place is its core; a faint outer ring with
 * small ticks turns about it, very slowly; the brain's widgets (clock,
 * weather, his desk, and the owner's agenda and inbox once the brain has
 * fed them) sit on the ring as sigil-nodes, each on a thread from the core
 * that is lit while the widget's data is fresh, on a stretch of the ring
 * clear of the cards when it has the room. Faint, like a
 * watermark (the owner's call): the lit threads are the brightest thing in
 * it, and still soft. It fades out while he is hidden.
 *
 * Pure geometry and drawing on a 2D context, for the paced loop in
 * main.ts: nothing here keeps time or listens.
 */
import { SKY_PATHS, type SkySigil } from "../shared/weather";
import type { Box } from "./due";

/** The colours it is drawn in, from the page's own tokens. */
export interface Ink {
  /** The faintest line: the inner ring, the ticks, an unlit thread. */
  line: string;
  /** The outer ring. */
  lineStrong: string;
  /** A lit thread, and a lit node, a little under it. */
  glow: string;
  /** The light at the core, and the spark's (spark.ts). */
  accent: string;
  /** An unlit node. */
  dim: string;
}

/** The ink from the tokens as the page wears them now; null while one is
 * missing. */
export function inkOf(style: Pick<CSSStyleDeclaration, "getPropertyValue">): Ink | null {
  const read = (name: string): string => style.getPropertyValue(name).trim();
  const ink = {
    line: read("--line"),
    lineStrong: read("--line-strong"),
    glow: read("--line-glow"),
    accent: read("--accent-ink"),
    dim: read("--text-dim"),
  };
  return Object.values(ink).every((v) => v !== "") ? ink : null;
}

/** The widgets on the ring, in the order they sit along it. */
export const NODES = ["clock", "agenda", "inbox", "weather", "desk"] as const;
export type NodeName = (typeof NODES)[number];

/** The nodes drawn only once the brain has fed them: the owner's, which
 * it feeds only to the owner's desks with Google on (elsewhere they would
 * sit dark for good). Once heard, a node stays until the brain says it
 * no longer feeds this desk its widget (`widget:gone`). */
export const ONCE_HEARD: readonly NodeName[] = ["agenda", "inbox"];

/** The nodes to draw, in their order, `heard` saying whether the brain
 * has fed a widget, and not let go of it since (`widget:gone`). Pure. */
export function nodesShown(heard: (name: NodeName) => boolean): NodeName[] {
  return NODES.filter((n) => !ONCE_HEARD.includes(n) || heard(n));
}

/** The ring's radius for Fritz `size` tall (CSS pixels): a little more than
 * half his window's height, within bounds a small or huge window can't
 * break. */
export function radiusFor(size: number): number {
  const r = Number.isFinite(size) ? size * 0.62 : 0;
  return Math.min(560, Math.max(120, r));
}

/** How far in from the page's edge a node must sit to be seen whole. */
export const NODE_MARGIN = 24;

const TAU = Math.PI * 2;

/** Whether a node centred at (`x`, `y`) comes nearer any of `cards` than
 * CARD_CLEARANCE. Pure. */
function nearACard(x: number, y: number, cards: readonly Box[]): boolean {
  const c = CARD_CLEARANCE;
  return cards.some((b) => x > b.left - c && x < b.right + c && y > b.top - c && y < b.bottom + c);
}

/** The longest run of the ring, as [from, to] in radians (canvas angles,
 * y down, `to` > `from`), whose points are inside a `width` × `height`
 * page by `margin`, and no nearer any of `cards` than CARD_CLEARANCE:
 * where the nodes can go. The whole ring, if all of it is; null if none
 * of it is. Pure. */
export function openArc(
  cx: number, cy: number, r: number, width: number, height: number, margin = NODE_MARGIN,
  cards: readonly Box[] = [],
): [number, number] | null {
  const STEPS = 360;
  const inside = (k: number): boolean => {
    const a = (k / STEPS) * TAU;
    const x = cx + r * Math.cos(a);
    const y = cy + r * Math.sin(a);
    if (nearACard(x, y, cards)) return false;
    return x >= margin && x <= width - margin && y >= margin && y <= height - margin;
  };
  const ins = Array.from({ length: STEPS }, (_, k) => inside(k));
  if (ins.every(Boolean)) return [-Math.PI, Math.PI];
  if (!ins.some(Boolean)) return null;
  // Start just after a point that is out, so a run never wraps unseen.
  const out = ins.indexOf(false);
  let best: [number, number] = [0, 0];
  let run = 0;
  let runStart = 0;
  for (let j = 1; j <= STEPS; j++) {
    const k = (out + j) % STEPS;
    if (ins[k]) {
      if (run === 0) runStart = out + j;
      run += 1;
      if (run > best[1] - best[0]) best = [runStart, runStart + run - 1];
    } else {
      run = 0;
    }
  }
  return [(best[0] / STEPS) * TAU, (best[1] / STEPS) * TAU];
}

/** The angles of `n` nodes on `arc`: spread evenly across it, no closer
 * than `gap` (radians) when it has the room, centred on it. On the whole
 * ring, they gather above him and to his left, where a monitor usually
 * has room. Pure. */
export function nodeAngles(n: number, arc: [number, number], gap = 0.42): number[] {
  if (n <= 0) return [];
  const [from, to] = arc;
  const whole = to - from >= TAU - 1e-9;
  const span = whole ? gap * (n - 1) : Math.min(gap * (n - 1), to - from);
  const mid = whole ? -Math.PI * 0.6 : (from + to) / 2;
  if (n === 1) return [mid];
  return Array.from({ length: n }, (_, i) => mid - span / 2 + (span * i) / (n - 1));
}

/** How `n` nodes are spread on an arc. */
export type Spread = (n: number, arc: [number, number]) => number[];

/** Whether `n` nodes spread on `arc` sit apart on a ring of radius `r`: each
 * no nearer the next than NODES_APART between their edges. Pure. */
export function nodesFit(n: number, arc: [number, number], r: number, spread: Spread = nodeAngles): boolean {
  const a = spread(n, arc);
  for (let i = 1; i < a.length; i++) {
    if (2 * r * Math.sin(Math.abs(a[i]! - a[i - 1]!) / 2) < 2 * NODE_R + NODES_APART) return false;
  }
  return true;
}

/** Where the nodes go on a ring of radius `r` about (`cx`, `cy`): the
 * longest stretch on the page, as if there were no cards, while `n` nodes
 * there are all clear of the cards (so a card near no node moves none);
 * else the longest stretch on the page and clear of every card, when `n`
 * nodes fit on it apart; else the page's again (on a small screen, cards
 * around him can leave no room for them, and a node under a card's glass
 * beats nodes heaped on each other). They are where `spread` has them. Null
 * when none of the ring is on the page. Pure. */
export function nodeArc(
  cx: number, cy: number, r: number, width: number, height: number, cards: readonly Box[], n: number, spread: Spread = nodeAngles,
): [number, number] | null {
  const page = openArc(cx, cy, r, width, height);
  if (page === null) return null;
  const clearOf = spread(n, page).every((a) => {
    const p = nodeAt({ x: cx, y: cy, r }, a);
    return !nearACard(p.x, p.y, cards);
  });
  if (clearOf) return page;
  const clear = openArc(cx, cy, r, width, height, NODE_MARGIN, cards);
  return clear !== null && nodesFit(n, clear, r, spread) ? clear : page;
}

/** Seconds of scene time for one turn of the ring. */
export const SPIN_S = 900;
/** How far its ticks go between two of its frames, in CSS pixels: their own
 * width. */
const SPIN_STEP = 1;

/** Seconds of scene time between two frames of a circle of radius `r` that
 * stays where it is. Pure. */
export const spinWait = (r: number): number => (SPIN_STEP * SPIN_S) / (TAU * r);

/** What a frame of the circle shows. */
export interface CircleFrame {
  /** The core, in CSS pixels. */
  x: number;
  y: number;
  r: number;
  /** 0 (gone) to 1 (shown). */
  presence: number;
  /** The ring's turn, in radians. */
  spin: number;
  /** Each node's angle on the ring, and whether its thread is lit. */
  nodes: { name: NodeName; angle: number; lit: boolean; sigil: Sigils }[];
}

/** What a node may have in it: its own sigil, or for the weather's the one
 * of what it is (shared/weather.ts). */
export type Sigils = Exclude<NodeName, "weather"> | SkySigil;

/** The part of a 2D context the circle uses, so tests can watch it. */
export interface CirclePainter {
  globalAlpha: number;
  lineCap: CanvasLineCap;
  lineJoin: CanvasLineJoin;
  strokeStyle: string | CanvasGradient | CanvasPattern;
  fillStyle: string | CanvasGradient | CanvasPattern;
  lineWidth: number;
  save(): void;
  restore(): void;
  beginPath(): void;
  moveTo(x: number, y: number): void;
  lineTo(x: number, y: number): void;
  arc(x: number, y: number, r: number, start: number, end: number): void;
  stroke(path?: Path2D): void;
  fill(path?: Path2D): void;
  setLineDash(segments: number[]): void;
  translate(x: number, y: number): void;
  scale(x: number, y: number): void;
  createRadialGradient(x0: number, y0: number, r0: number, x1: number, y1: number, r1: number): CanvasGradient;
}

/** A node's glyph as a path in its sigil's 24-unit box, or null where
 * paths can't be made (a test). */
export type Glyphs = (name: Sigils) => { stroke: Path2D; fill: Path2D | null } | null;

/** A node's radius, and its glyph's size within it. */
export const NODE_R = 11;
/** How near a card's edge a node's centre may come: the node clear of it,
 * and a little more. */
export const CARD_CLEARANCE = NODE_R + 6;
/** The least room between two nodes' edges on the ring. */
export const NODES_APART = 4;
const GLYPH_SCALE = 0.62;
/** How many ticks ring the circle, and every how many is a long one. */
export const TICKS = 72;
const LONG_EVERY = 6;

/** How far from the core anything of a circle of radius `r` is drawn, in
 * CSS pixels: its nodes' far edges, and a little for their lines. Pure. */
export function circleReach(r: number): number {
  return r + NODE_R + 2;
}

export interface Point {
  x: number;
  y: number;
}

/** Where a node at `angle` sits. Pure. */
export function nodeAt(f: Pick<CircleFrame, "x" | "y" | "r">, angle: number): Point {
  return { x: f.x + f.r * Math.cos(angle), y: f.y + f.r * Math.sin(angle) };
}

/** A thread's two ends: just off the core, and at its node's edge. Pure. */
export function threadOf(f: Pick<CircleFrame, "x" | "y" | "r">, angle: number): { from: Point; to: Point } {
  const at = nodeAt(f, angle);
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return {
    from: { x: f.x + f.r * 0.14 * c, y: f.y + f.r * 0.14 * s },
    to: { x: at.x - NODE_R * c, y: at.y - NODE_R * s },
  };
}

/** How long the threads of a circle of radius `r` are. Pure. */
export const threadLong = (r: number): number => r * 0.86 - NODE_R;

/** Draw a frame of the circle. Nothing when it is all but gone. */
export function drawCircle(ctx: CirclePainter, f: CircleFrame, ink: Ink, glyphs: Glyphs): void {
  const p = Math.min(1, Math.max(0, Number.isFinite(f.presence) ? f.presence : 0));
  if (p < 0.005 || !(f.r > 0)) return;
  ctx.save();
  // The core: a soft light, the faintest wash of the accent.
  const core = ctx.createRadialGradient(f.x, f.y, 0, f.x, f.y, f.r * 0.55);
  core.addColorStop(0, ink.accent);
  core.addColorStop(1, "transparent");
  ctx.globalAlpha = 0.07 * p;
  ctx.fillStyle = core;
  ctx.beginPath();
  ctx.arc(f.x, f.y, f.r * 0.55, 0, TAU);
  ctx.fill();

  // The rings, and the ticks between them, turning with the spin.
  ctx.lineWidth = 1;
  ctx.setLineDash([]);
  ctx.globalAlpha = 0.9 * p;
  ctx.strokeStyle = ink.lineStrong;
  ctx.beginPath();
  ctx.arc(f.x, f.y, f.r, 0, TAU);
  ctx.stroke();
  ctx.globalAlpha = 0.8 * p;
  ctx.strokeStyle = ink.line;
  ctx.beginPath();
  ctx.arc(f.x, f.y, f.r * 0.9, 0, TAU);
  ctx.stroke();
  ctx.beginPath();
  for (let k = 0; k < TICKS; k++) {
    const a = f.spin + (k / TICKS) * TAU;
    const inner = f.r * (k % LONG_EVERY === 0 ? 0.865 : 0.915);
    const c = Math.cos(a);
    const s = Math.sin(a);
    ctx.moveTo(f.x + inner * c, f.y + inner * s);
    ctx.lineTo(f.x + f.r * 0.985 * c, f.y + f.r * 0.985 * s);
  }
  ctx.stroke();

  // The threads, from just off the core to each node.
  for (const n of f.nodes) {
    const { from, to } = threadOf(f, n.angle);
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    if (n.lit) {
      ctx.setLineDash([]);
      ctx.lineWidth = 1.25;
      ctx.strokeStyle = ink.glow;
      ctx.globalAlpha = 0.85 * p;
    } else {
      ctx.setLineDash([2, 6]);
      ctx.lineWidth = 1;
      ctx.strokeStyle = ink.line;
      ctx.globalAlpha = 0.9 * p;
    }
    ctx.stroke();
  }

  // The nodes, each its widget's sigil in a small ring: a lit one in its
  // thread's own light, a little under it, so the threads stay the
  // brightest thing in the circle.
  ctx.setLineDash([]);
  for (const n of f.nodes) {
    const at = nodeAt(f, n.angle);
    const colour = n.lit ? ink.glow : ink.dim;
    const alpha = (n.lit ? 0.7 : 0.4) * p;
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = colour;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(at.x, at.y, NODE_R, 0, TAU);
    ctx.stroke();
    const g = glyphs(n.sigil);
    if (!g) continue;
    ctx.save();
    ctx.translate(at.x - 12 * GLYPH_SCALE, at.y - 12 * GLYPH_SCALE);
    ctx.scale(GLYPH_SCALE, GLYPH_SCALE);
    // As Sigil.tsx draws them: round ends and corners.
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = colour;
    ctx.stroke(g.stroke);
    if (g.fill) {
      ctx.fillStyle = colour;
      ctx.fill(g.fill);
    }
    ctx.restore();
  }
  ctx.restore();
}

/** The nodes' sigils as SVG path data, in the 24-unit box of
 * src/divora/sigils/Sigil.tsx: its own `clock`, `calendar` (the agenda's),
 * `inbox` and `desk`, every path as it is there (its circles and
 * its rounded rectangles written as paths). Stroked as the set
 * strokes them, 1.5 wide with round ends and corners. The weather's are
 * shared/weather.ts's. */
export const GLYPH_PATHS: Readonly<Record<Exclude<NodeName, "weather">, { stroke: string[]; fill: string[] }>> = {
  clock: {
    stroke: ["M20 12 A8 8 0 1 1 4 12 A8 8 0 1 1 20 12 Z", "M12 7.5 V12 L15 14"],
    fill: [],
  },
  desk: {
    stroke: [
      "M3.5 13.5 H20.5 M6 13.5 V20 M18 13.5 V20",
      "M14.1 8.5 H15.9 A0.6 0.6 0 0 1 16.5 9.1 V12.9 A0.6 0.6 0 0 1 15.9 13.5 H14.1 A0.6 0.6 0 0 1 13.5 12.9 V9.1 A0.6 0.6 0 0 1 14.1 8.5 Z",
    ],
    fill: ["M15 3.5 C16.3 5 16.3 6.3 15 7 C13.7 6.3 13.7 5 15 3.5 Z"],
  },
  agenda: {
    stroke: [
      "M6.5 5.5 H17.5 A2.5 2.5 0 0 1 20 8 V17.5 A2.5 2.5 0 0 1 17.5 20 H6.5 A2.5 2.5 0 0 1 4 17.5 V8 A2.5 2.5 0 0 1 6.5 5.5 Z",
      "M4 10 H20 M8.5 3.5 V7 M15.5 3.5 V7",
    ],
    fill: ["M13.4 15 A1.4 1.4 0 1 1 10.6 15 A1.4 1.4 0 1 1 13.4 15 Z"],
  },
  inbox: {
    stroke: [
      "M6.5 7.5 L4 13.5 V18.5 A1.5 1.5 0 0 0 5.5 20 H18.5 A1.5 1.5 0 0 0 20 18.5 V13.5 L17.5 7.5",
      "M4 13.5 H8.5 L10 15.5 H14 L15.5 13.5 H20",
      "M12 3.5 V11 M9.5 8.5 L12 11 L14.5 8.5",
    ],
    fill: [],
  },
};

/** The glyphs as Path2D, made once, in a page that has Path2D. */
export function makeGlyphs(make: (d: string) => Path2D = (d) => new Path2D(d)): Glyphs {
  const made = new Map<string, { stroke: Path2D; fill: Path2D | null }>();
  for (const [name, { stroke, fill }] of Object.entries(GLYPH_PATHS)) {
    made.set(name, { stroke: make(stroke.join(" ")), fill: fill.length ? make(fill.join(" ")) : null });
  }
  for (const [name, stroke] of Object.entries(SKY_PATHS)) made.set(name, { stroke: make(stroke.join(" ")), fill: null });
  return (name) => made.get(name) ?? null;
}
