/**
 * The study's window (plan 28, F3): a pointed arch of four lights under a rose
 * of twelve petals, which is his seal: the six marks of his face, twice round
 * an hourglass. The same figure is drawn at whole, half and quarter size, so
 * every circle in it truly touches what it should. On the sheet, in the
 * glass's own plane.
 */
import { ROSE, WINDOW_X } from "./camera";
import { mark } from "./marks";
import { TAU, css, disc, lit, mix, numbers, shape, type Pen, type Rgb } from "./pen";

/** The window's left edge, width, where its arches spring from and its sill. */
export const WINDOW = { x: WINDOW_X - 280, width: 560, spring: 505, sill: 845 } as const;
/** What the window's own pictures are drawn on: all of it, and a little over. */
export const PANE = { x: 960, y: 78, width: 580, height: 774 } as const;

/** How much of the arch's width its two sides are struck with. */
const POINTED = 0.8;
/** The stone's width, at the edge, between the pairs and between the lights. */
const EDGE = 14;
const PAIR = 13;
const LIGHT = 9;

type Lines = Pick<Path2D, "moveTo" | "lineTo" | "arc" | "closePath">;

/** A pointed arch, `inset` in from its own edge; `open`, without its foot. */
export function arch<P extends Lines>(p: P, x: number, width: number, spring: number, foot: number, inset = 0, open = false): P {
  const r = POINTED * width;
  const R = r - inset;
  const over = r - width / 2;
  const high = Math.sqrt(R * R - over * over);
  p.moveTo(x + inset, foot - inset);
  p.lineTo(x + inset, spring);
  p.arc(x + r, spring, R, Math.PI, Math.atan2(-high, -over) + TAU);
  p.arc(x + width - r, spring, R, Math.atan2(-high, over), 0);
  p.lineTo(x + width - inset, foot - inset);
  if (!open) p.closePath();
  return p;
}

interface Tracery {
  /** All of the opening. */
  whole: Path2D;
  /** The rose's edge; the two pairs' arches; the four lights', and the two
   * small roses' edges. */
  rose: Path2D;
  pairs: Path2D;
  lights: Path2D;
  /** The stone left in each light's head once three foils are cut from it,
   * those foils' edge, and what is open between the stone, down to the sill. */
  heads: Path2D;
  foils: Path2D;
  open: Path2D;
}

/** The two small roses, each in its pair's arch. */
const SMALL = [0, 1].map((i) => ({ x: WINDOW.x + ((i + 0.5) * WINDOW.width) / 2, y: (WINDOW.spring + ROSE.y) / 2 }));

function cut(): Tracery {
  const { x, width, spring, sill } = WINDOW;
  const t: Tracery = { whole: arch(new Path2D(), x, width, spring, sill), rose: new Path2D(), pairs: new Path2D(), lights: new Path2D(), heads: new Path2D(), foils: new Path2D(), open: new Path2D() };
  t.rose.moveTo(ROSE.x + ROSE.r, ROSE.y);
  t.rose.arc(ROSE.x, ROSE.y, ROSE.r, 0, TAU);
  for (const [i, s] of SMALL.entries()) {
    arch(t.pairs, x + (i * width) / 2, width / 2, spring, sill + 6, 0, true);
    t.lights.moveTo(s.x + ROSE.r / 2, s.y);
    t.lights.arc(s.x, s.y, ROSE.r / 2, 0, TAU);
  }
  // Where a head's side foil and its top one cross, from the light's middle.
  const [side, top] = [{ out: 33, r: 32, y: spring - 14 }, { r: 33, y: spring - 52 }];
  const apart = Math.hypot(side.out, side.y - top.y);
  const k = (apart * apart + side.r ** 2 - top.r ** 2) / (2 * apart);
  const q = Math.sqrt(side.r ** 2 - k * k);
  const [ux, uy] = [side.out / apart, (top.y - side.y) / apart];
  const cross = { x: -side.out + ux * k + uy * q, y: side.y + uy * k - ux * q };
  for (let i = 0; i < 4; i++) {
    const left = x + (i * width) / 4;
    const mid = left + width / 8;
    arch(t.lights, left, width / 4, spring, sill + 6, 0, true);
    const trefoil = (p: Path2D, foot: number): void => {
      p.moveTo(mid - side.out - side.r, foot);
      p.arc(mid - side.out, side.y, side.r, Math.PI, Math.atan2(cross.y - side.y, cross.x + side.out) + TAU);
      p.arc(mid, top.y, top.r, Math.atan2(cross.y - top.y, cross.x), Math.atan2(cross.y - top.y, -cross.x));
      p.arc(mid + side.out, side.y, side.r, Math.atan2(cross.y - side.y, -cross.x - side.out), 0);
      p.lineTo(mid + side.out + side.r, foot);
    };
    arch(t.heads, left, width / 4, spring, spring);
    trefoil(t.heads, spring);
    t.heads.closePath();
    trefoil(t.foils, spring);
    trefoil(t.open, sill - EDGE);
    t.open.closePath();
  }
  return t;
}

let cutOnce: Tracery | null = null;
export const tracery = (): Tracery => (cutOnce ??= cut());

/** The stone between the glass: all of it (`share` 1, so that what is left is
 * the glass), or as it stands out from the sky, narrower; under a tenth, the
 * hairline where the light turns its edge. */
export function stone(pen: Pen, style: string, share: number): void {
  const t = tracery();
  const all = share >= 1;
  const hairline = share < 0.2;
  pen.save();
  pen.lineJoin = "round";
  pen.lineCap = "butt";
  pen.strokeStyle = style;
  pen.fillStyle = style;
  pen.clip(t.whole);
  pen.lineWidth = LIGHT * share;
  pen.stroke(t.lights);
  if (all) pen.fill(t.heads, "evenodd");
  else if (hairline) {
    pen.stroke(t.foils);
    const [a, b, foot] = [WINDOW.x + EDGE, WINDOW.x + WINDOW.width - EDGE, WINDOW.sill - EDGE];
    pen.beginPath();
    pen.moveTo(a, WINDOW.spring);
    pen.lineTo(a, foot);
    pen.lineTo(b, foot);
    pen.lineTo(b, WINDOW.spring);
    pen.stroke();
  }
  pen.lineWidth = PAIR * share;
  pen.stroke(t.pairs);
  pen.stroke(t.rose);
  if (all) {
    pen.lineWidth = EDGE * 2;
    pen.stroke(t.whole);
  }
  pen.restore();
}

/** Let what is drawn next show only through the four lights below the roses:
 * what falls outside. */
export function throughLights(pen: Pen): void {
  const { x, width, sill } = WINDOW;
  const above = new Path2D();
  above.rect(x + EDGE, 400, width - 2 * EDGE, sill - EDGE - 400);
  pen.clip(above);
  const panes = new Path2D();
  // Up to the stone between them, which is widest in the middle.
  const [thin, thick] = [LIGHT / 2, PAIR / 2];
  for (let i = 0; i < 4; i++) {
    const [left, right] = [i === 2 ? thick : thin, i === 1 ? thick : thin];
    panes.rect(x + (i * width) / 4 + left, 400, width / 4 - left - right, 500);
  }
  pen.clip(panes);
  pen.clip(tracery().open);
}

/** The roses' glass, by the accent: two petals taking turns and the small
 * roses' leaves and hearts, as seen against the sky, and as the light through
 * them is thrown. */
interface Glass {
  petals: readonly [Rgb, Rgb];
  leaf: Rgb;
  heart: Rgb;
  eye: Rgb;
}
export type Accent = "brand" | "abyssal" | "ember";
const GLASS: Record<Accent, { seen: Glass; thrown: Glass }> = {
  brand: {
    seen: { petals: [[92, 72, 208], [70, 52, 172]], leaf: [104, 86, 208], heart: [146, 130, 232], eye: [214, 202, 255] },
    thrown: { petals: [[158, 132, 255], [126, 98, 246]], leaf: [172, 150, 255], heart: [206, 192, 255], eye: [214, 202, 255] },
  },
  abyssal: {
    seen: { petals: [[34, 122, 158], [24, 94, 130]], leaf: [40, 134, 168], heart: [104, 186, 210], eye: [196, 236, 246] },
    thrown: { petals: [[96, 204, 236], [62, 172, 214]], leaf: [120, 214, 240], heart: [178, 234, 250], eye: [196, 236, 246] },
  },
  ember: {
    seen: { petals: [[190, 112, 46], [158, 84, 32]], leaf: [198, 124, 56], heart: [226, 170, 104], eye: [255, 228, 188] },
    thrown: { petals: [[250, 178, 98], [232, 146, 66]], leaf: [252, 188, 112], heart: [255, 216, 164], eye: [255, 228, 188] },
  },
};
/** The gems round them, gold and rose, whatever the accent. */
const GEMS = { seen: [[214, 160, 82], [176, 48, 112]], thrown: [[255, 206, 120], [236, 70, 140]] } as const satisfies Record<string, readonly [Rgb, Rgb]>;
const GILT: Rgb = [255, 224, 160];
const PEARL: Rgb = [206, 194, 255];

/** The three roses: seen against the sky at `strength`, with its colour in
 * them and the stone for lead; or, with no `air`, as their light is thrown. */
export function roses(pen: Pen, accent: Accent, strength: number, air: { colour: Rgb; lead: string } | null): void {
  const how = air ? "seen" : "thrown";
  const glass = GLASS[accent][how];
  const [gold, red] = GEMS[how];
  const lead = air?.lead ?? "#000";
  const next = numbers(12);
  const tint = (c: Rgb, k = 1): string => css(lit(air ? mix(c, air.colour, 0.16) : c, strength * k));
  const { x, y } = ROSE;
  const R = ROSE.r - EDGE + 1;
  disc(pen, x, y, ROSE.r, lead);

  const out = R * 0.725;
  const wide = out * Math.sin(Math.PI / 12) * 0.86;
  const gilt = css(lit(GILT, Math.min(1, strength * 1.12)), air ? 0.92 : 1);
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * TAU - Math.PI / 2;
    pen.save();
    pen.translate(x, y);
    pen.rotate(a);
    pen.beginPath();
    pen.moveTo(R * 0.43, -R * 0.075);
    pen.lineTo(out, -wide);
    pen.arc(out, 0, wide, -Math.PI / 2, Math.PI / 2);
    pen.lineTo(R * 0.43, R * 0.075);
    pen.arc(R * 0.43, 0, R * 0.075, Math.PI / 2, -Math.PI / 2);
    pen.closePath();
    // No two panes of old glass are quite the same.
    pen.fillStyle = tint(glass.petals[(i % 2) as 0 | 1], 0.92 + next() * 0.16);
    pen.fill();
    pen.restore();
    mark(pen, i, x + Math.cos(a) * out * 0.985, y + Math.sin(a) * out * 0.985, R * 0.2, a + Math.PI / 2, gilt, air ? 1.9 : 3);
    const b = a + TAU / 24;
    disc(pen, x + Math.cos(b) * R * 0.915, y + Math.sin(b) * R * 0.915, R * 0.058, tint(i % 3 === 1 ? red : gold, 0.8 + next() * 0.25));
  }
  disc(pen, x, y, R * 0.315, tint(glass.petals[1], 0.9));
  for (let i = 0; i < 12; i++) {
    const a = ((i + 0.5) / 12) * TAU;
    disc(pen, x + Math.cos(a) * R * 0.262, y + Math.sin(a) * R * 0.262, air ? 1.9 : 3, tint(PEARL));
  }
  disc(pen, x, y, R * 0.2, lead);
  disc(pen, x, y, R * 0.168, tint(glass.eye, air ? 0.92 : 1));
  const [w, h] = [R * 0.095, R * 0.09];
  shape(pen, [[x - w, y - h], [x + w, y - h], [x + 1.4, y], [x + w, y + h], [x - w, y + h], [x - 1.4, y]], tint(lit(glass.petals[1], 0.62)));

  for (const s of SMALL) {
    const r = ROSE.r / 2 - LIGHT / 2;
    disc(pen, s.x, s.y, r + 1, lead);
    for (let j = 0; j < 4; j++) {
      const a = (j / 4) * TAU;
      disc(pen, s.x + Math.cos(a) * r * 0.46, s.y + Math.sin(a) * r * 0.46, r * 0.42, tint(glass.leaf, 0.94 + next() * 0.12));
    }
    disc(pen, s.x, s.y, r * 0.42, lead);
    disc(pen, s.x, s.y, r * 0.38, tint(glass.heart));
    pen.beginPath();
    pen.arc(s.x, s.y, r * 0.62, 0, TAU);
    pen.strokeStyle = lead;
    pen.lineWidth = air ? 1 : 2;
    pen.stroke();
    for (let j = 0; j < 4; j++) {
      const a = (j / 4) * TAU + Math.PI / 4;
      disc(pen, s.x + Math.cos(a) * r * 0.8, s.y + Math.sin(a) * r * 0.8, r * 0.085, tint(gold, 0.9));
    }
  }
}
