/**
 * Settings › Layout's arithmetic (sections/Layout.tsx): where a card's chip
 * sits on the small copy of the screen and how big it is, and where a drag,
 * an arrow key or the size slider puts the card. All of it in percent of
 * the primary monitor's work area, as the settings keep it. Pure.
 *
 * The plumbing of LorraineAtelier's control.ts layout editor (the owner's
 * own app, at d62b7ec; in docs/LIFTED.md): a chip's corner and size in
 * percent of the copy, the size the wallpaper measured, the grab's offset
 * on the chip kept through a drag, the corner kept from 0 to 99. Changed:
 * a size is the card's at scale 1, so a chip follows the slider at once;
 * a card the scene hasn't measured has its usual size, worked out as the
 * scene would draw it on the primary monitor, rather than one size for
 * all; the arrow keys move a chip too; places are rounded as they are
 * saved; a card moved or sized here is kept on the screen, at the larger
 * of its size and its usual one (hers could be put with its corner at 99%,
 * all but out of sight); a dragged card is put on the line its edge comes
 * near, and cards over one another are told (hers did neither).
 */
import type { LayoutView } from "./api";
import { DEFAULTS, GAP_PX, MAX_SCALE, MIN_SCALE, PLACE_MAX, cardScale, firstPlaces, type Place, type WidgetName } from "../wallpaper/widgets/layout";
import { USUAL_PX, held, reach, sizeOf, type Size } from "../wallpaper/widgets/measure";

export { USUAL_PX, reach };

/** The copy's shape until Windows says: a 16:10 screen. */
export const USUAL_ASPECT = 16 / 10;

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));

/** Widget `name`'s card at scale 1, in percent of the primary monitor's
 * work area: as the scene measured it, or else its usual size as the scene
 * would draw it there (measure.ts's `sizeOf`, from the page's height and
 * scale), or, with no monitor known, as on a 16:10 screen 960 CSS pixels
 * tall. */
export function sizeAt(name: WidgetName, view: LayoutView | null): Size {
  const seen = view?.sizes[name];
  if (seen) return seen;
  const px = USUAL_PX[name];
  if (view?.work && view.page) {
    const usual = sizeOf(px, { x: 0, y: 0, ...view.work }, view.page.dpr, view.page.height, view.page.text);
    if (usual) return usual;
  }
  return { w: (px.width / 960 / USUAL_ASPECT) * 100, h: (px.height / 960) * 100 };
}

/** The room widget `name`'s card takes at scale 1, which a card moved or
 * sized here is kept on the screen by: the larger of its size now and its
 * usual size, so a card put against an edge stays on the screen as its
 * words change (his desk's, the agenda's and the inbox's usual are their
 * tallest, and their widths fixed; words longer than the usual ones can
 * still widen the clock or the weather). */
export function roomOf(name: WidgetName, view: LayoutView | null): Size {
  const now = sizeAt(name, view);
  const usual = sizeAt(name, view && { ...view, sizes: {} });
  return { w: Math.max(now.w, usual.w), h: Math.max(now.h, usual.h) };
}

/** Where each card sits until it is placed, as the scene has it: `large`,
 * with their drawings where there is room. */
export function firstOn(view: LayoutView | null, large: boolean): Readonly<Record<WidgetName, Place>> {
  return view?.work && view.page ? firstPlaces(view.work, view.icons, view.page.dpr, view.page.height, view.page.text, large) : DEFAULTS;
}

/** Where the scene draws a card whose place is `p`: there, or, with larger
 * text, drawn in as far as keeps it on the screen (measure.ts's `held`). */
export function drawnAt(name: WidgetName, p: Place, view: LayoutView | null): Place {
  return view?.work && view.page ? held(name, p, { x: 0, y: 0, ...view.work }, view.page.dpr, view.page.height, view.page.text) : p;
}

/** The width of the copy the desktop's icons usually take, in percent; 0
 * when there are none, or no screen is known. */
export function iconsOn(view: LayoutView | null): number {
  return view?.work ? clamp((view.icons / view.work.width) * 100, 0, 100) : 0;
}

/** A box on the copy, in percent of it. */
export interface Box {
  left: number;
  top: number;
  width: number;
  height: number;
}

/** A chip's box on the copy, in percent of it: its card's corner, and its
 * card's size at its scale. */
export function chipBox(place: Place, size: Size): Box {
  return { left: place.x, top: place.y, width: size.w * place.scale, height: size.h * place.scale };
}

/** The largest scale a card of `size` at scale 1 can be drawn at and
 * still fit on the screen, to a hundredth, within the scale's bounds (at
 * the least MIN_SCALE, if even that doesn't fit: a portrait screen's). */
export function fitScale(size: Size): number {
  const fit = Math.min(100 / size.w, 100 / size.h);
  return clamp(Math.floor(fit * 100) / 100, MIN_SCALE, MAX_SCALE);
}

/** A place as it is saved: its scale to a hundredth, within bounds (and,
 * given its card's size at scale 1, no bigger than fits the screen), and
 * its corner to a tenth of a percent, from 0 to 99, and, given that size,
 * no further than the card stays wholly on the screen. */
export function kept(p: Place, size?: Size): Place {
  const scale = Math.min(
    Math.round(clamp(p.scale, MIN_SCALE, MAX_SCALE) * 100) / 100,
    size ? fitScale(size) : MAX_SCALE,
  );
  const far = size ? reach({ ...p, scale }, size) : { x: PLACE_MAX, y: PLACE_MAX };
  return {
    x: Math.min(far.x, Math.round(clamp(p.x, 0, PLACE_MAX) * 10) / 10),
    y: Math.min(far.y, Math.round(clamp(p.y, 0, PLACE_MAX) * 10) / 10),
    scale,
  };
}

/** Where on a copy at `rect` (client pixels) the point `(x, y)` is, in
 * percent of it. */
export function percentAt(rect: { left: number; top: number; width: number; height: number }, x: number, y: number): { x: number; y: number } {
  return {
    x: rect.width > 0 ? ((x - rect.left) / rect.width) * 100 : 0,
    y: rect.height > 0 ? ((y - rect.top) / rect.height) * 100 : 0,
  };
}

/** Where a drag puts a card at `p`: its corner under the pointer at
 * `pointer`, less where on the chip it was taken hold of (`grab`, both in
 * percent of the copy), kept on the screen (wholly, given its `size`); its
 * scale kept. */
export function dragged(p: Place, grab: { x: number; y: number }, pointer: { x: number; y: number }, size?: Size): Place {
  return kept({ x: pointer.x - grab.x, y: pointer.y - grab.y, scale: p.scale }, size);
}

/** How near a line, in the copy's own pixels, a dragged card's edge is put
 * on it. */
export const SNAP_PX = 6;

/** The lines a dragged card was put on, across and down the copy in percent
 * of it: null where it was put on none. */
export interface Lines {
  x: number | null;
  y: number | null;
}

/** What is kept between a card and the next beside it, or the desktop's
 * icons, across and down in percent of the screen: as the first places
 * keep. */
export function gapOn(view: LayoutView | null): { x: number; y: number } {
  if (!view?.work || !view.page) return { x: (GAP_PX / 960 / USUAL_ASPECT) * 100, y: (GAP_PX / 960) * 100 };
  const px = GAP_PX * cardScale(view.page.height, view.page.text) * view.page.dpr * 100;
  return { x: px / view.work.width, y: px / view.work.height };
}

/** One way, across or down: the nearest of the places in `to` (each with
 * the line it puts the card on) within `near` of `at` and no further than
 * `far`; or `at`, on no line. (None is before 0: the edge is nearer.) */
function nearest(at: number, near: number, far: number, to: readonly (readonly [place: number, line: number])[]): readonly [number, number | null] {
  let best: readonly [number, number] | null = null;
  for (const t of to) {
    if (t[0] > far || Math.abs(t[0] - at) > near) continue;
    if (!best || Math.abs(t[0] - at) < Math.abs(best[0] - at)) best = t;
  }
  return best ?? [at, null];
}

/** A dragged card at `p`, put on the line its edge is near: the screen's
 * edges, the `icons`' band (its width) and a gap, another card's edge
 * across or down from it, or a gap beside one it is level with. `size` is
 * its own at scale 1 as it is drawn, `room` what it is kept on the screen
 * by, `others` the other cards' boxes, `near` how near counts: all in
 * percent of the screen. Pure. */
export function snapped(
  p: Place,
  size: Size,
  room: Size,
  others: readonly Box[],
  { icons, gap, near }: { icons: number; gap: { x: number; y: number }; near: { x: number; y: number } },
): { place: Place; lines: Lines } {
  const far = reach(p, room);
  const { width, height } = chipBox(p, size);
  const level = (a: number, along: number, b: number, long: number) => a < b + long && b < a + along;
  const across: [number, number][] = [[0, 0]];
  const down: [number, number][] = [[0, 0]];
  // A card smaller now than usual is stopped short of the far edges, for
  // its room: on no line there. (Its reach is cut to a tenth.)
  if (far.x + width > 99.8) across.push([far.x, 100]);
  if (far.y + height > 99.8) down.push([far.y, 100]);
  if (icons > 0) across.push([icons + gap.x, icons + gap.x]);
  for (const b of others) {
    const [right, bottom] = [b.left + b.width, b.top + b.height];
    across.push([b.left, b.left], [right - width, right]);
    down.push([b.top, b.top], [bottom - height, bottom]);
    if (level(p.y, height, b.top, b.height)) across.push([right + gap.x, right + gap.x], [b.left - gap.x - width, b.left - gap.x]);
    if (level(p.x, width, b.left, b.width)) down.push([bottom + gap.y, bottom + gap.y], [b.top - gap.y - height, b.top - gap.y]);
  }
  const [x, atX] = nearest(p.x, near.x, far.x, across);
  const [y, atY] = nearest(p.y, near.y, far.y, down);
  return { place: kept({ ...p, x, y }), lines: { x: atX, y: atY } };
}

/** Whether one card lies over another: by more than the tenth of a percent
 * a place is rounded to, both ways. */
export function overlaps(a: Box, b: Box): boolean {
  const over = (at: number, along: number, to: number, long: number) => Math.min(at + along, to + long) - Math.max(at, to) > 0.1;
  return over(a.left, a.width, b.left, b.width) && over(a.top, a.height, b.top, b.height);
}

/** The arrow keys' steps: a percent a press, five with Shift, a tenth with
 * Alt. */
export const STEP = 1;
export const SHIFT_STEP = 5;
export const FINE_STEP = 0.1;

/** How far an arrow key moves a card, with the keys held as in `e`. */
export const stepOf = (e: { shiftKey: boolean; altKey: boolean }): number => (e.altKey ? FINE_STEP : e.shiftKey ? SHIFT_STEP : STEP);

const ARROWS: Readonly<Record<string, [number, number]>> = {
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
  ArrowUp: [0, -1],
  ArrowDown: [0, 1],
};

/** Where an arrow key moves a card at `p`, `step` percent a press, kept on
 * the screen (wholly, given its `size`); null for any other key. */
export function nudged(p: Place, key: string, step: number, size?: Size): Place | null {
  const d = ARROWS[key];
  if (!d) return null;
  return kept({ x: p.x + d[0] * step, y: p.y + d[1] * step, scale: p.scale }, size);
}

/** A card at `p` drawn at `scale` instead, within bounds; its corner kept,
 * or drawn in as far as it must be to keep it wholly on the screen, given
 * its `size`. */
export function scaled(p: Place, scale: number, size?: Size): Place {
  return kept({ ...p, scale: Number.isFinite(scale) ? scale : p.scale }, size);
}

/** Where the cards were before a change: each it touches, with its place, or
 * null for one that had none of its own. */
export type Step = Partial<Record<WidgetName, Place | null>>;

/** Whether two cards' own places are the same, null for none. */
export const sameOwn = (a: Place | null, b: Place | null): boolean => (a && b ? samePlace(a, b) : a === b);

/** Whether two places are the same. */
export const samePlace = (a: Place, b: Place): boolean => a.x === b.x && a.y === b.y && a.scale === b.scale;
