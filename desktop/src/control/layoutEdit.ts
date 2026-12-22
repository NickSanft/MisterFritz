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
 * all but out of sight).
 */
import type { LayoutView } from "./api";
import { DEFAULTS, MAX_SCALE, MIN_SCALE, PLACE_MAX, firstPlaces, type Place, type WidgetName } from "../wallpaper/widgets/layout";
import { sizeOf, type Size } from "../wallpaper/widgets/measure";

/** Each card's usual size at scale 1 in CSS pixels, until the scene has
 * measured it, and the least it is kept on the screen by: widgets.css's
 * cards at their largest with their usual words (their heights are
 * layout.test.ts's). The clock at a 12-hour "10:00 PM" (eight Space Mono
 * glyphs at 34 pixels, and its padding); the weather with a three-figure
 * temperatures and a two-figure wind on its last line, wider than its head
 * with a town's name ("Weather · Murfreesboro", about 240 pixels; a longer
 * one is cut); his desk at its tallest, its question at two lines, his
 * answer at four, his note at three and its line saying he is without his
 * brain; the agenda at its five events and its line saying there are more;
 * the inbox at its three subjects (the last three each as wide as his desk, fixed). Words
 * longer than these can still widen the clock or the weather. */
export const USUAL_PX: Readonly<Record<WidgetName, { width: number; height: number }>> = {
  clock: { width: 200, height: 81 },
  weather: { width: 266, height: 123 },
  desk: { width: 300, height: 236 },
  agenda: { width: 300, height: 159 },
  inbox: { width: 300, height: 105 },
};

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
    const usual = sizeOf(px, { x: 0, y: 0, ...view.work }, view.page.dpr, view.page.height);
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

/** Where each card sits until it is placed, as the scene has it. */
export function firstOn(view: LayoutView | null): Readonly<Record<WidgetName, Place>> {
  return view?.work && view.page ? firstPlaces(view.work.width, view.icons, view.page.dpr, view.page.height) : DEFAULTS;
}

/** The width of the copy the desktop's icons usually take, in percent; 0
 * when there are none, or no screen is known. */
export function iconsOn(view: LayoutView | null): number {
  return view?.work ? clamp((view.icons / view.work.width) * 100, 0, 100) : 0;
}

/** A chip's box on the copy, in percent of it: its card's corner, and its
 * card's size at its scale. */
export function chipBox(place: Place, size: Size): { left: number; top: number; width: number; height: number } {
  return { left: place.x, top: place.y, width: size.w * place.scale, height: size.h * place.scale };
}

/** The furthest across and down a card at `p` can be put, its size at
 * scale 1 being `size`, and still be wholly on the screen: to a tenth of a
 * percent, from 0 to 99. */
export function reach(p: Place, size: Size): { x: number; y: number } {
  const room = (s: number) => clamp(Math.floor((100 - s) * 10) / 10, 0, PLACE_MAX);
  return { x: room(size.w * p.scale), y: room(size.h * p.scale) };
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

/** The arrow keys' steps: a percent a press, five with Shift. */
export const STEP = 1;
export const SHIFT_STEP = 5;

const ARROWS: Readonly<Record<string, [number, number]>> = {
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
  ArrowUp: [0, -1],
  ArrowDown: [0, 1],
};

/** Where an arrow key moves a card at `p`, kept on the screen (wholly,
 * given its `size`); null for any other key. */
export function nudged(p: Place, key: string, shift: boolean, size?: Size): Place | null {
  const d = ARROWS[key];
  if (!d) return null;
  const step = shift ? SHIFT_STEP : STEP;
  return kept({ x: p.x + d[0] * step, y: p.y + d[1] * step, scale: p.scale }, size);
}

/** A card at `p` drawn at `scale` instead, within bounds; its corner kept,
 * or drawn in as far as it must be to keep it wholly on the screen, given
 * its `size`. */
export function scaled(p: Place, scale: number, size?: Size): Place {
  return kept({ ...p, scale: Number.isFinite(scale) ? scale : p.scale }, size);
}

/** Whether two places are the same. */
export const samePlace = (a: Place, b: Place): boolean => a.x === b.x && a.y === b.y && a.scale === b.scale;
