/**
 * How big the study scene draws each widget's card, for Settings › Layout's
 * small copy of the screen: the primary monitor's page measures its cards
 * and tells the shell (`widget_sizes_seen`), which passes it on to Settings
 * (`widget:sizes`). A size is a card's at its own scale 1, in percent of
 * the work area's width and height, with the monitor's own scale
 * (`cardScale`) in it, so Settings draws a chip at any scale from it.
 *
 * The plumbing of LorraineAtelier's reported widget geometry (the owner's
 * own app, at d62b7ec; in docs/LIFTED.md): each widget's size as a share of
 * the work area, reported by the primary monitor's page alone, so the
 * control window's preview is what the wallpaper shows. Changed: a size
 * only, at scale 1 (the places are the settings'): the card's drawn box
 * less the scale it is drawn at (mount.tsx's `boxOf`), with the page's own
 * scale and height in it.
 *
 * The same report says where each card is, for Fritz's hop to it (plan 18,
 * M7): in the monitor's own pixels from its corner, rounded outward, as
 * drawn, so with its scale; the shell adds where the monitor is.
 */
import type { Area } from "../screen";
import { PLACE_MAX, WIDGETS, cardScale, type Place, type WidgetName } from "./layout";

export const SIZES_CMD = "widget_sizes_seen";

export interface Size {
  /** Percent of the work area's width and height. */
  w: number;
  h: number;
}

/** Each drawn card's size, by its widget. */
export type Sizes = Partial<Record<WidgetName, Size>>;

/** Where a card is, in the monitor's own pixels from its corner. */
export interface Rect {
  left: number;
  top: number;
  right: number;
  bottom: number;
  /** It has more to say than it does shut, so a click opens it, or it is
   * open and a click shuts it (hook.rs). */
  opens: boolean;
}

/** Each drawn card's place, by its widget. */
export type Rects = Partial<Record<WidgetName, Rect>>;

/** The screen sizes were measured on, as the page has it: its work area in
 * physical pixels, its own height in CSS pixels, its scale, and how much
 * larger its cards are for Text size. The shell shows them only while that is the primary monitor's. */
export interface Measured {
  width: number;
  height: number;
  pageHeight: number;
  dpr: number;
  text: number;
}

/** `widget_sizes_seen`'s arguments, by the keys the shell takes. */
export const sizesArgs = (sizes: Sizes, rects: Rects, screen: Measured) => ({ sizes, rects, screen });

/** The screen a page with `work` (physical pixels), `dpr`, `pageHeight`
 * (CSS pixels) and `text` measures on. Pure. */
export function measuredOn(work: Area, dpr: number, pageHeight: number, text: number): Measured {
  return { width: work.width, height: work.height, pageHeight, dpr: Number.isFinite(dpr) && dpr > 0 ? dpr : 1, text };
}

/** Whether two screens are the same. Pure. */
export const sameScreen = (a: Measured, b: Measured): boolean =>
  a.width === b.width && a.height === b.height && a.pageHeight === b.pageHeight && a.dpr === b.dpr && a.text === b.text;

const hundredths = (v: number): number => Math.round(v * 100) / 100;

/** A card `box` CSS pixels big before its scale (mount.tsx's `boxOf`: its
 * drawn box less that scale, to the fraction of a pixel), on a page at
 * `dpr` and `pageHeight` CSS pixels tall with its text `text` times larger, as a share of `work` (physical
 * pixels); null while it has no size (not laid out yet). At most the whole
 * work area. Pure. */
export function sizeOf(box: { width: number; height: number }, work: Area, dpr: number, pageHeight: number, text: number): Size | null {
  const d = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
  const k = cardScale(pageHeight, text) * d * 100;
  const w = hundredths((box.width * k) / work.width);
  const h = hundredths((box.height * k) / work.height);
  if (!(w > 0) || !(h > 0)) return null;
  return { w: Math.min(100, w), h: Math.min(100, h) };
}

/** A card drawn at `box` (CSS pixels from the page's corner, as drawn) on
 * a page at `dpr` (uncapped: the monitor's own pixels, which the shell
 * keeps), in those pixels, rounded outward so all of it is in, and whether
 * it `opens` at a click; null while it has no area. Pure. */
export function rectOf(box: { left: number; top: number; right: number; bottom: number }, dpr: number, opens = false): Rect | null {
  const d = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
  // A hair under a whole pixel is that pixel: 1.5 × 0.1 is 0.15000000000000002.
  const out = (v: number, round: (x: number) => number) => round(Math.round(v * d * 1e6) / 1e6);
  const r = { left: out(box.left, Math.floor), top: out(box.top, Math.floor), right: out(box.right, Math.ceil), bottom: out(box.bottom, Math.ceil) };
  if (![r.left, r.top, r.right, r.bottom].every(Number.isFinite) || !(r.right > r.left) || !(r.bottom > r.top)) return null;
  return { ...r, opens };
}

/** Whether two reports put the cards in the same places, and have the same
 * ones open at a click. Pure. */
export function sameRects(a: Rects, b: Rects): boolean {
  return WIDGETS.every((n) => {
    const x = a[n];
    const y = b[n];
    return x === y || (x !== undefined && y !== undefined && x.left === y.left && x.top === y.top && x.right === y.right && x.bottom === y.bottom && x.opens === y.opens);
  });
}

/** Whether two reports say the same. Pure. */
export function sameSizes(a: Sizes, b: Sizes): boolean {
  return WIDGETS.every((n) => {
    const x = a[n];
    const y = b[n];
    return x === y || (x !== undefined && y !== undefined && x.w === y.w && x.h === y.h);
  });
}

/** Each small card's usual size at scale 1 in CSS pixels, until the scene has
 * measured it, and the least it is kept on the screen by: widgets.css's
 * cards at their largest with their usual words (their heights are
 * layout.test.ts's). The clock at a 12-hour "10:00 PM" (eight Space Mono
 * glyphs at 34 pixels, and its padding); the weather with a three-figure
 * temperatures and a two-figure wind on its last line, wider than its head
 * with a town's name ("Weather · Murfreesboro", about 240 pixels; a longer
 * one is cut); his desk at its tallest, his note at three lines under its
 * label, its question at one, his answer at three and its line saying he is
 * without his brain; the agenda at its five events and its line saying there are more;
 * the inbox at its three subjects; his bells with the next and the last; the
 * omen in two lines; Tyria (each from the agenda on as wide as his desk, fixed). Words
 * longer than these can still widen the clock or the weather. */
export const USUAL_PX: Readonly<Record<WidgetName, { width: number; height: number }>> = {
  clock: { width: 200, height: 81 },
  weather: { width: 266, height: 123 },
  desk: { width: 300, height: 229 },
  agenda: { width: 300, height: 159 },
  inbox: { width: 300, height: 105 },
  bells: { width: 300, height: 90 },
  omen: { width: 300, height: 90 },
  tyria: { width: 300, height: 72 },
};

/** Each large card's size at scale 1 in CSS pixels, with the most it says
 * and its drawing: what it needs to be drawn large (`largeOnes`). As a
 * browser lays them out, in his fonts, and a pixel or two over. */
export const LARGE_PX: Readonly<Record<WidgetName, { width: number; height: number }>> = {
  clock: { width: 300, height: 158 },
  weather: { width: 300, height: 226 },
  desk: { width: 300, height: 273 },
  agenda: { width: 300, height: 230 },
  inbox: { width: 300, height: 129 },
  bells: { width: 300, height: 136 },
  omen: { width: 300, height: 130 },
  tyria: { width: 300, height: 92 },
};

/** Which of the `drawn` cards are drawn large (plan 28, F8): each in turn
 * that would then be wholly on the screen and over no other, as large as
 * those are by then. So a card the owner put close to another, or low on a
 * short screen, is as it was, and none is ever over another for being large.
 * `places` are the cards', on that work area and page. Pure. */
export function largeOnes(
  drawn: readonly WidgetName[], places: Readonly<Record<WidgetName, Place>>, work: Area, dpr: number, pageHeight: number, text: number,
): ReadonlySet<WidgetName> {
  const out = new Set<WidgetName>();
  const boxOf = (name: WidgetName, large: boolean) => {
    const size = sizeOf((large ? LARGE_PX : USUAL_PX)[name], work, dpr, pageHeight, text);
    const at = held(name, places[name], work, dpr, pageHeight, text);
    return size && { l: at.x, t: at.y, r: at.x + size.w * at.scale, b: at.y + size.h * at.scale };
  };
  for (const name of drawn) {
    const a = boxOf(name, true);
    if (!a || a.r > 100 || a.b > 100) continue;
    const clear = drawn.every((n) => {
      const b = n === name ? null : boxOf(n, out.has(n));
      return !b || a.l >= b.r || b.l >= a.r || a.t >= b.b || b.t >= a.b;
    });
    if (clear) out.add(name);
  }
  return out;
}

/** The furthest across and down a card at `p` can be put, its size at
 * scale 1 being `size`, and still be wholly on the screen: to a tenth of a
 * percent, from 0 to 99. */
export function reach(p: Place, size: Size): { x: number; y: number } {
  const room = (s: number) => Math.min(PLACE_MAX, Math.max(0, Math.floor((100 - s) * 10) / 10));
  return { x: room(size.w * p.scale), y: room(size.h * p.scale) };
}

/** What the line saying he is without his brain adds to a card's height, at
 * scale 1 in CSS pixels. His desk's sizes have it in them. */
export const AWAY_PX = 23;

/** Where the card at `place` is drawn with its text `text` times larger
 * (Text size), on that work area and page. A place is kept on the screen as
 * it is saved, by its card's size then, and larger text grows the card from
 * its corner: it is drawn in as far as keeps it, at its usual size, wholly
 * on the screen. The place itself is as it was, and the card back at it once
 * text is. So is one `more` CSS pixels taller than usual for a while. At the
 * first size and height, the place. Pure. */
export function held(name: WidgetName, place: Place, work: Area, dpr: number, pageHeight: number, text: number, more = 0): Place {
  const { width, height } = USUAL_PX[name];
  const size = text > 1 || more > 0 ? sizeOf({ width, height: height + more }, work, dpr, pageHeight, text) : null;
  if (!size) return place;
  const far = reach(place, size);
  return { ...place, x: Math.min(place.x, far.x), y: Math.min(place.y, far.y) };
}
