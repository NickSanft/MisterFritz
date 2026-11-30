/**
 * How big the study scene draws each widget's card, for Settings › Layout's
 * small copy of the screen: the primary monitor's page measures its cards
 * and tells the shell (`widget_sizes_seen`), which passes it on to Settings
 * (`widget:sizes`). A size is a card's at its own scale 1, in percent of
 * the work area's width and height, with the monitor's own scale
 * (`uiScale`) in it, so Settings draws a chip at any scale from it.
 *
 * The plumbing of LorraineAtelier's reported widget geometry (the owner's
 * own app, at d62b7ec; in docs/LIFTED.md): each widget's size as a share of
 * the work area, reported by the primary monitor's page alone, so the
 * control window's preview is what the wallpaper shows. Changed: a size
 * only, at scale 1 (the places are the settings'): the card's drawn box
 * less the scale it is drawn at (mount.tsx's `boxOf`), with the page's own
 * scale and height in it.
 */
import type { Area } from "../screen";
import { WIDGETS, uiScale, type WidgetName } from "./layout";

export const SIZES_CMD = "widget_sizes_seen";

export interface Size {
  /** Percent of the work area's width and height. */
  w: number;
  h: number;
}

/** Each drawn card's size, by its widget. */
export type Sizes = Partial<Record<WidgetName, Size>>;

/** The screen sizes were measured on, as the page has it: its work area in
 * physical pixels, its own height in CSS pixels, and its scale. The shell
 * shows them only while that is the primary monitor's. */
export interface Measured {
  width: number;
  height: number;
  pageHeight: number;
  dpr: number;
}

/** `widget_sizes_seen`'s arguments, by the keys the shell takes. */
export const sizesArgs = (sizes: Sizes, screen: Measured) => ({ sizes, screen });

/** The screen a page with `work` (physical pixels), `dpr` and `pageHeight`
 * (CSS pixels) measures on. Pure. */
export function measuredOn(work: Area, dpr: number, pageHeight: number): Measured {
  return { width: work.width, height: work.height, pageHeight, dpr: Number.isFinite(dpr) && dpr > 0 ? dpr : 1 };
}

/** Whether two screens are the same. Pure. */
export const sameScreen = (a: Measured, b: Measured): boolean =>
  a.width === b.width && a.height === b.height && a.pageHeight === b.pageHeight && a.dpr === b.dpr;

const hundredths = (v: number): number => Math.round(v * 100) / 100;

/** A card `box` CSS pixels big before its scale (mount.tsx's `boxOf`: its
 * drawn box less that scale, to the fraction of a pixel), on a page at
 * `dpr` and `pageHeight` CSS pixels tall, as a share of `work` (physical
 * pixels); null while it has no size (not laid out yet). At most the whole
 * work area. Pure. */
export function sizeOf(box: { width: number; height: number }, work: Area, dpr: number, pageHeight: number): Size | null {
  const d = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
  const k = uiScale(pageHeight) * d * 100;
  const w = hundredths((box.width * k) / work.width);
  const h = hundredths((box.height * k) / work.height);
  if (!(w > 0) || !(h > 0)) return null;
  return { w: Math.min(100, w), h: Math.min(100, h) };
}

/** Whether two reports say the same. Pure. */
export function sameSizes(a: Sizes, b: Sizes): boolean {
  return WIDGETS.every((n) => {
    const x = a[n];
    const y = b[n];
    return x === y || (x !== undefined && y !== undefined && x.w === y.w && x.h === y.h);
  });
}
