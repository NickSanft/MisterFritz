/**
 * Where each widget sits on the primary monitor's study scene. The saved
 * layout (`settings.widgetLayout`, by widget name) gives each widget's
 * top-left corner as a share of the monitor's work area (the monitor less
 * the taskbar), in percent, and a scale; a widget with no saved place has
 * a default, in two columns at the left, away from Fritz's corner: the
 * clock, the weather and his desk down the first, the owner's agenda and
 * inbox down the second, and under those the three that are off at first
 * (plan 28, F14); the first clear of the desktop's icons, which
 * draw over the scene (`firstPlaces`; plan 22, R6). The size of
 * everything follows the monitor's height as well (`cardScale`): on one
 * taller than 960 CSS pixels a widget is the same share of it as on one of
 * 960, up to 2.2 times its size (2112 pixels); on a shorter one it keeps
 * its size, and the defaults leave room for each card down a column to a
 * 480-pixel work area.
 *
 * A card is drawn in one of two sizes (plan 28, F8): small, as they all were
 * once, or large, with its figures bigger and its drawing on it, where it has
 * the room (measure.ts's `largeOnes`). On a work area `LARGE_FROM` tall or
 * more, in a card's own pixels, the defaults leave the first five room to be
 * large, and the last three on one 917 tall (1920x1080). On one under 672,
 * the omen has no room of its own beside all the rest, and starts over his
 * desk's foot. On a landscape screen 1280 CSS pixels wide or more
 * they keep every card apart, on the screen, and clear of Fritz at his
 * first spot and of his circle's nodes. On a narrower one (1920x1080 at
 * 175%, 1366x768 at 125%) there is no room for two columns, him and his
 * circle, nor on one on its side (a card is sized by the screen's height):
 * the circle's nodes go on a stretch of the ring clear of the cards when
 * they fit there (circle.ts `nodeArc`), and the owner moves the cards off
 * him in Settings › Layout.
 *
 * The anchoring is the plumbing of LorraineAtelier's wallpaper.ts
 * `applyWidgetLayout` (the owner's own app, at d62b7ec): left and top in
 * percent, scaled from the top-left corner. Fritz's widgets, defaults and
 * bounds are his own.
 */
import type { Area } from "../screen";

/** The widgets drawn, in the protocol's order, which the shell's list
 * keeps too (settings.rs; wire.fixture.json holds both). */
export const WIDGETS = ["clock", "weather", "desk", "agenda", "inbox", "bells", "omen", "tyria"] as const;
export type WidgetName = (typeof WIDGETS)[number];

export interface Place {
  /** The top-left corner, in percent of the work area's width and height. */
  x: number;
  y: number;
  /** On top of the monitor's own scale. */
  scale: number;
}

/** Where each sits until the owner moves it, on a short screen with no icons
 * (`firstPlaces` moves them across to clear those): far enough apart that
 * the small cards don't meet, and clear of him and his circle on a landscape
 * one 1280 CSS pixels wide (layout.test.ts). */
export const DEFAULTS: Readonly<Record<WidgetName, Place>> = {
  clock: { x: 3, y: 3, scale: 1 },
  weather: { x: 3, y: 22, scale: 1 },
  desk: { x: 3, y: 50, scale: 1 },
  agenda: { x: 30, y: 3, scale: 1 },
  inbox: { x: 30, y: 38, scale: 1 },
  bells: { x: 30, y: 62, scale: 1 },
  omen: { x: 3, y: 85.3, scale: 1 },
  tyria: { x: 30, y: 82.5, scale: 1 },
};

/** The same on a screen with the room for the large ones. */
export const LARGE_DEFAULTS: Readonly<Record<WidgetName, Place>> = {
  clock: { x: 3, y: 3, scale: 1 },
  weather: { x: 3, y: 26.5, scale: 1 },
  desk: { x: 3, y: 59.6, scale: 1 },
  agenda: { x: 30, y: 3, scale: 1 },
  inbox: { x: 30, y: 38, scale: 1 },
  bells: { x: 30, y: 57.4, scale: 1 },
  omen: { x: 30, y: 84.8, scale: 1 },
  tyria: { x: 30, y: 73.5, scale: 1 },
};
/** How tall a work area is, at the least, that they are for: in the pixels of
 * a card at scale 1. */
export const LARGE_FROM = 709;

/** A card at its widest (widgets.css's max-width), and the least it is kept
 * from the icons and from the next column, in CSS pixels at the monitor's
 * scale. */
const CARD_PX = 300;
export const GAP_PX = 8;
/** What the second column leaves free at the screen's right, past its own
 * width: his first spot and his circle's (layout.test.ts holds it to
 * them), in CSS pixels at the monitor's scale, whatever the size of text. */
const HIS_PX = 594;

/** Where each sits until the owner moves it, on the work area `work`, across
 * whose first `icons` the desktop's icons take (both in physical pixels),
 * with the page's `dpr` and height and its cards `text` times larger
 * (Text size): `LARGE_DEFAULTS` where there is room for two columns of large
 * cards, unless they are not to be `spread` (`Cards`), else
 * `DEFAULTS`, the first column moved
 * across past the icons and the second as far as that needs, but no nearer
 * him. More icons than that leaves room for are under the cards still, as
 * is a screen too narrow for the two columns and him. Pure. */
export function firstPlaces(
  work: Pick<Area, "width" | "height">, icons: number, dpr: number, pageHeight: number, text: number, spread: boolean,
): Readonly<Record<WidgetName, Place>> {
  const { width } = work;
  const [px, his] = [text, 1].map((t) => cardScale(pageHeight, t) * (Number.isFinite(dpr) && dpr > 0 ? dpr : 1)) as [number, number];
  const [one, two] = [DEFAULTS.clock.x, DEFAULTS.agenda.x];
  // Where the columns meet, as on a screen that stands, the second's cards
  // are to go between the first's, which the closer places leave them.
  const placesAt = (x1: number, x2: number) =>
    spread && work.height / px >= LARGE_FROM && ((x2 - x1) * width) / 100 >= CARD_PX * px ? LARGE_DEFAULTS : DEFAULTS;
  if (!(width > 0) || !(icons > 0)) return placesAt(one, two);
  // In tenths of a percent, as the editor keeps a place: a card is put past
  // what it clears, and short of what it must leave.
  const past = (v: number) => Math.ceil((v / width) * 1000 - 1e-6) / 10;
  const short = (v: number) => Math.floor((v / width) * 1000 + 1e-6) / 10;
  const column = (CARD_PX + GAP_PX) * px;
  const last = Math.max(two, short(width - CARD_PX * px - HIS_PX * his));
  const x1 = Math.max(one, Math.min(past(icons + GAP_PX * px), short((last * width) / 100 - column)));
  const x2 = Math.max(two, Math.min(last, past((x1 * width) / 100 + column)));
  const places = placesAt(x1, x2);
  return Object.fromEntries(
    WIDGETS.map((n) => [n, { ...places[n], x: places[n].x === one ? x1 : x2 }]),
  ) as Record<WidgetName, Place>;
}

/** A widget's own scale, on top of the monitor's: at least and at most. */
export const MIN_SCALE = 0.5;
export const MAX_SCALE = 2.5;
/** How far across or down the work area a corner may be, in percent:
 * never past 99, so some of the card is on the screen. */
export const PLACE_MAX = 99;

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));

/** The saved places in a settings payload, by name; widgets it doesn't
 * name, or names badly, are left out (and sit at their defaults). */
export function savedLayout(settings: unknown): Partial<Record<WidgetName, Place>> {
  const s = settings as { widgetLayout?: unknown } | null;
  const map = s && typeof s === "object" ? s.widgetLayout : undefined;
  if (!map || typeof map !== "object" || Array.isArray(map)) return {};
  const out: Partial<Record<WidgetName, Place>> = {};
  for (const name of WIDGETS) {
    const p = (map as Record<string, unknown>)[name] as Record<string, unknown> | undefined;
    if (!p || typeof p !== "object") continue;
    const { x, y, scale } = p;
    if (typeof x !== "number" || typeof y !== "number" || typeof scale !== "number") continue;
    if (![x, y, scale].every(Number.isFinite)) continue;
    out[name] = { x, y, scale };
  }
  return out;
}

/** Where widget `name` sits: its saved place, kept on the work area (its
 * corner from 0 to 99 percent, its scale within bounds), else its
 * `first` place. Pure. */
export function placeOf(
  name: WidgetName,
  saved: Partial<Record<WidgetName, Place>>,
  first: Readonly<Record<WidgetName, Place>> = DEFAULTS,
): Place {
  const p = saved[name] ?? first[name];
  return { x: clamp(p.x, 0, PLACE_MAX), y: clamp(p.y, 0, PLACE_MAX), scale: clamp(p.scale, MIN_SCALE, MAX_SCALE) };
}

/** The monitor's own scale for a page `height` CSS pixels tall: 1 up to
 * 960, then with the height, to at most 2.2 (Lorraine's numbers). Pure. */
export function uiScale(height: number): number {
  return Number.isFinite(height) ? clamp(height / 960, 1, 2.2) : 1;
}

/** How large a card at scale 1 is drawn on that page: the monitor's own
 * scale, times how much larger Settings › Appearance › Text size has text
 * (a card grows whole, as a zoomed window does). Pure. */
export const cardScale = (height: number, text: number): number => uiScale(height) * text;

/** Where on the page a widget at `place` goes, in CSS pixels, for a work
 * area in physical ones, the page's `dpr` and its text's size: its left
 * and top, and its scale. Pure. */
export function cssPlace(place: Place, work: Area, dpr: number, pageHeight: number, text: number): { left: number; top: number; scale: number } {
  const d = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
  return {
    left: (work.x + (work.width * place.x) / 100) / d,
    top: (work.y + (work.height * place.y) / 100) / d,
    scale: place.scale * cardScale(pageHeight, text),
  };
}
