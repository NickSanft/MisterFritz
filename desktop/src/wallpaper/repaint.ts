/**
 * How much of the study scene a frame draws again (plans/18-fritz-model.md,
 * M8). The scene is the whole monitor, and drawing it whole is what costs:
 * at 3840×2400 the backdrop and the grain are most of what the integrated
 * GPU does for Fritz, parked or not. So the whole scene is drawn at its own
 * rate, SCENE_FPS, and at any frame drawn out of turn; while the summoning
 * ring flares the loop runs faster, and a frame in between draws again only
 * the ring's patch: where it is now and where it was, with everything else
 * as the last whole frame drew it (main.ts keeps that frame's time and the
 * circle as it stood), so nothing shows a seam.
 *
 * A circle on its way after Fritz has every frame drawn whole, as before.
 * Its fades keep the scene's own rate: it is faint, and they are slow.
 *
 * Pure: main.ts asks once a frame, and clips to what it is told.
 */
import type { Ring } from "./portal";
import { SCENE_FPS } from "./scene";

/** A patch of the page, in CSS pixels. */
export interface Rect {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

/** The page's size, in CSS pixels. */
export interface View {
  width: number;
  height: number;
}

/** Seconds between whole frames. */
export const WHOLE_S = 1 / SCENE_FPS;
/** How far the ring's drawing reaches past its radius, in CSS pixels: its
 * line, and its glow, `shadowBlur` 12, which blurs about 18 device pixels
 * out whatever the page's scale (so 18 CSS pixels at most, as the page's
 * scale is never under 1 on Windows), with room to spare. */
export const RING_REACH = 26;
/** Patches this large a share of the page or more (where they overlap,
 * counted once): the page is drawn whole, as clipping would save little. */
export const WHOLE_SHARE = 0.5;

/** The patch `ring` draws on. Pure. */
export function ringBox(ring: Pick<Ring, "x" | "y" | "r">): Rect {
  const reach = Math.max(0, ring.r) + RING_REACH;
  return { left: ring.x - reach, top: ring.y - reach, right: ring.x + reach, bottom: ring.y + reach };
}

/** `r` within the page, out to whole device pixels (`dpr` to a CSS pixel)
 * so the clip's edges fall between pixels and nothing is blended along
 * them; null when none of it is on the page. Pure. */
export function onPage(r: Rect, view: View, dpr: number): Rect | null {
  const k = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
  const left = Math.max(0, Math.floor(r.left * k) / k);
  const top = Math.max(0, Math.floor(r.top * k) / k);
  const right = Math.min(view.width, Math.ceil(r.right * k) / k);
  const bottom = Math.min(view.height, Math.ceil(r.bottom * k) / k);
  return right > left && bottom > top ? { left, top, right, bottom } : null;
}

const area = (r: Rect): number => (r.right - r.left) * (r.bottom - r.top);
/** How much of the page `a` and `b` both cover. */
const shared = (a: Rect, b: Rect): number =>
  Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left)) * Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
const same = (a: Rect, b: Rect): boolean =>
  a.left === b.left && a.top === b.top && a.right === b.right && a.bottom === b.bottom;

export class Repaint {
  /** Seconds since the last whole frame. */
  private since = Number.POSITIVE_INFINITY;
  /** The ring's patch at the last frame, to be drawn over once it moves on
   * or goes. */
  private last: Rect | null = null;

  /** The canvas was cleared, or what is on it may not be how things are
   * (a resize, new colours, the display back, something the circle shows
   * changed): the next frame is drawn whole. */
  reset(): void {
    this.since = Number.POSITIVE_INFINITY;
  }

  /**
   * The frame `dt` seconds after the last: null to draw it whole, or the
   * patches to draw again. `ring` is the ring's patch now, null when none
   * flares; `travelling`, that the circle is on its way after him.
   */
  next(dt: number, ring: Rect | null, view: View, dpr: number, travelling: boolean): Rect[] | null {
    const was = this.last;
    this.last = ring;
    const real = Number.isFinite(dt) && dt > 0 ? dt : 0;
    this.since += real;
    // Out of turn (a resize, new colours, a still frame), the circle on its
    // way, no ring now or just gone, or the scene's own frame due: whole. A
    // frame half a frame short of the time counts, so whole frames keep the
    // scene's rate however the faster loop's frames fall.
    if (real === 0 || travelling || (ring === null && was === null) || this.since + real / 2 >= WHOLE_S) {
      this.since = 0;
      return null;
    }
    const patches = [ring, was]
      .map((r) => (r === null ? null : onPage(r, view, dpr)))
      .filter((r): r is Rect => r !== null)
      .filter((r, i, all) => i === 0 || !same(r, all[0]!));
    // The page the patches cover: the ring now and as it was overlap nearly
    // all over, a big ring's round a card (the tour's) above all.
    const [a, b] = patches;
    const drawn = a === undefined ? 0 : b === undefined ? area(a) : area(a) + area(b) - shared(a, b);
    if (drawn >= WHOLE_SHARE * view.width * view.height) {
      this.since = 0;
      return null;
    }
    return patches;
  }
}
