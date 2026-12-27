/**
 * The study scene's small canvases (plans/26-efficiency.md, E3): the circle
 * round Fritz, its spark and the summoning ring are each drawn on a clear
 * canvas just large enough for it, over the backdrop's. So a frame of theirs draws that
 * much again and no more: at 3840×2400 the whole page, ten times a second,
 * was most of what the integrated GPU did for Fritz.
 *
 * A canvas lies on the backdrop's own grid of pixels, wherever it is put,
 * so what is drawn on it falls where it would on the page itself.
 */

import { round, type Box } from "./due";

/** A square of the page, in whole canvas pixels from its corner. */
export interface Patch {
  left: number;
  top: number;
  side: number;
}

/** A canvas grows and shrinks by this many pixels: one resized a little at
 * each frame (his window's size easing) would be made anew at each. */
export const STEP = 64;

/** The patch that holds everything within `reach` of (`x`, `y`), all three
 * in CSS pixels, `dpr` canvas pixels to one. Pure. */
export function patchAround(x: number, y: number, reach: number, dpr: number): Patch {
  const k = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
  // Two over, for the corner put on a whole pixel.
  const side = Math.ceil((2 * Math.max(0, reach) * k + 2) / STEP) * STEP;
  return { left: Math.floor(x * k - side / 2), top: Math.floor(y * k - side / 2), side };
}

/** What a canvas needs of the page; tests pass a fake. */
export interface Sheet {
  width: number;
  height: number;
  readonly style: { visibility: string; width: string; height: string; transform: string };
}

/** One small canvas: put round what is drawn on it, cleared, and drawn. */
export class Overlay<C extends Pick<CanvasRenderingContext2D, "setTransform" | "clearRect">> {
  private at: Patch | null = null;
  private dpr = 0;
  private lost = false;

  constructor(
    private readonly sheet: Sheet,
    private readonly ctx: C | null,
  ) {}

  /** Its side in pixels; 0 while nothing is drawn on it. */
  get side(): number {
    return this.at?.side ?? 0;
  }

  /** What drawing it round (`x`, `y`) changes of the page, in CSS pixels:
   * where it will be, and where it is. */
  over(x: number, y: number, reach: number): Box {
    const to = { left: x - reach, top: y - reach, right: x + reach, bottom: y + reach };
    if (this.at === null) return to;
    const [left, top, side] = [this.at.left / this.dpr, this.at.top / this.dpr, this.at.side / this.dpr];
    return round(to, { left, top, right: left + side, bottom: top + side });
  }

  /** Draw it anew: all `paint` draws, in the page's CSS pixels, must be
   * within `reach` of (`x`, `y`). */
  draw(x: number, y: number, reach: number, dpr: number, paint: (ctx: C) => void): void {
    if (!this.ctx || this.lost) return;
    const to = patchAround(x, y, reach, dpr);
    const { sheet, ctx } = this;
    if (this.at?.side !== to.side) {
      // Given a size, it is cleared too.
      sheet.width = to.side;
      sheet.height = to.side;
    } else {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, to.side, to.side);
    }
    if (this.at?.side !== to.side || this.dpr !== dpr) {
      sheet.style.width = `${to.side / dpr}px`;
      sheet.style.height = `${to.side / dpr}px`;
    }
    if (this.at?.left !== to.left || this.at.top !== to.top || this.dpr !== dpr) {
      sheet.style.transform = `translate(${to.left / dpr}px, ${to.top / dpr}px)`;
    }
    const first = this.at === null;
    this.at = to;
    this.dpr = dpr;
    ctx.setTransform(dpr, 0, 0, dpr, -to.left, -to.top);
    paint(ctx);
    if (first) sheet.style.visibility = "visible";
  }

  /** Nothing of it shows, and its pixels are given back. */
  clear(): void {
    if (this.at === null) return;
    this.hide();
    this.sheet.width = 0;
    this.sheet.height = 0;
  }

  /** A GPU reset has its context (`true`): it is drawn again only once it
   * has it back, and is given its size anew then. */
  setLost(lost: boolean): void {
    this.hide();
    this.lost = lost;
  }

  private hide(): void {
    this.at = null;
    this.sheet.style.visibility = "hidden";
  }
}
