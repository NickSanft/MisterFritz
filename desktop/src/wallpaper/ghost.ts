/**
 * A scene's last picture, going (plan 28, F3): painted anew for the hour, or
 * as something in it changes, the new one is there at once, and the old one,
 * on a canvas over it, fades for most of a second. Only while the scene
 * moves: held still, the new one is simply there.
 */
import type { Box, Layer } from "./due";

/** How long it takes to go, and between two steps of that (ms). */
const FADE_MS = 800;
const FADE_STEP_MS = 100;

export class Ghost {
  readonly layer: Layer;
  /** Since when it has been going, and when it last went on, by the page's
   * clock (ms); null while there is none. */
  private fading: { from: number; at: number } | null = null;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    /** What it is the last picture of. */
    private readonly of: HTMLCanvasElement,
    private readonly lively: () => boolean,
    whole: () => Box,
  ) {
    // Lost, it was on its way out.
    canvas.addEventListener("contextlost", () => this.settle());
    this.layer = {
      due: () => (this.fading ? this.fading.at + FADE_STEP_MS : Number.POSITIVE_INFINITY),
      box: whole,
      draw: () => this.step(),
    };
  }

  /** What is on the page now, over what is about to be. */
  keep(): void {
    const { canvas, of } = this;
    const pen = canvas.getContext("2d", { alpha: false });
    if (!pen) return;
    canvas.width = of.width;
    canvas.height = of.height;
    pen.drawImage(of, 0, 0);
    canvas.style.opacity = "1";
    canvas.style.visibility = "visible";
    const now = performance.now();
    this.fading = { from: now, at: now };
  }

  /** It is gone, and its pixels are given back. */
  settle(): void {
    if (this.fading === null) return;
    this.fading = null;
    this.canvas.style.visibility = "hidden";
    this.canvas.width = this.canvas.height = 0;
  }

  private step(): void {
    const f = this.fading;
    if (!f) return;
    const now = performance.now();
    const left = 1 - (now - f.from) / FADE_MS;
    if (left <= 0 || !this.lively()) {
      this.settle();
      return;
    }
    f.at = now;
    this.canvas.style.opacity = left.toFixed(3);
  }
}
