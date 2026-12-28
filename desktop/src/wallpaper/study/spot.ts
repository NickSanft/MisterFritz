/**
 * A canvas of its own for a part of the study that moves (life.ts), over the
 * still picture: as large as the part, on the page's own grid of pixels, and
 * none of it where the page doesn't reach. The rest of the page isn't drawn
 * again for a flame.
 */
import type { Box } from "../due";
import type { Sheet } from "./camera";
import type { Part } from "./life";
import type { Pen } from "./pen";

export class Spot {
  private readonly ctx: CanvasRenderingContext2D | null;
  private lost = false;
  private sheet: Sheet | null = null;
  /** Where it is, in the page's canvas pixels. */
  private at = { left: 0, top: 0, width: 0, height: 0 };
  private shown = false;

  /** `again`: its picture is gone (a GPU reset), and to be drawn anew. */
  constructor(
    readonly canvas: HTMLCanvasElement,
    private readonly part: Part,
    again: () => void,
  ) {
    this.ctx = canvas.getContext("2d");
    canvas.addEventListener("contextlost", () => {
      this.lost = true;
      this.hide();
    });
    canvas.addEventListener("contextrestored", () => {
      this.lost = false;
      again();
    });
  }

  /** Whether any of it is on the page. */
  get there(): boolean {
    return this.at.width > 0 && this.at.height > 0;
  }

  /** Whether anything is drawn on it. */
  get drawn(): boolean {
    return this.shown;
  }

  /** What drawing it changes of the page, in CSS pixels. */
  get box(): Box {
    const dpr = this.sheet?.dpr ?? 1;
    const { left, top, width, height } = this.at;
    return { left: left / dpr, top: top / dpr, right: (left + width) / dpr, bottom: (top + height) / dpr };
  }

  /** The page has another size: nothing is drawn on it until it is again. */
  fit(s: Sheet): void {
    this.clear();
    this.sheet = s;
    const { part } = this;
    const across = (x: number): number => Math.min(Math.round(s.width * s.dpr), Math.max(0, (x * s.unit + s.x) * s.dpr));
    const down = (y: number): number => Math.min(Math.round(s.height * s.dpr), Math.max(0, y * s.unit * s.dpr));
    const [left, top] = [Math.floor(across(part.x)), Math.floor(down(part.y))];
    this.at = { left, top, width: Math.ceil(across(part.x + part.width)) - left, height: Math.ceil(down(part.y + part.height)) - top };
  }

  /** Draw it anew: `paint` draws in the sheet's units. */
  draw(paint: (pen: Pen) => void): void {
    const { ctx, canvas, sheet: s } = this;
    if (!ctx || this.lost || !s || !this.there) return;
    const { left, top, width, height } = this.at;
    if (!this.shown) {
      canvas.width = width;
      canvas.height = height;
      canvas.style.width = `${width / s.dpr}px`;
      canvas.style.height = `${height / s.dpr}px`;
      canvas.style.transform = `translate(${left / s.dpr}px, ${top / s.dpr}px)`;
    } else {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, width, height);
    }
    const k = s.unit * s.dpr;
    ctx.setTransform(k, 0, 0, k, s.x * s.dpr - left, -top);
    paint(ctx);
    if (!this.shown) canvas.style.visibility = "visible";
    this.shown = true;
  }

  /** How much of it shows, 0 to 1: a glow that wavers is drawn once. */
  dim(level: number): void {
    const value = level.toFixed(2);
    if (this.canvas.style.opacity !== value) this.canvas.style.opacity = value;
  }

  /** Nothing of it shows, and its pixels are given back. */
  clear(): void {
    if (!this.shown) return;
    this.hide();
    this.canvas.width = 0;
    this.canvas.height = 0;
  }

  private hide(): void {
    this.shown = false;
    this.canvas.style.visibility = "hidden";
  }
}
