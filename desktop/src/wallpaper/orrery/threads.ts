/**
 * The orrery's threads (plan 28, F3): from him to a mark for each of his
 * cards, on the ring of his face's marks, as the quiet scene's circle has them
 * (circle.ts): lit while what the card says is fresh. In the plate's own
 * colours, which are the same on either theme.
 */
import type { Accent } from "../../shared/settings";
import { NODE_R, nodeAt, threadOf, type CircleFrame, type Glyphs } from "../circle";
import { TAU, css, mix, type Pen, type Rgb } from "../study/pen";
import { DYES } from "./plate";

/** A mark's radius: a little more than the circle's, which its thread ends
 * under. */
const MARK_R = NODE_R + 2.5;
/** How far from its middle anything of it goes, for a ring of radius `r`. */
export const threadsReach = (r: number): number => r + MARK_R + 2;

const GLYPH = 0.72;
const UNDER: Rgb = [15, 12, 24];

/** Draw a frame of them. Nothing when they are all but gone. */
export function drawThreads(pen: Pen, f: CircleFrame, accent: Accent, glyphs: Glyphs): void {
  if (!(f.presence >= 0.005) || !(f.r > 0)) return;
  const { deep, pale } = DYES[accent];
  const bright = mix(deep, pale, 0.4);
  pen.save();
  pen.globalAlpha = Math.min(1, f.presence);
  for (const n of f.nodes) {
    const { from, to } = threadOf(f, n.angle);
    const draw = (style: string | CanvasGradient, wide: number, dash: number[]): void => {
      pen.beginPath();
      pen.moveTo(from.x, from.y);
      pen.lineTo(to.x, to.y);
      pen.setLineDash(dash);
      pen.strokeStyle = style;
      pen.lineWidth = wide;
      pen.stroke();
    };
    if (!n.lit) {
      draw(css(pale, 0.2), 1, [2, 6]);
      continue;
    }
    const along = (alpha: number): CanvasGradient => {
      const g = pen.createLinearGradient(from.x, from.y, to.x, to.y);
      g.addColorStop(0, css(bright, alpha * 0.1));
      g.addColorStop(1, css(bright, alpha));
      return g;
    };
    draw(along(0.16), 5, []);
    draw(along(0.85), 1.4, []);
  }
  pen.setLineDash([]);
  for (const n of f.nodes) {
    const { x, y } = nodeAt(f, n.angle);
    pen.beginPath();
    pen.arc(x, y, MARK_R, 0, TAU);
    pen.fillStyle = css(UNDER);
    pen.fill();
    pen.strokeStyle = css(n.lit ? bright : pale, n.lit ? 0.95 : 0.3);
    pen.lineWidth = 1.4;
    pen.stroke();
    const g = glyphs(n.sigil);
    if (!g) continue;
    pen.save();
    pen.translate(x - 12 * GLYPH, y - 12 * GLYPH);
    pen.scale(GLYPH, GLYPH);
    pen.lineCap = "round";
    pen.lineJoin = "round";
    pen.lineWidth = 1.6;
    pen.strokeStyle = css(pale, n.lit ? 0.95 : 0.45);
    pen.stroke(g.stroke);
    if (g.fill) {
      pen.fillStyle = css(pale, n.lit ? 0.95 : 0.45);
      pen.fill(g.fill);
    }
    pen.restore();
  }
  pen.restore();
}
