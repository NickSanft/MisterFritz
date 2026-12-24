/**
 * The summoning ring (plans/18-fritz-model.md, M7): as the shell lets Fritz
 * go to a card, it tells the scene the card is drawn on where his core will
 * be (`wallpaper:portal`: physical pixels from the monitor's corner, and his
 * window's height, as `wallpaper:fritz` has them). A ring flares there in
 * the accent, opens a little as he comes, and fades once he has: PORTAL_S
 * in all, about what his going and coming back take.
 *
 * Only while the scene runs its loop: a still scene (no motion) draws no
 * ring, and a covered one shows nothing. Timed by the page's clock, not
 * by frames drawn, so one cut short by a cover never comes back later.
 * A card itself is rung the same way (`wallpaper:spotlight`): each the tour
 * shows (plans/20-demo-tour.md, T4), and the one he has put something on
 * (plan 22, R28), the ring at the card's middle and sized by the shell to
 * clear its corners.
 *
 * Pure geometry and drawing, for the paced loop in main.ts.
 */
import type { Ink } from "./circle";

export const PORTAL_EVENT = "wallpaper:portal";
/** A card is rung: the same payload, round it. */
export const SPOTLIGHT_EVENT = "wallpaper:spotlight";

/** Seconds it shows; to come in; and to fade, at its end. */
export const PORTAL_S = 2.2;
export const IN_S = 0.3;
export const OUT_S = 0.9;
/** Its radius as it begins and as it ends, as a share of his window's
 * height: round his middle. */
export const OPEN: readonly [number, number] = [0.22, 0.3];
/** How strong it is at its strongest: the brightest thing in the scene for
 * a moment, and soft still. */
export const PEAK = 0.85;
/** Ticks round it, which turn a little as it opens. */
const TICKS = 12;
/** How far its drawing reaches past its radius, in CSS pixels: its line,
 * and its glow, `shadowBlur` 12, which blurs about 18 device pixels out
 * whatever the page's scale (so 18 CSS pixels at most, as the page's scale
 * is never under 1 on Windows), with room to spare. */
export const RING_REACH = 26;

/** Where he will be, as the shell says it. */
export interface PortalAt {
  x: number;
  y: number;
  size: number;
}

/** The ring now, in CSS pixels. */
export interface Ring {
  x: number;
  y: number;
  r: number;
  /** Its radius once it has opened: its canvas is made for that at once. */
  open: number;
  /** How much of it shows, 0 to PEAK. */
  alpha: number;
  /** How far it has turned, in radians. */
  turn: number;
}

const int = (v: unknown): v is number => typeof v === "number" && Number.isSafeInteger(v);

/** A `wallpaper:portal` payload, or undefined when it isn't one. */
export function parsePortal(v: unknown): PortalAt | undefined {
  if (typeof v !== "object" || v === null || Array.isArray(v)) return undefined;
  const o = v as Record<string, unknown>;
  if (!int(o.x) || !int(o.y) || !int(o.size) || o.size <= 0) return undefined;
  return { x: o.x, y: o.y, size: o.size };
}

/** The ring `t` seconds after it flared at `at`, `dpr` device pixels to a
 * CSS pixel; null once it has gone. Pure. */
export function ringAt(at: PortalAt, t: number, dpr: number): Ring | null {
  if (!(t >= 0) || t >= PORTAL_S) return null;
  const k = t / PORTAL_S;
  const opened = 1 - (1 - k) ** 2;
  const alpha = PEAK * Math.min(1, t / IN_S, (PORTAL_S - t) / OUT_S);
  const size = at.size / dpr;
  return {
    x: at.x / dpr,
    y: at.y / dpr,
    r: size * (OPEN[0] + (OPEN[1] - OPEN[0]) * opened),
    open: size * OPEN[1],
    alpha,
    turn: opened * (Math.PI / TICKS),
  };
}

export class Portal {
  private at: PortalAt | null = null;
  /** When it flared, on the page's clock (ms). */
  private since = 0;
  private dpr = 1;

  /** The page's device pixels per CSS pixel, for the shell's physical ones. */
  setScale(dpr: number): void {
    this.dpr = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
  }

  /** It flares at `at`, at `now` on the page's clock (ms): a newer one
   * takes the place of one showing. */
  flare(at: PortalAt, now: number): void {
    this.at = at;
    this.since = now;
  }

  /** The ring at `now` on the page's clock (ms), or null once it has gone. */
  ring(now: number): Ring | null {
    if (this.at === null) return null;
    const ring = ringAt(this.at, (now - this.since) / 1000, this.dpr);
    if (ring === null) this.at = null;
    return ring;
  }
}

/** Draw `ring`: a bright ring, a fainter one inside it, and its ticks. */
export function drawPortal(c: CanvasRenderingContext2D, ring: Omit<Ring, "open">, ink: Ink): void {
  if (ring.alpha <= 0 || ring.r <= 0) return;
  c.save();
  c.globalAlpha = ring.alpha;
  c.strokeStyle = ink.accent;
  c.shadowColor = ink.accent;
  c.shadowBlur = 12;
  c.lineWidth = 2;
  c.beginPath();
  c.arc(ring.x, ring.y, ring.r, 0, Math.PI * 2);
  c.stroke();
  c.shadowBlur = 0;
  c.globalAlpha = ring.alpha * 0.5;
  c.strokeStyle = ink.glow;
  c.lineWidth = 1;
  c.beginPath();
  c.arc(ring.x, ring.y, ring.r * 0.86, 0, Math.PI * 2);
  c.stroke();
  c.beginPath();
  for (let i = 0; i < TICKS; i++) {
    const a = ring.turn + (i / TICKS) * Math.PI * 2;
    const [cos, sin] = [Math.cos(a), Math.sin(a)];
    c.moveTo(ring.x + cos * ring.r * 0.9, ring.y + sin * ring.r * 0.9);
    c.lineTo(ring.x + cos * ring.r * 0.97, ring.y + sin * ring.r * 0.97);
  }
  c.stroke();
  c.restore();
}
