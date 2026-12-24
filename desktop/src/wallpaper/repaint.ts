/**
 * How much of the study scene a frame draws again (plans/26-efficiency.md,
 * E3). The backdrop, the light and its grain, is the whole monitor, and
 * drawing that is what costs; and it drifts so slowly that nobody sees it
 * move. So it is on a canvas of its own, drawn again only once the light
 * has moved for BACKDROP_S, or when what is on the canvas may not be how
 * things are. The circle is on a small one over
 * it (overlay.ts), drawn at the scene's own rate, and at every frame while
 * it is on its way after Fritz; its fades keep the scene's rate: it is
 * faint, and they are slow. The summoning ring, which has one too, is drawn
 * at every frame it flares.
 *
 * Pure: main.ts asks once a frame.
 */
import { SCENE_FPS } from "./scene";

/** Seconds of scene time between two backdrops: in five, no pixel changes
 * by more than one shade of its 255, in any mood, dark or light; in ten,
 * some change by two (measured). By the scene's time and not the clock, so that the
 * step is as small at any motion level, and a light that rests is never
 * drawn again. */
export const BACKDROP_S = 5;
/** Seconds between two circles, while it stays where it is. */
export const CIRCLE_S = 1 / SCENE_FPS;

/** What a frame draws again, but for the ring. */
export interface Drawn {
  backdrop: boolean;
  circle: boolean;
}

export class Repaint {
  /** The scene time the backdrop was last drawn at; null for one to be
   * drawn at the next frame. */
  private lit: number | null = null;
  /** Seconds since the circle was last drawn. */
  private since = Number.POSITIVE_INFINITY;

  /** The backdrop's canvas was cleared, or what is on it may not be how
   * things are (a resize, new colours, the display back): it is drawn at
   * the next frame. */
  reset(): void {
    this.lit = null;
  }

  /**
   * The frame at scene time `t`, `dt` seconds of real time after the last (0
   * for one drawn out of turn); `travelling`, that the circle is on its way
   * after him.
   */
  next(t: number, dt: number, travelling: boolean): Drawn {
    const backdrop = this.lit === null || Math.abs(t - this.lit) >= BACKDROP_S;
    if (backdrop) this.lit = t;
    const real = Number.isFinite(dt) && dt > 0 ? dt : 0;
    this.since += real;
    // Out of turn (a resize, new colours, a still frame, a card come or
    // gone), on its way, or its own frame due. A frame half a frame short of
    // the time counts, so it keeps the scene's rate however the faster
    // loop's frames fall.
    const circle = real === 0 || travelling || this.since + real / 2 >= CIRCLE_S;
    if (circle) this.since = 0;
    return { backdrop, circle };
  }
}
