/**
 * How often he is drawn: FPS times a second while anything on his page
 * moves fast enough to see it step, and CALM_FPS otherwise, when he only
 * breathes, sways and turns his glyphs. Frames are most of what he costs the
 * graphics card, and he has nothing to do for most of the day.
 *
 * What comes from outside (a question, the cursor) may wait for the next calm
 * frame, a fifteenth of a second at the most.
 *
 * Only the drawing slows: he moves FPS times a second either way
 * (VrmActor.update), since his springs would swing otherwise at another rate.
 *
 * Kept pure: the page says what is moving at the end of each frame, and
 * `tick` says the rate from there on.
 */

/** Frames a second, and how often he moves whatever is drawn. */
export const FPS = 30;
/** Frames a second with nothing moving but his idle. */
export const CALM_FPS = 15;
/** How long his coat and his hair go on swinging after he has moved. */
export const SWING_S = 1.5;

/** What is moving on his page, or about to. */
export interface Moving {
  /** A turn he hasn't done with. */
  turn: boolean;
  /** His bubble coming or going. */
  bubble: boolean;
  /** Anything he has left to say aloud, and his mouth until it is shut. */
  mouth: boolean;
  /** A mood coming or going. */
  mood: boolean;
  /** A blink, or one so near that a calm frame would swallow the start of
   * it: his eyes are shut in less than one. */
  blink: boolean;
  /** A clip, or his head on its way somewhere: what swings his coat and his
   * hair (VrmActor's `stirring`). */
  body: boolean;
  arranging: boolean;
  /** Shown just now, with the shell waiting to hear he is drawn. */
  arriving: boolean;
  /** A hop to a card (hop.ts) or its gesture under way, or he is going or
   * coming back: the frames with nothing of him are counted. */
  hop: boolean;
}

export class Pace {
  /** Seconds since his body moved. New, he is taken to have just moved. */
  private still = 0;

  /** Frames a second from here on, `dt` seconds after the last one. */
  tick(dt: number, now: Moving): number {
    this.still = now.body ? 0 : this.still + dt;
    return this.still < SWING_S || Object.values(now).some(Boolean) ? FPS : CALM_FPS;
  }
}
