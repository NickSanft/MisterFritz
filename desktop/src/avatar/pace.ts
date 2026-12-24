/**
 * How often he is drawn: FPS times a second while anything on his page
 * moves fast enough to see it step, and CALM_FPS otherwise, when he only
 * breathes, sways and turns his glyphs. Frames are most of what he costs the
 * graphics card, and he has nothing to do for most of the day. While he is to
 * go easy on the PC (easy.ts), that is halved again; what he does is drawn as
 * often as ever.
 *
 * What comes from outside (a question, the cursor) may wait for the next calm
 * frame, a fifteenth of a second at the most, or twice that going easy.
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
/** The same, while he is to go easy on the PC. */
export const EASY_FPS = CALM_FPS / 2;
/** Frames a second with nothing moving but his idle, going `easy` or not. */
export const calmFps = (easy: boolean): number => (easy ? EASY_FPS : CALM_FPS);
/** How near a blink is for the full rate to begin, in seconds: before the
 * next frame at that rate, which may come late. */
export const blinkNear = (easy: boolean): number => 1 / calmFps(easy) + 1 / CALM_FPS;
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

  /** Frames a second from here on, `dt` seconds after the last one; `easy`,
   * that he is to go easy on the PC. */
  tick(dt: number, now: Moving, easy = false): number {
    this.still = now.body ? 0 : this.still + dt;
    return this.still < SWING_S || Object.values(now).some(Boolean) ? FPS : calmFps(easy);
  }
}
