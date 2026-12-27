/**
 * When the study scene draws: one decision, from everything that can stop
 * it, so no one event restarts the loop while another reason to stop still
 * holds (the display coming back while a fullscreen game still covers the
 * monitor, say).
 */

/** The shell's word to one study scene: `true` while its monitor is
 * covered (another app's fullscreen window, a window over all of its work
 * area, or the lock screen). */
export const COVERED_EVENT = "wallpaper:covered";
/** Whether it is covered now, for a page that starts after the last word. */
export const COVERED_CMD = "wallpaper_covered";

/** What the scene does: run the paced loop, rest as one still frame, or
 * nothing at all (no one could see it). */
export type Drawing = "loop" | "still" | "none";

/** The decision: nothing while the display is off or the monitor is
 * covered; a still frame at motion's functional level (`factor` 0), and
 * while the scene is `held` still (SceneRun.setEasy); the loop otherwise.
 * Pure. */
export function drawing(displayOn: boolean, covered: boolean, factor: number, held = false): Drawing {
  if (!displayOn || covered) return "none";
  return factor > 0 && !held ? "loop" : "still";
}

/** What the scene needs of its loop; tests pass a fake. */
export interface Loop {
  readonly running: boolean;
  start(): void;
  stop(): void;
}

/** The scene's clock and its loop. Scene time moves only while the loop
 * runs, at the owner's motion factor, so the circle's turn and its spark pick
 * up where they stopped, and rest where they are at functional; the light goes
 * by the clock (backdrop.ts). Nothing is drawn before the first theme (the
 * page has no colours until then).
 *
 * While it is to go easy on the PC (avatar/easy.ts: energy saver on, nobody
 * there, or, for the scene alone, on battery) it rests too, but not from
 * what the owner should see: with his circle on its way after him, or the
 * ring flaring, the loop runs until that has done. */
export class SceneRun {
  private displayOn = true;
  private covered = false;
  private factor = 0;
  private easy = false;
  private themed = false;
  private t = 0;
  /** What the covered page keeps is out of date (his place changed while
   * the display was off): drawn once the display is back. */
  private stale = false;

  /** `paint(t, dt)`: draw the scene at scene time `t`, `dt` seconds of
   * real time after the last frame (0 for a frame drawn out of turn: the
   * loop's first, a resize, new colours, a still frame), for what eases in
   * real time.
   * `stirring()`: whether something on the scene is on its way somewhere
   * now, and isn't to be left there. */
  constructor(
    private readonly paint: (t: number, dt: number) => void,
    private readonly loop: Loop,
    private readonly stirring: () => boolean = () => false,
  ) {}

  /** Scene time now, in seconds. */
  get time(): number {
    return this.t;
  }

  get now(): Drawing {
    return this.themed ? drawing(this.displayOn, this.covered, this.factor, this.easy && !this.stirring()) : "none";
  }

  /** Whether what is to move on it may: it is seen, and its motion isn't
   * functional's none. */
  get lively(): boolean {
    return drawing(this.displayOn, this.covered, this.factor) === "loop";
  }

  /** How fast scene time goes: the owner's motion, 0 to 1. */
  get pace(): number {
    return this.factor;
  }

  /** One of the loop's frames, `dt` seconds after the last. */
  tick(dt: number): void {
    const real = Number.isFinite(dt) && dt > 0 ? dt : 0;
    this.t += real * this.factor;
    this.paint(this.t, real);
    // Going easy, what it ran for has done: it rests again.
    if (this.now !== "loop") this.apply();
  }

  /** It is to go easy on the PC, or needn't any more: the scene rests where
   * it is, or goes on from there. */
  setEasy(easy: boolean): void {
    if (easy === this.easy) return;
    this.easy = easy;
    this.apply();
  }

  /** Something on it has set out (`stirring()`): the loop runs, if it was
   * resting. */
  stir(): void {
    if (this.now === "loop") this.loop.start();
  }

  setDisplay(on: boolean): void {
    this.displayOn = on;
    this.apply();
    if (on && this.covered && this.stale && this.themed) {
      this.stale = false;
      this.paint(this.t, 0);
    }
  }

  setCovered(covered: boolean): void {
    const was = this.covered;
    this.covered = covered;
    this.apply();
    // Covered now: the frame kept is drawn as things are now, with
    // whatever was on its way (a fade, a still frame due) put in place.
    if (covered && !was) this.keep();
  }

  /** A theme, with the motion factor it brings (0, 0.6 or 1): its colours
   * are drawn at once, not at the next frame, and under a cover too, where
   * a theme left to Windows can change by itself. */
  setTheme(factor: number): void {
    this.factor = Number.isFinite(factor) && factor > 0 ? factor : 0;
    this.themed = true;
    this.apply();
    if (this.covered) this.keep();
    else if (this.now === "loop") this.paint(this.t, 0);
  }

  /** Something the scene shows changed (a resize, new colours): drawn now,
   * unless nothing is being drawn. */
  redraw(): void {
    if (this.now !== "none") this.paint(this.t, 0);
  }

  /** Something drawn changed out of turn (where Fritz is, a canvas
   * cleared). While the monitor is covered, nothing is drawn, but the frame
   * its page keeps is the one the owner sees the moment the cover goes, so
   * it must be how things are now (Fritz hidden by the fullscreen app, say):
   * it is drawn at the cover's coming and at each change the page tells it
   * of, or, with the display off (or no theme yet), once that is back.
   * Otherwise what it means: the loop will draw it, a still scene is to be
   * drawn again, or nothing is drawn. */
  placed(): "covered" | Drawing {
    if (!this.covered) {
      this.stir();
      return this.now;
    }
    this.keep();
    return "covered";
  }

  /** Draw the frame a covered page keeps as things are now, or owe it
   * until the display (and a theme) is there. */
  private keep(): void {
    if (this.themed && this.displayOn) {
      this.stale = false;
      this.paint(this.t, 0);
    } else {
      this.stale = true;
    }
  }

  /** Start or stop the loop for the decision now; a still frame is drawn
   * each time the scene comes to rest or is seen again (a resize while it
   * was covered cleared the canvas). */
  private apply(): void {
    const now = this.now;
    if (now === "loop") {
      this.loop.start();
      return;
    }
    this.loop.stop();
    if (now === "still") this.paint(this.t, 0);
  }
}
