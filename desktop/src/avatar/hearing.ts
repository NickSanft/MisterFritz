/**
 * What he can say of what he hears while push-to-talk is held (plan 22,
 * R32): the seconds left of what he can take in at once, when they are few;
 * that he hardly hears the owner, while there is time to do something about
 * it; and that Esc throws it all away. Pure: his page feeds it the shell's
 * levels (`ptt:level`), the first of which says when the microphone began,
 * and whether Esc is his (`ptt:esc`), which another app may have kept.
 *
 * None of it is told to a screen reader: it would speak into the microphone.
 */

// The shell's own (audio_in.rs; wire.fixture.json holds them to it).
/** The longest clip, in seconds. */
export const CLIP_S = 30;
/** How often it tells a level. */
export const LEVEL_EVERY_MS = 50;
/** The loudest level is under this for a voice he hardly hears... */
export const FAINT = 0.01;
/** ...and under this for none at all: a microphone off by a switch of its
 * own, or not the one being spoken into. */
export const SILENT = 0.0005;

/** How well he heard a clip, by its loudest level (`audio_in::Heard`). */
export const HEARD = ["well", "faint", "nothing"] as const;
export type Heard = (typeof HEARD)[number];
export const heardBy = (loudest: number): Heard => (loudest >= FAINT ? "well" : loudest >= SILENT ? "faint" : "nothing");

/** The seconds left are said from here on. */
export const COUNT_FROM_S = 25;
/** How long he waits for the owner to begin before he says it is too quiet. */
export const QUIET_AFTER_MS = 3_000;
/** A question is mostly over by then: one that isn't may be going wrong. */
export const ESC_AFTER_MS = 5_000;

export const HARDLY = "I can hardly hear you";
export const NO_SOUND = "I hear nothing at all: is your microphone on?";
export const ESC_THROWS = "Esc throws this away";

export interface Hears {
  /** Whole seconds until he can take in no more, once they are few. */
  left: number | null;
  /** The line under the meter. */
  line: string | null;
}

/** What he hears of the press he listens to now. */
export class Hearing {
  private press: number | null = null;
  private began = 0;
  private loudest = 0;
  private throws: number | null = null;

  /** Press `press`'s level `rms`, heard at `at` (ms): a newer press starts
   * afresh, and an older one's late level is dropped. */
  hear(press: number, rms: number, at: number): void {
    if (this.press !== null && press < this.press) return;
    if (press !== this.press) {
      this.press = press;
      this.began = at - LEVEL_EVERY_MS;
      this.loudest = 0;
    }
    this.loudest = Math.max(this.loudest, rms);
  }

  /** Esc throws press `press` away. */
  esc(press: number): void {
    this.throws = press;
  }

  /** What to say of press `press` at `now`: nothing until it is heard. */
  view(press: number, now: number): Hears {
    if (press !== this.press) return { left: null, line: null };
    const ms = now - this.began;
    const left = ms >= COUNT_FROM_S * 1000 ? Math.max(1, Math.ceil(CLIP_S - ms / 1000)) : null;
    const heard = heardBy(this.loudest);
    let line: string | null = null;
    if (heard !== "well" && ms >= QUIET_AFTER_MS) line = heard === "faint" ? HARDLY : NO_SOUND;
    else if (this.throws === press && ms >= ESC_AFTER_MS) line = ESC_THROWS;
    return { left, line };
  }
}
