/**
 * The tour's script (plans/20-demo-tour.md, T1): tour.json, as his page and
 * the panel read it; the shell reads the same file (tour.rs). Pure: what a
 * step says, how long it lasts, and how many lines of his bubble its words
 * take. Nothing here performs it yet (T2).
 */
import script from "./tour.json";

/** Where the tour is, and why it stopped: the shell's names (tour.rs). */
export const TOUR_PHASES = ["idle", "starting", "step", "ending"] as const;
export type TourPhase = (typeof TOUR_PHASES)[number];
export const TOUR_STOPS = [
  "finished", "panel", "turn", "reminder", "pushToTalk", "summon", "park", "hide", "arrange", "fullscreen", "window", "quit",
] as const;
export type TourStop = (typeof TOUR_STOPS)[number];

/** Why a step can't be shown (visit.rs's `Why`): a window in front, his
 * study off, no card his brain has sent yet, he off the main screen, no room
 * for him beside the card, a model that can't vanish, or anything else. */
export const WHYS = ["covered", "off", "undrawn", "hidden", "away", "room", "model", "other"] as const;
export type Why = (typeof WHYS)[number];
export const asWhy = (v: unknown): Why | null => ((WHYS as readonly unknown[]).includes(v) ? (v as Why) : null);
/** Those a try again may mend, from where the person is: a window moved, or
 * a moment gone by. The rest take Settings, or Arrange, which end the tour. */
export const mends = (why: Why | null): boolean => why === "covered" || why === "other";

export type Daypart = "morning" | "afternoon" | "evening";
/** His keys, as Settings names them (the hotkey actions). */
export type KeyAction = "prompt" | "ptt";
/** A line's gaps for his keys, and the key each names. */
export const KEY_GAPS = { summon: "prompt", talk: "ptt" } as const;
export type KeyGap = keyof typeof KEY_GAPS;

export interface TourStep {
  id: string;
  title: string;
  /** The panel's line, or none: the step's cards' lines or its places stand in. */
  caption: string | null;
  /** What he says, or nothing. */
  line: string | null;
  /** Played one after another; one named for a mood is shown as it. */
  acts: string[];
  appear?: boolean;
  leave?: boolean;
  upClose?: boolean;
  cards?: string[];
  cardCaptions?: Record<string, string>;
  hop?: string;
  /** Its own length, in seconds. */
  seconds?: number;
  fallbackActs?: string[];
  /** What the panel says when it can't be shown, by why; `other` for any
   * without a line of its own. */
  fallbackCaptions?: Partial<Record<Why, string>>;
  example?: string;
  places?: string[];
  placeNames?: Record<string, string>;
  placeMarks?: { on: string; off: string };
}

export interface TourScript {
  pauseS: number;
  wordsPerSecond: number;
  ringS: number;
  /** Seconds more to try again in, where that may mend it. */
  tryS: number;
  unboundKeys: Record<KeyGap, string>;
  steps: TourStep[];
}

export const TOUR: TourScript = script as TourScript;

/** Good morning before noon, good afternoon before six, good evening after. */
export function daypart(hour: number): Daypart {
  return hour < 12 ? "morning" : hour < 18 ? "afternoon" : "evening";
}

/** What fills a line's gaps: the time of day, and his keys as Settings has
 * them (a key unbound, or blank: the script's words for it). */
export interface Filling {
  daypart: Daypart;
  keys: Partial<Record<KeyAction, string | null>>;
}

/** A gap in a line: `{daypart}`, `{summon}` or `{talk}`. */
export const GAP = /\{(\w+)\}/g;

/** Lines of his bubble a line of his may take. */
export const BUBBLE_MAX_LINES = 3;

/** `text`, its gaps filled. Keys so long the line would run past
 * `BUBBLE_MAX_LINES` are named as if unbound. A gap the script doesn't know
 * is left as it is (the tests hold the script to the three). */
export function fill(text: string, by: Filling): string {
  const put = (keys: Filling["keys"]): string =>
    text.replace(GAP, (gap, name: string) => {
      if (name === "daypart") return by.daypart;
      if (name === "summon" || name === "talk") return keys[KEY_GAPS[name]]?.trim() || TOUR.unboundKeys[name];
      return gap;
    });
  const said = put(by.keys);
  return bubbleLines(said) <= BUBBLE_MAX_LINES ? said : put({});
}

/** Seconds he takes to say `text`. */
export function wordsSeconds(text: string | null): number {
  const words = text ? text.split(/\s+/).filter(Boolean).length : 0;
  return words / TOUR.wordsPerSecond;
}

/** What the panel says of a step that can't be shown for `why`: none for a
 * step with nothing to say of it, which goes on as it is. */
export const fallbackCaption = (step: TourStep, why: Why): string | null => step.fallbackCaptions?.[why] || step.fallbackCaptions?.other || null;

/** Seconds a step is given once it can't be shown for `why`: to read what
 * the panel says, and, where that may mend it, to try again. */
export function fallbackSeconds(step: TourStep, why: Why): number {
  const caption = fallbackCaption(step, why);
  return caption === null ? 0 : wordsSeconds(caption) + (mends(why) ? TOUR.tryS : 0);
}

/** What a step shows as it is performed (T4): the cards on show, to ring,
 * and why it can't be shown, if it can't. */
export interface Shown {
  cards: number;
  fallback: Why | null;
}

/** How long a step lasts: its acts one after another (`actSeconds` each), his
 * words (`line`, filled), its cards rung (those `shown`, else all of them),
 * the time its fallback takes, or its own length, whichever is longest, and
 * the pause. */
export function stepSeconds(step: TourStep, line: string | null, actSeconds: (act: string) => number, shown?: Shown): number {
  const acts = step.acts.reduce((sum, act) => sum + actSeconds(act), 0);
  const rung = (shown ? shown.cards : (step.cards?.length ?? 0)) * TOUR.ringS;
  const words = Math.max(wordsSeconds(line), shown?.fallback ? fallbackSeconds(step, shown.fallback) : 0);
  return Math.max(acts, words, rung, step.seconds ?? 0) + TOUR.pauseS;
}

/** Characters on a line of his bubble: its widest text, BUBBLE_MAX_WIDTH less
 * its padding (16 px a side), over a character of its 14 px type (about
 * 0.55 em). */
export const BUBBLE_LINE_CHARS = 34;

/** Lines `text` takes in his bubble, as the page breaks it (bubble.css:
 * `white-space: pre-wrap`, `overflow-wrap: anywhere`): a new line at each
 * newline, else at a space; a word longer than a line starts a line and runs
 * on over as many as it fills. Runs of spaces count as one. Nothing but
 * spaces: none. */
export function bubbleLines(text: string, perLine = BUBBLE_LINE_CHARS): number {
  if (!text.trim()) return 0;
  let lines = 0;
  for (const part of text.split("\n")) {
    let here = 0;
    let at = 0;
    for (const word of part.split(/\s+/).filter(Boolean)) {
      const n = [...word].length;
      if (here > 0 && at + 1 + n <= perLine) {
        at += 1 + n;
      } else {
        const filled = Math.ceil(n / perLine);
        here += filled;
        at = n - (filled - 1) * perLine;
      }
    }
    lines += Math.max(here, 1);
  }
  return lines;
}
