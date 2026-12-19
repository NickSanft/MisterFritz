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
  fallbackCaption?: string;
  example?: string;
  places?: string[];
  placeNames?: Record<string, string>;
  placeMarks?: { on: string; off: string };
}

export interface TourScript {
  pauseS: number;
  wordsPerSecond: number;
  ringS: number;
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

/** What a step shows as it is performed (T4): the cards on show, to ring,
 * and the fallback caption it shows instead, if it falls back. */
export interface Shown {
  cards: number;
  fallback: string | null;
}

/** How long a step lasts: its acts one after another (`actSeconds` each), his
 * words (`line`, filled), its cards rung (those `shown`, else all of them),
 * the time to read its fallback caption, or its own length, whichever is
 * longest, and the pause. */
export function stepSeconds(step: TourStep, line: string | null, actSeconds: (act: string) => number, shown?: Shown): number {
  const acts = step.acts.reduce((sum, act) => sum + actSeconds(act), 0);
  const rung = (shown ? shown.cards : (step.cards?.length ?? 0)) * TOUR.ringS;
  const words = Math.max(wordsSeconds(line), wordsSeconds(shown?.fallback ?? null));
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
