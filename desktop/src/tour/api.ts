/**
 * The tour panel's side of the shell (plans/20-demo-tour.md, T3): the
 * commands it calls and the status that comes back, read strictly. The
 * names and argument keys are the shell's (src/avatar/wire.fixture.json
 * holds both sides to them).
 */
import { invoke } from "@tauri-apps/api/core";
import { TOUR, TOUR_PHASES, asWhy, type TourPhase, type Why } from "../shared/tour";
import type { Press } from "./view";

/** The shell tells the panel where the tour stands, after every change. */
export const PANEL_EVENT = "tour:status";

export const CMD = {
  status: "tour_status",
  press: "tour_press",
  sound: "tour_sound",
} as const;

/** The argument objects, by the keys the shell's commands take. */
export const args = {
  press: (what: Press, step: number | null = null) => ({ what, step }),
  sound: (on: boolean) => ({ on }),
};

/** Where the tour stands. `seq` grows with every change the shell makes. */
export interface PanelStatus {
  seq: number;
  phase: TourPhase;
  step: number | null;
  steps: number;
  /** The step's turn, new each time one is begun; 0 with none on. */
  turn: number;
  paused: boolean;
  /** He says his lines (`tour.spoken`): the sound toggle. */
  spoken: boolean;
  /** The study's card rung now (T4), one of the step's. */
  card: string | null;
  /** Why the step can't be shown, if it can't. */
  fallback: Why | null;
  /** How long the step lasts, in milliseconds; 0 until his page has said. */
  lastsMs: number;
  /** Which of his other places are on, as the tour began; null when that
   * isn't Fritz's to know (a brain the person runs). */
  placesOn: string[] | null;
}

/** Every place the script names. */
const PLACES: readonly string[] = TOUR.steps.flatMap((s) => s.places ?? []);

const placesOk = (v: unknown): v is string[] | null =>
  v === null || (Array.isArray(v) && v.every((p: unknown, i) => typeof p === "string" && PLACES.includes(p) && v.indexOf(p) === i));

const count = (v: unknown): v is number => typeof v === "number" && Number.isInteger(v) && v >= 0;

/** The shell's status, or null when it isn't one. */
export function parsePanelStatus(v: unknown): PanelStatus | null {
  if (typeof v !== "object" || v === null || Array.isArray(v)) return null;
  const o = v as Record<string, unknown>;
  if (!count(o.seq) || !count(o.steps) || !count(o.turn) || !count(o.lastsMs)) return null;
  if (!(TOUR_PHASES as readonly unknown[]).includes(o.phase)) return null;
  if (o.step !== null && !(count(o.step) && o.step < o.steps)) return null;
  if ((o.phase === "step") !== (o.step !== null)) return null;
  if (typeof o.paused !== "boolean" || typeof o.spoken !== "boolean") return null;
  const fallback = asWhy(o.fallback);
  if (o.fallback !== null && fallback === null) return null;
  // A card and a fallback are a step's.
  const cards = o.step === null ? [] : (TOUR.steps[o.step as number]?.cards ?? []);
  if (o.card !== null && !(typeof o.card === "string" && cards.includes(o.card))) return null;
  if (o.step === null && fallback !== null) return null;
  if (!placesOk(o.placesOn)) return null;
  const placesOn = o.placesOn === null ? null : [...o.placesOn];
  const { phase, step, paused, spoken, card } = o as { phase: TourPhase; step: number | null; paused: boolean; spoken: boolean; card: string | null };
  return { seq: o.seq, phase, step, steps: o.steps, turn: o.turn, paused, spoken, card, fallback, lastsMs: o.lastsMs, placesOn };
}

/** What the panel shows after hearing `next`: it, unless what it has is
 * newer (an answer can come after an event it predates). */
export function newer(have: PanelStatus | null, next: PanelStatus | null): PanelStatus | null {
  if (next === null) return have;
  return have === null || next.seq >= have.seq ? next : have;
}

/** The shell's refusal as words. */
function words(e: unknown): string {
  if (typeof e === "string") return e;
  return e instanceof Error ? e.message : String(e);
}

export async function status(): Promise<PanelStatus | null> {
  return parsePanelStatus(await invoke<unknown>(CMD.status));
}

/** A button, a key or a dot. The tour's status says what came of it. */
export async function press(what: Press, step: number | null = null): Promise<void> {
  try {
    await invoke(CMD.press, args.press(what, step));
  } catch (e) {
    console.warn(`tour: the shell refused ${what}: ${words(e)}`);
  }
}

/** The sound toggle: whether the shell kept it. */
export async function sound(on: boolean): Promise<boolean> {
  try {
    await invoke(CMD.sound, args.sound(on));
    return true;
  } catch (e) {
    console.warn(`tour: the shell refused the sound: ${words(e)}`);
    return false;
  }
}
