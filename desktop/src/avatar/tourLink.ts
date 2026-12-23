/**
 * The tour on the wire (plans/20-demo-tour.md, T2): what the shell tells
 * his page (`tour_host.rs`), and the page's three answers, by the names
 * both sides pin in wire.fixture.json. Nothing of his lines crosses it:
 * the page reads them from the script itself.
 */
import { invoke } from "@tauri-apps/api/core";
import type { ShowsMessage } from "./tour";
import fixture from "./wire.fixture.json";

/** Perform a step (`tour.ts`'s `parseStep` reads it). */
export const TOUR_STEP_EVENT = "tour:step";
/** Hold the step, or go on with it. */
export const TOUR_PAUSE_EVENT = "tour:pause";
export const TOUR_RESUME_EVENT = "tour:resume";
/** The tour is over: `{ why }`. */
export const TOUR_HALT_EVENT = "tour:halt";
/** He is about to be shown for the tour: gone first, to come into view. */
export const TOUR_APPEAR_EVENT = "tour:appear";
/** Vanish, and say so: he is to be hidden again. */
export const TOUR_LEAVE_EVENT = "tour:leave";
/** Stop vanishing: he is wanted whole, for his real business or for a tour
 * given as he was going. */
export const TOUR_STAY_EVENT = "tour:stay";
/** The panel's sound toggle (T3): off stops the line he is saying. */
export const TOUR_SOUND_EVENT = "tour:sound";

export const TOUR_STEP_DONE_CMD = "avatar_tour_step_done";
/** What a step shows now (T4): the card rung, why it falls back, if it does,
 * and how long it lasts. */
export const TOUR_SHOWS_CMD = "avatar_tour_shows";
export const TOUR_STOP_CMD = "avatar_tour_stop";
export const TOUR_GONE_CMD = "avatar_tour_gone";

/** Why the shell may stop a tour (`tour.rs`'s `Stop`). */
export const TOUR_STOPS: readonly string[] = fixture.tourStops;
/** What only his page hears of, and stops the tour for. */
export type PageStop = "turn" | "reminder";

export const stepDoneArgs = (instance: number, turn: number) => ({ instance, turn });
export const showsArgs = (instance: number, s: ShowsMessage) => ({ instance, turn: s.turn, card: s.card, fallback: s.fallback, lastsMs: s.lastsMs });
export const tourStopArgs = (instance: number, why: PageStop) => ({ instance, why });
/** `tour:sound`'s payload: whether he may say his lines now. */
export const parseSound = (v: unknown): boolean | null => (typeof v === "boolean" ? v : null);
export const tourGoneArgs = (instance: number) => ({ instance });

/** Why the tour stopped, from the wire: null for anything else. */
export function parseHalt(v: unknown): string | null {
  const why = typeof v === "object" && v !== null ? (v as Record<string, unknown>).why : undefined;
  return typeof why === "string" && TOUR_STOPS.includes(why) ? why : null;
}

type Call = (cmd: string, args: Record<string, unknown>) => Promise<unknown>;

async function send(cmd: string, args: Record<string, unknown>, call: Call): Promise<void> {
  try {
    await call(cmd, args);
  } catch (e) {
    console.warn(`avatar: ${cmd} failed`, e);
  }
}

/** The step handed out as `turn` is done. */
export const sendStepDone = (instance: number, turn: number, call: Call = invoke): Promise<void> =>
  send(TOUR_STEP_DONE_CMD, stepDoneArgs(instance, turn), call);

/** What the step handed out as `s.turn` shows now. */
export const sendShows = (instance: number, s: ShowsMessage, call: Call = invoke): Promise<void> =>
  send(TOUR_SHOWS_CMD, showsArgs(instance, s), call);

/** The tour gives way to a turn or a reminder. */
export const sendTourStop = (instance: number, why: PageStop, call: Call = invoke): Promise<void> =>
  send(TOUR_STOP_CMD, tourStopArgs(instance, why), call);

/** He has vanished at the tour's end. */
export const sendTourGone = (instance: number, call: Call = invoke): Promise<void> =>
  send(TOUR_GONE_CMD, tourGoneArgs(instance), call);
