// Lifted from DivoraVoiceMod (MIT, Copyright (c) 2026 Divora Contributors),
// src/overlay/status.ts at 62ed6a5. See desktop/LICENSES/DivoraVoiceMod.txt.

/**
 * The avatar window's side of the shell's handshake: the status the shell
 * emits on every change, and the commands the page answers with. Commands,
 * never events, for the page's half: tauri parks Rust event listeners on lock
 * contention.
 *
 * The page learns status only from `avatar:status` events, which the shell
 * emits under its lock in the order the state changed. A command's reply is
 * not applied: replies aren't ordered against events, so a stale one could
 * undo a newer park (DivoraVoice's page works the same way).
 */
import { invoke } from "@tauri-apps/api/core";
import { asWhy, type Why } from "../shared/tour";

export const STATUS_EVENT = "avatar:status";
export const HANDSHAKE_CMD = "avatar_handshake";
export const BEAT_CMD = "avatar_beat";
export const MODE_CMD = "set_avatar_mode";
export const VRM_CMD = "avatar_vrm";
/** His hop to a card (plan 18, M7, hop.ts): may he go; none of him is
 * drawn, or he may be seen again; home now. */
export const VISIT_CMD = "avatar_visit";
export const PRESENCE_CMD = "avatar_presence";
export const VISIT_HOME_CMD = "avatar_visit_home";
export const PLACED_CMD = "avatar_placed";
/** His renderer's line, once a load, for the desk's log (render.ts). */
export const RENDERER_CMD = "avatar_renderer";
/** The control window's "Load it again": the page loads its model anew. */
export const RELOAD_EVENT = "avatar:reload";

/** Set by an init script when FRITZ_PRETEND_AVATAR_NO_READY is set in a debug
 * build: the page then skips its ready handshake, so the watchdog can be seen
 * to close it. */
export const NO_READY_GLOBAL = "__FRITZ_AVATAR_NO_READY__";

export type Mode = "locked" | "arrange";
export type PhaseName = "closed" | "starting" | "shown" | "painted" | "closing";
export type HandshakeStage = "ready" | "painted" | "noGraphics";
export type ModeRequest = "locked" | "arrange" | "toggle";
export type VisitStage = "granted" | "leaving" | "atCard" | "returning";
export type Side = "left" | "right";

/** A visit to a card under way (plan 18, M7): its number, the card and which
 * way it is from him (he turns to it), how far it has got, and whether this
 * leg's move is done, so the page knows when to draw its empty frames there
 * and say he is shown. */
export interface VisitStatus {
  gen: number;
  card: string;
  side: Side;
  stage: VisitStage;
  moved: boolean;
}

/** The shell's OverlayStatus, as it goes over the wire. */
export interface AvatarStatus {
  open: boolean;
  phase: PhaseName;
  instance: number;
  mode: Mode;
  arrangeGen: number;
  canArrange: boolean;
  fit: boolean;
  parked: boolean;
  error: string | null;
  visit: VisitStatus | null;
}

const PHASES: readonly string[] = ["closed", "starting", "shown", "painted", "closing"];
const MODES: readonly string[] = ["locked", "arrange"];
const STAGES: readonly string[] = ["granted", "leaving", "atCard", "returning"];
const SIDES: readonly string[] = ["left", "right"];

function count(v: unknown): v is number {
  return typeof v === "number" && Number.isInteger(v) && v >= 0;
}

/** A visit from the wire: null for none, undefined when it isn't one. */
function parseVisit(v: unknown): VisitStatus | null | undefined {
  if (v === null) return null;
  if (typeof v !== "object") return undefined;
  const o = v as Record<string, unknown>;
  if (!count(o.gen) || typeof o.card !== "string" || o.card === "") return undefined;
  if (typeof o.side !== "string" || !SIDES.includes(o.side)) return undefined;
  if (typeof o.stage !== "string" || !STAGES.includes(o.stage)) return undefined;
  if (typeof o.moved !== "boolean") return undefined;
  return { gen: o.gen, card: o.card, side: o.side as Side, stage: o.stage as VisitStage, moved: o.moved };
}

/** A status from the wire, or null when it isn't one. */
export function parseStatus(v: unknown): AvatarStatus | null {
  if (typeof v !== "object" || v === null) return null;
  const o = v as Record<string, unknown>;
  if (!count(o.instance) || !count(o.arrangeGen)) return null;
  if (typeof o.phase !== "string" || !PHASES.includes(o.phase)) return null;
  if (typeof o.mode !== "string" || !MODES.includes(o.mode)) return null;
  for (const flag of ["open", "canArrange", "fit", "parked"]) {
    if (typeof o[flag] !== "boolean") return null;
  }
  if (o.error !== null && typeof o.error !== "string") return null;
  const visit = parseVisit(o.visit);
  if (visit === undefined) return null;
  return {
    open: o.open as boolean,
    phase: o.phase as PhaseName,
    instance: o.instance,
    mode: o.mode as Mode,
    arrangeGen: o.arrangeGen,
    canArrange: o.canArrange as boolean,
    fit: o.fit as boolean,
    parked: o.parked as boolean,
    error: (o.error as string | null) ?? null,
    visit,
  };
}

/** This window's number, from `avatar.html?instance=<n>`; 0 without one. */
export function pageInstance(search: string): number {
  const n = Number(new URLSearchParams(search).get("instance"));
  return Number.isInteger(n) && n > 0 ? n : 0;
}

// The commands' arguments, built in one place so the wire-contract test
// checks exactly what is sent.
export const handshakeArgs = (instance: number, stage: HandshakeStage) => ({ instance, stage });
export const beatArgs = (instance: number, gen: number) => ({ instance, gen });
export const modeArgs = (mode: ModeRequest) => ({ mode });
export const vrmArgs = () => ({});
export const visitArgs = (instance: number, card: string) => ({ instance, card });
export const presenceArgs = (instance: number, gen: number, shown: boolean) => ({ instance, gen, shown });
export const visitHomeArgs = (instance: number, gen: number) => ({ instance, gen });
export const placedArgs = (instance: number, card: string) => ({ instance, card });
export const rendererArgs = (line: string) => ({ line });

export async function sendHandshake(instance: number, stage: HandshakeStage): Promise<void> {
  try {
    await invoke(HANDSHAKE_CMD, handshakeArgs(instance, stage));
  } catch (e) {
    console.warn(`avatar: ${HANDSHAKE_CMD}(${stage}) failed`, e);
  }
}

export async function sendBeat(instance: number, gen: number): Promise<void> {
  try {
    await invoke(BEAT_CMD, beatArgs(instance, gen));
  } catch (e) {
    console.warn(`avatar: ${BEAT_CMD} failed`, e);
  }
}

export async function requestLock(): Promise<void> {
  try {
    await invoke(MODE_CMD, modeArgs("locked"));
  } catch (e) {
    console.warn(`avatar: ${MODE_CMD}(locked) failed`, e);
  }
}

/** May he go to `card`? Null if so (the status says how it goes), else
 * why not, as the tour says it (visit.rs's `Refused`; its words are in the
 * shell's log). */
export async function askVisit(instance: number, card: string): Promise<Why | null> {
  try {
    await invoke(VISIT_CMD, visitArgs(instance, card));
    return null;
  } catch (e) {
    return asWhy((e as { why?: unknown } | null | undefined)?.why) ?? "other";
  }
}

/** What he put on `card` shows there: the shell rings it if it is on show.
 * Whether a window hides it instead; not when that can't be known. */
export async function sendPlaced(instance: number, card: string): Promise<boolean> {
  try {
    return (await invoke(PLACED_CMD, placedArgs(instance, card))) === true;
  } catch (e) {
    console.warn(`avatar: ${PLACED_CMD}(${card}) failed`, e);
    return false;
  }
}

export async function sendPresence(instance: number, gen: number, shown: boolean): Promise<void> {
  try {
    await invoke(PRESENCE_CMD, presenceArgs(instance, gen, shown));
  } catch (e) {
    console.warn(`avatar: ${PRESENCE_CMD}(${shown}) failed`, e);
  }
}

export async function sendVisitHome(instance: number, gen: number): Promise<void> {
  try {
    await invoke(VISIT_HOME_CMD, visitHomeArgs(instance, gen));
  } catch (e) {
    console.warn(`avatar: ${VISIT_HOME_CMD} failed`, e);
  }
}

export async function sendRenderer(line: string): Promise<void> {
  try {
    await invoke(RENDERER_CMD, rendererArgs(line));
  } catch (e) {
    console.warn(`avatar: ${RENDERER_CMD} failed`, e);
  }
}

/** What `make` draws him with. A PC may have none to give (WebGL off or
 * blocked, its driver broken): the page can't go on, so the shell is told,
 * closes the window at once, and has Settings say why. */
export function drawnWith<T>(instance: number, make: () => T): T {
  try {
    return make();
  } catch (e) {
    void sendRenderer(`none: ${e instanceof Error ? e.message : String(e)}`);
    void sendHandshake(instance, "noGraphics");
    throw e;
  }
}

/** The owner's own model as raw bytes; rejects when there is none. */
export function fetchOwnersModel(): Promise<ArrayBuffer> {
  return invoke<ArrayBuffer>(VRM_CMD, vrmArgs());
}

/** After every load: what the page wears now (the owner's model, his own
 * body, or the placeholder; wear.ts), and why one before it was passed
 * over. The shell keeps it for the control window. */
export const LOADED_CMD = "avatar_loaded";
export const WEARINGS = ["export", "fritz", "placeholder"] as const;
export type Wearing = (typeof WEARINGS)[number];
export const loadedArgs = (wearing: Wearing, error: string | null) => ({ wearing, error });
export async function reportLoaded(wearing: Wearing, error: string | null): Promise<void> {
  try {
    await invoke(LOADED_CMD, loadedArgs(wearing, error));
  } catch (e) {
    console.error("avatar: couldn't tell the shell which model loaded", e);
  }
}

/** What a failed `avatar_vrm` means: "none" is no file there (not an
 * error, he just wears his own body); anything else is why the file
 * couldn't be had (too large, unreadable). */
export function vrmFetchError(e: unknown): string | null {
  const text = typeof e === "string" ? e : e instanceof Error ? e.message : String(e);
  return text === "none" ? null : text;
}
