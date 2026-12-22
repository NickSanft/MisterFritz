/**
 * Whether the owner is away (plan 22, R13): no key or mouse for a minute,
 * as the shell's cover watch reads it (cover.rs). Told to his window alone.
 * Meanwhile a reminder holds up, and those that come wait to be gathered
 * with it (reminders.ts).
 */
import { invoke } from "@tauri-apps/api/core";

/** `true` as the owner goes away, `false` as they come back. */
export const AWAY_EVENT = "avatar:away";
/** Whether they are away now, for a page that starts after the last event. */
export const AWAY_CMD = "avatar_away";

export function parseAway(v: unknown): boolean | null {
  return typeof v === "boolean" ? v : null;
}

/** Whether the owner is away, from the shell; not, if it can't say. */
export async function fetchAway(): Promise<boolean> {
  try {
    return parseAway(await invoke<unknown>(AWAY_CMD)) ?? false;
  } catch {
    return false;
  }
}
