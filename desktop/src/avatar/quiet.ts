/**
 * Whether he is to be quiet (plan 22, R16): the owner asked for it from his
 * menu or the tray, or Windows says they are busy (the shell's quiet.rs,
 * which alone knows why; the tray's tooltip says). Told to his window, and to
 * the study scene, where nothing passes by then (study/moments.ts).
 * Meanwhile his reminders wait, to be gathered once it is over
 * (reminders.ts); he has no habits and goes to no card, though he answers
 * what he is asked; and a sign over his head says so.
 */
import { invoke } from "@tauri-apps/api/core";

/** `true` as his quiet begins, `false` as it ends. */
export const QUIET_EVENT = "avatar:quiet";
/** Whether he is to be quiet now, for a page that starts after the last
 * event. */
export const QUIET_CMD = "avatar_quiet";

export function parseQuiet(v: unknown): boolean | null {
  return typeof v === "boolean" ? v : null;
}

/** Whether he is to be quiet, from the shell; not, if it can't say. */
export async function fetchQuiet(): Promise<boolean> {
  try {
    return parseQuiet(await invoke<unknown>(QUIET_CMD)) ?? false;
  } catch {
    return false;
  }
}
