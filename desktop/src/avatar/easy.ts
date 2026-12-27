/**
 * Whether a page is to go easy on the PC (plan 26, E6): Windows' energy saver
 * is on, or nobody has touched the PC for five minutes; and, for the study's
 * page alone, the PC is on battery (plan 28, F1). The shell says so (easy.rs)
 * to his page and to the study's, to each its own, and not why. He is then
 * drawn half as often while he has nothing to do (pace.ts), and the study
 * holds still (wallpaper/scene.ts).
 */
import { invoke } from "@tauri-apps/api/core";

/** `true` as he is to go easy, `false` as he needn't any more. */
export const EASY_EVENT = "power:easy";
/** Whether he is to now, for a page that starts after the last event. */
export const EASY_CMD = "power_easy";

export function parseEasy(v: unknown): boolean | null {
  return typeof v === "boolean" ? v : null;
}

/** Whether he is to go easy, from the shell; not, if it can't say. */
export async function fetchEasy(): Promise<boolean> {
  try {
    return parseEasy(await invoke<unknown>(EASY_CMD)) ?? false;
  } catch {
    return false;
  }
}
