/**
 * The pictures he conjures, kept (plan 22, R33): a turn's `done.images`
 * handed to the shell, which saves them in Pictures › Mister Fritz
 * (pictures.rs) and turns on his menu's *Open his last picture*. His
 * bubble's note says how many were kept, and where.
 */
import { invoke } from "@tauri-apps/api/core";

/** The shell's command: `stamp` names the files, `images` are the brain's
 * data: URLs. */
export const PICTURES_CMD = "avatar_pictures";

/** The most of a turn's the shell keeps (pictures.rs `MOST`): no more are
 * sent, as each may be megabytes. */
export const MOST_KEPT = 8;

/** Where they go, as his note says it. */
export const PICTURES_PLACE = "Pictures › Mister Fritz";

/** The local time `at`, as the files are named by: "2026-12-22 15.04.05". */
export function stampOf(at: Date): string {
  const two = (n: number) => String(n).padStart(2, "0");
  return `${at.getFullYear()}-${two(at.getMonth() + 1)}-${two(at.getDate())} ${two(at.getHours())}.${two(at.getMinutes())}.${two(at.getSeconds())}`;
}

/** How many of a turn's pictures the shell kept; none, if it can't say. */
export function parseKept(v: unknown): number {
  if (typeof v !== "object" || v === null) return 0;
  const kept = (v as { kept?: unknown }).kept;
  return typeof kept === "number" && Number.isInteger(kept) && kept >= 0 ? kept : 0;
}

/** A turn's pictures kept: how many; none, if the shell couldn't. */
export async function keepPictures(images: readonly string[], at: Date = new Date()): Promise<number> {
  if (images.length === 0) return 0;
  try {
    return parseKept(await invoke<unknown>(PICTURES_CMD, { stamp: stampOf(at), images: images.slice(0, MOST_KEPT) }));
  } catch (e) {
    console.warn("avatar: his pictures weren't kept", e);
    return 0;
  }
}
