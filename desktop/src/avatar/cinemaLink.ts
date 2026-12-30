/**
 * How the cinema stands, told to a brain on this PC (plan 29, C24): the shell
 * runs it and its door, and this page has the line to him. The shell says only
 * that there is something new (`cinema:here`), as any window may hear that;
 * this page alone may ask what (`cinema_here`), since the word that he and the
 * cinema know each other by is in it. It is never kept here or logged.
 *
 * He is told once he welcomes this desk, and whenever something of it changes:
 * the newest, one at a time.
 */
import { invoke } from "@tauri-apps/api/core";
import type { CinemaSaid, CompanionClient } from "../shared/companion";
import { CINEMA_DOOR_VALUES } from "../shared/protocol";

export const CINEMA_HERE_EVENT = "cinema:here";
export const CINEMA_HERE_CMD = "cinema_here";

/** What the shell says of it, or null when it isn't that. */
export function parseCinemaSaid(v: unknown): CinemaSaid | null {
  if (typeof v !== "object" || v === null) return null;
  const o = v as Record<string, unknown>;
  if (Object.keys(o).sort().join() !== "address,disk,door,line,port,wants,why,word") return null;
  if (![o.word, o.address, o.wants, o.why].every((one) => typeof one === "string")) return null;
  if (!Number.isInteger(o.port) || ![o.line, o.disk].every((n) => n === null || Number.isInteger(n))) return null;
  return (CINEMA_DOOR_VALUES as readonly unknown[]).includes(o.door) ? (o as unknown as CinemaSaid) : null;
}

/** The page's part, on `client`: `told` is for the shell's word that there is
 * something new. */
export function linkCinema(
  client: Pick<CompanionClient, "cinema" | "takesCinema" | "on">,
  read: () => Promise<unknown> = () => invoke<unknown>(CINEMA_HERE_CMD),
): { told(): Promise<void>; stop(): void } {
  let asking = false;
  let again = false;
  const told = async (): Promise<void> => {
    again = true;
    if (asking) return;
    asking = true;
    while (again && client.takesCinema) {
      again = false;
      try {
        const said = parseCinemaSaid(await read());
        if (said === null) console.warn("avatar: what the shell said of the cinema didn't make sense");
        // What came meanwhile is newer.
        else if (!again) client.cinema(said);
      } catch (e) {
        console.warn(`avatar: ${CINEMA_HERE_CMD} failed`, e);
      }
    }
    asking = again = false;
  };
  return { told, stop: client.on("welcome", () => void told()) };
}
