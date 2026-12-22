/**
 * What he said's side of the shell (plans/22-desktop-ux-research.md, R3):
 * the commands it calls and the entries that come back, read strictly. The
 * names are the shell's (src/avatar/wire.fixture.json holds both sides to
 * them).
 */
import { invoke } from "@tauri-apps/api/core";

/** The shell sends each entry it keeps to this window alone. */
export const KEPT_EVENT = "said:kept";

export const CMD = {
  now: "said_now",
  open: "said_open",
  close: "said_close",
} as const;

/** The argument objects, by the keys the shell's commands take. */
export const args = {
  open: (url: string) => ({ url }),
};

/** How many the shell keeps (`said::KEEP`): the page keeps no more. */
export const KEEP = 20;

export type Kind = "turn" | "note" | "reminder";
const KINDS: readonly Kind[] = ["turn", "note", "reminder"];

/** One entry, as the shell keeps it (`said::Kept`). */
export interface Entry {
  /** Numbered by the shell, from 1: later ones are larger. */
  n: number;
  /** When it was kept, in milliseconds since 1970. */
  at: number;
  kind: Kind;
  asked: string | null;
  reply: string;
  apology: string | null;
  notices: string[];
  cut: boolean;
  pictures: number;
}

const count = (v: unknown): v is number => typeof v === "number" && Number.isSafeInteger(v) && v >= 0;
const text = (v: unknown): v is string | null => v === null || typeof v === "string";

/** The shell's entry, or null when it isn't one. */
export function parseEntry(v: unknown): Entry | null {
  if (typeof v !== "object" || v === null || Array.isArray(v)) return null;
  const o = v as Record<string, unknown>;
  if (!count(o.n) || o.n < 1 || !count(o.at) || !count(o.pictures)) return null;
  if (!(KINDS as readonly unknown[]).includes(o.kind)) return null;
  if (!text(o.asked) || typeof o.reply !== "string" || !text(o.apology) || typeof o.cut !== "boolean") return null;
  if (!Array.isArray(o.notices) || !o.notices.every((s: unknown) => typeof s === "string")) return null;
  return {
    n: o.n,
    at: o.at,
    kind: o.kind as Kind,
    asked: o.asked,
    reply: o.reply,
    apology: o.apology,
    notices: [...(o.notices as string[])],
    cut: o.cut,
    pictures: o.pictures,
  };
}

/** `have` and `more` together, oldest first, each once, the last KEEP;
 * `have` itself when `more` brings nothing new. An entry never changes
 * once kept, so the one held stays: its row is never drawn again (a
 * screen reader would read the log again). Pure. */
export function merged(have: readonly Entry[], more: readonly Entry[]): readonly Entry[] {
  const by = new Map<number, Entry>(have.map((e) => [e.n, e]));
  const before = by.size;
  for (const e of more) if (!by.has(e.n)) by.set(e.n, e);
  if (by.size === before) return have;
  return [...by.values()].sort((a, b) => a.n - b.n).slice(-KEEP);
}

/** Every entry the shell keeps; one it can't read is left out. */
export async function now(call: typeof invoke = invoke): Promise<Entry[]> {
  const got = await call<unknown>(CMD.now, {});
  if (!Array.isArray(got)) return [];
  return got.map(parseEntry).filter((e): e is Entry => e !== null);
}

/** A link opens in the owner's browser: the shell opens only a web link
 * an entry it keeps holds. */
export async function openLink(url: string, call: typeof invoke = invoke): Promise<void> {
  await call(CMD.open, args.open(url));
}

/** The window hides, giving the keyboard back. */
export async function close(call: typeof invoke = invoke): Promise<void> {
  await call(CMD.close, {});
}
