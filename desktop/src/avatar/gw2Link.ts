/**
 * Settings › About you's Guild Wars 2 (plan 15 G8), the avatar page's part:
 * the page holds the brain's session, so the shell hands it each request
 * (`companion:gw2`: `{id, action, key?}`) and the page answers the shell
 * once (`companion_gw2_answer`) with the brain's `gw2_said`, or why there
 * is none:
 *
 * - `offline`, `not_private`, `bad`: not sent (the client's own refusal: a
 *   key goes only over a private link, see shared/companion.ts);
 * - `bad_frame`: the brain refused it as a frame, under its ask_id;
 * - `unsupported`: a refusal naming no frame while a request waited: a
 *   brain older than G8, which doesn't know the frame;
 * - `dropped`: the link went before the brain answered;
 * - `silent`: no answer within GW2_PAGE_WAIT_MS.
 *
 * The key is in this page only while it is sent: never kept, never logged
 * (a warning names the command, never the payload).
 *
 * There too, a new conversation (plan 27): `companion:afresh`, `{id}`, sent
 * on as an `afresh` and answered by the same command, with its
 * `afresh_said` or the same refusals. And Settings › Discord's banner of his
 * (plan 28): `companion:banner`, `{id, action}`, as a `banner`, with its
 * `banner_said`.
 */
import { invoke } from "@tauri-apps/api/core";
import type { CompanionClient, Gw2Sent } from "../shared/companion";
import { BANNER_ACTION_VALUES, GW2_ACTION_VALUES, type BannerAction, type Gw2Action } from "../shared/protocol";

export const GW2_EVENT = "companion:gw2";
export const AFRESH_EVENT = "companion:afresh";
export const BANNER_EVENT = "companion:banner";
export const GW2_ANSWER_CMD = "companion_gw2_answer";
/** How long the page waits for the brain: registering asks ArenaNet, up
 * to twice, at 15 seconds a read. The shell waits a little longer. */
export const GW2_PAGE_WAIT_MS = 70_000;

/** A request the shell hands over. */
export interface Gw2Ask {
  id: number;
  action: Gw2Action;
  key?: string;
}

export type Gw2Refusal = Exclude<Gw2Sent, "sent"> | "bad_frame" | "unsupported" | "dropped" | "silent";
/** What the page tells the shell: the brain's answer, or why there is none. */
export type Gw2Answer =
  | { text: string; enabled: boolean; held: boolean | null }
  | { text: string; done: boolean }
  | { text: string; up: boolean | null; picture: string }
  | { refused: Gw2Refusal };

const obj = (v: unknown): Record<string, unknown> | null =>
  typeof v === "object" && v !== null && !Array.isArray(v) ? (v as Record<string, unknown>) : null;

/** The number of what the shell hands over, or null when it has none. */
export function askNumber(v: unknown): number | null {
  const id = obj(v)?.id;
  return typeof id === "number" && Number.isSafeInteger(id) && id > 0 ? id : null;
}

/** A `companion:gw2`, or null when it isn't one. */
export function parseGw2Ask(v: unknown): Gw2Ask | null {
  const o = obj(v);
  const id = askNumber(v);
  if (!o || id === null) return null;
  if (!(GW2_ACTION_VALUES as readonly unknown[]).includes(o.action)) return null;
  const action = o.action as Gw2Action;
  if (action === "register") return typeof o.key === "string" ? { id, action, key: o.key } : null;
  return o.key === undefined || o.key === null ? { id, action } : null;
}

/** The brain's name for request `id`. */
export const askIdOf = (id: number): string => `gw2-${id}`;

export const answerArgs = (id: number, answer: Gw2Answer) => ({ id, answer });

/** Tell the shell what became of request `id`. */
export async function answerGw2(
  id: number,
  answer: Gw2Answer,
  call: (cmd: string, args: Record<string, unknown>) => Promise<unknown> = invoke,
): Promise<void> {
  try {
    await call(GW2_ANSWER_CMD, answerArgs(id, answer));
  } catch (e) {
    console.warn(`avatar: ${GW2_ANSWER_CMD} failed`, e);
  }
}

export interface Gw2Timers {
  set(cb: () => void, ms: number): unknown;
  clear(handle: unknown): void;
}

const browserTimers: Gw2Timers = {
  set: (cb, ms) => setTimeout(cb, ms),
  clear: (h) => clearTimeout(h as ReturnType<typeof setTimeout>),
};

/** What this brain may be too old for, the newest first: each question's name
 * begins so (the rest are the key's). */
const NEWER = ["banner-", "afresh-"] as const;

/** The page's part, on `client`: `ask`, `afresh` and `banner` take what the
 * shell handed over; `stop` lets go of the client's frames (and answers nothing
 * more). */
export function linkGw2(
  client: Pick<CompanionClient, "gw2" | "afresh" | "banner" | "on" | "onLink">,
  answer: (id: number, a: Gw2Answer) => Promise<void> = answerGw2,
  timers: Gw2Timers = browserTimers,
): { ask(payload: unknown): void; afresh(payload: unknown): void; banner(payload: unknown): void; stop(): void } {
  const waiting = new Map<string, { id: number; timer: unknown }>();

  const settle = (askId: string, a: Gw2Answer): void => {
    const entry = waiting.get(askId);
    if (!entry) return;
    waiting.delete(askId);
    timers.clear(entry.timer);
    void answer(entry.id, a);
  };
  const settleAll = (a: Gw2Answer): void => {
    for (const askId of [...waiting.keys()]) settle(askId, a);
  };

  /** Send request `id` on, once, and wait for its answer. */
  const put = (id: number, askId: string, send: () => Gw2Sent): void => {
    if (waiting.has(askId)) return;
    const sent = send();
    if (sent !== "sent") {
      void answer(id, { refused: sent });
      return;
    }
    waiting.set(askId, { id, timer: timers.set(() => settle(askId, { refused: "silent" }), GW2_PAGE_WAIT_MS) });
  };

  const unsubscribe = [
    client.on("gw2_said", (f) => settle(f.ask_id, { text: f.text, enabled: f.enabled, held: f.held })),
    client.on("afresh_said", (f) => settle(f.ask_id, { text: f.text, done: f.done })),
    client.on("banner_said", (f) => settle(f.ask_id, { text: f.text, up: f.up, picture: f.picture })),
    client.on("error", (f) => {
      if (f.code !== "bad_frame") return;
      if (f.turn_id !== null) return settle(f.turn_id, { refused: "bad_frame" });
      // Whichever this brain is too old for. With several waiting that is the
      // newest question: it may be at the others this moment.
      const asked = [...waiting.keys()];
      const newest = NEWER.map((kind) => asked.filter((askId) => askId.startsWith(kind))).find((of) => of.length > 0);
      for (const askId of newest ?? asked) settle(askId, { refused: "unsupported" });
    }),
    client.onLink((s) => {
      if (s.link !== "online") settleAll({ refused: "dropped" });
    }),
  ];

  return {
    ask(payload: unknown): void {
      const ask = parseGw2Ask(payload);
      if (ask === null) {
        // Unanswerable without its number; the shell's wait ends it.
        console.warn("avatar: a companion:gw2 that isn't one");
        return;
      }
      const askId = askIdOf(ask.id);
      put(ask.id, askId, () => client.gw2(askId, ask.action, ask.key));
    },
    afresh(payload: unknown): void {
      const id = askNumber(payload);
      if (id === null) {
        console.warn("avatar: a companion:afresh that isn't one");
        return;
      }
      const askId = `afresh-${id}`;
      put(id, askId, () => client.afresh(askId));
    },
    banner(payload: unknown): void {
      const id = askNumber(payload);
      const action = obj(payload)?.action as BannerAction;
      if (id === null || !BANNER_ACTION_VALUES.includes(action)) {
        console.warn("avatar: a companion:banner that isn't one");
        return;
      }
      const askId = `banner-${id}`;
      put(id, askId, () => client.banner(askId, action));
    },
    stop(): void {
      for (const off of unsubscribe) off();
      for (const entry of waiting.values()) timers.clear(entry.timer);
      waiting.clear();
    },
  };
}
