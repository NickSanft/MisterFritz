/**
 * The brain's link as every window reads it: the avatar's page reports it,
 * the shell keeps it and tells every window (`companion:status`), and each
 * page reads it strictly and says it in the same words.
 */
import type { AvatarStatus } from "../avatar/status";
import { HOST_WORDS, type HostWord, type Link, type LinkStatus, type Reason } from "./companion";
import { CAP_VALUES, type Cap } from "./protocol";

/** The avatar's page reported the brain's link (a `LinkStatus`). */
export const COMPANION_STATUS_EVENT = "companion:status";

function obj(v: unknown): Record<string, unknown> | null {
  return typeof v === "object" && v !== null && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
}

export const LINKS: readonly Link[] = ["unconfigured", "connecting", "online", "offline", "refused"];
export const REASONS: readonly Reason[] = ["token", "version", "hello", "full", "quiet", "unreachable", null];

/** The link as the avatar's page reported it, or null when it isn't one. */
export function parseCompanionStatus(v: unknown): LinkStatus | null {
  const o = obj(v);
  if (!o) return null;
  if (!LINKS.includes(o.link as Link) || !REASONS.includes(o.reason as Reason)) return null;
  if (o.retryIn !== null && !(typeof o.retryIn === "number" && Number.isInteger(o.retryIn) && o.retryIn >= 0)) return null;
  for (const k of ["identity", "displayName", "threadId"]) {
    if (o[k] !== null && typeof o[k] !== "string") return null;
  }
  // What the brain can take: the protocol's caps, as the shell keeps them.
  const caps = o.serverCaps;
  if (!Array.isArray(caps) || !caps.every((c) => CAP_VALUES.includes(c as Cap))) return null;
  // The shell's own word on where the brain is and how the one Fritz runs
  // stands (R4).
  if (o.local !== undefined && typeof o.local !== "boolean") return null;
  if (o.host !== undefined && o.host !== null && !HOST_WORDS.includes(o.host as HostWord)) return null;
  return {
    link: o.link as Link,
    reason: o.reason as Reason,
    retryIn: o.retryIn as number | null,
    identity: o.identity as string | null,
    displayName: o.displayName as string | null,
    threadId: o.threadId as string | null,
    serverCaps: [...(caps as Cap[])],
    local: o.local === true,
    host: (o.host ?? null) as HostWord | null,
  };
}

/** How the brain Fritz runs stands while it isn't running, as Settings ›
 * Brain heads it (tray.rs's `host_title`; the fixture's linkTitleSamples
 * hold both to them). */
export const HOST_TITLES: Record<HostWord, string> = {
  starting: "His brain is starting…",
  stopping: "His brain is stopping…",
  waiting: "His brain stopped",
  failed: "His brain isn't running",
};

const HOST_DETAILS: Record<HostWord, string> = {
  starting: "Fritz has started it; it answers in a minute or so.",
  stopping: "Fritz starts it again once it has stopped.",
  waiting: "Fritz starts it again in a moment.",
  failed: "Fritz doesn't start it again until it is restarted; his log says why.",
};

/** The brain Fritz runs, with only the link's word for it (Settings ›
 * Brain says more: control/view.ts's `hostLines`). */
export function hostWords(h: HostWord): ConnectionLines {
  return { title: HOST_TITLES[h], detail: HOST_DETAILS[h], tone: h === "failed" ? "bad" : h === "waiting" ? "warn" : "quiet" };
}

/** The pillar: LOCAL only when the brain he reaches runs on this PC
 * (plan 22, R4); no account either way. */
export function localMark(local: boolean): string {
  return local ? "LOCAL · NO ACCOUNT" : "NO ACCOUNT";
}

export interface ConnectionLines {
  title: string;
  detail: string;
  /** `bad` when the brain refused him (he won't try again by himself),
   * `warn` while he keeps trying. */
  tone: "ok" | "warn" | "bad" | "quiet";
}

/** Whether he connects, from what the avatar's page last reported. `url`
 * is the brain's address in the settings; `tokenPresent` is null until the
 * shell has said. A brain Fritz runs (`hosted`) has nothing of these for
 * the owner to look up. */
export function connectionLines(
  s: LinkStatus | null,
  avatar: AvatarStatus | null,
  tokenPresent: boolean | null,
  url: string,
  hosted = false,
): ConnectionLines {
  if (tokenPresent === false) {
    return {
      title: "He needs his brain's access code",
      detail: "Paste it above, then press Connect.",
      tone: "warn",
    };
  }
  if (tokenPresent === null || !s) return { title: "Asking how he's connected…", detail: "", tone: "quiet" };
  // The brain Fritz runs speaks first while it isn't running, as it heads
  // Settings › Brain (R4).
  if (s.host) return hostWords(s.host);
  // His page holds the connection: with his window closed there is none.
  if (avatar && (!avatar.open || avatar.phase === "closed" || avatar.phase === "closing")) {
    return { title: "His window is closed", detail: avatar.error ?? "Show him and he'll connect to his brain.", tone: "quiet" };
  }
  const wait = s.retryIn === null ? "Trying again now." : `Trying again in ${s.retryIn} s.`;
  switch (s.link) {
    case "unconfigured":
    case "connecting":
      return { title: "Connecting…", detail: `To his brain at ${url}.`, tone: "quiet" };
    case "online":
      return { title: "Connected", detail: `To his brain at ${url}.`, tone: "ok" };
    case "offline":
      if (s.reason === "full") {
        return {
          title: "His brain has all the desks it allows",
          detail: `As many as it takes are connected to it already${hosted ? "." : ": Advanced, below, says what sets how many."} ${wait}`,
          tone: "warn",
        };
      }
      if (s.reason === "quiet") {
        return { title: "His brain stopped answering", detail: `At ${url}. ${wait}`, tone: "warn" };
      }
      // A socket that never opened can't say whether the brain is down or
      // its /companion route is off.
      return {
        title: "Can't reach his brain",
        detail: hosted
          ? `Nothing answers at ${url}. ${wait}`
          : `Nothing answers at ${url}: is the brain running, and set to let desks in? Advanced, below, says what lets them in. ${wait}`,
        tone: "warn",
      };
    case "refused":
      if (s.reason === "token") {
        return {
          title: "His brain refused the access code",
          detail: "Copy COMPANION_TOKEN from the brain's .env again, paste it above, then press Connect.",
          tone: "bad",
        };
      }
      if (s.reason === "version") {
        return {
          title: "His brain speaks another version",
          detail: "Fritz and his brain need updating to the same release. Reconnect once they are.",
          tone: "bad",
        };
      }
      return {
        title: "His brain couldn't read his hello",
        detail: "The brain's log says why. Reconnect once it's mended.",
        tone: "bad",
      };
  }
}
