/**
 * What the prompt says about whether he can be asked now: pure, so it is
 * tested without a window. The words are the control window's
 * (`connectionLines`), so both windows say the same; the dot's colour only
 * repeats them.
 */
import type { AvatarStatus } from "../avatar/status";
import { acceleratorToKeys } from "../divora/hotkeys";
import type { LinkStatus } from "../shared/companion";
import { HOST_TITLES, connectionLines } from "../shared/link";

export interface PromptStatus {
  /** `ok`: he can be asked now; `wait`: not yet; `bad`: not until
   * something changes. */
  tone: "ok" | "wait" | "bad";
  text: string;
  /** The gradient rule under the panel shows only while he can be asked. */
  rule: boolean;
  /** The brain he reaches runs on this PC: the LOCAL mark is true (R4). */
  local: boolean;
  /** The status is only that he is connected, which the dot and the rule
   * say too: with nothing typed, the keys are named in its place. */
  plain?: boolean;
  /** He can't be asked for a while, and the line says why over the ask
   * for a click (R4: the brain Fritz runs isn't running). */
  hold?: boolean;
}

/** The shell's own words when his window is closed (companion.rs's
 * `say_refusal`). */
export const WINDOW_CLOSED = "His window is closed: show him first.";
export const HIDDEN = "He's hidden: his answer waits until he's shown.";

/** What the line says while the shell decides. */
export const ASKING = "Asking him…";

/** The field's placeholder while the prompt waits for a click: Windows
 * kept the keyboard where it was after a gesture on him. */
export const WAITING_PLACEHOLDER = "Click here to type…";
/** The line while it waits, naming the prompt's key as Settings › Hotkeys
 * shows it (plan 22, R18), if one is bound: it takes the keyboard in too. */
export function waitingLine(key: string | null): string {
  if (key === null) return "Click once to type. Anywhere else closes it.";
  return `Click once to type, or press ${acceleratorToKeys(key).join("+")}. Anywhere else closes it.`;
}

/** How the prompt looks: asking for a click (it waits and hasn't the
 * keyboard), or ready to type. */
export type Face = "waiting" | "typing";

export function face(waiting: boolean, focused: boolean): Face {
  return waiting && !focused ? "waiting" : "typing";
}

/** The line under the field. */
export interface Line {
  text: string;
  /** A refusal: read out at once. */
  alert: boolean;
  /** The waiting line. */
  waiting: boolean;
}

/** What the line says: a refusal first, then the question being asked, then
 * (waiting for a click) the ask for one, with the prompt's `key`, unless he
 * can't be asked anyway, when the status says why; else the status. */
export function lineFor(status: PromptStatus, refusal: string | null, asking: boolean, f: Face, key: string | null = null): Line {
  if (refusal !== null) return { text: refusal, alert: true, waiting: false };
  if (asking) return { text: ASKING, alert: false, waiting: false };
  if (f === "waiting" && status.tone !== "bad" && status.hold !== true) return { text: waitingLine(key), alert: false, waiting: true };
  return { text: status.text, alert: false, waiting: false };
}

/** The field's keys (keys.ts), for the line while nothing is typed (plan 22,
 * R7); ↑'s only once there is a question for it to bring back. */
export function keysLine(last: boolean): string {
  return ["Enter asks", "Shift+Enter new line", ...(last ? ["↑ last question"] : [])].join(" · ");
}

/** Whether the line names the keys: nothing typed, and nothing else to say. */
export function namesKeys(status: PromptStatus, refusal: string | null, asking: boolean, f: Face, empty: boolean): boolean {
  return empty && status.plain === true && refusal === null && !asking && f === "typing";
}

export function status(link: LinkStatus | null, avatar: AvatarStatus | null): PromptStatus {
  const local = link?.local === true;
  if (avatar && (!avatar.open || avatar.phase === "closed" || avatar.phase === "closing")) {
    return { tone: "bad", text: WINDOW_CLOSED, rule: false, local };
  }
  // The brain Fritz runs, while it isn't running: amber while it will
  // answer by itself, red once it has failed (R4).
  if (link?.host) return { tone: link.host === "failed" ? "bad" : "wait", text: HOST_TITLES[link.host], rule: false, local, hold: true };
  // With no token there is nothing to connect with, so the link says
  // unconfigured: the shell's first answer, and the page's report.
  const tokenPresent = link === null ? null : link.link !== "unconfigured";
  const { title } = connectionLines(link, avatar, tokenPresent, "");
  if (link === null || link.link === "connecting") return { tone: "wait", text: title, rule: false, local };
  if (link.link === "online") {
    const plain = avatar?.parked !== true;
    return { tone: "ok", text: plain ? title : HIDDEN, rule: true, local, ...(plain ? { plain } : {}) };
  }
  return { tone: "bad", text: title, rule: false, local };
}
