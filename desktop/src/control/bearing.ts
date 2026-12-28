/**
 * How he stands, for his name bar at the top of Settings (plan 28, F18): the
 * ring round his tie, a line in the words Settings › Brain and the tray use,
 * and the one thing worth doing about it. Its drawing is FMark's, by the same
 * states as the tray's icon (tray.rs's `reach`): no tie while he is hidden, a
 * stroke through it while the microphone is off, an amber dot while his brain
 * is out of reach, though the tray waits ten seconds for that.
 */
import type { AvatarStatus } from "../avatar/status";
import type { LinkStatus } from "../shared/companion";
import type { Stands } from "../shared/FMark";
import { connectionLines } from "../shared/link";
import { standing } from "./view";

/** What his name bar's button does. */
export type Fitting = "ask" | "show" | "try" | "start" | "code" | "why" | "models";

export const FITTING: Record<Fitting, string> = {
  ask: "Ask him…",
  show: "Show him",
  try: "Try now",
  start: "Start it now",
  code: "Enter it",
  why: "See why",
  models: "See to it",
};

export interface Bearing {
  face: Stands;
  line: string;
  /** Something is wrong, and says so. */
  loud: boolean;
  fits: Fitting | null;
}

/** `mindless`: the brain Fritz runs is known to have no models to think with. */
export function bearing(link: LinkStatus | null, avatar: AvatarStatus | null, tokenPresent: boolean | null, muted: boolean, mindless = false): Bearing {
  const { title, tone } = connectionLines(link, avatar, tokenPresent, "");
  const hidden = avatar !== null && standing(avatar).offerShow;
  const face = (ring: Stands["ring"]): Stands => ({ ring, hidden, muted });
  const show = hidden ? "show" : null;
  if (tokenPresent === null || !link || !avatar) return { face: face("dotted"), line: title, loud: false, fits: null };
  if (tone === "bad" || tone === "warn") {
    const fits = tokenPresent === false || (link.host === null && link.reason === "token") ? "code"
      : link.host ? "start"
        : link.link === "refused" ? "why"
          : "try";
    return { face: face("broken"), line: title, loud: true, fits };
  }
  // His window is closed, or he is hidden: that is no trouble, and one press
  // brings him back.
  if (tone === "ok") {
    // Connected, as the tray says, but he can answer nothing.
    if (mindless) return { face: face("whole"), line: avatar.error ?? "He has no models yet", loud: false, fits: "models" };
    const duty = link.local ? "On duty, on this PC" : "On duty";
    const line = avatar.error ?? (hidden ? "On duty, out of sight" : muted ? `${duty}, microphone off` : duty);
    return { face: face("whole"), line, loud: false, fits: show ?? "ask" };
  }
  const closed = link.host === null && hidden && !avatar.parked;
  return { face: face(closed ? "whole" : "dotted"), line: title, loud: false, fits: show };
}
