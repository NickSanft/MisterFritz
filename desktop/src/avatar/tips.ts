/**
 * What he tells once (tips.rs): the ways to reach him, for something the
 * person did (plan 22, R7), a lone click on him, or Hide Fritz from his
 * menu; and that he is a newer version than he was (R31). The shell offers a
 * tip with the key it names, as bound; the page shows it in his bubble,
 * silently, unless something of his is there already, and says whether it
 * did.
 */
import { invoke } from "@tauri-apps/api/core";
import { winNamed } from "../shared/keys";
import whatsNew from "../shared/whats-new.json";

/** The shell's event, its payload an `Offer`. */
export const TIP_EVENT = "avatar:tip";
/** The page's answer, and its arguments' keys (wire.fixture.json). */
export const TIPPED_CMD = "avatar_tipped";
export const tippedArgs = (tip: TipName, shown: boolean) => ({ tip, shown });

export const TIPS = ["click", "hide", "updated"] as const;
export type TipName = (typeof TIPS)[number];

export interface Offer {
  tip: TipName;
  /** The key it names, as bound; null when none is. */
  key: string | null;
}

/** The shell's `payload`, or null for anything else. */
export function parseTip(payload: unknown): Offer | null {
  const o = payload as { tip?: unknown; key?: unknown } | null;
  if (typeof o !== "object" || o === null || !TIPS.includes(o.tip as TipName)) return null;
  return { tip: o.tip as TipName, key: typeof o.key === "string" && o.key !== "" ? o.key : null };
}

/** His words for it. */
export function tipWords({ tip, key }: Offer, news = whatsNew): string {
  if (tip === "updated") {
    // The note is the changelog's, which speaks of him: quoted.
    return `I am ${news.version} now, sir. New: “${news.notes[0]}” ${news.notes.length > 1 ? "The rest is" : "It is"} in Settings, under About.`;
  }
  const k = key === null ? null : winNamed(key);
  if (tip === "click") {
    return `Double-click me, sir,${k === null ? "" : ` or press ${k},`} to ask me something. A right-click brings my menu.`;
  }
  return k === null
    ? "Very good, sir. My icon by the clock brings me back."
    : `Very good, sir. ${k} brings me back, as does my icon by the clock.`;
}

/** What there is of his now. */
export interface Now {
  /** The turn shown is over. */
  ended: boolean;
  /** His voice, or his bubble, still going. */
  speaking: boolean;
  standing: boolean;
  touring: boolean;
  quiet: boolean;
  /** Hidden already: it would wait there for his return. */
  hidden: boolean;
}

/** Whether a tip may show: with nothing else of his there, and not while he
 * is to be quiet, or has gone. */
export const mayTip = (n: Now): boolean => n.ended && !n.speaking && !n.standing && !n.touring && !n.quiet && !n.hidden;

/** Tell the shell whether it showed. */
export async function sendTipped(tip: TipName, shown: boolean): Promise<void> {
  await invoke(TIPPED_CMD, tippedArgs(tip, shown));
}
