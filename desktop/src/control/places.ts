/**
 * Where Settings can be gone to (plan 22, R10): its sections, by the plain
 * names their headings and the list down the side both take from here, and
 * the places within them a link or the tray lands on. "Settings › Voice",
 * said anywhere in the window, is found by `mentions` and drawn as a way
 * there (layout.tsx's `Linked`).
 */
import type { SigilName } from "../divora/sigils/Sigil";
import { SECTIONS, type AnchorId, type Spot, type SectionId } from "./api";

/** Each section's name, as its heading says it, and its sigil. */
export const NAMED: Record<SectionId, { name: string; sigil: SigilName }> = {
  fritz: { name: "Fritz", sigil: "butler" },
  hotkeys: { name: "Hotkeys", sigil: "keyboard" },
  voice: { name: "Voice", sigil: "speaking" },
  model: { name: "Model", sigil: "image" },
  brain: { name: "Brain", sigil: "link" },
  you: { name: "About you", sigil: "badge" },
  data: { name: "Documents & data", sigil: "folder" },
  appearance: { name: "Appearance", sigil: "eye" },
  layout: { name: "Layout", sigil: "screen" },
  discord: { name: "Discord", sigil: "chat" },
  google: { name: "Google", sigil: "inbox" },
  plex: { name: "Plex", sigil: "play" },
  diagnostics: { name: "Diagnostics", sigil: "search" },
  about: { name: "About", sigil: "info" },
};

/** The places within a section, by the words on the row there. */
export const WITHIN: Record<AnchorId, string> = {
  "fritz-tour": "Give a tour",
  "fritz-autostart": "Start with Windows",
  "about-updates": "Newer versions",
};

/** The list's groups: the page's sections, in the page's order. Each has a
 * sigil too, in the page's margin where it begins; Him, his own mark. */
export const GROUPS: readonly { name: string; sigil: SigilName | null; sections: readonly SectionId[] }[] = [
  { name: "Him", sigil: null, sections: ["fritz", "hotkeys", "voice", "model"] },
  { name: "His brain", sigil: "thinking", sections: ["brain", "you", "data"] },
  { name: "The desk", sigil: "desk", sections: ["appearance", "layout"] },
  { name: "Connections", sigil: "external", sections: ["discord", "google", "plex"] },
  { name: "The app", sigil: "settings", sections: ["diagnostics", "about"] },
];
/** The group a section begins, if it does. */
export const begins = (id: SectionId) => GROUPS.find((g) => g.sections[0] === id);

/** The sections only the brain Fritz runs has: one of the owner's own has
 * this in its .env and its folder, which aren't Fritz's to change. */
export const ONLY_HIS: readonly SectionId[] = ["data"];

/** The section a place is in, itself if it is one. */
export function sectionOf(at: Spot): SectionId {
  return at.split("-")[0] as SectionId;
}

/** Each place by how it is said after "Settings › ". */
const SAID = new Map<string, Spot>([
  ...SECTIONS.map((s): [string, Spot] => [NAMED[s].name, s]),
  ...(Object.entries(WITHIN) as [AnchorId, string][]).map(([a, name]): [string, Spot] => [`${NAMED[sectionOf(a)].name} › ${name}`, a]),
]);
/** The longest first, so a place within a section is never cut short. */
const MENTION = new RegExp(`Settings › (${[...SAID.keys()].sort((a, b) => b.length - a.length).join("|")})(?![\\w-])`, "g");

/** `text` in pieces: what it says, and the places in Settings it names. */
export function mentions(text: string): (string | { to: Spot; said: string })[] {
  const out: (string | { to: Spot; said: string })[] = [];
  let from = 0;
  for (const m of text.matchAll(MENTION)) {
    if (m.index > from) out.push(text.slice(from, m.index));
    out.push({ to: SAID.get(m[1])!, said: m[0] });
    from = m.index + m[0].length;
  }
  if (from < text.length) out.push(text.slice(from));
  return out;
}

/** Which section is being read: the last whose top has come within the
 * upper third of the view. Where there is little `left` to scroll the line
 * comes down with it, to the view's foot at the page's end, so that each of
 * the last ones has its turn however tall the window. `tops` are from the
 * view's own top, in the page's order. */
export function reading(tops: readonly number[], height: number, left: number): number {
  const line = Math.max(height / 3, height - left);
  let at = 0;
  tops.forEach((top, i) => {
    if (top <= line) at = i;
  });
  return at;
}
