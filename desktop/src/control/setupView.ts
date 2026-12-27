/**
 * What is said of setting up a brain Fritz runs, in the first run's steps
 * and in Settings › Brain, About you, Documents & data and Discord
 * (sections/Models.tsx, Discord.tsx, You.tsx, BringOver.tsx and
 * HisSetup.tsx draw it): pure, so it is tested without a window.
 */
import {
  EYES, MINDS, MIND_NEEDS, MIND_SEES, hasMind, mindNow, needs, type Bot, type BringStatus, type Found, type Mind, type OllamaMemory, type Place,
  type SetupModels, type SetupOllama, type SetupStatus,
} from "./setup";
import type { ConnectionLines } from "./view";

/** Bytes as a download is spoken of: "13.8 GB", "670 MB". */
export function bytesSaid(bytes: number): string {
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.ceil(bytes / 1e6)} MB`;
}

/** What a card has, as it is sold: one of 16 GB says a little less of
 * itself. */
const gigabytes = (card: SetupStatus["card"]): number => Math.round((card?.memory ?? 0) / 2 ** 30);

/** The graphics card he would think on. */
export function cardLine(card: SetupStatus["card"]): string {
  if (!card) return "No graphics card was found here, so he'd think slowly.";
  const gb = gigabytes(card);
  return gb >= 1 ? `Your ${card.name} has ${gb} GB.` : `Your ${card.name} has no memory of its own, so he'd think slowly.`;
}

/** What he thinks with, by each choice. */
/** Each named for the models it is: "Both" read as Gemma 4 and gpt-oss,
 * the two before it (plan 22, R35). */
export const MIND_LABEL: Record<Mind, string> = { gemma: "Gemma 4", large: "gpt-oss", both: "gpt-oss + llama3.2", small: "llama3.2" };
const MIND_SAYS: Record<Mind, string> = {
  gemma: "Gemma 4 does all his thinking, quick and sure: him at his best.",
  large: "gpt-oss does all his thinking, slower than Gemma 4 and less sure of his tools.",
  both: "gpt-oss thinks, and llama3.2 does what is quick, with room for both at once.",
  small: "llama3.2 is small and quick, but he is noticeably less able with it.",
};
/** What each wants of a card, in GB. llama3.2 wants none, and suits a card
 * only where it is the one advised for it. */
const MIND_GB: Record<Mind, number> = { gemma: 12, large: 16, both: 24, small: 0 };

export function mindLine(status: SetupStatus, mind: Mind): string {
  const [gb, wants] = [gigabytes(status.card), MIND_GB[mind]];
  const suits = wants ? gb >= wants : mind === status.advised && gb >= 1;
  const more = suits ? "It suits this card." : wants ? `It wants a card with ${wants} GB.` : "";
  return [cardLine(status.card), MIND_SAYS[mind], more].filter(Boolean).join(" ");
}

/** The choice a list of models was got for, or null when it is none's. */
export function mindOf(names: readonly string[]): Mind | null {
  const thinking = names.filter((n) => n !== EYES).join();
  return MINDS.find((m) => MIND_NEEDS[m].join() === thinking) ?? null;
}

/** Whether his settings have llava look for a mind that sees for itself, as
 * setup once wrote down for everybody. Getting that mind ready anew has it
 * look (the shell's get_models). */
const oldEyes = (status: SetupStatus, mind: Mind): boolean => status.eyes === EYES && MIND_SEES.includes(mind);

/** The row on what looks at his pictures; null where llava is to be fetched
 * for that, or not, as his owner likes. */
export function sightRow(
  status: SetupStatus, ollama: SetupOllama | null, mind: Mind, running: boolean,
): { title: string; detail: string; ok: boolean } | null {
  const here = (name: string) => ollama?.models.find((m) => m.name === name)?.ready === true;
  const title = "He can look at pictures";
  const its = MIND_LABEL[mind];
  if (status.eyes !== null && status.eyes !== EYES) {
    return { title, detail: `With ${status.eyes}, as his settings say.`, ok: here(status.eyes) };
  }
  if (oldEyes(status, mind)) {
    const soon = running ? `${its} will, once these are ready.` : `The button below has ${its} do it, which reads them far better.`;
    // Without llava there, he sees nothing.
    return ollama && !here(EYES)
      ? { title: "He can't look at pictures", detail: `His settings have llava do it, which isn't here. ${soon}`, ok: false }
      : { title, detail: `His settings still have llava do it. ${soon}`, ok: false };
  }
  if (MIND_SEES.includes(mind)) {
    return { title, detail: `${its} does that as well, with nothing more to download.`, ok: MIND_NEEDS[mind].every(here) };
  }
  return here(EYES) ? { title, detail: "With llava, which is here already.", ok: true } : null;
}

/** What there is to get for a choice: the bytes, and whether each is ready;
 * null before Ollama has said. */
export function toGet(ollama: SetupOllama | null, names: readonly string[]): { bytes: number; ready: boolean } | null {
  if (!ollama) return null;
  const its = ollama.models.filter((m) => names.includes(m.name));
  return { bytes: its.reduce((sum, m) => sum + m.download, 0), ready: its.length === names.length && its.every((m) => m.ready) };
}

/** The row his models are got by: what it says, how far a download is (0 to
 * 1, or null with nothing to count), and what its button does, if anything. */
export interface FetchRow extends ConnectionLines {
  share: number | null;
  act: "get" | "stop" | null;
  label: string;
  /** What went wrong, said as an alert in place of the detail. */
  alert: string | null;
}

export function fetchRow(status: SetupStatus, models: SetupModels, ollama: SetupOllama | null, mind: Mind, pictures: boolean): FetchRow {
  const row = (title: string, detail: string, tone: FetchRow["tone"], act: FetchRow["act"], label: string, more: Partial<FetchRow> = {}): FetchRow =>
    ({ title, detail, tone, act, label, share: null, alert: null, ...more });
  if (models.running) {
    const at = models.model === null ? 0 : models.names.indexOf(models.model) + 1;
    const title = at > 0 ? `Fetching ${models.model}, ${at} of ${models.names.length}` : "Fetching his models";
    const { done, total } = models;
    if (models.doing === "downloading" && done !== null && total) {
      const share = Math.min(done / total, 1);
      return row(title, `${bytesSaid(done)} of ${bytesSaid(total)} (${Math.floor(share * 100)}%).`, "quiet", "stop", "Stop", { share });
    }
    const doing: Record<string, string> = {
      checking: "Checking what was downloaded, which can take a few minutes.",
      making: "Setting it up for him.",
    };
    return row(title, doing[models.doing ?? ""] ?? "Asking Ollama for it.", "quiet", "stop", "Stop");
  }
  const names = needs(mind, pictures);
  const get = toGet(ollama, names);
  // What was last asked for says something of this choice only.
  const same = models.names.join() === names.join();
  if (status.mind === mind && !oldEyes(status, mind) && (get?.ready || (same && models.finished))) {
    return row("He has his models", "They are all here, and he thinks with them.", "ok", null, "Ready");
  }
  const size = get && get.bytes > 0 ? `${bytesSaid(get.bytes)} to download.` : "";
  if (same && models.failed) {
    return row("His models didn't all come", "", "bad", "get", "Try again", { alert: models.failed.say });
  }
  if (same && models.names.length > 0 && !models.finished) {
    return row("Stopped", `${size} It goes on from what it has, unless Ollama restarts first.`.trim(), "warn", "get", "Go on");
  }
  // His settings name others, which these would take the place of.
  const instead = status.own ? ` He would think with ${MIND_LABEL[mind]} then, not with ${status.own}.` : "";
  if (get && get.bytes === 0) return row("They are here already", `Nothing to download: he only has to be told.${instead}`, "quiet", "get", "Use these");
  return row("Fetch them", `${size}${instead}`.trim(), "quiet", "get", "Download");
}

/** What Ollama may hold of this PC's memory (plan 26, E1). The figures are
 * plan 26's: ten messages to Gemma 4, before and after. */
export const SPARING = "Keep Ollama's memory use down";
const SPARING_SAYS =
  "Ollama keeps old prompts in this PC's memory. With Gemma 4 that came to 9 GB, or 6 with this on, and he was as quick. It is for every program that uses Ollama, not only him.";
const SPARING_WHEN = "Ollama reads it as it starts: after a change, quit it by its icon near the clock and start it again.";
/** Quit half way through a download, it begins that anew. */
const SPARING_LATER =
  "Ollama reads it as it starts: once his models are all here, quit it by its icon near the clock and start it again. Before that, what it has of them half downloaded would be lost.";

/** Whether some of his models are half here: on their way, or stopped or
 * failed on it. */
export const halfHere = (m: SetupModels | null): boolean => m !== null && (m.running || (m.names.length > 0 && !m.finished));

/** The row on it: `can` where there is something for Fritz to change, and
 * `on` while he has one set, as turning it off is what takes that away.
 * `half`: some of his models are half here. */
export function sparingRow(m: OllamaMemory, half = false): { title: string; detail: string; can: boolean; on: boolean } {
  const set = m.theirs.map((v) => `${v.name} is ${v.value}`).join(", and ");
  if (m.on && !m.his) return { title: "Ollama's memory use is set already", detail: `${set}. Fritz didn't set that, so he leaves it alone.`, can: false, on: true };
  const gone = m.his && !m.on && "One of its two settings has been taken away since: turn this off and on to have both.";
  const detail = [SPARING_SAYS, set && `${set} already, and stays so.`, gone, half ? SPARING_LATER : SPARING_WHEN].filter(Boolean).join(" ");
  return { title: SPARING, detail, can: true, on: m.on || m.his };
}

/** A Discord account's number, as Copy User ID gives it: the shell's
 * setup::is_discord_id. */
export const isDiscordId = (id: string): boolean => /^[0-9]{15,20}$/.test(id);

/** What becomes of all he learned at this desk once the account `id` is his
 * owner's, as `before` was: it goes along the first time, and only then. */
export function learnedLine(before: string | null, id: string): string {
  if (!before) return "What he learned of you at this desk goes to that account.";
  return before === id ? "" : `What he has learned so far stays with the account before it, ${before}.`;
}

/** Who his owner is on Discord, once a bot is kept. */
export function ownerLine(owner: string | null, bot: Bot | null): string {
  if (!owner) return "His settings name somebody who isn't a Discord account.";
  const who = bot?.owner?.id === owner ? bot.owner.name : `The account ${owner}`;
  return `${who}. He knows you there and at this desk as one person.`;
}

/** Where a place is, for one with no name. */
export const placeName = (p: Place): string => p.name || `${p.latitude}, ${p.longitude}`;

/** Time zones by the part of the world their names begin with, each with
 * what it is called there: "Argentina, Buenos Aires" in America. */
export function zonesByRegion(zones: readonly string[]): { region: string; zones: { name: string; label: string }[] }[] {
  const regions = new Map<string, { name: string; label: string }[]>();
  for (const name of zones) {
    const [region, ...rest] = name.split("/");
    const [of, label] = rest.length > 0 ? [region, rest.join(", ").replaceAll("_", " ")] : ["Other", name];
    regions.set(of, [...(regions.get(of) ?? []), { name, label }]);
  }
  return [...regions].map(([region, its]) => ({ region, zones: its }));
}

const many = (n: number, what: string): string => `${n.toLocaleString("en")} ${what}${n === 1 ? "" : "s"}`;

/** What is in the folder he was run from before. */
export function foundLine(f: Found): string {
  const last = new Intl.DateTimeFormat("en", { dateStyle: "long" }).format(new Date(f.used * 1000));
  return [
    `${f.folder}: ${many(f.conversations, "conversation")} and ${many(f.documents, "document")}, ${bytesSaid(f.bytes)} in all, last used on ${last}.`,
    f.discord ? "His Discord bot comes too." : "",
    f.missed.length > 0 ? `Some of it is otherwise here: ${f.missed.join(" ")}` : "",
    f.running ? "He is running from there now: stop him there first." : "",
  ].filter(Boolean).join(" ");
}

/** The row to choose that folder by. */
export function bringLine(s: BringStatus | null): { title: string; detail: string } {
  if (s?.brought) {
    return {
      title: "He is brought over",
      detail: "He starts again with it. What he knew here before is set aside in his folder, under backups.",
    };
  }
  return {
    title: "Bring over what he knows",
    detail: "Choose the folder you ran him from, the one with his fritz.db in it: his memories, his conversations, his documents, his settings and his Discord bot come from there. It is left as it is.",
  };
}

/** How far it is, or what it does. */
export function bringingLine(s: BringStatus): { title: string; detail: string; share: number | null } {
  if (!s.bringing) {
    return {
      title: "Bring him over",
      detail: "What he knows here now is set aside, and he starts again with this. Don't start the other one after that: both would answer you, and both would send your reminders.",
      share: null,
    };
  }
  const { done, total } = s.bringing;
  const share = total > 0 ? Math.min(done / total, 1) : 0;
  return { title: "Bringing him over", detail: `${bytesSaid(done)} of ${bytesSaid(total)} (${Math.floor(share * 100)}%).`, share };
}

/** In Settings › Brain, before it is opened: what he thinks with. */
export function modelsLine(status: SetupStatus, models: SetupModels | null, ollama: SetupOllama | null): string {
  const now = {
    gemma: "He thinks with Gemma 4.",
    large: "He thinks with gpt-oss.",
    both: "He thinks with gpt-oss, and llama3.2 does what is quick.",
    small: "He thinks with llama3.2.",
  };
  const none = status.own ? `He thinks with ${status.own}, as his settings say.` : "None were fetched for him here. Without any, he can't answer.";
  const its = mindNow(status, ollama);
  const mind = its ? now[its] : none;
  const his = status.mind && oldEyes(status, status.mind) ? `${mind} llava still looks at his pictures: Change has ${MIND_LABEL[status.mind]} do it.` : mind;
  return models?.running ? `${his} ${hasMind(status, ollama) ? "More" : "Some"} are coming.` : his;
}

/** And whether he is on Discord. */
export function discordLine(status: SetupStatus): string {
  if (status.token === "unreadable") return "His bot's token can't be read any more: paste it again.";
  if (status.token === "no") return "He isn't there. With a bot of his own, he can be.";
  return status.bot ? `His bot there is ${status.bot.bot}.` : "He has a bot there.";
}
