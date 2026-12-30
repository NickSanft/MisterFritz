/**
 * Setting him up, from the pages' side (plan 19, I4 and I5): what the shell's
 * setup.rs is asked and what it answers, read strictly, as api.ts does for
 * the rest. His bot's token goes to the shell and never comes back.
 */
import { invoke } from "@tauri-apps/api/core";

export const SETUP_CMD = {
  setupStatus: "setup_status",
  setupOllama: "setup_ollama",
  setupOllamaMemory: "setup_ollama_memory",
  setupModels: "setup_models",
  stopSetupModels: "stop_setup_models",
  checkDiscord: "check_discord",
  keepDiscord: "keep_discord",
  forgetDiscord: "forget_discord",
  openPage: "open_page",
  setupChoose: "setup_choose",
  findPlace: "find_place",
  openHisSettings: "open_his_settings",
  openHisPanel: "open_his_panel",
  openHisChat: "open_his_chat",
  brainAlreadyHere: "brain_already_here",
  bringStatus: "bring_status",
  lookToBring: "look_to_bring",
  bringOver: "bring_over",
} as const;

/** How far his models are, anew: each step, each bit of a download, and
 * the end. */
export const SETUP_MODELS_EVENT = "setup:models";
/** How bringing over what he knows goes, anew as it does, and its end. */
export const BRING_STATUS_EVENT = "bring:status";

/** What he thinks with: Gemma 4, its thinking off (the brain's own
 * default); gpt-oss; gpt-oss with llama3.2 for what is quick; or llama3.2
 * (the shell's setup::Mind). */
export const MINDS = ["gemma", "large", "both", "small"] as const;
export type Mind = (typeof MINDS)[number];

/** What each takes, in the order it is got. */
export const MIND_NEEDS: Record<Mind, readonly string[]> = {
  gemma: ["mxbai-embed-large", "gemma4-fritz"],
  large: ["mxbai-embed-large", "gpt-oss"],
  both: ["mxbai-embed-large", "llama3.2", "gpt-oss"],
  small: ["mxbai-embed-large", "llama3.2"],
};
/** Those that look at pictures themselves, with nothing more to get. */
export const MIND_SEES: readonly Mind[] = ["gemma"];
/** What he looks at pictures with otherwise, if he may. */
export const EYES = "llava";
export const needs = (mind: Mind, pictures: boolean): string[] =>
  [...MIND_NEEDS[mind], ...(pictures && !MIND_SEES.includes(mind) ? [EYES] : [])];

/** Whether he has a bot's token; "unreadable" is one Windows can't open,
 * to be pasted again. */
export const TOKENS = ["no", "yes", "unreadable"] as const;
export type TokenKept = (typeof TOKENS)[number];

/** The pages the shell opens in the owner's browser, by name. */
export const PAGES = [
  "ollama", "discordApplications", "discordInvite", "gw2Keys", "releases",
  "googleGuards", "googleOwnBrain", "googlePersonal", "googleStart", "googleAudience", "googleClients", "gmailApi", "calendarApi", "driveApi",
  "plexDownload",
  "duckDns",
] as const;
export type Page = (typeof PAGES)[number];

/** How warm it is said to be: with the wind in mph, or in km/h. */
export const UNITS = ["fahrenheit", "celsius"] as const;
export type Unit = (typeof UNITS)[number];

/** Somewhere his weather may be for. */
export interface Place {
  /** What it is called; empty when only where it is is known. */
  name: string;
  latitude: number;
  longitude: number;
}

/** Those of his settings that the pages change. */
export interface Choices {
  /** The zone he keeps time in; null for this PC's. */
  timeZone: string | null;
  /** Null for no weather. */
  place: Place | null;
  /** Null for a word in his settings that he wouldn't start with. */
  unit: Unit | null;
  /** He may look at a Guild Wars 2 account. */
  gw2: boolean;
  /** He looks at the owner's Plex server. */
  plex: boolean;
  /** He looks in the owner's documents for anyone who asks. */
  documents: boolean;
  /** The web chat is on. */
  chat: boolean;
}

/** One of them, as it is to be. */
export type Choice = { [K in keyof Choices]: Record<K, NonNullable<Choices[K]>> }[keyof Choices] | { timeZone: null } | { place: null };

/** What a Guild Wars 2 key has to allow for all he does with one
 * (gw2_store.py's; without the first, he takes none). */
export const GW2_PERMISSIONS = [
  "account", "characters", "inventories", "builds", "progression", "unlocks", "wallet", "tradingpost",
] as const;

/** Why a step couldn't be done: `why` for the page, `say` for the owner. */
export interface Failed {
  why: string;
  say: string;
}

export interface SetupModels {
  running: boolean;
  /** Those asked for, in the order they are got. */
  names: string[];
  /** The one at hand, and what is done about it. */
  model: string | null;
  doing: string | null;
  done: number | null;
  total: number | null;
  failed: Failed | null;
  finished: boolean;
}

/** Whether this PC has Ollama hold less of its memory for old prompts (the
 * shell's ollama_memory.rs): two settings of Ollama's own. */
export interface OllamaMemory {
  /** Both are set, by whomever. */
  on: boolean;
  /** Fritz set one or both, and can take away what he set. */
  his: boolean;
  /** Those somebody else set, which he leaves alone. */
  theirs: { name: string; value: string }[];
}

export interface SetupOllama {
  version: string;
  /** Each of his models: whether it is ready, and the bytes to get. */
  models: { name: string; ready: boolean; download: number }[];
  /** Null for an Ollama on another PC, and where Windows wouldn't say. */
  memory: OllamaMemory | null;
}

export interface Bot {
  bot: string;
  applicationId: string;
  /** Whose it is, a team's owner too; null when Discord doesn't say. */
  owner: { id: string; name: string } | null;
  /** Anyone can add it to a server of theirs: its Public Bot is on. */
  public: boolean;
}

export interface SetupStatus {
  /** The graphics card he would think on, and its bytes. */
  card: { name: string; memory: number } | null;
  /** What suits it. */
  advised: Mind;
  /** What he is set to think with; null until it is chosen, and for models
   * of the owner's own. */
  mind: Mind | null;
  /** The model his settings name to think with, where they name some of the
   * owner's own. */
  own: string | null;
  /** What his settings name to look at his pictures; null when that goes
   * with what he thinks with. */
  eyes: string | null;
  models: SetupModels;
  token: TokenKept;
  /** The bot he has, if Discord was last asked about that one. */
  bot: Bot | null;
  /** His owner's number on Discord. */
  owner: string | null;
  choices: Choices;
}

/** Which of the choices he thinks with. His brain takes Gemma 4 where his
 * settings name nothing, so that is his too if Ollama has it already. */
export function mindNow(s: SetupStatus, ollama: SetupOllama | null): Mind | null {
  const ready = (name: string) => ollama?.models.find((m) => m.name === name)?.ready === true;
  return s.mind ?? (s.own === null && MIND_NEEDS.gemma.every(ready) ? "gemma" : null);
}
/** Whether he has something to think with: one of the choices here, or
 * models of the owner's own. Not before the shell has said. */
export const hasMind = (s: SetupStatus | null, ollama: SetupOllama | null): boolean =>
  s !== null && (s.own !== null || mindNow(s, ollama) !== null);

/** What is in the folder the owner ran him from before (the shell's
 * bring::Found). */
export interface Found {
  folder: string;
  /** He is running from there now, and has to be stopped first. */
  running: boolean;
  conversations: number;
  documents: number;
  /** All there is to copy. */
  bytes: number;
  /** When he last kept something there, in seconds since 1970. */
  used: number;
  /** What he does otherwise here, in a sentence each. */
  missed: string[];
  /** He has a bot on Discord there. */
  discord: boolean;
}

export interface BringStatus {
  /** What is in the folder chosen last, until it is brought. */
  found: Found | null;
  /** He is being brought over: how far, in bytes. */
  bringing: { done: number; total: number } | null;
  /** Why the last look, or the last bringing, came to nothing. */
  failed: string | null;
  /** He was brought over since Fritz started. */
  brought: boolean;
}

type Read<T> = (v: unknown) => v is T;

const text: Read<string> = (v): v is string => typeof v === "string";
const flag: Read<boolean> = (v): v is boolean => typeof v === "boolean";
const count: Read<number> = (v): v is number => Number.isSafeInteger(v) && (v as number) >= 0;
const within = (most: number): Read<number> => (v): v is number => typeof v === "number" && Math.abs(v) <= most;
const oneOf = <T extends string>(all: readonly T[]): Read<T> => (v): v is T => (all as readonly unknown[]).includes(v);
const orNull = <T>(is: Read<T>): Read<T | null> => (v): v is T | null => v === null || is(v);
const listOf = <T>(is: Read<T>): Read<T[]> => (v): v is T[] => Array.isArray(v) && v.every(is);
/** An object of exactly these keys, each of its kind. */
const only = <T>(kinds: { [K in keyof T]-?: Read<T[K]> }): Read<T> => (v): v is T => {
  if (typeof v !== "object" || v === null || Array.isArray(v)) return false;
  const its = v as Record<string, unknown>;
  const keys = Object.keys(kinds);
  return Object.keys(its).length === keys.length
    && keys.every((k) => Object.hasOwn(its, k) && kinds[k as keyof T](its[k]));
};

const failed = only<Failed>({ why: text, say: text });
const models = only<SetupModels>({
  running: flag, names: listOf(text), model: orNull(text), doing: orNull(text),
  done: orNull(count), total: orNull(count), failed: orNull(failed), finished: flag,
});
const memory = only<OllamaMemory>({ on: flag, his: flag, theirs: listOf(only<OllamaMemory["theirs"][number]>({ name: text, value: text })) });
const ollama = only<SetupOllama>({
  version: text,
  models: listOf(only<SetupOllama["models"][number]>({ name: text, ready: flag, download: count })),
  memory: orNull(memory),
});
const bot = only<Bot>({
  bot: text, applicationId: text,
  owner: orNull(only<{ id: string; name: string }>({ id: text, name: text })), public: flag,
});
const place = only<Place>({ name: text, latitude: within(90), longitude: within(180) });
const choices = only<Choices>({ timeZone: orNull(text), place: orNull(place), unit: orNull(oneOf(UNITS)), gw2: flag, plex: flag, documents: flag, chat: flag });
const status = only<SetupStatus>({
  card: orNull(only<{ name: string; memory: number }>({ name: text, memory: count })),
  advised: oneOf(MINDS), mind: orNull(oneOf(MINDS)), own: orNull(text), eyes: orNull(text), models, token: oneOf(TOKENS), bot: orNull(bot), owner: orNull(text),
  choices,
});

const bring = only<BringStatus>({
  found: orNull(only<Found>({
    folder: text, running: flag, conversations: count, documents: count, bytes: count, used: count, missed: listOf(text), discord: flag,
  })),
  bringing: orNull(only<{ done: number; total: number }>({ done: count, total: count })), failed: orNull(text), brought: flag,
});

const parsed = <T>(is: Read<T>) => (v: unknown): T | null => (is(v) ? v : null);

/** The shell's word on each, or null when it isn't one. */
export const parseSetupStatus = parsed(status);
export const parseSetupModels = parsed(models);
export const parseSetupOllama = parsed(ollama);
export const parseOllamaMemory = parsed(memory);
export const parseBot = parsed(bot);
export const parsePlaces = parsed(listOf(place));
export const parseBringStatus = parsed(bring);

/** What a refused command came back with: the shell says why either in one
 * sentence, or with a word for the page as well. */
export function failure(e: unknown): Failed {
  if (failed(e)) return e;
  return { why: "refused", say: text(e) ? e : e instanceof Error ? e.message : String(e) };
}

/** The argument objects, by the keys the shell's commands take. */
export const setupArgs = {
  setupOllamaMemory: (on: boolean) => ({ on }),
  setupModels: (mind: Mind, pictures: boolean) => ({ mind, pictures }),
  checkDiscord: (token: string | null) => ({ token }),
  keepDiscord: (owner: string | null) => ({ owner }),
  openPage: (which: Page) => ({ which }),
  setupChoose: (choice: Choice) => ({ choice }),
  findPlace: (name: string) => ({ name }),
};

export async function setupStatus(): Promise<SetupStatus | null> {
  return parseSetupStatus(await invoke<unknown>(SETUP_CMD.setupStatus));
}

/** Whether Ollama is on this PC and what it has ready, or a `failure`. */
export async function setupOllama(): Promise<SetupOllama | null> {
  return parseSetupOllama(await invoke<unknown>(SETUP_CMD.setupOllama));
}

/** Have this PC's Ollama hold less for old prompts, or no longer: how that
 * stands then. */
export async function setOllamaMemory(on: boolean): Promise<OllamaMemory | null> {
  return parseOllamaMemory(await invoke<unknown>(SETUP_CMD.setupOllamaMemory, setupArgs.setupOllamaMemory(on)));
}

/** Get the models for `mind`, with his eyes (`pictures`) or not, and have
 * him think with them: how that stands as it begins. SETUP_MODELS_EVENT
 * tells the rest. */
export async function getModels(mind: Mind, pictures: boolean): Promise<SetupModels | null> {
  return parseSetupModels(await invoke<unknown>(SETUP_CMD.setupModels, setupArgs.setupModels(mind, pictures)));
}

export async function stopModels(): Promise<void> {
  await invoke(SETUP_CMD.stopSetupModels);
}

/** Ask Discord whose bot `token` is, or with none, whose the one he has
 * is: the bot, or a `failure`. */
export async function checkDiscord(token: string | null): Promise<Bot | null> {
  return parseBot(await invoke<unknown>(SETUP_CMD.checkDiscord, setupArgs.checkDiscord(token)));
}

/** Keep the token Discord knew, and have him be there. `owner` is the
 * owner's number on Discord; null for the bot's own owner. */
export async function keepDiscord(owner: string | null): Promise<void> {
  await invoke(SETUP_CMD.keepDiscord, setupArgs.keepDiscord(owner));
}

export async function forgetDiscord(): Promise<void> {
  await invoke(SETUP_CMD.forgetDiscord);
}

export async function openPage(which: Page): Promise<void> {
  await invoke(SETUP_CMD.openPage, setupArgs.openPage(which));
}

/** Set one of his settings: he is started anew to read it. */
export async function chooseSetting(choice: Choice): Promise<void> {
  await invoke(SETUP_CMD.setupChoose, setupArgs.setupChoose(choice));
}

/** The places called `name`, the best known first, or a `failure`. */
export async function findPlace(name: string): Promise<Place[] | null> {
  return parsePlaces(await invoke<unknown>(SETUP_CMD.findPlace, setupArgs.findPlace(name)));
}

/** Open his settings file, for the owner to change. */
export async function openHisSettings(): Promise<void> {
  await invoke(SETUP_CMD.openHisSettings);
}

/** Open his panel in the owner's browser, its password on the clipboard. */
export async function openHisPanel(): Promise<void> {
  await invoke(SETUP_CMD.openHisPanel);
}

/** Open the web chat in the owner's browser, its password on the clipboard. */
export async function openHisChat(): Promise<void> {
  await invoke(SETUP_CMD.openHisChat);
}

/** Whether a brain the owner runs is answering on this PC already. */
export async function brainAlreadyHere(): Promise<boolean> {
  return (await invoke<unknown>(SETUP_CMD.brainAlreadyHere)) === true;
}

/** How bringing over what he knows stands. */
export async function bringStatus(): Promise<BringStatus | null> {
  return parseBringStatus(await invoke<unknown>(SETUP_CMD.bringStatus));
}

/** Have the owner choose the folder he was run from, in Windows' own
 * window, and look at what is there. */
export async function lookToBring(): Promise<BringStatus | null> {
  return parseBringStatus(await invoke<unknown>(SETUP_CMD.lookToBring));
}

/** Bring over what was found there: how that stands as it begins.
 * BRING_STATUS_EVENT tells the rest. */
export async function bringOver(): Promise<BringStatus | null> {
  return parseBringStatus(await invoke<unknown>(SETUP_CMD.bringOver));
}
