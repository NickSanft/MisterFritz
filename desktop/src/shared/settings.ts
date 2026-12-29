/**
 * The settings every page reads, as the shell sends them (settings.rs, in
 * camelCase): the event that carries them on every change, the command that
 * asks for them, and the parts more than one page uses, read strictly.
 */

/** Every window hears the whole settings on every change. */
export const SETTINGS_EVENT = "settings:changed";
/** The settings now, for a page that starts after the last event. */
export const GET_SETTINGS_CMD = "get_settings";

/** The two looks there are. */
export type ThemeName = "dark" | "light";
/** What `theme.theme` may be: one of them, or whichever Windows has its
 * apps in (plan 22, R35). */
export type ThemeChoice = ThemeName | "system";
export type Mood = "ink" | "dusk" | "midnight";
export type Accent = "brand" | "abyssal" | "ember";
/** How long a finished reply stays in his bubble (plan 22, R14): as long
 * as it needs to be read, three times that, or until cleared (motion.ts
 * `holdMs`). */
export type WordsStay = "briefly" | "longer" | "untilCleared";
export type TextSize = "100" | "115" | "130";

/** `settings.theme`. Plan 14 § 7 Q9's defaults are the shell's
 * (`Theme::default`), pinned to wire.fixture.json's `themeDefaults`. */
export interface Theme {
  theme: ThemeChoice;
  mood: Mood;
  accent: Accent;
  /** 0 to 1; snapped to a level (theme.ts `motionLevel`). */
  motion: number;
  /** Parchment grain, on the control window and the study scene, never on him. */
  grain: boolean;
  /** Keep his motion when Windows asks for less. */
  motionUser: boolean;
  /** Settings › Appearance › His words stay. */
  wordsStay: WordsStay;
  /** Settings › Appearance › Text size, in percent. */
  textSize: TextSize;
}

/** The theme as it is worn: what a page draws itself in, never "system". */
export type WornTheme = Omit<Theme, "theme"> & { theme: ThemeName };

/** `t` as it is worn while Windows has its apps light, or doesn't. */
export const wornTheme = (t: Theme, windowsLight: boolean): WornTheme => ({
  ...t,
  theme: t.theme !== "system" ? t.theme : windowsLight ? "light" : "dark",
});

/** `theme.theme`'s choices, the shell's `THEMES`. */
export const THEMES: readonly ThemeChoice[] = ["dark", "light", "system"];
const MOODS: readonly Mood[] = ["ink", "dusk", "midnight"];
const ACCENTS: readonly Accent[] = ["brand", "abyssal", "ember"];
/** `theme.wordsStay`'s choices, the shell's `WORDS_STAY`. */
export const WORDS_STAY: readonly WordsStay[] = ["briefly", "longer", "untilCleared"];
/** `theme.textSize`'s, the shell's `TEXT_SIZES`. */
export const TEXT_SIZES: readonly TextSize[] = ["100", "115", "130"];

/** How many times larger *Text size* has text: for his bubble and the
 * study's cards, whose pages the shell doesn't zoom (text_size.rs). */
export const textScale = (t: Pick<Theme, "textSize">): number => Number(t.textSize) / 100;

function obj(v: unknown): Record<string, unknown> | null {
  return typeof v === "object" && v !== null && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
}

/** `settings.brain`: where the brain is, and who this desk is to it. The
 * shell checks each when it is set (a ws:// or wss:// URL; the protocol's
 * client id; a name of 1 to 64 characters). */
export interface Brain {
  url: string;
  clientId: string;
  clientName: string;
}

/** `settings.brain` from the wire, or null when it isn't one. */
export function parseBrain(v: unknown): Brain | null {
  const b = obj(v);
  if (!b) return null;
  if (typeof b.url !== "string" || typeof b.clientId !== "string" || typeof b.clientName !== "string") return null;
  return { url: b.url, clientId: b.clientId, clientName: b.clientName };
}

/** `settings.theme` from the wire, or null when it isn't one: an unknown
 * name, a motion outside 0 to 1, a missing flag. The shell puts a bad value
 * back to its default at load and refuses one from a window, so null means
 * a shell and page out of step, not an owner's typo. */
export function parseTheme(v: unknown): Theme | null {
  const t = obj(v);
  if (!t) return null;
  if (!THEMES.includes(t.theme as ThemeChoice)) return null;
  if (!MOODS.includes(t.mood as Mood)) return null;
  if (!ACCENTS.includes(t.accent as Accent)) return null;
  if (typeof t.motion !== "number" || !(t.motion >= 0 && t.motion <= 1)) return null;
  if (typeof t.grain !== "boolean" || typeof t.motionUser !== "boolean") return null;
  if (!WORDS_STAY.includes(t.wordsStay as WordsStay)) return null;
  if (!TEXT_SIZES.includes(t.textSize as TextSize)) return null;
  return {
    theme: t.theme as ThemeChoice,
    mood: t.mood as Mood,
    accent: t.accent as Accent,
    motion: t.motion,
    grain: t.grain,
    motionUser: t.motionUser,
    wordsStay: t.wordsStay as WordsStay,
    textSize: t.textSize as TextSize,
  };
}

/** `settings.cards` (plan 28, F9): which of the study scene's cards are
 * drawn, by their widgets, and how much is said on those that hold the
 * owner's own words, or have more to say. The shell's `Cards`; the last three
 * cards (F14) are off by default and every one shut, and the rest is on. */
export interface Cards {
  clock: boolean;
  weather: boolean;
  desk: boolean;
  agenda: boolean;
  inbox: boolean;
  bells: boolean;
  omen: boolean;
  tyria: boolean;
  /** What was last asked of him and his answer, not his note alone. */
  deskWords: boolean;
  /** The events' names, not their times alone. */
  agendaTitles: boolean;
  /** The newest subjects, not how many are unread alone. */
  inboxSubjects: boolean;
  /** His reminders' words, not their times alone. */
  bellWords: boolean;
  /** Those that are open, by their widgets, with all they have to say: over
   * the others, the last opened last and over the rest. A click on one turns
   * it too. */
  open: readonly string[];
  /** Those with the room are drawn large, with their drawings; else every
   * one small. */
  drawings: boolean;
  /** Whether those not placed sit where each has the room to be large; not
   * for places the owner chose before there were large ones. The shell's to
   * say. */
  spread: boolean;
}

/** What the owner has until they say otherwise. */
export const CARDS_AT_FIRST: Readonly<Cards> = {
  clock: true, weather: true, desk: true, agenda: true, inbox: true, bells: false, omen: false, tyria: false,
  deskWords: true, agendaTitles: true, inboxSubjects: true, bellWords: true, open: [], drawings: true,
  spread: true,
};
const CARD_KEYS = (Object.keys(CARDS_AT_FIRST) as (keyof Cards)[]).filter((k) => k !== "open");
const isNames = (v: unknown): v is string[] => Array.isArray(v) && v.every((n) => typeof n === "string");

/** `settings.cards` from the wire, or null when it isn't one. */
export function parseCards(v: unknown): Cards | null {
  const c = obj(v);
  if (!c || !isNames(c.open) || !CARD_KEYS.every((k) => typeof c[k] === "boolean")) return null;
  return { ...Object.fromEntries(CARD_KEYS.map((k) => [k, c[k]])), open: c.open } as unknown as Cards;
}

/** The cards in a settings payload: as at first, but for what it says. */
export function cardsOf(settings: unknown): Cards {
  const c = obj(obj(settings)?.cards);
  const said = CARD_KEYS.map((k) => [k, typeof c?.[k] === "boolean" ? c[k] : CARDS_AT_FIRST[k]]);
  return { ...Object.fromEntries(said), open: isNames(c?.open) ? c.open : [] } as unknown as Cards;
}

/** The cards open once `name`'s is turned over: shut if it was open, else over
 * the others. The shell's `Cards::turned`. */
export const turnedCards = (open: readonly string[], name: string): string[] =>
  open.includes(name) ? open.filter((n) => n !== name) : [...open, name];

/** What is behind the icons, `settings.wallpaper.scene` (plan 28, F3): his
 * study, the circle round him on the mood's own light, or the orrery he
 * stands in the middle of. The shell's `SCENES`. */
export type Scene = "study" | "quiet" | "orrery";
export const SCENES: readonly Scene[] = ["study", "quiet", "orrery"];

/** Which of the study's rare moments there are, `settings.wallpaper.moments`
 * (plan 28, F6): all of them; the tree outside with the seasons and nothing
 * that passes; or neither. The shell's `MOMENTS`. */
export type Moments = "all" | "still" | "none";
export const MOMENTS: readonly Moments[] = ["all", "still", "none"];

/** Those in a settings payload, and whether the visitor may come; none while
 * it can't be told. */
export function momentsOf(settings: unknown): { moments: Moments; visitor: boolean } {
  const wallpaper = obj(obj(settings)?.wallpaper);
  const moments = MOMENTS.includes(wallpaper?.moments as Moments) ? (wallpaper!.moments as Moments) : "none";
  return { moments, visitor: moments === "all" && wallpaper?.visitor === true };
}

/** The scene in a settings payload; the plainer one while it can't be told. */
export function sceneOf(settings: unknown): Scene {
  const wallpaper = typeof settings === "object" && settings !== null ? (settings as Record<string, unknown>).wallpaper : null;
  const scene = typeof wallpaper === "object" && wallpaper !== null ? (wallpaper as Record<string, unknown>).scene : null;
  return SCENES.includes(scene as Scene) ? (scene as Scene) : "quiet";
}
