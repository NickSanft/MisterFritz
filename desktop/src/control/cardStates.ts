/**
 * What Settings › Layout says of the study's cards (plan 22, R25): what each
 * is for, and whether it shows what is so now, or why it doesn't, in words,
 * beside the switch that hides it (plan 28, F9). From the brain's last word
 * on which it feeds this desk, and when each was last heard, as the shell
 * keeps them (`widget_states`), never what one says. The cards themselves
 * say when theirs is from. Pure: the caller passes the clock.
 */
import type { Cards, Scene } from "../shared/settings";
import { WIDGETS, type WidgetName } from "../wallpaper/widgets/layout";
import type { CardStates } from "./api";

/** Each card's name on its chip: the titles the scene gives the weather,
 * his desk, the agenda and the inbox, and the clock's own (its card has
 * none). */
export const CARD_NAMES: Readonly<Record<WidgetName, string>> = {
  clock: "Clock",
  weather: "Weather",
  desk: "His desk",
  agenda: "Agenda",
  inbox: "Inbox",
  bells: "Bells",
  omen: "Omen",
  tyria: "Tyria",
};

/** What each is for. */
const FOR: Readonly<Record<WidgetName, string>> = {
  clock: "The time and the date.",
  weather: "The weather in his town, from Open-Meteo.",
  desk: "The note he leaves you, and what was last said.",
  agenda: "What is left of your day, from your Google calendar.",
  inbox: "Your unread mail.",
  bells: "What he will remind you of next, and the last reminder that came.",
  omen: "Your card of the day, out of his old deck: the one /oracle deals you on Discord, if this desk is linked to you there.",
  tyria: "How far your day's vault in Guild Wars 2 is and, opened, what is in it and in your week's. With it your legendaries stand in gold on his study's shelves, as many as your cards leave room for, if your key lets him see them. While this shows, he looks at your account there by himself, every 15 minutes.",
};

/** What each says once it is hidden: his brain isn't asked for it then. The
 * last three are at first, so theirs say what they are, and Tyria's what
 * turning it on has him do. */
const HIDDEN: Readonly<Record<WidgetName, string>> = {
  clock: "Hidden.",
  weather: "Hidden.",
  desk: "Hidden.",
  agenda: "Hidden: he doesn't look at your calendar for it.",
  inbox: "Hidden: he doesn't look at your mail for it.",
  bells: "Hidden. It has what he will remind you of next, and the last reminder that came.",
  omen: "Hidden. It has your card of the day, out of his old deck.",
  tyria: "Hidden. It has how far your day's vault in Guild Wars 2 is and, opened, what is in it and in your week's. With it your legendaries stand in gold on his study's shelves, as many as your cards leave room for. While it shows, he looks at your account there by himself, every 15 minutes.",
};

/** What Settings knows of a brain Fritz runs himself. */
export interface HisBrain {
  /** Fritz runs it, so Settings › About you has His weather. */
  here: boolean;
  /** Whether he is signed in to Google there; null when not known, or for
   * a brain of the owner's own. */
  signedIn: boolean | null;
}

/** Why the brain doesn't feed this desk a card: the weather with no place
 * it is for, the owner's two with Google off or on someone else's desk
 * (widgets.py's `fed_to`, which feeds both or neither), and Tyria with the
 * game off; any other, a brain
 * that doesn't know it. */
function unfed(name: WidgetName, his: HisBrain): string {
  if (name === "weather") return his.here ? "Needs a town (Settings › About you)." : "Needs a place, in his brain's own settings file.";
  if (name === "agenda" || name === "inbox") return "Needs Google, on your own desk.";
  if (name === "tyria") return his.here ? "Needs You play Guild Wars 2 on (Settings › About you)." : "Needs Guild Wars 2 on in his brain's own settings file, and a brain that knows this card.";
  return "Not sent by this brain.";
}

/** Whether `name` waits on the owner: Google is on, but he isn't signed in
 * to it, so no look can be had. */
const signedOut = (name: WidgetName, his: HisBrain): boolean =>
  his.signedIn === false && (name === "agenda" || name === "inbox");

/** What a card fed but not heard yet waits for: whoever the brain asks. */
function awaited(name: WidgetName): string {
  if (name === "weather") return "Nothing from there yet.";
  if (name === "agenda" || name === "inbox") return "Nothing from Google yet.";
  if (name === "tyria") return "Nothing from the game yet.";
  return "Not in yet.";
}

/** How long ago, to the minute, the hour or the day. */
export function ago(ms: number): string {
  const minutes = Math.max(1, Math.floor(ms / 60_000));
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  const days = Math.floor(hours / 24);
  return `${days} day${days === 1 ? "" : "s"} ago`;
}

/** What is known of the cards, for what is said of one. */
export interface Known {
  /** How they stand; null before the shell has said, and for a scene that is
   * off. */
  states: CardStates | null;
  /** Whether he has his brain; null before the shell has said. */
  online: boolean | null;
  his: HisBrain;
}

/** What of the weather a scene shows whatever its card does, where it is on and
 * he sends any. */
const STILL: Record<Scene, string | null> = {
  study: "His study's window still shows the weather.",
  quiet: null,
  orrery: "His orrery still has the sun of the town it is for.",
};

/** What the row of `name`'s switch says at `now` (the page's clock, as the
 * states were read by): what the card is for, and that it is hidden, or how
 * it stands, as far as that is known; without his brain, `cardsLine` says it
 * of them all. */
export function cardLine(name: WidgetName, cards: Cards | null, { states, online, his }: Known, now: number, scene: Scene): string {
  if (cards && !cards[name]) {
    const still = name === "weather" && states && states.fed?.includes(name) !== false ? STILL[scene] : null;
    return still ? `Hidden. ${still}` : HIDDEN[name];
  }
  if (!states?.fed || online !== true) return FOR[name];
  const h = states.heard[name];
  const how = !states.fed.includes(name) ? unfed(name, his)
    : h && (h.ttlS === 0 || now - h.at < h.ttlS * 1000) ? "Up to date."
      : signedOut(name, his) ? "Waits for you to sign in to Google."
        : h ? `Last heard ${ago(now - h.at)}.` : awaited(name);
  return `${FOR[name]} ${how}`;
}

/** Why the scene has no card for `name`, in a word or two for its chip; null
 * when it has one, or that isn't known. */
export function absentFor(name: WidgetName, cards: Cards | null, { states, online, his }: Known): string | null {
  if (cards && !cards[name]) return "hidden";
  if (!states?.fed || online !== true) return null;
  if (states.fed.includes(name)) return signedOut(name, his) && !states.heard[name] ? "needs a sign-in" : null;
  if (name === "weather") return his.here ? "needs a town" : "needs a place";
  if (name === "tyria") return "needs the game on";
  return name === "agenda" || name === "inbox" ? "needs Google" : "not sent";
}

/** What is so of all the cards at once: that he is without his brain; null
 * while he has it, or nothing is known of them. */
export function cardsLine({ states, online }: Known): string | null {
  if (!states || online !== false) return null;
  return WIDGETS.some((n) => states.heard[n])
    ? "He is without his brain. The cards keep what he last said, and say when that was."
    : "He is without his brain. The cards show once he has it.";
}
