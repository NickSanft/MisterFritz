/**
 * What Settings › Layout says of the study's cards (plan 22, R25): which
 * show what is so now, and why the others don't, in words. From the brain's
 * last word on which it feeds this desk, and when each was last heard, as
 * the shell keeps them (`widget_states`), never what one says. The cards
 * themselves say when theirs is from. Pure: the caller passes the clock.
 */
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
 * (widgets.py's `fed_to`, which feeds both or neither); any other, a brain
 * that doesn't know it. */
function unfed(name: WidgetName, his: HisBrain): string {
  if (name === "weather") return his.here ? "needs a town (Settings › About you)" : "needs a place, in his brain's own settings file";
  if (name === "agenda" || name === "inbox") return "need Google, on your own desk";
  return "not sent by this brain";
}

/** Whether `name` waits on the owner: Google is on, but he isn't signed in
 * to it, so no look can be had. */
const signedOut = (name: WidgetName, his: HisBrain): boolean =>
  his.signedIn === false && (name === "agenda" || name === "inbox");

/** What a card fed but not heard yet waits for: whoever the brain asks. */
function awaited(name: WidgetName): string {
  if (name === "weather") return "nothing from Open-Meteo yet";
  if (name === "agenda" || name === "inbox") return "nothing from Google yet";
  return "not in yet";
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

/** How the cards stand at `now` (the page's clock, as `states` was read
 * by), as one line; null while there is nothing to say of them: the shell
 * hasn't said, or a brain just reached hasn't. `online` is whether he has
 * his brain, null before the shell has said. */
export function cardsLine(states: CardStates | null, online: boolean | null, now: number, his: HisBrain): string | null {
  if (!states || online === null) return null;
  const { fed, heard } = states;
  if (!online) {
    return WIDGETS.some((n) => heard[n])
      ? "He is without his brain. The cards keep what he last said, and say when that was."
      : "He is without his brain. The cards show once he has it.";
  }
  if (!fed) return null;
  // The cards that stand the same are said together, in their own order.
  const said = new Map<string, WidgetName[]>();
  for (const name of WIDGETS) {
    const h = heard[name];
    const how = !fed.includes(name) ? unfed(name, his)
      : h && (h.ttlS === 0 || now - h.at < h.ttlS * 1000) ? "up to date"
        : signedOut(name, his) ? "wait for you to sign in to Google"
          : h ? `last heard ${ago(now - h.at)}` : awaited(name);
    said.set(how, [...(said.get(how) ?? []), name]);
  }
  return [...said].map(([how, names]) => `${names.map((n) => CARD_NAMES[n]).join(", ")}: ${how}.`).join(" ");
}
