// What the cinema's page says, and when (plan 29, C23): each thing that can
// be so in plain words, for somebody who has only pressed a link.
import type { Bye, Film } from "./inStep";
import type { Picture } from "./projector";

/** 0:07, 12:34, 1:02:03. */
export function clock(seconds: number): string {
  const all = Math.max(0, Math.floor(seconds));
  const [h, m, s] = [Math.floor(all / 3600), Math.floor(all / 60) % 60, all % 60];
  const two = (n: number) => String(n).padStart(2, "0");
  return h ? `${h}:${two(m)}:${two(s)}` : `${m}:${two(s)}`;
}

export const who = ({ here, named }: Film): string =>
  here === 1 && named === 1 ? "Only you are here" : `${here} of ${named} ${here === 1 ? "is" : "are"} here`;

/** Before they have joined. `where` it is now. */
export function lobby(film: Film | null, where: number): string {
  if (!film) return "One moment…";
  if (!film.lasts) return "There is no film in here yet.";
  if (film.plays) return `It is on: ${clock(where)} of ${clock(film.lasts)}.`;
  if (film.at >= film.lasts) return "It has come to its end.";
  if (film.at > 0) return `It stands at ${clock(film.at)} of ${clock(film.lasts)}.`;
  return "It hasn't begun yet.";
}

export interface Now {
  film: Film | null;
  where: number;
  /** Stopped here, and not for everybody. */
  out: boolean;
  /** There is nothing to show for the moment. */
  waits: boolean;
  /** It stands behind a hole in the film, and the others are before it. */
  early: boolean;
  /** So many tries in a row to reach the cinema have come to nothing. */
  lost: number;
  trouble: "" | "none" | "cant" | "enough";
}

/** While they watch: the one thing that is to be known now; "" for nothing. */
export function state({ film, where, out, waits, early, lost, trouble }: Now): string {
  if (trouble === "cant") return "This browser can't play the film. Try Chrome, Edge, Firefox or Safari, as new as they come. An iPhone needs iOS 17.1.";
  if (trouble === "enough") return "You have been sent all of this film more than once, and the cinema sends no more of it.";
  if (lost >= 3) return "The cinema doesn't answer. Your line may be down, or the evening over. I keep trying.";
  if (trouble === "none" || (film && !film.lasts)) return "There is no film in here yet. It comes up by itself.";
  if (!film) return "One moment…";
  if (out) return film.plays ? `You have stopped it for yourself. The others are at ${clock(where)}.` : "You have stopped it for yourself.";
  if (film.plays && film.since === null) {
    return film.for ? `Starts once ${film.for === 1 ? "one more is" : `${film.for} more are`} ready…` : "Starts…";
  }
  if (!film.plays) {
    if (film.at >= film.lasts) return "The end.";
    if (film.holds) return film.at > 0 ? "It stands for everybody." : "Press play when everybody is here.";
    return film.at > 0 ? "It stands. It goes on when a host presses play." : "It begins when a host presses play.";
  }
  if (early) return "A bit of the film is missing here. It goes on in a moment.";
  return waits ? "Fetching the film…" : "";
}

/** The film's own picture isn't for this browser: nearly always as it is HEVC,
 * which each of them has in a way of its own. */
export function unplayable(agent: string): string {
  const said = "This browser can't play the film's own picture.";
  if (/Edg\//.test(agent)) return `${said} Edge can with Microsoft's HEVC Video Extensions.`;
  return /Chrome\//.test(agent) ? said : `${said} Chrome or Edge may.`;
}

export function called({ name, height, bright }: Picture): string {
  if (name !== "original") return `${height}p`;
  return `Original, ${height > 1600 ? "4K" : `${height}p`}${bright ? " HDR" : ""}`;
}

/** Why it is over for this page, and what may be done about it. */
export const BYES: Record<Bye, { said: string; do?: string }> = {
  over: { said: "The evening is over. Good night." },
  out: {
    said: "You are signed out of this evening. Its list may have changed, or you have come in with more devices than one person may.",
    do: "Sign in again",
  },
  elsewhere: { said: "You have this evening open on many other pages, and this one made room for them.", do: "Watch here" },
  odd: { said: "This page and the cinema don't understand each other any more.", do: "Load it anew" },
};
