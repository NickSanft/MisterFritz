import { describe, expect, it } from "vitest";
import type { CardStates } from "./api";
import { CARDS_AT_FIRST } from "../shared/settings";
import { WIDGETS, type WidgetName } from "../wallpaper/widgets/layout";
import { absentFor, ago, cardLine, cardsLine, type Known } from "./cardStates";

const MIN = 60_000;
const NOW = 100 * MIN;
/** A brain Fritz runs, signed in to Google. */
const HERE = { here: true, signedIn: true };
const ALL = ["clock", "weather", "desk", "agenda", "inbox"];
/** The cards there are at first. */
const FIVE = WIDGETS.filter((n) => CARDS_AT_FIRST[n]);
const heard = (more: CardStates["heard"] = {}): CardStates["heard"] => ({
  clock: { ttlS: 120, at: NOW - MIN }, weather: { ttlS: 1800, at: NOW - 10 * MIN }, desk: { ttlS: 0, at: 0 },
  agenda: { ttlS: 600, at: NOW - 5 * MIN }, inbox: { ttlS: 240, at: NOW - MIN }, ...more,
});

/** What each row says of how its card stands, after what it is for. */
const stands = (known: Partial<Known>) => {
  const k: Known = { states: null, online: true, his: HERE, ...known };
  return Object.fromEntries(FIVE.map((n) => [n, cardLine(n, CARDS_AT_FIRST, k, NOW, "quiet").slice(cardLine(n, CARDS_AT_FIRST, { ...k, states: null }, NOW, "quiet").length).trim()]));
};
const chips = (known: Partial<Known>, cards = CARDS_AT_FIRST) =>
  Object.fromEntries(FIVE.map((n) => [n, absentFor(n, cards, { states: null, online: true, his: HERE, ...known })]).filter(([, why]) => why));
const FRESH = "Up to date.";

describe("how the study's cards stand, in Settings \u203a Layout (plan 22, R25)", () => {
  it("is said on each one's row, after what it is for", () => {
    const states = { fed: ALL, heard: heard() };
    expect(stands({ states })).toEqual({ clock: FRESH, weather: FRESH, desk: FRESH, agenda: FRESH, inbox: FRESH });
    expect(cardLine("clock", CARDS_AT_FIRST, { states, online: true, his: HERE }, NOW, "study")).toBe("The time and the date. Up to date.");
    expect(chips({ states })).toEqual({});
  });

  it("says what one the brain doesn't feed this desk wants, and in short on its chip", () => {
    const { clock, desk } = heard();
    const states = { fed: ["clock", "desk"], heard: { clock, desk } };
    expect(stands({ states })).toEqual({
      clock: FRESH, desk: FRESH, weather: "Needs a town (Settings \u203a About you).", agenda: "Needs Google, on your own desk.", inbox: "Needs Google, on your own desk.",
    });
    expect(chips({ states })).toEqual({ weather: "needs a town", agenda: "needs Google", inbox: "needs Google" });
    // One it no longer feeds isn't up to date for having been heard once.
    expect(stands({ states: { fed: ["clock", "desk", "weather"], heard: heard() } }).agenda).toBe("Needs Google, on your own desk.");
    expect(stands({ states: { fed: ["weather"], heard: heard() } }).desk).toBe("Not sent by this brain.");
    expect(chips({ states: { fed: ["weather"], heard: heard() } }).clock).toBe("not sent");
  });

  it("names the way to his town only for a brain Fritz runs, which has it here", () => {
    const states = { fed: ["clock", "desk"], heard: heard() };
    const his = { here: false, signedIn: null };
    expect(stands({ states, his }).weather).toBe("Needs a place, in his brain's own settings file.");
    expect(chips({ states, his }).weather).toBe("needs a place");
  });

  it("says the owner's two wait on them while he isn't signed in to Google", () => {
    const his = { here: true, signedIn: false };
    const waits = "Waits for you to sign in to Google.";
    const { clock, weather, desk, agenda } = heard();
    const none = { fed: ALL, heard: { clock, weather, desk } };
    expect(stands({ states: none, his })).toMatchObject({ clock: FRESH, agenda: waits, inbox: waits });
    expect(chips({ states: none, his })).toEqual({ agenda: "needs a sign-in", inbox: "needs a sign-in" });
    // What was read before he was signed out is up to date for as long as it
    // holds, and on the desktop for longer.
    const some = { fed: ALL, heard: { clock, weather: { ttlS: 1800, at: NOW - 40 * MIN }, desk, agenda, inbox: { ttlS: 240, at: NOW - 9 * MIN } } };
    expect(stands({ states: some, his })).toEqual({ clock: FRESH, desk: FRESH, agenda: FRESH, weather: "Last heard 40 min ago.", inbox: waits });
    expect(chips({ states: some, his })).toEqual({});
    // Not known, or Google off: no word of signing in.
    expect(stands({ states: { fed: ALL, heard: {} }, his: { here: true, signedIn: null } }).agenda).toBe("Nothing from Google yet.");
    expect(stands({ states: { fed: ["clock"], heard: {} }, his }).inbox).toBe("Needs Google, on your own desk.");
  });

  it("says whom one fed but not heard yet waits for", () => {
    const states = { fed: ALL, heard: {} };
    expect(stands({ states })).toEqual({
      clock: "Not in yet.", desk: "Not in yet.", weather: "Nothing from there yet.", agenda: "Nothing from Google yet.", inbox: "Nothing from Google yet.",
    });
    expect(chips({ states })).toEqual({});
  });

  it("says how long ago one that isn't fresh was heard: his desk's holds until the next", () => {
    const old = heard({ agenda: { ttlS: 600, at: NOW - 25 * MIN }, inbox: { ttlS: 240, at: NOW - 25 * MIN } });
    expect(stands({ states: { fed: ALL, heard: old } })).toEqual({ clock: FRESH, weather: FRESH, desk: FRESH, agenda: "Last heard 25 min ago.", inbox: "Last heard 25 min ago." });
    // To its last moment, and no longer.
    const edge = (at: number) => stands({ states: { fed: ["clock"], heard: { clock: { ttlS: 120, at } } } }).clock;
    expect(edge(NOW - 2 * MIN + 1)).toBe(FRESH);
    expect(edge(NOW - 2 * MIN)).toBe("Last heard 2 min ago.");
  });

  it("says a card is hidden before anything else of it (plan 28, F9)", () => {
    const none = { ...CARDS_AT_FIRST, clock: false, weather: false, desk: false, agenda: false, inbox: false };
    for (const known of [{ states: { fed: ALL, heard: heard() }, online: true, his: HERE }, { states: null, online: null, his: HERE }]) {
      const said = Object.fromEntries(FIVE.map((n) => [n, cardLine(n, none, known, NOW, "quiet")]));
      expect(said).toEqual({
        clock: "Hidden.", weather: "Hidden.", desk: "Hidden.",
        agenda: "Hidden: he doesn't look at your calendar for it.", inbox: "Hidden: he doesn't look at your mail for it.",
      });
      // His study's window has the weather all the same, where it is on.
      expect(cardLine("weather", none, known, NOW, "study")).toBe(known.states ? "Hidden. His study's window still shows the weather." : "Hidden.");
      // And the orrery's sun is that town's.
      expect(cardLine("weather", none, known, NOW, "orrery")).toBe(known.states ? "Hidden. His orrery still has the sun of the town it is for." : "Hidden.");
      expect(cardLine("agenda", none, known, NOW, "study")).toBe(said.agenda);
      expect(chips(known, none)).toEqual({ clock: "hidden", weather: "hidden", desk: "hidden", agenda: "hidden", inbox: "hidden" });
    }
    expect(chips({ states: { fed: ALL, heard: heard() } }, { ...CARDS_AT_FIRST, inbox: false })).toEqual({ inbox: "hidden" });
    // Not where he sends none, with no town set.
    const line = (fed: WidgetName[] | null) => cardLine("weather", none, { states: { fed, heard: {} }, online: true, his: HERE }, NOW, "study");
    expect([line(["clock"]), line(null)]).toEqual(["Hidden.", "Hidden. His study's window still shows the weather."]);
  });

  it("says what each of the three that aren't there at first is, before it is turned on, and what Tyria has him do (plan 28, F14)", () => {
    const known = (more: Partial<Known>): Known => ({ states: { fed: ALL, heard: heard() }, online: true, his: HERE, ...more });
    const line = (n: WidgetName, on: boolean, more: Partial<Known> = {}) => cardLine(n, { ...CARDS_AT_FIRST, [n]: on }, known(more), NOW, "quiet");
    expect([CARDS_AT_FIRST.bells, CARDS_AT_FIRST.omen, CARDS_AT_FIRST.tyria]).toEqual([false, false, false]);
    expect(line("bells", false)).toBe("Hidden. It has what he will remind you of next, and the last reminder that came.");
    expect(line("omen", false)).toBe("Hidden. It has your card of the day, out of his old deck.");
    // By himself, and how often: before, and while it shows.
    for (const on of [false, true]) {
      expect(line("tyria", on)).toContain("he looks at your account there by himself, every 15 minutes.");
      // What it puts in the room, which has no words of its own (F6).
      expect(line("tyria", on)).toContain("your legendaries stand in gold on his study's shelves, as many as your cards leave room for");
    }
    const all = { fed: [...WIDGETS], heard: { bells: { ttlS: 0, at: 0 }, omen: { ttlS: 3600, at: NOW }, tyria: { ttlS: 900, at: NOW - 20 * MIN } } };
    expect((["bells", "omen", "tyria"] as const).map((n) => line(n, true, { states: all }).split(". ").at(-1))).toEqual(["Up to date.", "Up to date.", "Last heard 20 min ago."]);
    expect(line("tyria", true, { states: { fed: [...WIDGETS], heard: {} } })).toMatch(/Nothing from the game yet\.$/);
    // With the game off at his brain, and by a brain from before them.
    expect(line("tyria", true)).toMatch(/Needs You play Guild Wars 2 on \(Settings › About you\)\.$/);
    expect(line("tyria", true, { his: { here: false, signedIn: null } })).toMatch(/Needs Guild Wars 2 on in his brain's own settings file, and a brain that knows this card\.$/);
    expect(line("bells", true)).toMatch(/Not sent by this brain\.$/);
    const chip = (n: WidgetName, on = true) => absentFor(n, { ...CARDS_AT_FIRST, [n]: on }, known({}));
    expect([chip("tyria"), chip("omen"), chip("bells", false)]).toEqual(["needs the game on", "not sent", "hidden"]);
  });

  it("says he is without his brain, for all of them at once", () => {
    const states = { fed: ALL, heard: heard() };
    expect(cardsLine({ states, online: false, his: HERE })).toBe("He is without his brain. The cards keep what he last said, and say when that was.");
    expect(cardsLine({ states: { fed: null, heard: {} }, online: false, his: HERE })).toBe("He is without his brain. The cards show once he has it.");
    expect(cardsLine({ states, online: true, his: HERE })).toBeNull();
    // Each row then says only what its card is for.
    expect(new Set(Object.values(stands({ states, online: false })))).toEqual(new Set([""]));
    expect(chips({ states: { fed: ["clock"], heard: {} }, online: false })).toEqual({});
  });

  it("says nothing before the shell, or a brain just reached, has said", () => {
    for (const known of [{ states: null }, { states: { fed: ALL, heard: heard() }, online: null }, { states: { fed: null, heard: {} } }]) {
      expect(new Set(Object.values(stands(known)))).toEqual(new Set([""]));
      expect(chips(known)).toEqual({});
      expect(cardsLine({ online: true, his: HERE, ...known })).toBeNull();
    }
  });

  it("counts in minutes, then hours, then days", () => {
    expect([ago(0), ago(59 * MIN + 59_000), ago(60 * MIN), ago(24 * 60 * MIN - 1), ago(24 * 60 * MIN), ago(72 * 60 * MIN)])
      .toEqual(["1 min ago", "59 min ago", "1 h ago", "23 h ago", "1 day ago", "3 days ago"]);
  });
});
