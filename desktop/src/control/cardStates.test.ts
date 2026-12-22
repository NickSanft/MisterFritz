import { describe, expect, it } from "vitest";
import type { CardStates } from "./api";
import { ago, cardsLine } from "./cardStates";

const MIN = 60_000;
const NOW = 100 * MIN;
/** A brain Fritz runs, signed in to Google. */
const HERE = { here: true, signedIn: true };
const ALL = ["clock", "weather", "desk", "agenda", "inbox"];
const heard = (more: CardStates["heard"] = {}): CardStates["heard"] => ({
  clock: { ttlS: 120, at: NOW - MIN }, weather: { ttlS: 1800, at: NOW - 10 * MIN }, desk: { ttlS: 0, at: 0 },
  agenda: { ttlS: 600, at: NOW - 5 * MIN }, inbox: { ttlS: 240, at: NOW - MIN }, ...more,
});

describe("how the study's cards stand, in Settings \u203a Layout (plan 22, R25)", () => {
  it("is said together for those that stand the same, in the cards' order", () => {
    expect(cardsLine({ fed: ALL, heard: heard() }, true, NOW, HERE)).toBe("Clock, Weather, His desk, Agenda, Inbox: up to date.");
  });

  it("says what one the brain doesn't feed this desk wants", () => {
    const { clock, desk } = heard();
    expect(cardsLine({ fed: ["clock", "desk"], heard: { clock, desk } }, true, NOW, HERE)).toBe(
      "Clock, His desk: up to date. Weather: needs a town (Settings \u203a About you). Agenda, Inbox: need Google, on your own desk.",
    );
    // One it no longer feeds isn't up to date for having been heard once.
    expect(cardsLine({ fed: ["clock", "desk", "weather"], heard: heard() }, true, NOW, HERE)).toContain("Agenda, Inbox: need Google");
    expect(cardsLine({ fed: ["weather"], heard: heard() }, true, NOW, HERE)).toContain("Clock, His desk: not sent by this brain.");
  });

  it("names the way to his town only for a brain Fritz runs, which has it here", () => {
    const states = { fed: ["clock", "desk"], heard: heard() };
    expect(cardsLine(states, true, NOW, { here: false, signedIn: null })).toContain("Weather: needs a place, in his brain's own settings file.");
  });

  it("says the owner's two wait on them while he isn't signed in to Google", () => {
    const out = { here: true, signedIn: false };
    const { clock, weather, desk, agenda } = heard();
    expect(cardsLine({ fed: ALL, heard: { clock, weather, desk } }, true, NOW, out)).toBe(
      "Clock, Weather, His desk: up to date. Agenda, Inbox: wait for you to sign in to Google.",
    );
    // What was read before he was signed out is up to date for as long as it holds.
    const some = { clock, weather: { ttlS: 1800, at: NOW - 40 * MIN }, desk, agenda, inbox: { ttlS: 240, at: NOW - 9 * MIN } };
    expect(cardsLine({ fed: ALL, heard: some }, true, NOW, out)).toBe(
      "Clock, His desk, Agenda: up to date. Weather: last heard 40 min ago. Inbox: wait for you to sign in to Google.",
    );
    // Not known, or Google off: no word of signing in.
    expect(cardsLine({ fed: ALL, heard: {} }, true, NOW, { here: true, signedIn: null })).toContain("Agenda, Inbox: nothing from Google yet.");
    expect(cardsLine({ fed: ["clock"], heard: {} }, true, NOW, out)).toContain("Agenda, Inbox: need Google, on your own desk.");
  });

  it("says whom one fed but not heard yet waits for", () => {
    expect(cardsLine({ fed: ALL, heard: {} }, true, NOW, HERE)).toBe(
      "Clock, His desk: not in yet. Weather: nothing from Open-Meteo yet. Agenda, Inbox: nothing from Google yet.",
    );
  });

  it("says how long ago one that isn't fresh was heard: his desk's holds until the next", () => {
    const old = heard({ agenda: { ttlS: 600, at: NOW - 25 * MIN }, inbox: { ttlS: 240, at: NOW - 25 * MIN } });
    expect(cardsLine({ fed: ALL, heard: old }, true, NOW, HERE)).toBe("Clock, Weather, His desk: up to date. Agenda, Inbox: last heard 25 min ago.");
    // To its last moment, and no longer.
    const edge = (at: number) => cardsLine({ fed: ["clock"], heard: { clock: { ttlS: 120, at } } }, true, NOW, HERE)!.split(". ")[0];
    expect(edge(NOW - 2 * MIN + 1)).toBe("Clock: up to date");
    expect(edge(NOW - 2 * MIN)).toBe("Clock: last heard 2 min ago");
  });

  it("says he is without his brain, for all of them at once", () => {
    expect(cardsLine({ fed: ALL, heard: heard() }, false, NOW, HERE)).toBe(
      "He is without his brain. The cards keep what he last said, and say when that was.",
    );
    expect(cardsLine({ fed: null, heard: {} }, false, NOW, HERE)).toBe("He is without his brain. The cards show once he has it.");
  });

  it("says nothing before the shell, or a brain just reached, has said", () => {
    expect(cardsLine(null, true, NOW, HERE)).toBeNull();
    expect(cardsLine({ fed: ALL, heard: heard() }, null, NOW, HERE)).toBeNull();
    expect(cardsLine({ fed: null, heard: {} }, true, NOW, HERE)).toBeNull();
  });

  it("counts in minutes, then hours, then days", () => {
    expect([ago(0), ago(59 * MIN + 59_000), ago(60 * MIN), ago(24 * 60 * MIN - 1), ago(24 * 60 * MIN), ago(72 * 60 * MIN)])
      .toEqual(["1 min ago", "59 min ago", "1 h ago", "23 h ago", "1 day ago", "3 days ago"]);
  });
});
