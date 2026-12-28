/**
 * The tour's script (plans/20-demo-tour.md, T1), held to his acts, his
 * cards, his keys, his bubble and the shell's names, and timed.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { ACT_NAMES } from "../avatar/acts";
import { BUBBLE_MAX_WIDTH } from "../avatar/bubble";
import fixture from "../avatar/wire.fixture.json";
import { WIDGETS } from "../wallpaper/widgets/layout";
import { CARDS_AT_FIRST } from "./settings";
import {
  BUBBLE_LINE_CHARS, BUBBLE_MAX_LINES, GAP, KEY_GAPS, TOUR, TOUR_PHASES, TOUR_STOPS, WHYS, asWhy, bubbleLines, daypart, fallbackCaption,
  fallbackSeconds, fill, mends, stepSeconds, wordsSeconds,
  type Daypart, type Filling, type TourStep,
} from "./tour";

/** Each act's length, in seconds, as his clips are made (model/design/clips.json). */
const CLIPS: Record<string, { seconds: number }> = JSON.parse(
  readFileSync(fileURLToPath(new URL("../../model/design/clips.json", import.meta.url)), "utf8"),
).clips;
const actSeconds = (act: string): number => CLIPS[act]!.seconds;

const DAYPARTS: Daypart[] = ["morning", "afternoon", "evening"];
const DEFAULT_KEYS = { prompt: fixture.hotkeyDefaults.prompt, ptt: fixture.hotkeyDefaults.ptt };
/** A long binding, every modifier held: longer still would only fall back the same way. */
const LONG = "Ctrl+Alt+Shift+Win+Space";
const FILLINGS: Filling[] = DAYPARTS.flatMap((d) => [
  { daypart: d, keys: DEFAULT_KEYS },
  { daypart: d, keys: { prompt: null, ptt: null } },
  { daypart: d, keys: { prompt: LONG, ptt: LONG } },
  { daypart: d, keys: { prompt: DEFAULT_KEYS.prompt, ptt: LONG } },
]);
const steps = TOUR.steps;
const gapsIn = (text: string | null | undefined): string[] => [...(text ?? "").matchAll(GAP)].map((m) => m[1]!);

describe("the tour's script", () => {
  it("has thirteen steps, each named once, each with a title, and a caption unless its cards or places stand in", () => {
    expect(steps).toHaveLength(13);
    expect(new Set(steps.map((s) => s.id)).size).toBe(13);
    for (const s of steps) {
      expect(s.title.trim(), s.id).not.toBe("");
      if (s.caption !== null) expect(s.caption.trim(), s.id).not.toBe("");
    }
    // The study's cards and the places carry theirs.
    expect(steps.filter((s) => s.caption === null).map((s) => s.id)).toEqual(["study", "elsewhere"]);
  });

  it("has him come into view first, and go back as he was last", () => {
    expect(steps.map((s) => !!s.appear)).toEqual(steps.map((_, i) => i === 0));
    expect(steps.map((s) => !!s.leave)).toEqual(steps.map((_, i) => i === steps.length - 1));
    expect(steps.filter((s) => s.upClose).map((s) => s.id)).toEqual(["upClose"]);
  });

  it("plays only his acts", () => {
    expect([...ACT_NAMES]).toEqual(fixture.actNames); // as tour.rs reads them
    for (const s of steps) {
      for (const act of [...s.acts, ...(s.fallbackActs ?? [])]) {
        expect(ACT_NAMES, `${s.id}: ${act}`).toContain(act);
        expect(CLIPS[act], act).toBeDefined();
      }
    }
  });

  it("rings each of his cards once, with a line each, and visits his desk card", () => {
    // The five there are at first; not the three that wait to be asked for.
    expect(steps.flatMap((s) => s.cards ?? [])).toEqual(WIDGETS.filter((n) => CARDS_AT_FIRST[n]));
    for (const s of steps.filter((s) => s.cards)) {
      expect(Object.keys(s.cardCaptions ?? {}), s.id).toEqual(s.cards);
    }
    const hops = steps.filter((s) => s.hop);
    expect(hops.map((s) => s.hop)).toEqual(["desk"]);
    expect(WIDGETS).toContain(hops[0]!.hop);
    // Where it can't be shown, he snaps his fingers, and says why.
    expect(hops[0]!.fallbackActs).toEqual(["snap"]);
  });

  it("says why a step can't be shown, and to try again only where that may mend it", () => {
    expect([...WHYS]).toEqual(fixture.tourWhys); // as visit.rs has them
    for (const why of WHYS) expect(asWhy(why)).toBe(why);
    for (const not of [null, undefined, true, "", "Covered", {}]) expect(asWhy(not), String(not)).toBeNull();
    expect(WHYS.filter(mends)).toEqual(["covered", "other"]);
    expect(mends(null)).toBe(false);
    const fall = steps.filter((s) => s.fallbackCaptions);
    expect(fall.map((s) => s.id)).toEqual(["study", "hop"]);
    // The hop has a line for each; the study for what can befall it.
    expect(Object.keys(fall[0]!.fallbackCaptions!)).toEqual(["covered", "off", "undrawn", "hidden", "other"]);
    expect(Object.keys(fall[1]!.fallbackCaptions!)).toEqual([...WHYS]);
    for (const s of fall) {
      for (const why of WHYS) {
        const line = fallbackCaption(s, why)!;
        expect(line, `${s.id}: ${why}`).toBe(s.fallbackCaptions![why] ?? s.fallbackCaptions!.other);
        if (s.fallbackCaptions![why]) expect(line.includes("Try again"), line).toBe(mends(why));
        expect(line.includes("Win+D"), line).toBe(why === "covered");
      }
      expect(new Set(Object.values(s.fallbackCaptions!)).size).toBe(Object.keys(s.fallbackCaptions!).length);
    }
    expect(fallbackCaption(steps[0]!, "covered")).toBeNull();
    expect(fallbackSeconds(steps[0]!, "covered")).toBe(0);
  });

  it("fills only the gaps it knows, and only in what he says", () => {
    for (const s of steps) {
      for (const gap of gapsIn(s.line)) expect(["daypart", "summon", "talk"], s.id).toContain(gap);
      for (const text of [s.title, s.caption, ...Object.values(s.fallbackCaptions ?? {}), s.example, ...Object.values(s.cardCaptions ?? {}), ...Object.values(s.placeNames ?? {})]) {
        expect(gapsIn(text), s.id).toEqual([]);
      }
    }
    expect(gapsIn(steps[0]!.line)).toEqual(["daypart"]);
    expect(gapsIn(steps.find((s) => s.id === "talk")!.line)).toEqual(["summon", "talk"]);
    expect(Object.keys(TOUR.unboundKeys).sort()).toEqual(Object.keys(KEY_GAPS).sort());
    for (const action of Object.values(KEY_GAPS)) expect(fixture.hotkeyActions).toContain(action);
  });

  it("says every line in three lines of his bubble, whatever his keys and the time of day", () => {
    expect(BUBBLE_LINE_CHARS).toBe(Math.floor((BUBBLE_MAX_WIDTH - 2 * 16) / (14 * 0.55)));
    for (const s of steps.filter((s) => s.line)) {
      for (const by of FILLINGS) {
        const said = fill(s.line!, by);
        expect(gapsIn(said), said).toEqual([]);
        expect(bubbleLines(said), said).toBeLessThanOrEqual(3);
        expect(BUBBLE_MAX_LINES).toBe(3);
      }
    }
  });

  it("marks its example as one", () => {
    const examples = steps.filter((s) => s.example);
    expect(examples.map((s) => s.id)).toEqual(["time"]);
    expect(examples[0]!.caption?.startsWith(`For example: ${examples[0]!.example}`)).toBe(true);
  });

  it("names only the places he keeps, each by name and marked, never anyone's", () => {
    const at = steps.filter((s) => s.places);
    expect(at.map((s) => s.id)).toEqual(["elsewhere"]);
    const { places, placeNames, placeMarks } = at[0]!;
    expect(places).toEqual(["discord", "web", "gw2", "google"]);
    expect(Object.keys(placeNames ?? {})).toEqual(places);
    expect(placeMarks).toEqual({ on: "on", off: "in Settings" });
  });

  it("runs between two and three minutes at rich motion", () => {
    for (const by of FILLINGS) {
      const each = steps.map((s) => stepSeconds(s, s.line && fill(s.line, by), actSeconds));
      for (const seconds of each) expect(seconds).toBeGreaterThan(TOUR.pauseS);
      const total = each.reduce((a, b) => a + b, 0);
      expect(total).toBeGreaterThanOrEqual(120);
      expect(total).toBeLessThanOrEqual(180);
    }
  });

  it("has the shell's names for where it is and why it stopped", () => {
    expect([...TOUR_PHASES]).toEqual(fixture.tourPhases);
    expect([...TOUR_STOPS]).toEqual(fixture.tourStops);
  });
});

describe("a line, filled", () => {
  it("greets by the time of day", () => {
    expect([0, 11, 12, 17, 18, 23].map(daypart)).toEqual(["morning", "morning", "afternoon", "afternoon", "evening", "evening"]);
    expect(fill("Good {daypart}.", { daypart: "evening", keys: {} })).toBe("Good evening.");
  });

  it("names his keys as Settings has them, or says what they are", () => {
    const line = "Press {summon}, hold {talk}.";
    expect(fill(line, { daypart: "morning", keys: { prompt: "Ctrl+Alt+F", ptt: " Ctrl+Alt+V " } })).toBe("Press Ctrl+Alt+F, hold Ctrl+Alt+V.");
    for (const unbound of [null, "", "  ", undefined]) {
      expect(fill(line, { daypart: "morning", keys: { prompt: unbound, ptt: unbound } })).toBe(
        "Press your prompt key, hold your push-to-talk key.",
      );
    }
  });

  it("names keys too long for his bubble as if unbound", () => {
    const talk = steps.find((s) => s.id === "talk")!.line!;
    const unbound = fill(talk, { daypart: "morning", keys: {} });
    expect(fill(talk, { daypart: "morning", keys: { prompt: LONG, ptt: LONG } })).toBe(unbound);
    // One long key alone still fits: both are named.
    const one = fill(talk, { daypart: "morning", keys: { prompt: "Ctrl+Alt+F", ptt: LONG } });
    expect(one).toContain("Ctrl+Alt+F");
    expect(one).toContain(LONG);
    expect(fill(talk, { daypart: "morning", keys: DEFAULT_KEYS })).toContain(DEFAULT_KEYS.ptt);
  });

  it("leaves a gap it doesn't know as it is", () => {
    expect(fill("{prompt}, {ptt} and {daypart}", { daypart: "morning", keys: { prompt: "F", ptt: "V" } })).toBe("{prompt}, {ptt} and morning");
  });
});

describe("how long a step lasts", () => {
  const step = (more: Partial<TourStep>): TourStep => ({ id: "x", title: "X", caption: "X.", line: null, acts: [], ...more });
  const seconds = (act: string) => ({ bow: 2, read: 7 })[act]!;

  it("is the longest of its acts, its words, its cards and its own length, and the pause", () => {
    const five = "one two three four five";
    expect(wordsSeconds(five)).toBe(5 / TOUR.wordsPerSecond);
    expect(wordsSeconds(null)).toBe(0);
    expect(wordsSeconds("  ")).toBe(0);
    expect(stepSeconds(step({ acts: ["bow", "read"] }), five, seconds)).toBe(9 + TOUR.pauseS);
    expect(stepSeconds(step({ acts: ["bow"] }), five, seconds)).toBe(Math.max(2, 5 / TOUR.wordsPerSecond) + TOUR.pauseS);
    expect(stepSeconds(step({ cards: ["clock", "weather"] }), null, seconds)).toBe(2 * TOUR.ringS + TOUR.pauseS);
    expect(stepSeconds(step({ seconds: 24, acts: ["bow"] }), five, seconds)).toBe(24 + TOUR.pauseS);
    expect(stepSeconds(step({}), null, seconds)).toBe(TOUR.pauseS);
  });

  it("rings only the cards on show, and gives a fallback caption its reading time", () => {
    const ten = "one two three four five six seven eight nine ten";
    const falls = { fallbackCaptions: { covered: ten, off: ten, other: "Not now." } };
    const study = step({ cards: ["clock", "weather", "desk"], ...falls });
    expect(stepSeconds(study, null, seconds, { cards: 2, fallback: null })).toBe(2 * TOUR.ringS + TOUR.pauseS);
    const read = 10 / TOUR.wordsPerSecond;
    expect(stepSeconds(study, null, seconds, { cards: 0, fallback: "off" })).toBe(read + TOUR.pauseS);
    // Time to try again too, where that may mend it.
    expect(TOUR.tryS).toBeGreaterThanOrEqual(5);
    expect(stepSeconds(study, null, seconds, { cards: 0, fallback: "covered" })).toBe(read + TOUR.tryS + TOUR.pauseS);
    // One with no line of its own: the line for any.
    expect(stepSeconds(study, null, seconds, { cards: 0, fallback: "room" })).toBe(2 / TOUR.wordsPerSecond + TOUR.pauseS);
    // The longest still wins: his line over a short fallback, his own length over a long one.
    expect(stepSeconds(step(falls), ten, seconds, { cards: 0, fallback: "room" })).toBe(read + TOUR.pauseS);
    expect(stepSeconds(step({ seconds: 10, ...falls }), null, seconds, { cards: 0, fallback: "off" })).toBe(10 + TOUR.pauseS);
  });
});

describe("lines in his bubble", () => {
  it("breaks at spaces, a line at most so many characters", () => {
    expect(bubbleLines("")).toBe(0);
    expect(bubbleLines("a".repeat(34))).toBe(1);
    expect(bubbleLines(`${"a".repeat(16)} ${"b".repeat(17)}`)).toBe(1); // 34 with its space
    expect(bubbleLines(`${"a".repeat(17)} ${"b".repeat(17)}`)).toBe(2);
    expect(bubbleLines(`aa ${"b".repeat(40)} cc`)).toBe(3); // a word too long starts a line, and runs on
    expect(bubbleLines("a".repeat(68))).toBe(2);
    expect(bubbleLines("a".repeat(69))).toBe(3);
    expect(bubbleLines(`x ${"a".repeat(68)}`)).toBe(3);
    expect(bubbleLines(`${"a".repeat(40)} ${"b".repeat(27)}`)).toBe(2); // 6 + 1 + 27 on the second
    expect(bubbleLines(`${"a".repeat(40)} ${"b".repeat(28)}`)).toBe(3);
    expect(bubbleLines("one  two\nthree", 9)).toBe(2);
    expect(bubbleLines("one\ntwo")).toBe(2); // a newline breaks the line
    expect(bubbleLines("one\n\ntwo")).toBe(3);
    expect(bubbleLines("  \n ")).toBe(0);
    expect(bubbleLines(`${"\u{1F56F}".repeat(20)} ${"\u{1F56F}".repeat(13)}`)).toBe(1); // characters, not UTF-16 units
  });
});
