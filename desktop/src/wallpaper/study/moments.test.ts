/**
 * What is outside the study's window on a few days of the year (plan 28, F6):
 * when, how seldom, and that each keeps to its own part of the window.
 */
import { momentsOf } from "../../shared/settings";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { skyAt } from "../../shared/sky";
import { hourOf, type Weather } from "./hour";
import {
  LASTS, MOMENTS, NONE_YET, PASSES, drawMoment, moonless, passed, passing, recall, remember, seasonAt, showers, type Kept, type Moment,
} from "./moments";
import { stubCanvases, testPen } from "./testPen";
import { drawView } from "./view";

const NORTH = { latitude: 36, longitude: 0 };
const SOUTH = { latitude: -36, longitude: 0 };
const HOUR = 3.6e6;
const DAY = 24 * HOUR;
const at = (iso: string): number => Date.parse(`${iso}Z`);
const all = (): boolean => true;
const outside = (ms: number, weather: Weather = "fair", place = NORTH) => ({ ms, sky: skyAt(ms, place), weather, south: place.latitude < 0 });
/** The hours of a year at which `is` begins to hold, and how long it does. */
function spells(year: number, is: (ms: number) => boolean): { from: number; hours: number }[] {
  const found: { from: number; hours: number }[] = [];
  let was = false;
  for (let ms = Date.UTC(year, 0, 1); ms < Date.UTC(year + 1, 0, 1); ms += HOUR) {
    const now = is(ms);
    if (now && !was) found.push({ from: ms, hours: 0 });
    if (now) found.at(-1)!.hours += 1;
    was = now;
  }
  return found;
}

describe("the seasons outside", () => {
  it("turn at the equinoxes and the solstices, the other way about in the south", () => {
    // The US Naval Observatory's, for 2026.
    const turns = [["2026-03-20T14:46", "winter", "spring"], ["2026-06-21T08:24", "spring", "summer"], ["2026-09-23T00:05", "summer", "autumn"], ["2026-12-21T20:50", "autumn", "winter"]] as const;
    const other = { spring: "autumn", summer: "winter", autumn: "spring", winter: "summer" } as const;
    for (const [when, before, after] of turns) {
      for (const [ms, season] of [[at(when) - HOUR, before], [at(when) + HOUR, after]] as const) {
        expect(seasonAt(ms, false), when).toBe(season);
        expect(seasonAt(ms, true), when).toBe(other[season]);
      }
    }
  });
});

describe("the nights they go by", () => {
  it("are the three best for shooting stars, each a day long, any year", () => {
    // As the International Meteor Organization has them for 2026.
    const best = [["2026-01-03T21:00", false], ["2026-08-13T03:00", false], ["2026-12-14T14:00", true]] as const;
    const nights = spells(2026, (ms) => showers(ms, false));
    expect(nights).toHaveLength(3);
    nights.forEach(({ from, hours }, i) => {
      expect(Math.abs(from + (hours * HOUR) / 2 - at(best[i]![0])) / HOUR, best[i]![0]).toBeLessThan(2.5);
      expect(hours).toBeGreaterThan(22);
      expect(hours).toBeLessThan(26);
    });
    // The south has December's alone.
    expect(spells(2026, (ms) => showers(ms, true)).map((n) => new Date(n.from).getUTCMonth())).toEqual([11]);
    for (const year of [2027, 2031, 2040]) expect(spells(year, (ms) => showers(ms, false)), String(year)).toHaveLength(3);
  });

  it("are the new moon's, a dozen a year, each a day long", () => {
    for (const year of [2026, 2027]) {
      const nights = spells(year, moonless);
      expect(nights.length, String(year)).toBeGreaterThanOrEqual(12);
      expect(nights.length, String(year)).toBeLessThanOrEqual(13);
      for (const { hours } of nights.slice(1, -1)) expect(Math.abs(hours - 24)).toBeLessThan(4);
    }
    // The new moon of August 2026, and her full one.
    expect([moonless(at("2026-08-12T17:37")), moonless(at("2026-08-28T04:18"))]).toEqual([true, false]);
  });
});

describe("what may pass", () => {
  const STAR = at("2026-12-14T05:00");
  const DARK = at("2026-10-10T22:00");

  it("is a shooting star on such a night, in a clear sky and a dark one", () => {
    expect(passing(outside(STAR), NONE_YET, all)).toBe("star");
    for (const weather of ["broken", "grey", "fog", "rain", "storm"] as const) expect(passing(outside(STAR, weather), NONE_YET, all), weather).toBeNull();
    expect(passing(outside(at("2026-12-14T11:00")), NONE_YET, all), "by day").toBeNull();
    expect(passing(outside(STAR + 2 * DAY), NONE_YET, all), "two nights on").toBeNull();
    // She is full over December's in 2027.
    for (let ms = at("2027-12-13T12:00"); ms < at("2027-12-16T00:00"); ms += HOUR) expect(passing(outside(ms), NONE_YET, all), new Date(ms).toISOString()).toBeNull();
  });

  it("is a fox once a winter, as it snows, by day or by night", () => {
    for (const when of ["2026-11-20T11:00", "2026-12-29T23:00", "2027-03-02T15:00"]) expect(passing(outside(at(when), "snow"), NONE_YET, all), when).toBe("fox");
    expect(passing(outside(at("2026-11-20T11:00")), NONE_YET, all)).toBeNull();
    const kept = passed("fox", outside(at("2026-11-20T11:00")), NONE_YET);
    for (const [when, name] of [["2026-12-29T23:00", null], ["2027-03-02T15:00", null], ["2027-11-30T15:00", "fox"]] as const) expect(passing(outside(at(when), "snow"), kept, all), when).toBe(name);
    // In the south, a winter lies within one year.
    const june = passed("fox", outside(at("2026-06-10T11:00"), "snow", SOUTH), NONE_YET);
    expect(["2026-08-30T11:00", "2027-06-10T11:00"].map((when) => passing(outside(at(when), "snow", SOUTH), june, all))).toEqual([null, "fox"]);
    // Another thing that passed since doesn't have it come again.
    expect(passing(outside(at("2027-01-20T15:00"), "snow"), passed("visitor", outside(at("2027-01-08T00:00")), kept), all)).toBeNull();
  });

  it("is the visitor with no moon, whatever the weather, but not before a shooting star", () => {
    for (const weather of ["fair", "grey", "rain", "storm"] as const) expect(passing(outside(DARK, weather), NONE_YET, all), weather).toBe("visitor");
    expect(passing(outside(at("2026-10-10T12:00")), NONE_YET, all), "by day").toBeNull();
    expect(passing(outside(DARK + 5 * DAY), NONE_YET, all)).toBeNull();
    // In August 2026 the new moon and the Perseids are one night: theirs.
    expect(passing(outside(at("2026-08-12T23:00")), NONE_YET, all)).toBe("star");
    expect(moonless(at("2026-08-12T22:00")) && !showers(at("2026-08-12T10:00"), false)).toBe(true);
    expect(passing({ ...outside(at("2026-08-12T10:00")), sky: skyAt(DARK, NORTH) }, NONE_YET, all)).toBeNull();
  });

  it("never costs a shooting star, by coming the same night or up to two days before", () => {
    let stars = 0;
    for (let ms = at("2028-12-01T00:00"); ms < at("2032-02-01T00:00"); ms += 2 * HOUR) {
      if (!showers(ms, false) || passing(outside(ms), NONE_YET, all) !== "star") continue;
      stars += 1;
      for (let before = 1; before <= 72; before += 3) {
        const o = outside(ms - before * HOUR, "grey");
        if (passing(outside(ms), passed("visitor", o, NONE_YET), all) === null) expect(passing(o, NONE_YET, all), new Date(o.ms).toISOString()).toBeNull();
      }
    }
    expect(stars).toBeGreaterThan(20);
    // Between two looks a whole day apart, January's of 2033 went unseen.
    const o = outside(at("2033-01-01T04:30"), "grey");
    expect([moonless(o.ms), o.sky.sun.altitude < -12, passing(o, NONE_YET, all)]).toEqual([true, true, null]);
  });

  it("is none the owner hasn't, and none but one in three days", () => {
    const but = (no: Moment) => (name: Moment): boolean => name !== no;
    expect(passing(outside(STAR), NONE_YET, but("star"))).toBeNull();
    expect(passing(outside(DARK), NONE_YET, but("visitor"))).toBeNull();
    expect(passing(outside(DARK, "snow"), NONE_YET, but("fox"))).toBe("visitor");
    const noon = new Date(2026, 9, 10, 12).getTime();
    for (const [days, name] of [[0, null], [1, null], [2, null], [3, "visitor"], [-4, "visitor"]] as const) {
      const kept: Kept = passed("star", { ms: noon - days * DAY, south: false }, NONE_YET);
      expect(passing({ ...outside(noon), sky: skyAt(DARK, NORTH) }, kept, all), `${days} days since`).toBe(name);
    }
  });

  it("comes to about a dozen in a year of nights, never two in three days", () => {
    let kept = NONE_YET;
    const came: { name: Moment; ms: number }[] = [];
    for (let ms = at("2026-07-01T00:00"); ms < at("2027-07-01T00:00"); ms += HOUR) {
      const month = new Date(ms).getUTCMonth();
      const day = Math.floor(ms / DAY);
      const o = outside(ms, [11, 0, 1].includes(month) && day % 9 === 0 ? "snow" : day % 3 ? "fair" : "rain");
      const name = passing(o, kept, all);
      if (!name) continue;
      kept = passed(name, o, kept);
      came.push({ name, ms });
    }
    expect(came.length).toBeGreaterThan(8);
    expect(came.length).toBeLessThan(17);
    expect(came.filter((c) => c.name === "fox")).toHaveLength(1);
    for (let i = 1; i < came.length; i++) expect(came[i]!.ms - came[i - 1]!.ms).toBeGreaterThan(2 * DAY);
  });
});

describe("what is remembered of them", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("is a day and a winter, and nothing it can't read is taken for either", () => {
    const store = new Map<string, string>();
    vi.stubGlobal("localStorage", { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => store.set(k, v) });
    expect(recall()).toEqual(NONE_YET);
    remember({ day: 20445, winter: 2026 });
    expect(recall()).toEqual({ day: 20445, winter: 2026 });
    for (const bad of ["", "{", "null", "3", '{"day":"x","winter":1.5}']) {
      store.set([...store.keys()][0]!, bad);
      expect(recall(), bad).toEqual(NONE_YET);
    }
    vi.stubGlobal("localStorage", undefined);
    expect(recall()).toEqual(NONE_YET);
    expect(() => remember(NONE_YET)).not.toThrow();
  });
});

describe("how they look", () => {
  beforeEach(() => void stubCanvases());
  afterEach(() => vi.unstubAllGlobals());
  const HOURS = [at("2026-12-14T02:00"), at("2026-12-28T12:00"), at("2026-12-28T17:10")];

  it("each is something from soon after it begins until just before it is over, at any moment", () => {
    for (const ms of HOURS) {
      for (const weather of ["fair", "snow", "storm"] as const) {
        const h = hourOf(skyAt(ms, NORTH), weather, true);
        for (const name of MOMENTS) {
          for (let k = 0; k <= 40; k++) {
            const { pen, seen } = testPen();
            drawMoment(name, pen, h, (LASTS[name] * k) / 40, 20_445 + k);
            expect(seen.marks, `${name} at ${k}`).toBeGreaterThan(0);
          }
        }
      }
    }
  });

  it("a star and a fox keep to their part of the window, and the visitor is larger than it", () => {
    const h = hourOf(skyAt(HOURS[0]!, NORTH), "snow", true);
    const reach = (name: Moment, seeds: number[]): { left: number; top: number; right: number; bottom: number } => {
      const box = { left: Infinity, top: Infinity, right: -Infinity, bottom: -Infinity };
      for (const seed of seeds) {
        for (let k = 0; k <= 60; k++) {
          const { pen, seen } = testPen();
          drawMoment(name, pen, h, (LASTS[name] * k) / 60, seed);
          [box.left, box.top] = [Math.min(box.left, seen.left), Math.min(box.top, seen.top)];
          [box.right, box.bottom] = [Math.max(box.right, seen.right), Math.max(box.bottom, seen.bottom)];
        }
      }
      return box;
    };
    const star = reach("star", Array.from({ length: 60 }, (_, i) => 20_000 + i * 37));
    const part = PASSES.star;
    expect(star.left).toBeGreaterThan(part.x);
    expect(star.top).toBeGreaterThan(part.y);
    expect(star.right).toBeLessThan(part.x + part.width);
    expect(star.bottom).toBeLessThan(part.y + part.height);
    // It goes on past the elm's trunk at the left, and comes from beyond the right.
    const fox = reach("fox", [1]);
    expect(fox.top).toBeGreaterThan(PASSES.fox.y);
    expect(fox.bottom).toBeLessThan(PASSES.fox.y + PASSES.fox.height);
    const visitor = reach("visitor", [1]);
    expect(visitor.right - visitor.left).toBeGreaterThan(3 * PASSES.visitor.width);
  });

  it("are gone at either end: nothing blinks into the window, or out of it", () => {
    const h = hourOf(skyAt(HOURS[0]!, NORTH), "snow", true);
    for (const name of ["fox", "visitor"] as const) {
      const { x, width } = PASSES[name];
      for (const t of [0, LASTS[name]]) {
        const { pen, seen } = testPen();
        drawMoment(name, pen, h, t, 1);
        if (name === "fox" && t) expect(seen.left).toBeLessThan(x - 10);
        else if (t) expect(seen.left).toBeGreaterThan(x + width);
        else expect(name === "fox" ? seen.left : -seen.right).toBeGreaterThan(name === "fox" ? 1516 : -x);
      }
    }
  });

  it("the elm has its leaves in three seasons of four, and is as it was with none", () => {
    const marks = (season: "spring" | "summer" | "autumn" | "winter" | null): number => {
      const { pen, seen } = testPen();
      drawView(pen, hourOf(skyAt(HOURS[1]!, NORTH), "fair", true, false, season), 3.7);
      return seen.marks;
    };
    const bare = marks(null);
    expect(marks("winter")).toBe(bare);
    for (const season of ["spring", "summer", "autumn"] as const) expect(marks(season), season).toBeGreaterThan(bare);
  });
});

describe("what the settings say of them", () => {
  const of = (wallpaper: unknown) => momentsOf({ wallpaper });

  it("has none until it can be told", () => {
    const none = { moments: "none", visitor: false };
    expect([momentsOf(null), of({}), of({ moments: "some", visitor: true }), of({ moments: 1 })]).toEqual([none, none, none, none]);
  });

  it("has the visitor come with the rest alone, and while it is wanted", () => {
    expect(of({ moments: "all", visitor: true })).toEqual({ moments: "all", visitor: true });
    expect(of({ moments: "all", visitor: false }).visitor).toBe(false);
    expect(of({ moments: "still", visitor: true }).visitor).toBe(false);
  });
});
