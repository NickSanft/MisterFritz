import { describe, expect, it } from "vitest";
import { skyAt, type Sky } from "../../shared/sky";
import { contrast } from "../../shared/testContrast";
import { EYE_Y } from "./camera";
import { falls, hourOf, lightAt, lightLasts, poolsOf, weatherOf, type Hour, type Weather } from "./hour";
import { css, type Rgb } from "./pen";
import { PALEST } from "./plate";
import { WINDOW } from "./tracery";

const WEATHERS: readonly Weather[] = ["fair", "broken", "grey", "fog", "rain", "snow", "storm"];
/** A sky with the sun there, and a moon. */
const sky = (sun: number, more: Partial<Sky["moon"]> = {}, azimuth = 120): Sky => ({
  sun: { altitude: sun, azimuth },
  moon: { altitude: 30, azimuth: 150, at: 0.5, lit: 1, waxing: true, tilt: 90, ...more },
});
/** Every kind of hour there is, through a day and night of each season. */
const HOURS = [0, 91, 182, 273].flatMap((day) => Array.from({ length: 24 }, (_, h) => skyAt(Date.UTC(2026, 0, 5 + day, h, 20), { latitude: 45, longitude: 0 })));

describe("the study's weather", () => {
  it("knows each code his weather card has (widgets.py's words for them)", () => {
    const kinds: Record<Weather, number[]> = {
      fair: [0, 1], broken: [2], grey: [3], fog: [45, 48],
      rain: [51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82],
      snow: [71, 73, 75, 77, 85, 86], storm: [95, 96, 99],
    };
    for (const [kind, codes] of Object.entries(kinds)) for (const code of codes) expect(weatherOf({ code }), String(code)).toBe(kind);
    for (const odd of [-1, 4, 44, 100, Number.NaN]) expect(weatherOf({ code: odd }), String(odd)).toBe("fair");
    expect(weatherOf(null)).toBe("fair");
    expect(WEATHERS.map(falls)).toEqual([null, null, null, null, "rain", "snow", "rain"]);
  });
});

describe("the study's hour", () => {
  it("has its candles lit whenever he has his brain, and never when he hasn't", () => {
    for (const s of HOURS) {
      for (const w of WEATHERS) {
        expect(hourOf(s, w, true).candles).toBeGreaterThanOrEqual(0.5);
        const dark = hourOf(s, w, false);
        expect(dark.candles).toBe(0);
        expect(poolsOf(dark).some((p) => p.x === 868)).toBe(false);
      }
    }
    // More light of them by night than by day.
    expect(hourOf(sky(-30), "fair", true).candles).toBe(1);
    expect(hourOf(sky(50), "fair", true).candles).toBe(0.5);
  });

  it("shows the sun as it rises on the left and sets on the right, and the moon at night alone", () => {
    const seen = (s: Sky, w: Weather = "fair"): [boolean, boolean] => {
      const h = hourOf(s, w, true);
      return [h.sun !== null, h.moon !== null];
    };
    expect(seen(sky(40))).toEqual([false, false]);
    expect(seen(sky(3))).toEqual([true, false]);
    expect(seen(sky(-20))).toEqual([false, true]);
    expect(seen(sky(-20, { altitude: -5 }))).toEqual([false, false]);
    expect(hourOf(sky(3, {}, 110), "fair", true).sun![0]).toBeLessThan(1250);
    expect(hourOf(sky(3, {}, 250), "fair", true).sun![0]).toBeGreaterThan(1250);
    // Either is over the hills, in the four lights, wherever it stands.
    for (const s of HOURS) {
      const h = hourOf(s, "fair", true);
      for (const at of [h.sun, h.moon?.at]) {
        if (!at) continue;
        expect(at[0]).toBeGreaterThan(WINDOW.x + 25);
        expect(at[0]).toBeLessThan(WINDOW.x + WINDOW.width - 25);
        expect(at[1]).toBeGreaterThan(at === h.sun ? 320 : 445);
        expect(at[1]).toBeLessThan(EYE_Y + 36);
      }
    }
    // The moon goes over from left to right, east to west, and up as it climbs.
    const moon = (azimuth: number, altitude = 30): readonly [number, number] => hourOf(sky(-20, { azimuth, altitude }), "fair", true).moon!.at;
    expect(moon(100)[0]).toBeLessThan(moon(170)[0]);
    expect(moon(170)[0]).toBeLessThan(moon(260)[0]);
    expect(moon(180, 60)[1]).toBeLessThan(moon(180, 10)[1]);
  });

  it("changes by nothing anyone would see from one picture to the next", () => {
    const start = Date.UTC(2026, 2, 21);
    for (const w of WEATHERS) {
      let was: Hour | null = null;
      for (let t = start; t < start + 864e5; ) {
        const s = skyAt(t, { latitude: 36, longitude: 0 });
        const is = hourOf(s, w, true);
        if (was) {
          for (const k of ["day", "night", "dusk", "candles", "fire", "strength", "halo"] as const) expect(Math.abs(is[k] - was[k]), `${k}, ${w}, ${new Date(t).toISOString()}`).toBeLessThan(0.13);
          for (const k of ["glass", "beam"] as const) is[k].forEach((v, i) => expect(Math.abs(v - was![k][i]!), `${k}, ${w}, ${new Date(t).toISOString()}`).toBeLessThan(16));
        }
        was = is;
        t += lightLasts(s.sun.altitude);
      }
    }
  });

  it("has the sun and the moon come from behind the hills, or the stone, or a sky still light, and never out of nowhere", () => {
    let came = 0;
    for (const start of [Date.UTC(2026, 2, 21), Date.UTC(2026, 6, 3), Date.UTC(2026, 11, 20)]) {
      let was: Hour | null = null;
      for (let t = start; t < start + 7 * 864e5; ) {
        const s = skyAt(t, { latitude: 36, longitude: 0 });
        const is = hourOf(s, "fair", true);
        for (const [a, b] of was ? [[was, is], [is, was]] as const : []) {
          // In the one and not in the other: hidden there still, or all but.
          if (a.sun && !b.sun) expect(a.sun[1] > 660 || a.sun[1] < 370, `the sun at ${a.sun}`).toBe(true);
          if (a.moon && !b.moon) expect(a.moon.at[1] > 670 || a.moon.clear < 0.15, `the moon at ${a.moon.at}, ${a.moon.clear}`).toBe(true);
          if ((a.sun === null) !== (b.sun === null) || (a.moon === null) !== (b.moon === null)) came += 1;
        }
        was = is;
        t += lightLasts(s.sun.altitude);
      }
    }
    expect(came).toBeGreaterThan(80);
  });

  it("has either go by a little at a time, wherever on the earth the house is, and the way it goes there", () => {
    for (const latitude of [70, 60, 52, 36, 10, -34, -54]) {
      const south = latitude < 0;
      for (const start of [Date.UTC(2026, 11, 20), Date.UTC(2026, 5, 20), Date.UTC(2026, 2, 21)]) {
        let was: Hour | null = null;
        const suns: number[] = [];
        for (let t = start; t < start + 2 * 864e5; ) {
          const s = skyAt(t, { latitude, longitude: 0 });
          const is = hourOf(s, "fair", true, south);
          if (was?.sun && is.sun) expect(Math.abs(is.sun[0] - was.sun[0]), `the sun at ${latitude}, ${new Date(t).toISOString()}`).toBeLessThan(3);
          if (was?.moon && is.moon) expect(Math.abs(is.moon.at[0] - was.moon.at[0]), `the moon at ${latitude}, ${new Date(t).toISOString()}`).toBeLessThan(8);
          // Up in the east: at the left looking south, at the right looking north.
          if (is.sun && !was?.sun && s.sun.altitude < 0 && Math.abs(latitude) < 60) suns.push(is.sun[0]);
          was = is;
          t += lightLasts(s.sun.altitude);
        }
        for (const x of suns) expect(south ? x > 1290 : x < 1210, `sunrise at ${latitude}: ${x}`).toBe(true);
        if (Math.abs(latitude) < 60) expect(suns.length, String(latitude)).toBeGreaterThan(0);
      }
    }
  });

  it("is as light at any hour as white words on the icons' side can be read over: 7:1", () => {
    // The palest there is, and where: one look at the end, not one at each point,
    // of which there are over a hundred thousand.
    let least = Infinity;
    let where = "";
    for (const s of HOURS) {
      for (const w of WEATHERS) {
        for (const lit of [true, false]) {
          const h = hourOf(s, w, lit);
          for (let x = -300; x <= 420; x += 60) {
            for (let y = 30; y < 1200; y += 90) {
              const k = lightAt(h, s.sun.altitude, x, y);
              const thing = k.map((v, i) => (v * PALEST[i]!) / 255) as unknown as Rgb;
              const c = css(thing).replace("rgba", "rgb").replace(/,1\)$/, ")");
              const read = contrast("#ffffff", hex(c));
              if (read >= least) continue;
              least = read;
              where = `${x}, ${y}, ${w}, the sun at ${Math.round(s.sun.altitude)}`;
            }
          }
        }
      }
    }
    expect(least, where).toBeGreaterThanOrEqual(7);
    // It isn't black, either.
    expect(least, where).toBeLessThan(15);
  });
});

const hex = (rgb: string): string => `#${rgb.match(/\d+/g)!.slice(0, 3).map((n) => Number(n).toString(16).padStart(2, "0")).join("")}`;
