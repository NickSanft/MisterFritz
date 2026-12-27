import { afterEach, describe, expect, it, vi } from "vitest";
import protocol from "./protocol.fixtures.json";
import fixture from "./sky.fixture.json";
import { PLANETS, days, moon, orbit, phase, placeOf, seen, skyAt, standing, sun, type Place, type Planet } from "./sky";

type Row = (string | number)[];
const at = (r: Row): number => Date.parse(r[0] as string);
const n = (r: Row, i: number): number => r[i] as number;
/** How far apart two angles are. */
const apart = (a: number, b: number): number => Math.abs((((a - b + 540) % 360) + 360) % 360 - 180);
const worst = (rows: Row[], off: (r: Row, d: number) => number): number => Math.max(...rows.map((r) => off(r, days(at(r)))));
const FROM: Place = fixture.from;

describe("the sky, against NASA's Horizons", () => {
  it("has the sun and the moon where they are", () => {
    expect(worst(fixture.sun, (r, d) => apart(sun(d), n(r, 1)))).toBeLessThan(0.02);
    expect(worst(fixture.moon, (r, d) => apart(moon(d).lon, n(r, 1)))).toBeLessThan(0.33);
    expect(worst(fixture.moon, (r, d) => Math.abs(moon(d).lat - n(r, 2)))).toBeLessThan(0.33);
  });

  it("has the moon lit as it is", () => {
    expect(worst(fixture.moon, (r, d) => Math.abs(phase(d).lit - n(r, 3)))).toBeLessThan(0.0025);
  });

  it("has both where they stand over a place", () => {
    const stood = worst(fixture.sunFrom, (r, d) => {
      const s = standing(d, FROM, sun(d));
      return Math.max(apart(s.azimuth, n(r, 1)) * Math.cos((s.altitude * Math.PI) / 180), Math.abs(s.altitude - n(r, 2)));
    });
    expect(stood).toBeLessThan(0.03);
    // The moon is near enough to stand lower than from the earth's middle.
    const moonStood = worst(fixture.moonFrom, (r) => {
      const m = skyAt(at(r), FROM).moon;
      return Math.max(apart(m.azimuth, n(r, 1)) * Math.cos((m.altitude * Math.PI) / 180), Math.abs(m.altitude - n(r, 2)));
    });
    expect(moonStood).toBeLessThan(0.4);
  });

  it("points the moon's lit side the right way", () => {
    // At the pole straight up is celestial north, and east of it is to the left.
    const pole = { latitude: 90, longitude: 0 };
    expect(worst(fixture.limb, (r) => apart(skyAt(at(r), pole).moon.tilt, -n(r, 1)))).toBeLessThan(0.6);
  });

  it("has the planets on their ways, and where they stand from here", () => {
    for (const name of PLANETS) {
      if (name === "earth") continue;
      // That table counts from where the equinox stood in 2000.
      const moved = (d: number): number => (1.397 * d) / 36525;
      expect(worst(fixture.orbits[name], (r, d) => apart(orbit(name, d).lon - moved(d), n(r, 1))), name).toBeLessThan(0.3);
      expect(worst(fixture.seen[name], (r, d) => apart(seen(name, d), n(r, 1))), name).toBeLessThan(0.3);
    }
    // The earth stands across from where the sun does.
    expect(worst(fixture.sun, (r, d) => apart(orbit("earth", d).lon, n(r, 1) + 180))).toBeLessThan(0.05);
    const out = PLANETS.map((name: Planet) => orbit(name, 9850).r);
    expect(out).toEqual([...out].sort((a, b) => a - b));
  });
});

describe("the moon's phases", () => {
  it("runs from new to new, lit most when full", () => {
    // Full on 24 December 2026 and new on 7 January 2027, UTC.
    const full = phase(days(Date.UTC(2026, 11, 24, 1, 28)));
    expect(full.at).toBeCloseTo(0.5, 2);
    expect(full.lit).toBeGreaterThan(0.99);
    const fresh = phase(days(Date.UTC(2027, 0, 7, 20, 24)));
    expect(apart(fresh.at * 360, 0)).toBeLessThan(1);
    expect(fresh.lit).toBeLessThan(0.01);
    expect(phase(days(Date.UTC(2026, 11, 20))).waxing).toBe(true);
    expect(phase(days(Date.UTC(2026, 11, 28))).waxing).toBe(false);
  });
});

describe("the sky a scene draws", () => {
  afterEach(() => vi.restoreAllMocks());

  it("is the place's own", () => {
    // Noon at Greenwich in June: high in the south; across the world, night.
    const noon = Date.UTC(2026, 5, 21, 12);
    const here = skyAt(noon, { latitude: 51, longitude: 0 });
    expect(here.sun.altitude).toBeGreaterThan(60);
    expect(apart(here.sun.azimuth, 180)).toBeLessThan(3);
    expect(skyAt(noon, { latitude: 51, longitude: 180 }).sun.altitude).toBeLessThan(-14);
    // Three hours west of Greenwich noon comes at three, and as far east at nine.
    for (const [hour, longitude] of [[15, -45], [9, 45]] as const) {
      const there = skyAt(Date.UTC(2026, 5, 21, hour), { latitude: 51, longitude }).sun;
      expect(there.altitude, `${longitude}`).toBeGreaterThan(60);
      expect(apart(there.azimuth, 180), `${longitude}`).toBeLessThan(3);
    }
    // The same moon hangs the other way up in the south.
    const evening = Date.UTC(2026, 11, 17, 0);
    const [north, south] = [45, -45].map((latitude) => skyAt(evening, { latitude, longitude: -90 }).moon);
    expect(north!.lit).toBe(south!.lit);
    expect(apart(north!.tilt, south!.tilt)).toBeGreaterThan(60);
  });

  it("runs from six to six by the PC's clock with no town set, under the true moon", () => {
    const local = (h: number, m = 0): number => new Date(2026, 6, 10, h, m).getTime();
    expect(skyAt(local(6), null).sun.altitude).toBeCloseTo(0, 6);
    expect(skyAt(local(18), null).sun.altitude).toBeCloseTo(0, 6);
    expect(skyAt(local(12), null).sun).toEqual({ altitude: 50, azimuth: 180 });
    expect(skyAt(local(0), null).sun.altitude).toBeCloseTo(-50, 6);
    expect(skyAt(local(5, 30), null).sun.altitude).toBeLessThan(-6);
    expect(skyAt(local(6, 30), null).sun.altitude).toBeGreaterThan(6);
    const there = skyAt(local(22), { latitude: 45, longitude: -new Date(local(22)).getTimezoneOffset() / 4 });
    expect(skyAt(local(22), null).moon).toEqual(there.moon);
  });

  it("takes the place from the weather, and none from an older brain's or a wrong one", () => {
    const weather = protocol.widgets.valid.filter((w) => w.name === "weather").map((w) => w.payload as Parameters<typeof placeOf>[0]);
    expect(weather.map(placeOf)).toContainEqual({ latitude: expect.any(Number), longitude: expect.any(Number) });
    expect(weather.map(placeOf)).toContain(null);
    expect(placeOf(null)).toBeNull();
    expect(placeOf({ latitude: 0, longitude: 0 })).toEqual({ latitude: 0, longitude: 0 });
    expect(placeOf({ latitude: 91, longitude: 0 })).toBeNull();
    expect(placeOf({ latitude: 0, longitude: 181 })).toBeNull();
    expect(placeOf({ latitude: 40, longitude: null })).toBeNull();
  });
});
