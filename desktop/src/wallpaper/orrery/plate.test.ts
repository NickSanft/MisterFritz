import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Accent, Mood } from "../../shared/settings";
import { skyAt, type Place } from "../../shared/sky";
import { contrast } from "../../shared/testContrast";
import { circleReach, type CircleFrame, type Glyphs } from "../circle";
import { css, type Rgb } from "../study/pen";
import { DARKS } from "../study/room";
import { TestPath, stubCanvases, testPen } from "../study/testPen";
import { dialOn, earthWay, type Dial } from "./dial";
import { DYES, SUN_REACH, bake, bandOf, drawSun, groundOf, nightness, sunGlow, type Plate } from "./plate";
import { drawThreads, threadsReach } from "./threads";

const MOODS = Object.keys(DARKS) as Mood[];
const ACCENTS = Object.keys(DYES) as Accent[];

beforeEach(() => void stubCanvases());
afterEach(() => void vi.unstubAllGlobals());

const hex = (c: Rgb): string => `#${css(c).match(/\d+/g)!.slice(0, 3).map((n) => Number(n).toString(16).padStart(2, "0")).join("")}`;

const plate = (more: Partial<Plate> & { him?: Parameters<typeof dialOn>[2] } = {}): Plate => {
  const [width, height] = [more.width ?? 1886, more.height ?? 1103];
  const dial = dialOn(width, height, more.him === undefined ? { x: 1490, y: 728, size: 573 } : more.him);
  return { width, height, dpr: 1, dial, way: earthWay(dial, width, height, []), ms: new Date(2026, 11, 26, 21, 41).getTime(), place: null, accent: "brand", dark: DARKS.dusk, twelves: true, ...more };
};
const seen = (p: Plate) => {
  const { pen, seen: s } = testPen({ width: p.width * p.dpr, height: p.height * p.dpr });
  bake(pen as CanvasRenderingContext2D, p);
  return s;
};

describe("the orrery's picture", () => {
  it("is all of the page and can be drawn, whatever its size, its colours and where he stands", () => {
    for (const p of [
      plate(), plate({ him: null }), plate({ dpr: 2 }), plate({ width: 1080, height: 1920, him: null }), plate({ width: 800, height: 600, him: { x: 700, y: 500, size: 200 } }),
      plate({ him: { x: 943, y: 560, size: 1000 } }), plate({ him: { x: 20, y: 40, size: 160 } }),
      ...MOODS.flatMap((mood) => ACCENTS.map((accent) => plate({ accent, dark: DARKS[mood], twelves: false }))),
    ]) {
      const s = seen(p);
      expect(s.left).toBeLessThanOrEqual(0);
      expect(s.top).toBeLessThanOrEqual(0);
      expect(s.right).toBeGreaterThanOrEqual(p.width * p.dpr);
      expect(s.bottom).toBeGreaterThanOrEqual(p.height * p.dpr);
      expect(s.marks).toBeGreaterThan(200);
    }
  });

  it("can be drawn at any hour of the year, anywhere, a new moon and a full one", () => {
    const places: (Place | null)[] = [null, { latitude: 36, longitude: -86 }, { latitude: 80, longitude: 20 }, { latitude: -90, longitude: 0 }];
    for (const place of places) {
      for (let i = 0; i < 24; i++) seen(plate({ place, ms: new Date(2026, i % 12, 1 + ((i * 5) % 28), (i * 7) % 24, 13).getTime() }));
    }
    // A leap day, and the year's own ends.
    for (const then of [new Date(2028, 1, 29, 12), new Date(2026, 11, 31, 23, 59, 59), new Date(2027, 0, 1)]) seen(plate({ ms: then.getTime() }));
  });

  it("is as light as the sun is high at that minute, and not at the quarter before", () => {
    const place = { latitude: 36, longitude: 0 };
    for (let minute = 1; minute < 24 * 60; minute += 97) {
      const p = plate({ place, ms: new Date(2026, 11, 28, 0, minute).getTime() });
      const { pen } = testPen({ width: p.width, height: p.height });
      const stops: string[][] = [];
      const radial = (): object => {
        const mine: string[] = [];
        stops.push(mine);
        return { addColorStop: (_: number, colour: string) => mine.push(colour) };
      };
      bake(new Proxy(pen, { get: (t, k) => (k === "createRadialGradient" ? radial : Reflect.get(t, k)), set: (t, k, v) => Reflect.set(t, k, v) }) as CanvasRenderingContext2D, p);
      expect(stops[0], `minute ${minute}`).toEqual(groundOf(p.accent, p.dark, skyAt(p.ms, place).sun.altitude).stops.map(([, colour]) => css(colour)));
    }
  });

  it("has more stars by night, and none by day", () => {
    const noon = seen(plate({ ms: new Date(2026, 11, 26, 12).getTime() })).marks;
    const night = seen(plate()).marks;
    expect(night - noon).toBeGreaterThan(200);
    expect([nightness(20), nightness(-20)]).toEqual([0, 1]);
  });

  it("is dark enough anywhere for the icons' white names: 7:1, by its light and by the day's band", () => {
    for (const mood of MOODS) {
      for (const accent of ACCENTS) {
        for (let sun = -60; sun <= 78; sun += 2) {
          const { stops } = groundOf(accent, DARKS[mood], sun);
          // Under the sun's own light, at its middle, where the ground is palest.
          const glow = sunGlow(sun);
          const lit = stops[0]![1].map((v, i) => v + (glow.colour[i]! - v) * glow.alpha) as unknown as Rgb;
          for (const c of [lit, bandOf(accent, DARKS[mood], sun)]) {
            expect(contrast("#ffffff", hex(c)), `${mood} ${accent}, the sun at ${sun}: ${hex(c)}`).toBeGreaterThanOrEqual(7);
          }
        }
      }
    }
  });
});

describe("the Sun where he isn't", () => {
  it("is within its reach, and nothing at all while he stands there", () => {
    const d: Dial = { x: 500, y: 400, r: 280 };
    const { pen, seen: s } = testPen();
    drawSun(pen, d, 0);
    expect(s.marks).toBe(0);
    drawSun(pen, d, 1);
    expect(s.marks).toBeGreaterThan(2);
    for (const far of [500 - s.left, s.right - 500, 400 - s.top, s.bottom - 400]) expect(far).toBeLessThanOrEqual(280 * SUN_REACH + 1e-6);
    // Small, it is drawn with the same lines, within it still.
    const small = testPen();
    drawSun(small.pen, { ...d, r: 60 }, 0.5);
    expect(small.seen.right - 500).toBeLessThanOrEqual(60 * SUN_REACH + 1e-6);
  });
});

describe("the threads to his cards", () => {
  const glyphs: Glyphs = () => ({ stroke: new TestPath() as unknown as Path2D, fill: null });
  const frame = (more: Partial<CircleFrame> = {}): CircleFrame => ({
    x: 500, y: 400, r: 200, presence: 1, spin: 0,
    nodes: [{ name: "clock", angle: 3, lit: true, sigil: "clock" }, { name: "weather", angle: 2.5, lit: false, sigil: "skyNight" }], ...more,
  });

  it("go from him to their marks, within their reach, in each accent", () => {
    for (const accent of ACCENTS) {
      const { pen, seen: s } = testPen();
      drawThreads(pen, frame(), accent, glyphs);
      expect(s.marks).toBeGreaterThan(5);
      for (const far of [500 - s.left, s.right - 500, 400 - s.top, s.bottom - 400]) expect(far).toBeLessThanOrEqual(threadsReach(200));
    }
    expect(threadsReach(200)).toBeLessThan(circleReach(200) + 10);
  });

  it("are nothing while he is gone, nor for no card", () => {
    const { pen, seen: s } = testPen();
    drawThreads(pen, frame({ presence: 0 }), "brand", glyphs);
    drawThreads(pen, frame({ nodes: [] }), "brand", glyphs);
    expect(s.marks).toBe(0);
  });
});
