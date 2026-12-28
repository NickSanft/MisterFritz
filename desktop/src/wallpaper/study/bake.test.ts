/**
 * The study painted on a canvas that refuses what a real one would drop
 * without a word (testPen.ts): at every kind of hour and weather, and on every
 * shape of screen.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { skyAt } from "../../shared/sky";
import { bake } from "./bake";
import { HIGH, UNASKED, fallOn, sheetOn, type Fall } from "./camera";
import { KINDS, PLACES, stand } from "./gold";
import { hourOf, type Weather } from "./hour";
import { LIVES, PARTS, draw, flicker, lives } from "./life";
import { DOOR, drawRoom } from "./plate";
import { drawShadow, feetOf, grounded, reachOf } from "./shadow";
import { drawView } from "./view";
import { stubCanvases, testPen, type Seen } from "./testPen";
import { frameSpan, HEADROOM, MARGIN } from "../../avatar/framing";

let made: { width: number; height: number }[] = [];
beforeEach(() => {
  made = stubCanvases();
});
afterEach(() => void vi.unstubAllGlobals());

const PLACE = { latitude: 36, longitude: 0 };
/** Midwinter: before dawn, at sunrise, noon, sunset and late, by turns. */
const AT = [5, 7.2, 12, 16.9, 23].map((h) => Date.UTC(2026, 11, 27) + h * 3.6e6);
const GOLD = stand([...KINDS, "a new one"], [], { left: 0, right: 2000 }, []);
const WEATHERS: readonly Weather[] = ["fair", "broken", "grey", "fog", "rain", "snow", "storm"];

function paint(at: number, weather: Weather, [width, height, dpr]: readonly [number, number, number], fall: Fall = UNASKED, lit = true, accent: "brand" | "abyssal" | "ember" = "brand"): Seen {
  const sky = skyAt(at, PLACE);
  const { pen, seen } = testPen();
  bake(pen as CanvasRenderingContext2D, { sheet: sheetOn(width, height, dpr), hour: hourOf(sky, weather, lit), sun: sky.sun.altitude, fall, accent, dark: [8, 7, 11], clouds: 3.7, gold: GOLD });
  return seen;
}

describe("the study's picture", () => {
  it("is painted at every hour, in every weather, with its candles lit or out", () => {
    AT.forEach((at, i) => WEATHERS.forEach((w, j) => expect(paint(at, w, [1920, 1200, 1], UNASKED, (i + j) % 3 > 0).marks, `${w}, ${new Date(at).toISOString()}`).toBeGreaterThan(2000)));
  });

  it("has what stands in gold on its shelves drawn, and drawn again in the light it throws back", () => {
    const [with_, without] = [GOLD, []].map((gold) => {
      const { pen, seen } = testPen();
      bake(pen as CanvasRenderingContext2D, { sheet: sheetOn(1920, 1200, 1), hour: hourOf(skyAt(AT[4]!, PLACE), "fair", true), sun: -40, fall: UNASKED, accent: "brand", dark: [8, 7, 11], clouds: 3.7, gold });
      return seen.marks;
    });
    // Its place, its dark side and foot, its light side, its edge, its board; then that.
    expect(with_! - without!).toBe(GOLD.length * 7);
  });

  it("has nothing else of the room over what stands in gold, wherever that is", () => {
    const each: { left: number; top: number; right: number; bottom: number }[] = [];
    drawRoom(testPen(undefined, each).pen, sheetOn(1920, 1200, 1), PLACES.map((place) => ({ kind: "ring", place })));
    for (const { box } of PLACES) {
      const its = each.findIndex((e) => Math.abs(e.left - (box.left - 0.5)) < 1e-6 && Math.abs(e.top - box.top) < 1e-6);
      expect(its).toBeGreaterThan(0);
      const over = each.slice(its + 1).filter((e) => e.left < box.right - 1 && e.right > box.left + 1 && e.top < box.bottom - 1 && e.bottom > box.top + 1);
      // But for its own foot, at the bottom of it.
      expect(over.filter((e) => !(e.top > box.bottom - 4 && e.left > box.left && e.right < box.right)), `${box.left}, ${box.top}`).toEqual([]);
    }
  });

  it("covers a page of any shape, to its last pixels, and gives back every canvas it made on the way", () => {
    for (const [i, page] of ([[1886, 1103, 1], [3440, 1440, 1], [1080, 1920, 1.25], [1280, 720, 1], [5120, 1440, 1]] as const).entries()) {
      made.length = 0;
      const seen = paint(AT[i]!, WEATHERS[i]!, page, fallOn([1500, 0, 2600, 1250, 1390][i]!, 1050)!, true, (["brand", "abyssal", "ember"] as const)[i % 3]);
      const [w, h] = [page[0] * page[2], page[1] * page[2]];
      expect(seen.left, String(page)).toBeLessThanOrEqual(0);
      expect(seen.top).toBeLessThanOrEqual(0);
      expect(seen.right).toBeGreaterThanOrEqual(w);
      expect(seen.bottom).toBeGreaterThanOrEqual(h);
      // The light on the room, and in the air, which are drawn smaller: with
      // their edges off the page, by as much as one is smoothed over.
      for (const share of [0.5, 0.25]) {
        const whole = seen.laid.filter((c) => c.width === Math.ceil(w * share) + 4);
        expect(whole, String(share)).toHaveLength(1);
        const { left, top, right, bottom } = whole[0]!;
        expect(Math.max(left, top)).toBeLessThan(-1.99 / share);
        expect(Math.min(right - w, bottom - h)).toBeGreaterThan(1.99 / share);
      }
      // But the grain's small tile, and the sky's half-size one.
      const left = made.filter((c) => c.width > 0);
      expect(left.reduce((n, c) => n + c.width * c.height, 0), "held on to").toBeLessThan(200_000);
      expect(made.length).toBeGreaterThan(5);
    }
  });
});

describe("its night sky", () => {
  it("has no star in front of a cloud, and some in every gap", () => {
    for (const [w, least, most] of [["fair", 40, 125], ["broken", 1, 60]] as const) {
      const counts = [0, 1.7, 5.2, 9.9].map((clouds) => {
        const { pen, seen } = testPen();
        const dots: string[] = [];
        const kept = new Proxy(pen, { set: (o, k, v) => {
          if (k === "fillStyle" && typeof v === "string" && /^rgba\((233,193,120|236,231,248),/.test(v)) dots.push(v);
          return Reflect.set(o, k, v);
        } });
        drawView(kept, { ...hourOf(skyAt(AT[4]!, PLACE), w, true), moon: null }, clouds);
        expect(seen.marks).toBeGreaterThan(20);
        return dots.length;
      });
      for (const n of counts) {
        expect(n, w).toBeGreaterThanOrEqual(least);
        expect(n, w).toBeLessThanOrEqual(most);
      }
    }
  });
});

describe("what moves in the study", () => {
  it("keeps to its own part of it, each at any moment", () => {
    for (const w of WEATHERS) {
      for (const at of AT) {
        const h = hourOf(skyAt(at, PLACE), w, true);
        for (const name of LIVES) {
          if (!lives(name, h)) continue;
          for (const t of [0, 0.5, 7.3, 1234.56, 86_400.9]) {
            const { pen, seen } = testPen();
            // The flames, drawn as far to either side as they are.
            draw(name, pen, h, t, at + t * 1000, name === "flames" ? [-1, 0, 1][Math.round(t) % 3] : 0);
            const { x, y, width, height } = PARTS[name];
            // What falls is cut to the window's lights as it is drawn.
            if (name !== "fall" && seen.marks) {
              const [left, top, right, bottom] = [seen.left - x, seen.top - y, x + width - seen.right, y + height - seen.bottom];
              expect(Math.min(left, top, right, bottom), `${name}, ${w}, ${t}: ${JSON.stringify(seen)}`).toBeGreaterThanOrEqual(0);
            }
          }
        }
      }
    }
  });

  it("draws the flames to the side he is on, and up a little, by no more than their own width", () => {
    const h = hourOf(skyAt(AT[0]!, PLACE), "fair", true);
    const tips = (...lean: number[]): [number, number][] => {
      const found: [number, number][] = [];
      const { pen } = testPen();
      const watched = new Proxy(pen, {
        get: (own, k) => (k === "bezierCurveTo" ? (...a: number[]) => void found.push([a[4]!, a[5]!]) : Reflect.get(own, k)),
        set: (own, k, v) => Reflect.set(own, k, v),
      });
      draw("flames", watched, h, 3, 0, ...lean);
      // Each is an outer and an inner one, up one side and down the other.
      return found.filter((_, i) => i % 4 === 0);
    };
    const still = tips();
    expect(still).toHaveLength(3);
    expect(tips(0)).toEqual(still);
    for (const side of [-1, 1]) for (const [i, [x, y]] of tips(side).entries()) {
      expect((x - still[i]![0]) * side).toBeGreaterThan(4);
      expect((x - still[i]![0]) * side).toBeLessThan(12.6);
      expect(still[i]![1] - y).toBeGreaterThan(1);
    }
  });

  it("swings the pendulum the whole width of the clock's glass, and never behind its frame", () => {
    const h = hourOf(skyAt(AT[2]!, PLACE), "fair", true);
    let [left, right] = [Infinity, -Infinity];
    for (let t = 0; t < 2; t += 0.05) {
      const { pen, seen } = testPen();
      draw("pendulum", pen, h, t, 0);
      left = Math.min(left, seen.left);
      right = Math.max(right, seen.right);
      // It hangs from above the point of the glass.
      expect(seen.top).toBeLessThan(DOOR.spring - Math.sqrt(40 ** 2 - 15 ** 2));
    }
    expect([left - DOOR.x, DOOR.x + DOOR.width - right].every((gap) => gap > 0.5 && gap < 3), `${left}, ${right}`).toBe(true);
  });

  it("is there when there is any of it: no flame while the candles are out, rain in the rain", () => {
    const now = (w: Weather, lit: boolean, at = AT[4]!): string[] => {
      const h = hourOf(skyAt(at, PLACE), w, lit);
      return LIVES.filter((name) => lives(name, h));
    };
    expect(now("fair", true)).toEqual(["motes", "glow", "embers", "hands", "pendulum", "flames"]);
    expect(now("fair", false)).toEqual(["motes", "embers", "hands", "pendulum"]);
    expect(now("rain", true)).toContain("fall");
    expect(now("snow", true)).toContain("fall");
    expect(now("storm", false, AT[2])).toContain("fall");
  });

  it("wavers, between a flame that is low and one that is high, and never leaps", () => {
    let was = flicker(0, 1.3);
    for (let t = 0; t < 900; t += 0.05) {
      const is = flicker(t, 1.3);
      expect(is).toBeGreaterThanOrEqual(0.62);
      expect(is).toBeLessThanOrEqual(1);
      expect(Math.abs(is - was)).toBeLessThan(0.05);
      was = is;
    }
    expect(new Set(Array.from({ length: 40 }, (_, i) => flicker(i * 1.3, 1.3))).size).toBe(3);
  });

  it("tells the time by its hands", () => {
    const h = hourOf(skyAt(AT[4]!, PLACE), "fair", true);
    const reach = (hour: number, minute: number): Seen => {
      const { pen, seen } = testPen();
      draw("hands", pen, h, 0, new Date(2026, 11, 27, hour, minute).getTime());
      return seen;
    };
    const { x, y, width, height } = PARTS.hands;
    const [cx, cy] = [x + width / 2, y + height / 2];
    // At six they are one line, up and down; at a quarter to three, across.
    const six = reach(18, 0);
    expect([Math.round(cy - six.top), Math.round(six.bottom - cy)]).toEqual([30, 21]);
    expect(six.right - six.left).toBeLessThan(8);
    const quarter = reach(14, 45);
    expect(cx - quarter.left).toBeGreaterThan(29);
    expect(quarter.right - cx).toBeGreaterThan(18);
    expect(cy - quarter.top).toBeLessThan(8);
  });
});

describe("his shadow", () => {
  it("is at his feet, as he is framed in his window and followed by the scene", () => {
    // His window as the avatar's page frames him, `size` tall, his core where
    // the shell has it (wallpaper.rs, core_of: the middle of what is below the
    // bubble's room).
    const size = 900;
    const { centerY, distance } = frameSpan(0, 1.8, 30, MARGIN, HEADROOM);
    const view = 2 * distance * Math.tan((15 * Math.PI) / 180);
    const down = (world: number): number => ((centerY + view / 2 - world) / view) * size;
    const core = size * (HEADROOM + (1 - HEADROOM) / 2);
    const feet = feetOf({ x: 400, y: 100 + core, size });
    expect(feet.x).toBe(400);
    expect(feet.y).toBeCloseTo(100 + down(0), 6);
    expect(feet.tall).toBeCloseTo(down(0) - down(1.8), 6);
  });

  it("keeps within its reach, at any size of him, and is there on the floor alone", () => {
    const s = sheetOn(1886, 1103, 2);
    const h = hourOf(skyAt(AT[4]!, PLACE), "fair", true);
    for (const size of [120, 460, 1100]) {
      const feet = feetOf({ x: 900, y: 700, size });
      const { pen, seen } = testPen();
      drawShadow(pen, feet, h, 1, 2);
      // A blur of ten spreads three times as far.
      const blur = (30 * feet.tall) / 764;
      expect(Math.max(feet.x - seen.left, seen.right - feet.x, feet.y - seen.top, seen.bottom - feet.y) + blur).toBeLessThanOrEqual(reachOf(feet));
    }
    const at = (y: number): number => grounded(s, { x: 900, y: y * s.unit, tall: 300 });
    expect([at(300), at(890)]).toEqual([0, 0]);
    expect(at(920)).toBeGreaterThan(0);
    expect([at(960), at(HIGH), at(1500)]).toEqual([1, 1, 1]);
  });
});
