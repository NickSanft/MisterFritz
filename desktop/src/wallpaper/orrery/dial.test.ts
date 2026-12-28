import { describe, expect, it } from "vitest";
import { days, phase, skyAt } from "../../shared/sky";
import { NODE_R, nodeArc, nodeAt, radiusFor, type Spread } from "../circle";
import { TAU } from "../study/pen";
import {
  DAY, MARKS, SIGNS, UP, WHEELS, WHEEL_NAMES, YEAR, crossings, dialOn, earthOn, earthWay, heights, hourAt, hourNow, inPlace, marksFor, moonAt, on, roundSun,
  signAt, wheelsNow,
} from "./dial";

const [WIDE, HIGH] = [1886, 1103];
/** The middle of the PC's own hours, where the sun is highest at about
 * twelve by its clock, whatever zone the test runs in. */
const middle = (ms: number): number => -new Date(ms).getTimezoneOffset() / 4;
const at = (month: number, day: number, hour = 12): number => new Date(2026, month - 1, day, hour).getTime();
const turn = (a: number): number => ((a % TAU) + TAU) % TAU;
/** How far one angle is from another, the short way. */
const apart = (a: number, b: number): number => Math.min(turn(a - b), turn(b - a));
const d = dialOn(WIDE, HIGH, { x: 1490, y: 728, size: 573 });

describe("the day's dial", () => {
  it("is round him, as large as his circle is, and on the page where nobody stands", () => {
    expect(d).toEqual({ x: 1490, y: 728, r: radiusFor(573) });
    for (const [w, h] of [[1886, 1103], [2560, 1080], [1080, 1920], [800, 600]] as const) {
      const alone = dialOn(w, h, null);
      expect(alone.x + alone.r * 1.2).toBeLessThan(w);
      expect(alone.x - alone.r * 1.2).toBeGreaterThan(0);
      expect(alone.y + alone.r * 1.2).toBeLessThan(h);
      expect(alone.y - alone.r * 1.2).toBeGreaterThan(0);
      // The icons, and the cards, are at the left of a wide one.
      if (w > h) expect(alone.x).toBeGreaterThan(w / 2);
    }
  });

  it("has noon at the top and midnight at the bottom, and goes as a clock does", () => {
    const [x, y] = on(d, 1, hourAt(12));
    expect(x).toBeCloseTo(d.x);
    expect(y).toBeCloseTo(d.y - d.r);
    expect(on(d, 1, hourAt(0))[1]).toBeCloseTo(d.y + d.r);
    // Six in the morning at the left of him, six in the evening at the right.
    expect(on(d, 1, hourAt(6))[0]).toBeCloseTo(d.x - d.r);
    expect(on(d, 1, hourAt(18))[0]).toBeCloseTo(d.x + d.r);
    expect(hourNow(new Date(2026, 11, 26, 21, 30).getTime())).toBeCloseTo(21.5);
  });

  it("has the sun come up and go down when it does there", () => {
    const of = (month: number, day: number, latitude: number): number[] => crossings(heights(at(month, day), { latitude, longitude: middle(at(month, day)) }, 96));
    // The solstices at 36 north: about 9 h 45 and 14 h 35 of day.
    for (const [month, long] of [[12, 9.75], [6, 14.6]] as const) {
      const [up, down] = of(month, 21, 36);
      expect(down! - up!).toBeCloseTo(long, 0);
      expect((up! + down!) / 2, "about noon").toBeCloseTo(12, 0);
    }
    expect(of(12, 21, -36)[1]! - of(12, 21, -36)[0]!, "the south's summer").toBeCloseTo(14.6, 0);
    // As the sky itself has it, to a couple of minutes.
    const place = { latitude: 36, longitude: middle(at(12, 21)) };
    const [up] = crossings(heights(at(12, 21), place, 96));
    const then = new Date(2026, 11, 21).getTime() + up! * 3600e3;
    expect(skyAt(then, place).sun.altitude).toBeCloseTo(UP, 0);
  });

  it("is all day or all night where the sun doesn't go down, or come up", () => {
    const of = (month: number, latitude: number): number[] => heights(at(month, 21), { latitude, longitude: middle(at(month, 21)) }, 96);
    for (const [month, latitude, day] of [[6, 75, true], [12, 75, false], [6, -75, false], [12, -90, true]] as const) {
      expect(crossings(of(month, latitude))).toEqual([]);
      expect(of(month, latitude).every((h) => h > UP === day), `${month} at ${latitude}`).toBe(true);
    }
  });

  it("is from six to six with no town to go by", () => {
    const [up, down] = crossings(heights(at(12, 21, 17), null, 96));
    expect(up).toBeCloseTo(6, 0);
    expect(down).toBeCloseTo(18, 0);
  });

  it("is the same day whatever the hour now", () => {
    const place = { latitude: 36, longitude: middle(at(3, 20)) };
    const [one, other] = [1, 23].map((h) => crossings(heights(at(3, 20, h), place, 96)));
    one!.forEach((h, i) => expect(Math.abs(h - other![i]!)).toBeLessThan(0.05));
  });
});

describe("the moon on it", () => {
  it("is by the sun when it is new, over against it when full, and a quarter behind at the first", () => {
    expect(moonAt(15, 0).angle).toBeCloseTo(hourAt(15));
    expect(apart(moonAt(15, 0.5).angle, hourAt(3))).toBeCloseTo(0);
    // The first quarter: highest as the sun goes down at six, its lit side
    // the sun's, at the right.
    const first = moonAt(18, 0.25);
    expect(apart(first.angle, hourAt(12))).toBeCloseTo(0);
    expect(apart(first.lit, 0)).toBeCloseTo(0);
    // The last: highest as it comes up at six, lit from the left.
    const last = moonAt(6, 0.75);
    expect(apart(last.angle, hourAt(12))).toBeCloseTo(0);
    expect(apart(last.lit, Math.PI)).toBeCloseTo(0);
  });

  it("is over his head within an hour or so of when it is highest in the sky", () => {
    for (let day = 3; day <= 28; day += 5) {
      const noon = at(10, day);
      const place = { latitude: 36, longitude: middle(noon) };
      const hours = Array.from({ length: 145 }, (_, i) => noon + (i - 72) * 600e3);
      const highest = hours.reduce((a, b) => (skyAt(b, place).moon.altitude > skyAt(a, place).moon.altitude ? b : a));
      const { angle } = moonAt(hourNow(highest), phase(days(highest)).at);
      expect((apart(angle, hourAt(12)) / TAU) * 24, new Date(highest).toISOString()).toBeLessThan(1.2);
    }
  });
});

describe("the planets' wheels", () => {
  it("are clear of the day and of each other, from the innermost out, the year round them all", () => {
    const radii = WHEEL_NAMES.map((n) => WHEELS[n]);
    expect(radii[0]).toBeGreaterThan(DAY.outer + 0.25);
    radii.slice(1).forEach((r, i) => expect(r - radii[i]!).toBeGreaterThan(0.12));
    expect(YEAR.inner).toBeGreaterThan(radii.at(-1)! + 0.2);
  });

  it("go against the clock, the earth once in a year and Mercury four times", () => {
    const start = at(1, 10);
    for (const [name, long] of [["earth", 365.25], ["mercury", 87.97], ["mars", 686.98]] as const) {
      const [then, week, round] = [0, 7, long].map((n) => roundSun(wheelsNow(start + n * 864e5)[name], 0, 0));
      expect(turn(then! - week!), name).toBeGreaterThan(0);
      expect(turn(then! - week!), name).toBeLessThan(1);
      expect(apart(then!, round!), name).toBeLessThan(0.05);
    }
  });

  it("have the earth where today is on the year, whatever way that is turned", () => {
    for (const [month, day] of [[1, 1], [3, 20], [7, 4], [12, 31]] as const) {
      const { earth } = wheelsNow(at(month, day));
      expect(apart(roundSun(earthOn(2026, month - 1, day), earth, 1.234), 1.234)).toBeLessThan(0.02);
    }
    // To the hour or so: it is noon there as it is by the PC's clock.
    for (const month of [1, 4, 7, 10]) expect(apart(roundSun(earthOn(2026, month - 1, 9), wheelsNow(at(month, 9)).earth, 1), 1)).toBeLessThan(1e-3);
    // The equinoxes and the solstices, by what is written there.
    for (const [month, day, lon] of [[3, 20, 180], [6, 21, 270], [9, 23, 0], [12, 21, 90]] as const) {
      expect(apart((earthOn(2026, month - 1, day) / 360) * TAU, (lon / 360) * TAU)).toBeLessThan(0.02);
    }
  });
});

describe("which way the earth is", () => {
  const seen = (dial: typeof d, way: number, r: number, cards: readonly { left: number; top: number; right: number; bottom: number }[]): boolean => {
    const [x, y] = on(dial, r, way);
    return x > 0 && y > 0 && x < WIDE && y < HIGH && !cards.some((b) => x > b.left && x < b.right && y > b.top && y < b.bottom);
  };

  it("is towards the page's middle from where he stands, on the page", () => {
    for (const him of [{ x: 1490, y: 728, size: 573 }, { x: 1650, y: 860, size: 460 }, { x: 300, y: 860, size: 460 }, { x: 943, y: 200, size: 300 }]) {
      const dial = dialOn(WIDE, HIGH, him);
      const way = earthWay(dial, WIDE, HIGH, []);
      expect(apart(way, Math.atan2(HIGH / 2 - him.y, WIDE / 2 - him.x))).toBeLessThan(0.6);
      expect(seen(dial, way, WHEELS.earth, []), JSON.stringify(him)).toBe(true);
    }
    // In the middle himself, and so large that the year is off the page.
    const large = dialOn(WIDE, HIGH, { x: 943, y: 560, size: 920 });
    expect(seen(large, earthWay(large, WIDE, HIGH, []), WHEELS.earth, [])).toBe(true);
  });

  it("is turned from a card that would have the earth or today behind it, and no further for one that wouldn't", () => {
    const free = earthWay(d, WIDE, HIGH, []);
    const [x, y] = on(d, YEAR.inner, free);
    const over = { left: x - 150, top: y - 80, right: x + 150, bottom: y + 80 };
    const way = earthWay(d, WIDE, HIGH, [over], free);
    expect(way).not.toBe(free);
    for (const r of [WHEELS.earth, YEAR.inner]) expect(seen(d, way, r, [over])).toBe(true);
    // The card gone, the sky doesn't turn back.
    expect(earthWay(d, WIDE, HIGH, [], way)).toBe(way);
    expect(earthWay(d, WIDE, HIGH, [{ left: 0, top: 0, right: 200, bottom: 100 }], free)).toBe(free);
  });

  it("is towards the middle where no way will do", () => {
    const all = { left: 0, top: 0, right: WIDE, bottom: HIGH };
    expect(earthWay(d, WIDE, HIGH, [all])).toBeCloseTo(Math.atan2(HIGH / 2 - d.y, WIDE / 2 - d.x));
  });
});

describe("his cards' marks", () => {
  const RING: [number, number] = [-Math.PI, Math.PI];
  const CARDS = [{ left: 110, top: 30, right: 450, bottom: 210 }, { left: 566, top: 400, right: 910, bottom: 548 }];
  const heightsOf = (all: number[]): number[] => all.map((a) => on(d, MARKS, a)[1]);

  it("are each in the place of one of the ring's signs, from the top down, on the cards' side of him", () => {
    for (const n of [1, 3, 5, 8]) {
      for (const side of [-1, 1]) {
        const cards = side < 0 ? CARDS : CARDS.map((b) => ({ ...b, left: b.left + 1700, right: b.right + 1700 }));
        const all = marksFor(d, n, RING, cards);
        expect(all).toHaveLength(n);
        for (const a of all) expect(Math.min(...Array.from({ length: SIGNS }, (_, i) => apart(a, signAt(i))))).toBeLessThan(1e-9);
        expect(new Set(all.map((a) => turn(a).toFixed(6))).size).toBe(n);
        if (n > 5) continue;
        expect(heightsOf(all)).toEqual([...heightsOf(all)].sort((a, b) => a - b));
        for (const a of all) expect(Math.sign(Math.cos(a))).toBe(side);
      }
    }
    expect(marksFor(d, 0, RING, CARDS)).toEqual([]);
  });

  it("are at his left with no card to go by", () => {
    for (const a of marksFor(d, 3, RING, [])) expect(Math.cos(a)).toBeLessThan(0);
  });

  it.each([[1160, 640], [726, 946]])("go elsewhere on the ring where a card is over their own places: him at %d, it at %d", (x, left) => {
    const dial = dialOn(WIDE, HIGH, { x, y: 600, size: 573 });
    const card = { left, top: 520, right: left + 300, bottom: 820 };
    const spread: Spread = (n, arc) => marksFor(dial, n, arc, [card]);
    const under = (all: number[]): number => all.filter((a) => {
      const p = nodeAt({ ...dial, r: dial.r * MARKS }, a);
      return p.x > card.left - NODE_R && p.x < card.right + NODE_R && p.y > card.top - NODE_R && p.y < card.bottom + NODE_R;
    }).length;
    expect(under(spread(5, [...RING]))).toBeGreaterThan(0);
    const arc = nodeArc(dial.x, dial.y, dial.r * MARKS, WIDE, HIGH, [card], 5, spread)!;
    expect(under(spread(5, arc))).toBe(0);
    // Upwards or down, they are as far apart.
    expect(spread(5, arc)).toHaveLength(5);
    expect(new Set(spread(5, arc)).size).toBe(5);
  });

  it("keep to what there is of the ring, closer where it is short", () => {
    // Any stretch of it, wherever it begins between two signs.
    for (let from = -3; from < 3; from += 0.037) {
      for (const long of [0.3, 0.7, 1.31, 2, 3.7]) {
        for (const a of marksFor(d, 4, [from, from + long], CARDS)) {
          expect(a, `${from} for ${long}`).toBeGreaterThanOrEqual(from - 1e-9);
          expect(a, `${from} for ${long}`).toBeLessThanOrEqual(from + long + 1e-9);
        }
      }
    }
    for (const arc of [[2, 4.4], [2.4, 3.8], [-0.6, 0.6], [2.6, 3.3]] as [number, number][]) {
      const all = marksFor(d, 5, arc, CARDS);
      for (const a of all) {
        expect(a).toBeGreaterThanOrEqual(arc[0] - 1e-9);
        expect(a).toBeLessThanOrEqual(arc[1] + 1e-9);
      }
      expect(new Set(all.map((a) => a.toFixed(4))).size, String(arc)).toBe(5);
      expect(heightsOf(all)).toEqual([...heightsOf(all)].sort((a, b) => a - b));
    }
  });
});

describe("the Sun's place", () => {
  it("is his while he stands in it, and less so the further he is moved off it", () => {
    const by = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 2].map((r) => inPlace(d, { x: d.x + r * d.r, y: d.y }));
    expect([by[0], by[1], by[5], by[6]]).toEqual([1, 1, 0, 0]);
    expect(by).toEqual([...by].sort((a, b) => b - a));
    expect(by[3]).toBeGreaterThan(0);
    expect(by[3]).toBeLessThan(1);
  });
});
