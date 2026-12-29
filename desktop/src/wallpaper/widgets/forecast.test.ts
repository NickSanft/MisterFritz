import { describe, expect, it } from "vitest";
import type { WeatherPayload } from "../../shared/protocol";
import { AHEAD, AHEAD_LEAST, CURVE, HOUR_MS, curveOf, hourText, outlookText, smooth, weekOf } from "./forecast";

const US = { locale: "en-US" };
const ZONE = "America/Chicago";
/** Quarter past three in the afternoon, there. */
const NOW = Date.parse("2026-11-29T15:15:00-06:00");
const at = (h: number) => new Date(Date.parse("2026-11-29T15:00:00-06:00") + h * HOUR_MS).toISOString();

type Told = { chance?: number | null; code?: number; t?: number };
/** A forecast from three o'clock on: each hour of `told` by its place, the
 * hour's own time being the END of what it tells of. */
function weather(told: Record<number, Told> = {}, more: Partial<WeatherPayload> = {}, count = 14): WeatherPayload {
  return {
    temperature: 50, feels_like: 48, high: 58, low: 39, unit: "F", code: 3, summary: "Overcast", wind: 7, wind_unit: "mph",
    is_day: true, observed_at: "2026-11-29T15:15-06:00",
    hours: Array.from({ length: count }, (_, i) => {
      const h = told[i] ?? {};
      return { at: at(i), temperature: h.t ?? 50, chance: h.chance === undefined ? 0 : h.chance, code: h.code ?? 3 };
    }),
    ...more,
  };
}
const say = (p: WeatherPayload, now: number | null = NOW, fmt = US, zone = ZONE) => outlookText(p, now, fmt, zone);

describe("what the next twelve hours have falling (plan 28, F10)", () => {
  it("is from the hour before the forecast's own time for it", () => {
    // By the figure for ten o'clock, seven hours on: rain from nine.
    expect(say(weather({ 7: { chance: 60, code: 61 } }))).toBe("Rain from about nine");
    expect(say(weather({ 1: { chance: 60, code: 61 } }))).toBe("Rain within the hour");
    expect(say(weather({ 10: { chance: 50 } }))).toBe("Rain from about midnight");
    // What is past, or past twelve hours, isn't said.
    expect(say(weather({ 0: { chance: 100, code: 61 }, 13: { chance: 100, code: 61 } }))).toBe("No rain likely");
  });

  it("may be, where it is less than likely, and never promises none", () => {
    expect(say(weather({ 7: { chance: 49 } }))).toBe("Perhaps rain about nine");
    expect(say(weather({ 1: { chance: 25 } }))).toBe("Perhaps rain within the hour");
    expect(say(weather({ 7: { chance: 24 } }))).toBe("No rain likely");
    // Its code has some, though few of the runs do.
    expect(say(weather({ 7: { chance: 5, code: 61 } }))).toBe("Perhaps rain about nine");
    // A likely one is what is said, over a possible one before it.
    expect(say(weather({ 3: { chance: 30 }, 7: { chance: 70 } }))).toBe("Rain from about nine");
    // No chance told: by the code.
    expect(say(weather({ 7: { chance: null, code: 61 }, 8: { chance: null } }))).toBe("Rain from about nine");
  });

  it("is until it ends, while it falls", () => {
    const raining = { code: 61, summary: "Light rain" };
    const wet = (n: number) => Object.fromEntries(Array.from({ length: n + 1 }, (_, i) => [i, { chance: 90, code: 61 }]));
    expect(say(weather(wet(4), raining))).toBe("Rain until about seven");
    expect(say(weather(wet(13), raining))).toBe("Rain for hours yet");
    // Over within the hour, by a forecast that has none of it.
    expect(say(weather({}, raining))).toBe("Rain until about four");
    // An hour's lull that is as likely wet isn't its end.
    expect(say(weather({ ...wet(4), 3: { chance: 60, code: 3 } }, raining))).toBe("Rain until about seven");
    // A reading over an hour old says nothing of now: the forecast does.
    expect(say(weather({ 4: { chance: 80 } }, raining), NOW + 1.5 * HOUR_MS)).toBe("Rain from about six");
    expect(say(weather({ 2: { chance: 80, code: 61 } }), NOW + 1 * HOUR_MS)).toBe("Rain until about five");
  });

  it("is what it is: snow, thunder, and rain that freezes", () => {
    expect(say(weather({ 7: { chance: 60, code: 73 } }))).toBe("Snow from about nine");
    expect(say(weather({ 7: { chance: 60, code: 95 } }))).toBe("Thunder from about nine");
    expect(say(weather({ 7: { chance: 60, code: 66 } }))).toBe("Freezing rain from about nine");
    expect(say(weather({}, { code: 75 }))).toBe("Snow until about four");
    // By how cold it is, where its code has nothing falling.
    expect(say(weather({ 7: { chance: 60, t: 30 } }))).toBe("Snow from about nine");
    expect(say(weather({ 7: { chance: 30, t: 33 } }))).toBe("Perhaps rain about nine");
    const cold = (t: number) => Object.fromEntries(Array.from({ length: 14 }, (_, i) => [i, { t }]));
    expect(say(weather(cold(20)))).toBe("No snow likely");
    expect(say(weather({ ...cold(20), 5: { t: 40 } }))).toBe("No rain likely");
    expect(say(weather(cold(1), { unit: "C" }))).toBe("No rain likely");
    expect(say(weather(cold(-1), { unit: "C" }))).toBe("No snow likely");
  });

  it("is what it turns to, while something falls: a worse one at once, a lesser once the worse is over", () => {
    /** Codes from the hour under way on, an hour each. */
    const then = (code: number, ...codes: number[]) => say(weather(Object.fromEntries(codes.map((c, i) => [i + 1, { chance: 90, code: c }])), { code }));
    const all = (n: number, code: number) => Array.from({ length: n }, () => code);
    // Rain to five, snow from then on: its hour's end isn't the rain's.
    expect(then(61, 61, 61, ...all(11, 73))).toBe("Rain, then snow about five");
    expect(then(61, 61, 61, ...all(5, 66))).toBe("Rain, freezing rain about five");
    expect(then(95, 95, ...all(12, 61))).toBe("Thunder, then rain about four");
    expect(then(66, 66, ...all(12, 95))).toBe("Freezing rain, thunder about four");
    // An hour of thunder within the rain is said, one of rain within thunder isn't.
    expect(then(61, 61, 61, 95, 61, 61)).toBe("Rain, then thunder about five");
    expect(then(95, 95, 61, 95, 61, 61)).toBe("Thunder, then rain about six");
    expect(then(95, 95, 61, 95)).toBe("Thunder until about six");
    // The reading's own, where the forecast has another by now.
    expect(then(95, ...all(3, 61))).toBe("Thunder, then rain within the hour");
    expect(then(61, 73, 73)).toBe("Rain, then snow within the hour");
    // An hour that is likely wet and doesn't say with what: more of the same.
    expect(say(weather({ 1: { chance: 90, code: 73 }, 2: { chance: 60, code: 3 }, 3: { chance: 90, code: 73 } }, { code: 73 }))).toBe("Snow until about six");
    // The same as the hour before it, not as now's.
    const vague = (code: number, ...codes: number[]) =>
      say(weather(Object.fromEntries(codes.map((c, i) => [i + 1, { chance: c === 3 ? 60 : 90, code: c }])), { code }));
    expect(vague(73, 73, 61, 61, 61, 3)).toBe("Snow, then rain about four");
    expect(vague(95, 95, 61, 3, 61)).toBe("Thunder, then rain about four");
    expect(vague(61, 61, 3, 73)).toBe("Rain, then snow about five");
  });

  it("says the hour as the owner's clock would, in its zone", () => {
    const rain = (i: number) => weather({ [i]: { chance: 60 } });
    const words = Array.from({ length: 11 }, (_, i) => say(rain(i + 2)));
    expect(words.map((w) => w!.replace("Rain from about ", ""))).toEqual([
      "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "midnight", "one", "two",
    ]);
    expect(say(rain(7), NOW, { locale: "en-GB" } as typeof US)).toBe("Rain from about 21:00");
    expect(say(rain(7), NOW, { ...US, hour12: false } as typeof US)).toBe("Rain from about 21:00");
    // Nine there is three in the morning by a clock in London, and noon in Tokyo.
    expect(say(rain(7), NOW, US, "Europe/London")).toBe("Rain from about three");
    expect(say(rain(7), NOW, US, "Asia/Tokyo")).toBe("Rain from about noon");
    // A zone whose hours aren't on the hour, written out.
    expect(say(rain(7), NOW, US, "Asia/Kathmandu")).toBe("Rain from about 8:45 AM");
  });

  it("goes by the reading's time until the clock has spoken, and is silent with too little to go by", () => {
    expect(say(weather({ 7: { chance: 60 } }), null)).toBe("Rain from about nine");
    for (const hours of [undefined, null, []]) {
      expect(say(weather({}, { hours })), String(hours)).toBeNull();
      expect(curveOf(weather({}, { hours }), NOW, US, ZONE)).toBeNull();
    }
    // As many as are left of an old one.
    expect(say(weather({}, {}, AHEAD_LEAST + 1))).toBe("No rain likely");
    expect(say(weather({}, {}, AHEAD_LEAST))).toBeNull();
    expect(say(weather(), NOW + 9 * HOUR_MS)).toBeNull();
    expect(say(weather({}, { observed_at: "soon" }), null)).toBeNull();
    // Out of order, twice over or not a time: each hour once, in order.
    const p = weather({ 7: { chance: 60 } });
    expect(say({ ...p, hours: [...p.hours!].reverse().concat(p.hours![3]!, { ...p.hours![2]!, at: "soon" }) })).toBe("Rain from about nine");
  });
});

describe("the next twelve hours, drawn (plan 28, F10)", () => {
  const drawn = (p: WeatherPayload, now: number | null = NOW, fmt = US) => curveOf(p, now, fmt, ZONE)!;
  const day = weather(Object.fromEntries([50, 52, 55, 58, 57, 54, 50, 46, 44, 42, 41, 40, 41, 43].map((t, i) => [i, { t }])), { temperature: 51 });

  it("are how warm, from the reading on, with the warmest and the coldest said", () => {
    const c = drawn(day);
    expect(c.path.startsWith(`M${c.now.x} ${c.now.y}C`)).toBe(true);
    expect(c.now.x).toBe(4);
    expect(c.marks.map((m) => m.text)).toEqual(["58°", "40°"]);
    expect(c.marks[0]!.y).toBeLessThan(c.marks[1]!.y);
    expect(c.marks[0]!.x).toBeLessThan(c.marks[1]!.x);
    expect(c.bars).toEqual([]);
    // To the edge, twelve hours on, between the hours either side of it.
    const ends = c.path.slice(c.path.lastIndexOf("C") + 1).split(" ").map(Number);
    expect(ends[4]).toBe(CURVE.width - 4);
    // Kept in its box, whatever the day.
    for (const p of [day, weather({}, { temperature: -40 }), weather({ 3: { t: 120 } })]) {
      const { marks, now } = drawn(p);
      for (const { x, y } of [...marks, now]) {
        expect(x).toBeGreaterThanOrEqual(0);
        expect(x).toBeLessThanOrEqual(CURVE.width);
        expect(y).toBeGreaterThanOrEqual(8);
        expect(y).toBeLessThanOrEqual(CURVE.height);
      }
    }
  });

  it("are nearly flat for a day that is, and say it once", () => {
    const c = drawn(weather({ 5: { t: 50.4 } }));
    expect(c.marks.map((m) => m.text)).toEqual(["50°"]);
    const flat = drawn(weather({ 5: { t: 51 } }));
    const ys = [...flat.path.matchAll(/[MC ](-?[\d.]+) (-?[\d.]+)/g)].map((m) => Number(m[2]));
    expect(Math.max(...ys) - Math.min(...ys)).toBeLessThan(4);
    // In the other unit a degree is nearly twice one of these.
    const c1 = drawn(weather({ 5: { t: 51 } }, { unit: "C" }));
    const ys1 = [...c1.path.matchAll(/[MC ](-?[\d.]+) (-?[\d.]+)/g)].map((m) => Number(m[2]));
    expect(Math.max(...ys1) - Math.min(...ys1)).toBeGreaterThan(3);
  });

  it("have the chance of rain in each hour where there is some to speak of, over that hour", () => {
    const c = drawn(weather({ 3: { chance: 10 }, 4: { chance: 50 }, 5: { chance: 100 } }));
    expect(c.bars.map((b) => b.height)).toEqual([2, 10, 20]);
    expect(new Set(c.bars.map((b) => b.y + b.height)).size).toBe(1);
    // 5 to 6 o'clock's, by the figure for 6: its middle, 2 hours and a quarter on.
    const middle = 4 + ((2.25) / AHEAD) * (CURVE.width - 8);
    expect(c.bars[0]!.x + c.bars[0]!.width / 2).toBeCloseTo(middle, 0);
    expect(drawn(weather({ 3: { chance: 24 }, 4: { chance: 10 } })).bars).toEqual([]);
    // Drawn while it falls, however small its chance by the forecast.
    expect(drawn(weather({ 1: { chance: 20, code: 61 }, 2: { chance: 15 } })).bars).toHaveLength(2);
    // As the sentence has it: by the reading, and by a later hour's code.
    expect(drawn(weather({ 1: { chance: 15 } }, { code: 61 })).bars).toHaveLength(1);
    expect(drawn(weather({ 5: { chance: 20, code: 61 } })).bars).toHaveLength(1);
  });

  it("have the hours along their foot, as the owner's clock writes them", () => {
    expect(drawn(day).hours.map((h) => h.text)).toEqual(["now", "7 PM", "11 PM", "3 AM"]);
    expect(drawn(day, NOW, { ...US, hour12: false } as typeof US).hours.map((h) => h.text)).toEqual(["now", "19:00", "23:00", "03:00"]);
    expect(drawn(day).hours.map((h) => h.anchor)).toEqual(["start", "middle", "middle", "end"]);
    // As many as the forecast still has.
    expect(drawn(day, NOW + 3 * HOUR_MS).hours.map((h) => h.text)).toEqual(["now", "10 PM", "2 AM"]);
    expect(hourText(NOW, US, "Asia/Kathmandu")).toBe("3 AM");
    expect(hourText(Date.parse("2026-11-29T15:00:00-06:00"), US, "Asia/Kathmandu")).toBe("2:45 AM");
  });

  it("go smoothly between the hours, and never past one of them", () => {
    const pts = [{ x: 0, y: 10 }, { x: 10, y: 30 }, { x: 20, y: 30 }, { x: 30, y: 5 }, { x: 40, y: 8 }];
    const d = smooth(pts);
    const curves = d.split("C").slice(1).map((c) => c.split(" ").map(Number));
    expect(curves).toHaveLength(4);
    curves.forEach(([x1, y1, x2, y2, x, y], i) => {
      const [lo, hi] = [Math.min(pts[i]!.y, pts[i + 1]!.y), Math.max(pts[i]!.y, pts[i + 1]!.y)];
      for (const v of [y1!, y2!]) {
        expect(v).toBeGreaterThanOrEqual(lo);
        expect(v).toBeLessThanOrEqual(hi);
      }
      expect(x1!).toBeGreaterThan(pts[i]!.x);
      expect(x2!).toBeLessThan(pts[i + 1]!.x);
      expect([x, y]).toEqual([pts[i + 1]!.x, pts[i + 1]!.y]);
    });
    expect([smooth([]), smooth([{ x: 1, y: 2 }])]).toEqual(["", "M1 2"]);
  });
});

describe("the week, on the weather opened", () => {
  const day = (d: string, low: number, high: number, chance: number | null = 0, code = 3) => ({ day: `2026-${d}`, low, high, chance, code });
  const week = (days: ReturnType<typeof day>[] | null, now: number | null = NOW, more: Partial<WeatherPayload> = {}) => weekOf(weather({}, { days, ...more }), now, US);

  it("is each day's sky and how warm it is, of the warmth of them all", () => {
    expect(week([day("11-29", 39.6, 58.4, 60, 61), day("11-30", 29.6, 49.6), day("12-01", 34.6, 69.6, null, 71)])).toEqual([
      { day: "Today", sky: "skyRain", chance: "60%", low: "40°", high: "58°", from: 25, wide: 47 },
      { day: "Mon", sky: "skyCloud", chance: null, low: "30°", high: "50°", from: 0, wide: 50 },
      { day: "Tue", sky: "skySnow", chance: null, low: "35°", high: "70°", from: 12.5, wide: 87.5 },
    ]);
    // All as warm as one another.
    expect(week([day("11-29", 40, 40), day("11-30", 40, 40)])!.map((d) => [d.from, d.wide])).toEqual([[0, 0], [0, 0]]);
  });

  it("has a cloud where rain is unlikely, whatever the worst of its hours", () => {
    expect(week([day("11-29", 30, 40, 24, 61), day("11-30", 30, 40, 25, 61)])!.map((d) => [d.sky, d.chance])).toEqual([["skyCloud", null], ["skyRain", "25%"]]);
  });

  it("begins with today where the weather is for, and leaves out the days that are over", () => {
    const days = [day("11-29", 30, 40), day("11-30", 30, 40), day("12-01", 30, 40)];
    const names = (now: string | null, more: object = {}) => week(days, now === null ? null : Date.parse(now), more)?.map((d) => d.day) ?? null;
    // Half past eleven at night there is the next day already by UTC.
    expect(names("2026-11-29T23:30:00-06:00")).toEqual(["Today", "Mon", "Tue"]);
    expect(names("2026-11-30T00:01:00-06:00")).toEqual(["Today", "Tue"]);
    expect(names("2026-11-30T00:01:00-06:00", { observed_at: "2026-11-30T15:15+09:00" })).toEqual(["Today", "Tue"]);
    expect(names("2026-11-29T23:30:00-06:00", { observed_at: "2026-11-30T14:30+09:00" }), "in Tokyo").toEqual(["Today", "Tue"]);
    // By the reading's own time until the clock has spoken.
    expect(names(null)).toEqual(["Today", "Mon", "Tue"]);
    expect(names("2026-12-01T09:00:00-06:00"), "one alone says no more than the card does").toBeNull();
  });

  it("is nothing by an older brain, or of what can't be read", () => {
    expect(week(null)).toBeNull();
    expect(weekOf(weather(), NOW, US)).toBeNull();
    expect(week([day("11-29", 30, 40), day("11-31x", 30, 40), day("12-01", 50, 40)])).toBeNull();
    expect(week([day("11-29", 30, 40), day("11-30", 30, 40)], null, { observed_at: "yesterday" })).toBeNull();
  });
});
