import { describe, expect, it } from "vitest";
import type { AgendaEvent, AgendaPayload, ClockPayload, WeatherPayload } from "../../shared/protocol";
import { ARC, RULER, arcOf, monthOf, moonPath, rulerOf, skyLines } from "./day";
import { inText } from "./text";

const GB = { locale: "en-GB" };
const US = { locale: "en-US" };
const HOUR = 3_600_000;

describe("the day on the clock card (plan 28, F11)", () => {
  /** Paris, to the nearest degree, as the brain tells it. */
  const weather = (more: Partial<WeatherPayload> = {}): WeatherPayload => ({
    temperature: 20, feels_like: 20, high: 25, low: 15, unit: "C", code: 0, summary: "Clear", wind: 5, wind_unit: "km/h", is_day: true,
    observed_at: "2026-06-21T14:00+02:00", place: "Paris, Île-de-France, France", latitude: 49, longitude: 2, ...more,
  });
  const clock = (now: string, zone = "Europe/Paris"): ClockPayload => ({ now, zone });
  const arc = (now: string, w: WeatherPayload | null = weather(), fmt: object = GB, zone?: string) => arcOf(clock(now, zone), w, Date.parse(now), fmt);
  const JUNE = "2026-06-21T14:00:00+02:00";
  const winter = weather({ observed_at: "2026-12-21T12:00+01:00" });
  const DECEMBER = "2026-12-21T12:00:00+01:00";
  /** How far a time on it is from the almanac's, in minutes. */
  const off = (said: string, almanac: string): number => {
    const [a, b] = [said, almanac].map((t) => { const [h, m] = t.split(":").map(Number); return h! * 60 + m!; });
    return Math.abs(a! - b!);
  };

  it("has the sun's rise and set there, to five minutes, as the almanac has them", () => {
    for (const [now, w, rise, set] of [[JUNE, weather(), "5:47", "21:58"], [DECEMBER, winter, "8:41", "16:56"]] as const) {
      const times = arc(now, w)!.times.map((t) => t.text);
      expect(times).toHaveLength(2);
      for (const t of times) expect(Number(t.split(":")[1]) % 5, t).toBe(0);
      expect(off(times[0]!, rise), times[0]).toBeLessThanOrEqual(5);
      expect(off(times[1]!, set), times[1]).toBeLessThanOrEqual(5);
    }
    // As the owner's clock writes it, without its half of the day.
    expect(arc(JUNE, weather(), US)!.times.map((t) => t.text).every((t) => /^\d{1,2}:\d{2}$/.test(t))).toBe(true);
    expect(arc(JUNE, weather(), US)!.times[1]!.text).toMatch(/^(9:5|10:0)/);
  });

  it("stands as high over its horizon as the season has it, and as long", () => {
    const parts = (path: string) => [...path.matchAll(/[ML](-?[\d.]+) (-?[\d.]+)/g)].map((m) => [Number(m[1]), Number(m[2])] as const);
    const [june, december] = [arc(JUNE)!, arc(DECEMBER, winter)!];
    const [summer, short] = [june, december].map((a) => {
      const pts = parts(a.path);
      expect(pts[0]![1]).toBe(ARC.horizon);
      expect(pts[pts.length - 1]![1]).toBe(ARC.horizon);
      expect([pts[0]![0], pts[pts.length - 1]![0]]).toEqual(a.marks);
      return { tall: ARC.horizon - Math.min(...pts.map((p) => p[1])), long: a.marks[1]! - a.marks[0]! };
    });
    expect(summer!.tall).toBeGreaterThan(short!.tall + 5);
    expect(short!.tall).toBeGreaterThan(12);
    expect(ARC.horizon - summer!.tall).toBeGreaterThan(0);
    expect(summer!.long / ARC.width).toBeCloseTo(16.2 / 24, 2);
    expect(short!.long / ARC.width).toBeCloseTo(8.25 / 24, 2);
  });

  it("has the sun where it is by the clock: on its way, or on the horizon while it is down", () => {
    const noon = arc(JUNE)!.sun;
    expect(noon.up).toBe(true);
    expect(noon.x).toBeCloseTo((14 / 24) * ARC.width, 0);
    expect(noon.y).toBeLessThan(10);
    for (const [now, x] of [["2026-06-21T23:30:00+02:00", 23.5], ["2026-06-21T00:00:30+02:00", 0]] as const) {
      expect(arc(now)!.sun).toEqual({ x: expect.closeTo((x / 24) * ARC.width, 0), y: ARC.horizon, up: false });
    }
  });

  it("has a day with no rise or set where there is none", () => {
    const north = (now: string) => arc(now, weather({ latitude: 78, longitude: 16, observed_at: now }))!;
    const light = north(JUNE);
    expect([light.marks, light.times, light.sun.up]).toEqual([[], [], true]);
    expect(light.path.startsWith("M0 ")).toBe(true);
    expect(light.path).toContain(`L${ARC.width} `);
    const dark = north("2026-12-21T12:00:00+01:00");
    expect(dark).toMatchObject({ path: "", marks: [], times: [], sun: { up: false, y: ARC.horizon } });
  });

  it("says when it rises and sets apart from one another, on the card, and in their order, all year far north too", () => {
    let near = 0;
    for (const latitude of [49, 65, 66, 68, 70, -78]) for (let day = 0; day < 365; day++) {
      const now = new Date(Date.parse("2026-01-01T12:00:00Z") + day * 24 * HOUR).toISOString().replace(".000Z", "+00:00");
      const a = arc(now, weather({ latitude, longitude: 0, observed_at: now }), GB, "UTC")!;
      a.times.forEach((t, i) => {
        // The widest are some 30 pixels.
        expect(t.x >= 16 && t.x <= ARC.width - 16, `${latitude}, day ${day}`).toBe(true);
        if (i > 0) expect(t.x - a.times[i - 1]!.x, `${latitude}, day ${day}`).toBeGreaterThanOrEqual(35.9);
      });
      if (a.marks.length === 2 && a.marks[1]! - a.marks[0]! < 36) near += 1;
      else if (a.marks.length === 2 && a.marks[0]! > 16 && a.marks[1]! < ARC.width - 16) expect(a.times.map((t) => t.x), "else each under its own").toEqual(a.marks);
    }
    expect(near).toBeGreaterThan(5);
  });

  it("isn't drawn without a place, or where the clock's zone isn't that place's", () => {
    expect(arc(JUNE, null)).toBeNull();
    expect(arc(JUNE, weather({ latitude: null }))).toBeNull();
    expect(arc(JUNE, weather({ latitude: undefined, longitude: undefined }))).toBeNull();
    expect(arc(JUNE, weather({ observed_at: "2026-06-21T08:00-04:00" }))).toBeNull();
    expect(arc(JUNE, weather(), GB, "Mars/Olympus")).toBeNull();
    expect(arc("soon")).toBeNull();
  });

  it("has the moon as she is, the lit side by the half of the month, turned in the south", () => {
    const lit = (now: string, more = {}) => arc(now, weather({ observed_at: now, ...more }))!.moon;
    // Full on 29 June 2026; new on 14 July; first quarter on 21 June.
    expect(lit("2026-06-21T23:00:00+02:00").path).toMatch(/^M0 -9A9 9 0 0 1 0 9A[0-2](\.\d)? 9 /);
    expect(lit("2026-06-30T00:00:00+02:00").path).toMatch(/A(9|8\.9) 9 0 0 [01] 0 -9Z$/);
    expect(lit("2026-07-07T23:00:00+02:00").path).toMatch(/^M0 -9A9 9 0 0 0 0 9A/);
    expect([lit(JUNE).south, lit(JUNE, { latitude: -34 }).south]).toEqual([false, true]);
    // The light's inner edge: the lit side's way in a crescent, the other's
    // past the half.
    expect(moonPath(0.25, true, 10)).toBe("M0 -10A10 10 0 0 1 0 10A5 10 0 0 0 0 -10Z");
    expect(moonPath(0.75, true, 10)).toBe("M0 -10A10 10 0 0 1 0 10A5 10 0 0 1 0 -10Z");
    expect(moonPath(0.25, false, 10)).toBe("M0 -10A10 10 0 0 0 0 10A5 10 0 0 1 0 -10Z");
    expect(moonPath(0.75, false, 10)).toBe("M0 -10A10 10 0 0 0 0 10A5 10 0 0 0 0 -10Z");
  });
});

describe("the month on the clock opened", () => {
  const month = (now: string, fmt: object = US, zone = "America/Chicago") => monthOf(Date.parse(now), zone, fmt);

  it("has its days under the days of the owner's week", () => {
    // December 2026 began on a Tuesday.
    const us = month("2026-12-28T12:00:00-06:00")!;
    expect([us.title, us.week.join(""), us.today]).toEqual(["December 2026", "SMTWTFS", 28]);
    expect([us.days.slice(0, 4), us.days.length]).toEqual([[null, null, 1, 2], 33]);
    const gb = month("2026-12-28T12:00:00-06:00", GB)!;
    expect([gb.week.join(""), gb.days.slice(0, 3), gb.days.length]).toEqual(["MTWTFSS", [null, 1, 2], 32]);
    // One that begins with the week has none before it, and February 28 or 29.
    expect(month("2027-02-10T12:00:00-06:00", GB)!.days).toEqual(Array.from({ length: 28 }, (_, i) => i + 1));
    expect(month("2028-02-10T12:00:00-06:00")!.days.at(-1)).toBe(29);
  });

  it("is the clock's own zone's, whatever this PC's", () => {
    const now = "2027-01-01T02:00:00Z";
    expect([month(now)!.title, month(now)!.today]).toEqual(["December 2026", 31]);
    expect([month(now, US, "Asia/Tokyo")!.title, month(now, US, "Asia/Tokyo")!.today]).toEqual(["January 2027", 1]);
    expect(month(now, US, "Nowhere/Atall")).toBeNull();
  });
});

describe("the sky today in words, on the clock opened", () => {
  const place = (observed_at: string, more: Partial<WeatherPayload> = {}): WeatherPayload => ({
    temperature: 20, feels_like: 20, high: 25, low: 15, unit: "C", code: 0, summary: "Clear", wind: 5, wind_unit: "km/h", is_day: true,
    observed_at, latitude: 49, longitude: 2, ...more,
  });
  const says = (now: string, w: WeatherPayload | null = null, fmt: object = GB, zone = "Europe/Paris") =>
    Object.fromEntries(skyLines({ now, zone }, w, Date.parse(now), fmt).map((l) => [l.what, l.says]));

  it("has the sun's day as the drawing has it, and how long that is", () => {
    const now = "2026-06-21T14:00:00+02:00";
    const w = place("2026-06-21T14:00+02:00");
    const drawn = arcOf({ now, zone: "Europe/Paris" }, w, Date.parse(now), GB)!.times.map((t) => t.text);
    expect(says(now, w).Sun).toBe(drawn.join(" to "));
    expect(says(now, w).Daylight).toMatch(/^16 h( (5|10|15) min)?$/);
  });

  it("says nothing of a sun it doesn't know, or that doesn't rise or set", () => {
    expect(Object.keys(says("2026-06-21T14:00:00+02:00"))).toEqual(["Moon"]);
    expect(Object.keys(says("2026-06-21T14:00:00+02:00", place("2026-06-21T07:00-05:00"))), "another place's").toEqual(["Moon"]);
    expect(Object.keys(says("2026-06-21T14:00:00+02:00", place("2026-06-21T14:00+02:00", { latitude: 78, longitude: 16 }), GB, "Arctic/Longyearbyen"))).toEqual(["Moon"]);
  });

  it("calls the moon as the almanac does, and says when she is next full, or new", () => {
    // Full on 24 December 2026 at 1:28 UTC, new on 7 January at 20:24, her
    // quarters on 17 and 30 December.
    for (const [day, said] of [
      ["2026-12-10T12:00:00Z", "Waxing crescent, full on 24 Dec"], ["2026-12-17T06:00:00Z", "First quarter, full on 24 Dec"], ["2026-12-20T12:00:00Z", "Waxing gibbous, full on 24 Dec"],
      ["2026-12-24T01:28:00Z", "Full, new on 7 Jan"], ["2026-12-28T12:00:00Z", "Waning gibbous, new on 7 Jan"], ["2026-12-30T19:00:00Z", "Last quarter, new on 7 Jan"],
      ["2027-01-04T12:00:00Z", "Waning crescent, new on 7 Jan"], ["2027-01-07T14:00:00Z", "New, full on 22 Jan"], ["2027-01-08T02:00:00Z", "New, full on 22 Jan"],
    ] as const) expect(says(day, null, GB, "UTC").Moon, day).toBe(said);
    // By the clock's own zone: the full moon was still the 23rd in Chicago.
    expect(says("2026-12-20T12:00:00Z", null, US, "America/Chicago").Moon).toBe("Waxing gibbous, full on Dec 23");
  });
});

describe("what is left of today on the agenda (plan 28, F11)", () => {
  const ZONE = "America/Chicago";
  const NOW = Date.parse("2026-12-07T18:41:07-06:00");
  const at = (time: string) => `2026-12-07T${time}:00-06:00`;
  const event = (start: string, end: string): AgendaEvent => ({ title: "x", start: at(start), end: at(end), all_day: false });
  const agenda = (events: AgendaEvent[], more = false): AgendaPayload => ({ day: "2026-12-07", events, more });
  const ruler = (events: AgendaEvent[], now: number | null = NOW, more = false, fmt: object = US, zone: string | undefined = ZONE) => rulerOf(agenda(events, more), now, fmt, zone);

  it("is a ruler from this hour to midnight, each event at its length, with now on it", () => {
    const r = ruler([event("19:00", "20:30"), event("20:00", "21:00")])!;
    // Six hours, from six.
    expect(r.hours).toEqual([0, 43.7, 87.3, 131, 174.7, 218.3, 262]);
    expect(r.now).toBeCloseTo((41 / 360) * RULER.width, 0);
    expect(r.events).toEqual([{ x: 43.7, width: 65.5 }, { x: 87.3, width: 43.7 }]);
    // One under way from where the ruler starts, and one past midnight to it.
    const wide = ruler([event("16:00", "19:00"), { ...event("23:00", "23:30"), end: "2026-12-08T02:00:00-06:00" }])!;
    expect(wide.events).toEqual([{ x: 0, width: 43.7 }, { x: 218.3, width: 43.7 }]);
    // A moment is still seen, at midnight's edge too.
    const brief = ruler([event("20:00", "20:00"), event("23:59", "23:59")])!;
    expect(brief.events.map((e) => e.width)).toEqual([3, 3]);
    expect(brief.events[1]!.x + 3).toBeLessThanOrEqual(RULER.width);
  });

  it("says how long until the next, by the clock's own minutes, or until when the last goes on", () => {
    expect(ruler([event("19:00", "20:30")])!.soon).toBe("in 19 min");
    expect(ruler([event("18:00", "19:30"), event("19:00", "20:30")])!.soon).toBe("in 19 min");
    expect(ruler([event("18:00", "19:30")])!.soon).toBe("until 7:30 PM");
    expect(ruler([event("18:00", "19:30"), event("18:10", "21:00")])!.soon).toBe("until 9:00 PM");
    expect(ruler([event("18:00", "19:30")], NOW, false, GB)!.soon).toBe("until 19:30");
    const from = Date.parse(at("12:00"));
    const said = [1, 59, 60, 61, 63, 118, 125, 179, 180, 209, 211, 600].map((m) => inText(from + m * 60_000, from + 7000));
    expect(said).toEqual([
      "in 1 min", "in 59 min", "in 1 h", "in 1 h", "in 1 h 5 min", "in 2 h", "in 2 h 5 min", "in 3 h", "in 3 hours", "in 3 hours", "in 4 hours", "in 10 hours",
    ]);
  });

  it("says until which day, of one that ends on another", () => {
    const till = (end: string): AgendaEvent => ({ ...event("09:00", "09:00"), end });
    const wed = till("2026-12-09T17:00:00-06:00");
    expect(ruler([wed])!.soon).toBe("until Wed");
    expect(ruler([till("2026-12-13T17:00:00-06:00")])!.soon).toBe("until Sun");
    expect(ruler([till("2026-12-14T17:00:00-06:00")])!.soon).toBe("until Dec 14");
    // At midnight, it is still today's.
    expect(ruler([till("2026-12-08T00:00:00-06:00")])!.soon).toBe("until 12:00 AM");
    // One of today's says when it ends before one that goes on.
    expect(ruler([wed, event("18:00", "19:30")])!.soon).toBe("until 7:30 PM");
  });

  it("doesn't say how long it goes on where there is more than it was told of", () => {
    expect(ruler([event("18:00", "19:30")], NOW, true)).toMatchObject({ soon: "more later", left: "1+ left today" });
    expect(ruler([event("18:00", "19:30"), event("20:00", "21:00")], NOW, true)!.soon).toBe("in 1 h 20 min");
  });

  it("ends at midnight on the nights the clocks change too", () => {
    const on = (day: string, offset: string, now: string, start: string, end: string, zone = ZONE) => rulerOf(
      { day, events: [{ title: "x", start: `${day}T${start}:00${offset}`, end: `${day}T${end}:00${offset}`, all_day: false }], more: false }, Date.parse(now), US, zone);
    // Twenty-five hours from midnight, by the change at two.
    const back = on("2026-11-01", "-06:00", "2026-11-01T00:30:00-05:00", "23:15", "23:45")!;
    expect(back.hours).toHaveLength(26);
    expect(back.events[0]!.x).toBeCloseTo((24.25 / 25) * RULER.width, 0);
    // Twenty-three.
    const on_ = on("2026-03-08", "-05:00", "2026-03-08T00:30:00-06:00", "23:00", "23:59")!;
    expect(on_.hours).toHaveLength(24);
    expect(on_.events[0]!.x).toBeCloseTo((22 / 23) * RULER.width, 0);
    // Where it is midnight itself that they skip.
    const south = (now: string, start: string, end: string) => on("2026-09-05", "-04:00", `2026-09-05T${now}:00-04:00`, start, end, "America/Santiago")!;
    const evening = south("20:20", "23:15", "23:45");
    expect(evening).toMatchObject({ soon: "in 2 h 55 min", left: "1 left today" });
    expect(evening.hours).toHaveLength(5);
    expect(evening.events[0]!.x).toBeCloseTo((3.25 / 4) * RULER.width, 0);
    const late = south("23:20", "22:00", "23:55");
    expect(late).toMatchObject({ soon: "until 11:55 PM", hours: [0, RULER.width] });
    expect(late.now).toBeCloseTo(RULER.width / 3, 0);
  });

  it("counts those left at a time of day, and says when there are more", () => {
    const holiday = { title: "x", start: "2026-12-07", end: "2026-12-08", all_day: true };
    const away = { ...holiday, title: "y", end: "2026-12-10" };
    expect(ruler([holiday, away, event("17:00", "18:00"), event("18:00", "19:30"), event("20:00", "21:00")])!.left).toBe("2 left today");
    expect(ruler([event("20:00", "21:00")], NOW, true)!.left).toBe("1+ left today");
    // None of those: nothing to draw.
    expect(ruler([holiday, away])).toBeNull();
    expect(ruler([event("17:00", "18:00")])).toBeNull();
    expect(ruler([event("20:00", "21:00")], null)).toBeNull();
    expect(ruler([event("20:00", "21:00")], NOW, false, US, "Mars/Olympus")).toBeNull();
    expect(ruler([{ ...event("20:00", "21:00"), start: "soon" }])).toBeNull();
    expect(ruler([{ ...event("20:00", "21:00"), start: at("00:10").replace("07T", "08T"), end: at("01:00").replace("07T", "08T") }])).toBeNull();
  });

  it("is of the clock's zone, whatever this PC's", () => {
    const r = ruler([event("19:00", "20:30")], NOW, false, US, "Asia/Kathmandu")!;
    // 6:26 in the morning there: from six, eighteen hours to midnight.
    expect(r.hours).toHaveLength(19);
    expect(r.now).toBeCloseTo((26 / (18 * 60)) * RULER.width, 0);
    expect(r.events[0]!.x).toBeCloseTo((45 / (18 * 60)) * RULER.width, 0);
    expect(r.events[0]!.width).toBeCloseTo((1.5 / 18) * RULER.width, 0);
  });
});
