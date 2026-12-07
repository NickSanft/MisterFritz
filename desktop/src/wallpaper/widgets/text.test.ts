import { describe, expect, it } from "vitest";
import fixtures from "../../shared/protocol.fixtures.json";
import wire from "../../avatar/wire.fixture.json";
import { isWidgetPayload, type ClockPayload, type DeskPayload, type WeatherPayload } from "../../shared/protocol";
import { CLOCK_FORMAT_CMD, clockText, deskNoteText, deskText, parseClockFormat, untilNextMinute, weatherText } from "./text";

const CLOCK: ClockPayload = { now: "2026-11-29T21:41:07-06:00", zone: "America/Chicago" };

describe("the clock's words", () => {
  it("are the brain's time in its zone, hours and minutes, in the owner's format", () => {
    expect(clockText(CLOCK, 0, { locale: "en-US" })).toEqual({ time: "9:41 PM", date: "Sun, Nov 29" });
    expect(clockText(CLOCK, 0, { locale: "en-GB" })?.time).toBe("21:41");
    // The brain's zone, not this machine's: 03:41 UTC is 12:41 in Tokyo.
    expect(clockText({ ...CLOCK, zone: "Asia/Tokyo" }, 0, { locale: "en-US" })).toEqual({ time: "12:41 PM", date: "Mon, Nov 30" });
    expect(clockText({ ...CLOCK, zone: "UTC" }, 0, { locale: "en-GB" })?.time).toBe("3:41");
  });

  it("are written as the owner writes them, 12 or 24 hours", () => {
    expect(clockText(CLOCK, 0, { locale: "en-US", hour12: false })?.time).toBe("21:41");
    expect(clockText(CLOCK, 0, { locale: "en-GB", hour12: true })?.time).toMatch(/^9:41\s?pm$/i);
    expect(clockText(CLOCK, 0, { locale: "en-GB", hour12: true })?.date).toBe("Sun 29 Nov");
    // Midnight on a 24-hour clock is 00, never 24.
    const midnight = { now: "2026-11-30T00:05:00-06:00", zone: "America/Chicago" };
    expect(clockText(midnight, 0, { locale: "en-US", hour12: false })?.time).toBe("00:05");
    expect(clockText(midnight, 0, { locale: "en-US", hour12: true })?.time).toBe("12:05 AM");
  });

  it("give the hour the digits Windows does, whatever the locale's own", () => {
    const early = { now: "2026-11-30T03:41:07-06:00", zone: "America/Chicago" };
    // H:mm and HH:mm, in a locale that pads 24 hours and one that doesn't.
    for (const locale of ["en-US", "en-GB"]) {
      expect(clockText(early, 0, { locale, hour12: false, hourDigits: 1 })?.time, locale).toBe("3:41");
      expect(clockText(early, 0, { locale, hour12: false, hourDigits: 2 })?.time, locale).toBe("03:41");
    }
    // hh:mm tt, and h:mm tt.
    expect(clockText(early, 0, { locale: "en-US", hour12: true, hourDigits: 2 })?.time).toBe("03:41 AM");
    expect(clockText(early, 0, { locale: "en-US", hour12: true, hourDigits: 1 })?.time).toBe("3:41 AM");
    // Two digits already, either way.
    expect(clockText(CLOCK, 0, { locale: "en-US", hour12: false, hourDigits: 1 })?.time).toBe("21:41");
    expect(clockText(CLOCK, 0, { locale: "en-GB", hour12: false, hourDigits: 2 })?.time).toBe("21:41");
    // Midnight on H:mm.
    const midnight = { now: "2026-11-30T00:05:00-06:00", zone: "America/Chicago" };
    expect(clockText(midnight, 0, { locale: "en-US", hour12: false, hourDigits: 1 })?.time).toBe("0:05");
    expect(clockText(midnight, 0, { locale: "en-GB", hour12: false, hourDigits: 1 })?.time).toBe("0:05");
    expect(clockText(midnight, 0, { locale: "en-GB", hour12: false, hourDigits: 2 })?.time).toBe("00:05");
    // Digits that aren't ASCII are left as the locale writes them, one
    // digit or two: no 0 put before a Persian, Arabic or Marathi one.
    for (const [locale, hour12] of [["fa-IR", false], ["ar-EG", true], ["mr-IN", false]] as const) {
      expect(clockText(early, 0, { locale, hour12, hourDigits: 2 })?.time, locale).not.toMatch(/[0-9]/);
    }
  });

  it("follow the shell's word on the format, kept only where this browser can use it", () => {
    expect(CLOCK_FORMAT_CMD).toBe(wire.commands.wallpaperClock.name);
    expect(parseClockFormat({ locale: "en-GB", hour12: false })).toEqual({ locale: "en-GB", hour12: false });
    expect(parseClockFormat({ locale: "en-GB", hour12: false, hourDigits: 2 })).toEqual({ locale: "en-GB", hour12: false, hourDigits: 2 });
    expect(parseClockFormat({ hourDigits: 1 })).toEqual({ hourDigits: 1 });
    expect(parseClockFormat({ locale: null, hour12: true })).toEqual({ hour12: true });
    for (const bad of [null, undefined, "en-GB", [], { locale: 5, hour12: "yes" }, { locale: "not a locale!" }, { locale: "" }, { locale: "zz-ZZ" },
                       { locale: "es-ES_tradnl" }, { hourDigits: 3 }, { hourDigits: "2" }]) {
      expect(parseClockFormat(bad), JSON.stringify(bad)).toEqual({});
    }
  });

  it("keep time between its payloads", () => {
    expect(clockText(CLOCK, 60_000, { locale: "en-US" })?.time).toBe("9:42 PM");
    expect(clockText(CLOCK, 3 * 3600_000, { locale: "en-US" })).toEqual({ time: "12:41 AM", date: "Mon, Nov 30" });
    expect(clockText(CLOCK, -5, { locale: "en-US" })?.time).toBe("9:41 PM");
    expect(clockText(CLOCK, Number.NaN, { locale: "en-US" })?.time).toBe("9:41 PM");
  });

  it("are none for a time or zone that can't be read", () => {
    expect(clockText({ now: "soon", zone: "America/Chicago" }, 0)).toBeNull();
    expect(clockText({ now: CLOCK.now, zone: "Mars/Olympus" }, 0)).toBeNull();
  });

  it("change as the minute turns, a little after", () => {
    // 7 s into the minute: the next turns in 53 s.
    expect(untilNextMinute(CLOCK, 0)).toBe(53_000 + 50);
    expect(untilNextMinute(CLOCK, 53_000)).toBe(60_000 + 50);
    expect(untilNextMinute({ now: "x", zone: "UTC" }, 0)).toBe(60_000);
  });
});

describe("the weather's words", () => {
  it("round every figure and keep the brain's units", () => {
    const p: WeatherPayload = {
      temperature: 51.3, feels_like: 47.9, high: 58.1, low: 39.2, unit: "F", code: 2, summary: "Partly cloudy",
      wind: 7.4, wind_unit: "mph", is_day: true, observed_at: "2026-11-29T15:15-06:00",
    };
    expect(weatherText(p)).toEqual({ now: "51°F", summary: "Partly cloudy", feels: "feels 48°", range: "58° / 39°", wind: "7 mph" });
    // Never "-0".
    expect(weatherText({ ...p, unit: "C", wind_unit: "km/h", temperature: -0.4 }).now).toBe("0°C");
    expect(weatherText({ ...p, unit: "C", temperature: -3.6 }).now).toBe("-4°C");
  });
});

describe("his desk's words", () => {
  it("are the last exchange and when it ended, or none yet", () => {
    const p: DeskPayload = { last: { asked: "What's on?", answered: "Nothing, sir.", mood: "dry", at: "2026-11-29T21:12:00Z" }, note: null };
    const t = deskText(p, { locale: "en-US" }, "UTC");
    expect(t?.asked).toBe("What's on?");
    expect(t?.answered).toBe("Nothing, sir.");
    expect(t?.at).toBe("9:12 PM");
    // In the clock's zone, as the owner writes the time.
    expect(deskText(p, { locale: "en-US" }, "Asia/Kolkata")?.at).toBe("2:42 AM");
    expect(deskText(p, { locale: "en-US", hour12: false }, "America/Chicago")?.at).toBe("15:12");
    // A zone this browser doesn't know, or none: the page's own.
    expect(deskText(p, { locale: "en-US" }, "Mars/Olympus")?.at).toMatch(/^\d{1,2}:\d{2} [AP]M$/);
    expect(deskText(p, { locale: "en-US" })?.at).toMatch(/^\d{1,2}:\d{2} [AP]M$/);
    expect(deskText({ last: null, note: null })).toBeNull();
    expect(deskText({ last: { ...p.last!, at: "later" }, note: null })?.at).toBeNull();
    expect(deskText({ last: { ...p.last!, at: "later" }, note: null }, { locale: "en-US" }, "UTC")?.at).toBeNull();
  });

  it("end with his note and when he left it, or none", () => {
    const p: DeskPayload = { last: null, note: { text: "Mind the kettle at four.", at: "2026-11-29T21:20:00Z" } };
    expect(deskNoteText(p, { locale: "en-US" }, "UTC")).toEqual({ label: "Note, 9:20 PM", text: "Mind the kettle at four." });
    // In the clock's zone, as the owner writes the time.
    expect(deskNoteText(p, { locale: "en-US", hour12: false }, "America/Chicago")?.label).toBe("Note, 15:20");
    // A zone this browser doesn't know: the page's own.
    expect(deskNoteText(p, { locale: "en-US" }, "Mars/Olympus")?.label).toMatch(/^Note, \d{1,2}:\d{2} [AP]M$/);
    // A time it can't read: the note alone.
    expect(deskNoteText({ ...p, note: { ...p.note!, at: "later" } }, { locale: "en-US" }, "UTC")).toEqual({ label: "Note", text: "Mind the kettle at four." });
    expect(deskNoteText({ last: null, note: null })).toBeNull();
  });
});

describe("the brain's own samples", () => {
  it("are what the cards read", () => {
    const valid = fixtures.widgets.valid as { why: string; name: string; payload: unknown }[];
    for (const { why, name, payload } of valid) {
      expect(isWidgetPayload(name as "clock", payload), why).toBe(true);
      if (name === "clock") expect(clockText(payload as ClockPayload, 0), why).not.toBeNull();
      if (name === "weather") expect(weatherText(payload as WeatherPayload).now, why).toMatch(/°[FC]$/);
      if (name === "desk") {
        expect(() => deskText(payload as DeskPayload), why).not.toThrow();
        expect(() => deskNoteText(payload as DeskPayload), why).not.toThrow();
      }
    }
    expect(new Set(valid.map((v) => v.name))).toEqual(new Set(["clock", "weather", "desk", "agenda", "inbox"]));
  });
});
