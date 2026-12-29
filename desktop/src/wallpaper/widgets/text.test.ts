import { afterEach, describe, expect, it, vi } from "vitest";
import fixtures from "../../shared/protocol.fixtures.json";
import wire from "../../avatar/wire.fixture.json";
import {
  isWidgetPayload, type AgendaPayload, type BellPayload, type BellsPayload, type ClockPayload, type DeskPayload, type InboxPayload, type OmenPayload,
  type TyriaPayload, type WeatherPayload,
} from "../../shared/protocol";
import {
  AGENDA_LINES, CLOCK_FORMAT_CMD, NEW_MS, RANG_MS, agendaMoreText, agendaText, asOfText, awayText, bellsText, clockText, deskEmptyText, deskMoreText,
  deskNoteText, deskText, inboxMoreText, inboxText, omenText,
  inText, parseClockFormat, tyriaText, untilNextMinute, weatherText, whenText,
} from "./text";
import { WIDGETS } from "./layout";

const CLOCK: ClockPayload = { now: "2026-11-29T21:41:07-06:00", zone: "America/Chicago" };

describe("the clock's words", () => {
  it("are a face with its half of the day apart, in the owner's order, and the date whole where there is room (plan 28, F8)", () => {
    const at = { now: "2026-11-29T21:41:07-06:00", zone: "America/Chicago" };
    const face = (locale: string, hour12?: boolean) => clockText(at, 0, { locale, hour12 })!.face;
    expect(face("en-US")).toEqual([{ text: "9:41", small: false }, { text: "PM", small: true }]);
    expect(face("en-US", false)).toEqual([{ text: "21:41", small: false }]);
    expect(face("ko-KR", true)).toEqual([{ text: "오후", small: true }, { text: "9:41", small: false }]);
    expect(clockText(at, 0, { locale: "en-US" }, true)!.date).toBe("Sunday, November 29");
    expect(clockText(at, 0, { locale: "en-US" })!.date).toBe("Sun, Nov 29");
  });

  it("are the brain's time in its zone, hours and minutes, in the owner's format", () => {
    expect(clockText(CLOCK, 0, { locale: "en-US" })).toMatchObject({ time: "9:41 PM", date: "Sun, Nov 29" });
    expect(clockText(CLOCK, 0, { locale: "en-GB" })?.time).toBe("21:41");
    // The brain's zone, not this machine's: 03:41 UTC is 12:41 in Tokyo.
    expect(clockText({ ...CLOCK, zone: "Asia/Tokyo" }, 0, { locale: "en-US" })).toMatchObject({ time: "12:41 PM", date: "Mon, Nov 30" });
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
    expect(clockText(CLOCK, 3 * 3600_000, { locale: "en-US" })).toMatchObject({ time: "12:41 AM", date: "Mon, Nov 30" });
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

describe("the formatters the cards write with (plan 26)", () => {
  afterEach(() => vi.restoreAllMocks());
  const EN = { locale: "en-US" };
  const at = Date.parse(CLOCK.now);
  /** How many new ones `run` makes. */
  const made = (run: () => void): number => {
    const spy = vi.spyOn(Intl, "DateTimeFormat");
    run();
    const n = spy.mock.calls.length;
    spy.mockRestore();
    return n;
  };
  const agenda = (zone: string) => agendaText({ day: "2026-11-29", events: [], more: false }, at, EN, zone);

  it("are made once and used again, for every card's words", async () => {
    // A page of its own: what the tests before it wrote with is kept too.
    vi.resetModules();
    const page = await import("./text");
    const zone = "Pacific/Chatham";
    const say = () => {
      page.clockText({ ...CLOCK, zone }, 0, EN);
      page.whenText(at, at, EN, zone);
      page.whenText(at, at + 48 * 3_600_000, EN, zone);
      page.agendaText({ day: "2026-11-29", events: [], more: false }, at, EN, zone);
    };
    // The time (the clock's and the rest's), the clock's date, a day, and
    // the agenda's day.
    expect(made(say)).toBe(4);
    expect(made(() => { for (let i = 0; i < 50; i++) say(); })).toBe(0);
  });

  it("aren't taken for one another's: each zone, language and clock has its own", () => {
    const time = (zone: string, fmt: object) => clockText({ ...CLOCK, zone }, 0, fmt);
    for (let round = 0; round < 2; round++) {
      expect(time("Asia/Tokyo", EN)).toMatchObject({ time: "12:41 PM", date: "Mon, Nov 30" });
      expect(time("America/Chicago", EN)).toMatchObject({ time: "9:41 PM", date: "Sun, Nov 29" });
      expect(time("America/Chicago", { ...EN, hour12: false })?.time).toBe("21:41");
      expect(time("America/Chicago", { ...EN, hour12: true })?.time).toBe("9:41 PM");
      expect(time("America/Chicago", { locale: "en-GB" })).toMatchObject({ time: "21:41", date: "Sun 29 Nov" });
      expect(whenText(at, at + 48 * 3_600_000, EN, "Asia/Tokyo")).toBe("Nov 30");
      expect(whenText(at, at + 48 * 3_600_000, EN, "America/Chicago")).toBe("Nov 29");
      expect(agenda("America/Chicago").another).toBe(false);
      expect(agenda("Asia/Tokyo").another).toBe(true);
    }
  });

  it("are new each time in the PC's own zone, which can change under the page", () => {
    expect(made(() => { for (let i = 0; i < 3; i++) whenText(at, null, EN); })).toBe(3);
  });

  it("are asked for anew with a zone this browser doesn't know, and nothing is kept of it", () => {
    for (let i = 0; i < 2; i++) {
      expect(clockText({ ...CLOCK, zone: "Nowhere/Here" }, 0, EN)).toBeNull();
      expect(whenText(at, null, EN, "Nowhere/Here")).toBe(whenText(at, null, EN));
    }
  });

  it("are a few at the most", () => {
    const zones = Intl.supportedValuesOf("timeZone").filter((z) => z.startsWith("America/")).slice(0, 40);
    expect(zones).toHaveLength(40);
    zones.forEach((z) => whenText(at, null, EN, z));
    // The last ones are still kept, the first are not.
    expect(made(() => whenText(at, null, EN, zones[39]))).toBe(0);
    expect(made(() => whenText(at, null, EN, zones[0]))).toBe(1);
  });
});

describe("when a card's words are from (plan 22, R25)", () => {
  // 10:20 PM on 21 December in Chicago: the 22nd by UTC.
  const AT = Date.parse("2026-12-21T22:20:00-06:00");
  const DAY = 24 * 60 * 60_000;
  const US = { locale: "en-US" };

  it("is the time while under a day ago, when it can only be the last one", () => {
    expect(whenText(AT, AT, US, "America/Chicago")).toBe("10:20 PM");
    expect(whenText(AT, AT + DAY - 1, US, "America/Chicago")).toBe("10:20 PM");
    expect(whenText(AT, AT - 5_000, US, "America/Chicago"), "a clock a little behind").toBe("10:20 PM");
    expect(whenText(AT, null, US, "America/Chicago"), "before the clock has spoken").toBe("10:20 PM");
    expect(whenText(AT, AT, { locale: "en-US", hour12: false }, "America/Chicago")).toBe("22:20");
  });

  it("is the day after that, in the clock's zone, as the owner writes it", () => {
    expect(whenText(AT, AT + DAY, US, "America/Chicago")).toBe("Dec 21");
    expect(whenText(AT, AT + 9 * DAY, US, "UTC")).toBe("Dec 22");
    expect(whenText(AT, AT + DAY, { locale: "en-GB" }, "America/Chicago")).toBe("21 Dec");
    // A zone this browser doesn't know: the page's own.
    expect(whenText(AT, AT + DAY, US, "Mars/Olympus")).toMatch(/^Dec 2[12]$/);
    expect(whenText(AT, AT, US, "Mars/Olympus")).toMatch(/^\d{1,2}:\d{2} [AP]M$/);
  });

  it("is nothing for no time", () => {
    expect(whenText(Number.NaN, AT, US, "UTC")).toBeNull();
    expect(asOfText(Number.NaN, AT, US, "UTC")).toBeNull();
  });

  it("is said of a card that isn't fresh, and of his being without his brain", () => {
    expect(asOfText(AT, AT, US, "America/Chicago")).toBe("as of 10:20 PM");
    expect(asOfText(AT, AT + DAY, US, "America/Chicago")).toBe("as of Dec 21");
    expect(awayText(AT, AT + 60_000, US, "America/Chicago")).toBe("Without his brain since 10:20 PM");
    expect(awayText(AT, AT + 3 * DAY, US, "America/Chicago")).toBe("Without his brain since Dec 21");
    expect(awayText(null, null, US)).toBe("Without his brain");
    expect(awayText(Number.NaN, AT, US)).toBe("Without his brain");
  });

  it("is said by the day of the weather, his desk's exchange and his note too, a day on", () => {
    const at = new Date(AT).toISOString();
    const weather: WeatherPayload = {
      temperature: 51.3, feels_like: 47.9, high: 58.1, low: 39.2, unit: "F", code: 2, summary: "Partly cloudy",
      wind: 7.4, wind_unit: "mph", is_day: true, observed_at: at,
    };
    const desk: DeskPayload = { last: { asked: "a", answered: "b", mood: null, at }, note: { text: "c", at } };
    const said = (now: number) => [
      weatherText(weather, US, "America/Chicago", now).asOf,
      deskText(desk, US, "America/Chicago", now)?.at,
      deskNoteText(desk, US, "America/Chicago", now)?.label,
    ];
    expect(said(AT + 60_000)).toEqual(["as of 10:20 PM", "10:20 PM", "New note · 10:20 PM"]);
    expect(said(AT + DAY)).toEqual(["as of Dec 21", "Dec 21", "Note · Dec 21"]);
  });
});

describe("the weather's words", () => {
  it("round every figure and keep the brain's units", () => {
    const p: WeatherPayload = {
      temperature: 51.3, feels_like: 47.9, high: 58.1, low: 39.2, unit: "F", code: 2, summary: "Partly cloudy",
      wind: 7.4, wind_unit: "mph", is_day: true, observed_at: "2026-11-29T15:15-06:00",
    };
    expect(weatherText(p, { locale: "en-US" }, "America/Chicago")).toEqual({
      town: null, asOf: "as of 3:15 PM", at: "3:15 PM", now: "51°F", degrees: "51°", unit: "F", summary: "Partly cloudy", feels: "feels 48°", range: "58° / 39°", wind: "7 mph",
    });
    // Never "-0".
    expect(weatherText({ ...p, unit: "C", wind_unit: "km/h", temperature: -0.4 }).now).toBe("0°C");
    expect(weatherText({ ...p, unit: "C", temperature: -3.6 }).now).toBe("-4°C");
  });

  it("say where it is for: the town alone, or nothing for no name (plan 22, R5)", () => {
    const p: WeatherPayload = {
      temperature: 51.3, feels_like: 47.9, high: 58.1, low: 39.2, unit: "F", code: 2, summary: "Partly cloudy",
      wind: 7.4, wind_unit: "mph", is_day: true, observed_at: "2026-11-29T15:15-06:00",
    };
    expect(weatherText({ ...p, place: "Paris, Île-de-France, France" }).town).toBe("Paris");
    expect(weatherText({ ...p, place: "Murfreesboro, Tennessee" }).town).toBe("Murfreesboro");
    expect(weatherText({ ...p, place: "  Reykjavík  " }).town).toBe("Reykjavík");
    for (const place of [undefined, null, "", " ", ", France"]) expect(weatherText({ ...p, place }).town, String(place)).toBeNull();
  });

  it("say when it was read, by the clock's zone, as the owner writes the time", () => {
    const p: WeatherPayload = {
      temperature: 51.3, feels_like: 47.9, high: 58.1, low: 39.2, unit: "F", code: 2, summary: "Partly cloudy",
      wind: 7.4, wind_unit: "mph", is_day: true, observed_at: "2026-11-29T15:15-06:00",
    };
    // Read at 3:15 PM in Chicago: 21:15 UTC, 4:15 PM in New York.
    expect(weatherText(p, { locale: "en-US", hour12: false }, "America/Chicago").asOf).toBe("as of 15:15");
    expect(weatherText(p, { locale: "en-US" }, "America/New_York").asOf).toBe("as of 4:15 PM");
    expect(weatherText(p, { locale: "en-US" }, "UTC").asOf).toBe("as of 9:15 PM");
    // A zone this browser doesn't know: the page's own.
    expect(weatherText(p, { locale: "en-US" }, "Not/A_Zone").asOf).toMatch(/^as of \d{1,2}:\d{2}/);
    // No time: nothing said of when.
    expect(weatherText({ ...p, observed_at: "soon" }, { locale: "en-US" }, "UTC").asOf).toBeNull();
  });
});

describe("his desk's words", () => {
  it("say how to ask before anything is, by the key the shell holds", () => {
    expect(deskEmptyText("Ctrl+Alt+F")).toBe("Nothing asked of him here yet. Press Ctrl+Alt+F.");
    expect(deskEmptyText("Super+Shift+K")).toBe("Nothing asked of him here yet. Press Win+Shift+K.");
    expect(deskEmptyText(null)).toBe("Nothing asked of him here yet.");
  });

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

  it("have his note and when he left it, or none", () => {
    const p: DeskPayload = { last: null, note: { text: "Mind the kettle at four.", at: "2026-11-29T21:20:00Z" } };
    expect(deskNoteText(p, { locale: "en-US" }, "UTC")).toEqual({ label: "Note · 9:20 PM", text: "Mind the kettle at four." });
    // In the clock's zone, as the owner writes the time.
    expect(deskNoteText(p, { locale: "en-US", hour12: false }, "America/Chicago")?.label).toBe("Note · 15:20");
    // A zone this browser doesn't know: the page's own.
    expect(deskNoteText(p, { locale: "en-US" }, "Mars/Olympus")?.label).toMatch(/^Note · \d{1,2}:\d{2} [AP]M$/);
    // A time it can't read: the note alone.
    expect(deskNoteText({ ...p, note: { ...p.note!, at: "later" } }, { locale: "en-US" }, "UTC")).toEqual({ label: "Note", text: "Mind the kettle at four." });
    expect(deskNoteText({ last: null, note: null })).toBeNull();
    // A new one for its first hour, by the brain's clock; not before that
    // has spoken, when nobody knows how old it is.
    const left = Date.parse(p.note!.at);
    const label = (now: number | null, note = p.note!) => deskNoteText({ last: null, note }, { locale: "en-US" }, "UTC", now)?.label;
    expect([label(left), label(left + NEW_MS - 1), label(left + NEW_MS)]).toEqual(["New note · 9:20 PM", "New note · 9:20 PM", "Note · 9:20 PM"]);
    expect(label(left - 60_000), "the brain's clock put back").toBe("New note · 9:20 PM");
    expect(label(left, { ...p.note!, at: "later" })).toBe("Note");
    expect(NEW_MS).toBe(3_600_000);
  });
});

// Monday 7 December 2026, 10 AM in Chicago.
const MORNING = Date.parse("2026-12-07T10:00:00-06:00");
const CHICAGO = "America/Chicago";
const AGENDA: AgendaPayload = {
  day: "2026-12-07",
  events: [
    { title: "Standup", start: "2026-12-07T09:30:00-06:00", end: "2026-12-07T09:45:00-06:00", all_day: false },
    { title: "Design review", start: "2026-12-07T09:50:00-06:00", end: "2026-12-07T10:30:00-06:00", all_day: false },
    { title: "Holiday", start: "2026-12-07", end: "2026-12-08", all_day: true },
    { title: "Conference", start: "2026-12-06", end: "2026-12-09", all_day: true },
    // Google's own offset, not the clock's zone: noon in Chicago.
    { title: "Lunch with Sam", start: "2026-12-07T18:00:00Z", end: "2026-12-07T19:00:00Z", all_day: false },
  ],
  more: false,
};

describe("the agenda's words", () => {
  /** A line's words alone, without the event it is of. */
  const plain = (rows: { when: string; title: string }[]) => rows.map(({ when, title }) => ({ when, title }));

  it("are what is left of today, each event at its start in the clock's zone", () => {
    const text = agendaText(AGENDA, MORNING, { locale: "en-US" }, CHICAGO);
    expect(text.rows.map((r) => r.event), "each the event it is of").toEqual(AGENDA.events.slice(1));
    expect({ ...text, rows: plain(text.rows) }).toEqual({
      rows: [
        { when: "now", title: "Design review" },
        { when: "all day", title: "Holiday" },
        { when: "all day", title: "Conference" },
        { when: "12:00 PM", title: "Lunch with Sam" },
      ],
      more: false,
      empty: null,
      another: false,
    });
    // As the owner writes the time, in another zone (Kathmandu is 5:45
    // ahead of UTC, still the 7th there at 9:45 PM).
    const kathmandu = agendaText(AGENDA, MORNING, { locale: "en-US", hour12: false }, "Asia/Kathmandu");
    expect(plain(kathmandu.rows).at(-1)).toEqual({ when: "23:45", title: "Lunch with Sam" });
  });

  it("leave an event off once it has ended, a day's on the day after its last", () => {
    // Ten to ten, as the review starts: under way, the standup ended.
    const starting = agendaText(AGENDA, MORNING - 10 * 60_000, { locale: "en-US" }, CHICAGO);
    expect(plain(starting.rows).slice(0, 1)).toEqual([{ when: "now", title: "Design review" }]);
    // Half past ten, as it ends: ended.
    const later = agendaText(AGENDA, MORNING + 30 * 60_000, { locale: "en-US" }, CHICAGO);
    expect(later.rows.map((r) => r.title)).toEqual(["Holiday", "Conference", "Lunch with Sam"]);
    // The next day's agenda, its first minutes: the conference's last day
    // is the 8th, the holiday's the 7th.
    const tomorrow = { ...AGENDA, day: "2026-12-08" };
    const midnight = Date.parse("2026-12-08T00:05:00-06:00");
    expect(plain(agendaText(tomorrow, midnight, {}, CHICAGO).rows)).toEqual([{ when: "all day", title: "Conference" }]);
  });

  it("say nothing of another day's agenda", () => {
    const after = Date.parse("2026-12-08T00:01:00-06:00");
    expect(agendaText(AGENDA, after, {}, CHICAGO)).toEqual({ rows: [], more: false, empty: "Today's isn't in yet.", another: true });
    // The day in the clock's zone, not the page's: 4 PM UTC on the 7th is
    // already the 8th in Tokyo.
    const afternoon = Date.parse("2026-12-07T16:00:00Z");
    expect(agendaText(AGENDA, afternoon, {}, "Asia/Tokyo").empty).toBe("Today's isn't in yet.");
    expect(agendaText(AGENDA, afternoon, {}, CHICAGO).empty).toBeNull();
  });

  it("are every event as it came before the clock has spoken", () => {
    const rows = agendaText(AGENDA, null, { locale: "en-US" }, CHICAGO).rows;
    expect(rows.map((r) => r.when)).toEqual(["9:30 AM", "9:50 AM", "all day", "all day", "12:00 PM"]);
  });

  it("say when there are more, or none", () => {
    expect(agendaText({ ...AGENDA, more: true }, MORNING, {}, CHICAGO).more).toBe(true);
    const none = { day: "2026-12-07", events: [], more: false };
    expect(agendaText(none, MORNING, {}, CHICAGO)).toEqual({ rows: [], more: false, empty: "Nothing more today.", another: false });
    expect(agendaText({ ...none, more: true }, MORNING, {}, CHICAGO).empty).toBe("More later today.");
    // Those shown all ended, more to come past them.
    const ended = { ...AGENDA, events: AGENDA.events.slice(0, 1), more: true };
    expect(agendaText(ended, MORNING, {}, CHICAGO)).toEqual({ rows: [], more: true, empty: "More later today.", another: false });
  });

  it("say until which day, without the names, of one that ends on another", () => {
    const event = (start: string, end: string) => ({ title: "x", start: `${start}:00-06:00`, end: `${end}:00-06:00`, all_day: false });
    const events = [event("2026-12-06T09:00", "2026-12-09T17:00"), event("2026-12-07T09:00", "2026-12-08T09:00"), event("2026-12-07T09:00", "2026-12-20T09:00"), event("2026-12-07T22:00", "2026-12-08T00:00")];
    const titles = agendaText({ ...AGENDA, events }, MORNING, { locale: "en-US" }, CHICAGO, false).rows.map((r) => r.title);
    expect(titles).toEqual(["until Wed", "until Tue", "until Dec 20", "until 12:00 AM"]);
  });

  it("leave out what can't be read, and never throw", () => {
    const odd: AgendaPayload = {
      day: "2026-12-07",
      events: [
        { title: "No time", start: "soon", end: "later", all_day: false },
        // Begun, with an end it can't read: not "now" for ever.
        { title: "No end", start: "2026-12-07T09:00:00-06:00", end: "later", all_day: false },
        { title: "No day", start: "today", end: "tomorrow", all_day: true },
        { title: "Kept", start: "2026-12-07T21:00:00Z", end: "2026-12-07T22:00:00Z", all_day: false },
      ],
      more: false,
    };
    expect(plain(agendaText(odd, MORNING, { locale: "en-US" }, CHICAGO).rows)).toEqual([{ when: "3:00 PM", title: "Kept" }]);
    // A zone this browser doesn't know: no day to keep to, the page's own times.
    expect(agendaText(odd, MORNING, { locale: "en-US" }, "Mars/Olympus").rows.map((r) => r.title)).toEqual(["Kept"]);
  });
});

describe("his desk opened", () => {
  const last = (asked: string, answered: string) => ({ asked, answered, mood: null, at: "2026-12-07T16:00:00Z" });
  const more = (p: Partial<DeskPayload>) => deskMoreText({ last: null, note: null, ...p }, { locale: "en-US" }, "America/Chicago", Date.parse("2026-12-07T17:00:00Z"));

  it("has the whole answer, and what was said before it", () => {
    expect(more({ last: last("Well?", "One. Two."), whole: "One.\nTwo.", earlier: [last("And?", "Quite."), { ...last("Hm?", "Hm."), at: "2026-12-01T16:00:00Z" }] })).toEqual({
      answered: "One.\nTwo.", earlier: [{ asked: "And?", answered: "Quite.", at: "10:00 AM" }, { asked: "Hm?", answered: "Hm.", at: "Dec 1" }],
    });
  });

  it("is more than it says shut only where that may be cut short, by an older brain too", () => {
    expect(more({ last: last("What's on tonight?", "Nothing at all, sir.") })).toBeNull();
    expect(more({ last: last("What's on tonight?", "Nothing at all, sir."), whole: null, earlier: [] })).toBeNull();
    expect(more({ last: last("What's on tonight?", "Nothing. ".repeat(12)) })).toEqual({ answered: "Nothing. ".repeat(12), earlier: [] });
    expect(more({ last: last("What is on tonight, and what is on tomorrow?", "Nothing.") })).toEqual({ answered: "Nothing.", earlier: [] });
    expect(more({ last: null, earlier: [last("And?", "Quite.")] })).toBeNull();
  });
});

describe("the agenda opened", () => {
  const on = (day: string, from: string, to: string, title = "E") => ({ title, start: `2026-12-${day}T${from}:00-06:00`, end: `2026-12-${day}T${to}:00-06:00`, all_day: false });
  const whole = (from: string, to: string, title = "D") => ({ title, start: `2026-12-${from}`, end: `2026-12-${to}`, all_day: true });
  const NOW = Date.parse("2026-12-07T10:00:00-06:00");
  const more = (p: Partial<AgendaPayload>, now: number | null = NOW, titles = true) =>
    agendaMoreText({ day: "2026-12-07", events: [], more: false, coming: [], coming_more: false, ...p }, now, { locale: "en-US" }, "America/Chicago", titles);
  const lines = (rows: { when: string; title: string; long?: string }[]) => rows.map((r) => [r.when, r.title, r.long]);

  it("has the rest of today, then each day with something on, and how long each is", () => {
    const got = more({
      events: [on("07", "09:30", "09:45", "Over"), on("07", "09:50", "10:30", "Review"), whole("06", "10", "Fair"), on("07", "12:00", "12:00", "Bell")],
      coming: [on("07", "19:00", "21:05", "Dinner"), on("08", "09:00", "09:45", "Boiler"), whole("10", "11", "Holiday"), { ...on("10", "22:00", "23:00", "Train"), end: "2026-12-12T06:00:00-06:00" }],
    })!;
    expect(lines(got.today)).toEqual([["now", "Review", "until 10:30 AM"], ["all day", "Fair", "until Wed"], ["12:00 PM", "Bell", "until 12:00 PM"], ["7:00 PM", "Dinner", "2 h 5 min"]]);
    expect(got.days.map((d) => [d.day, lines(d.rows)])).toEqual([
      ["Tomorrow", [["9:00 AM", "Boiler", "45 min"]]], ["Thu, Dec 10", [["all day", "Holiday", undefined], ["10:00 PM", "Train", "until Sat"]]]]);
    expect(got.rest).toBeNull();
  });

  it("goes by the clock's zone, whatever an event's own", () => {
    const got = more({ coming: [{ ...on("08", "00:00", "01:00"), start: "2026-12-08T04:00:00Z", end: "2026-12-08T05:00:00Z" }, { ...on("08", "00:00", "01:00"), start: "2026-12-08T06:00:00Z", end: "2026-12-08T07:00:00Z" }] })!;
    expect([lines(got.today), got.days.map((d) => [d.day, lines(d.rows)])]).toEqual([[["10:00 PM", "E", "1 h"]], [["Tomorrow", [["12:00 AM", "E", "1 h"]]]]]);
  });

  it("is no taller than its lines, and says what else there is", () => {
    const many = Array.from({ length: AGENDA_LINES + 3 }, (_, i) => on(i < 10 ? "08" : "09", "09:00", "10:00"));
    const got = more({ coming: many })!;
    expect([got.days.map((d) => d.rows.length), got.rest]).toEqual([[10, AGENDA_LINES - 10], "and 3 more this week"]);
    expect(more({ coming: many.slice(0, 2), coming_more: true })!.rest).toBe("and more this week");
  });

  it("says times alone where the titles aren't to be read", () => {
    const got = more({ events: [on("07", "12:00", "13:00", "Doctor")], coming: [on("08", "09:00", "10:00", "Lawyer"), whole("08", "09", "Trial")] }, NOW, false)!;
    expect(JSON.stringify([lines(got.today), got.days.map((d) => lines(d.rows))])).toBe(
      JSON.stringify([[["12:00 PM", "until 1:00 PM", undefined]], [[["all day", "1 event", undefined], ["9:00 AM", "until 10:00 AM", undefined]]]]));
  });

  it("is nothing of another day's, or by an older brain; and before the clock has spoken, what came", () => {
    expect(more({}, NOW + 86_400_000)).toBeNull();
    for (const coming of [null, undefined]) expect(more({ coming })).toBeNull();
    expect(more({})).toEqual({ today: [], days: [], rest: null });
    expect(lines(more({ events: [on("07", "09:30", "09:45", "Over")] }, null)!.today)).toEqual([["9:30 AM", "Over", "15 min"]]);
  });
});

describe("the inbox opened", () => {
  const mail = [{ sender: "Sam", subject: "Tea at four", at: "2026-12-07T15:58:00Z" }, { sender: "", subject: "(no subject)", at: null }];
  const more = (p: Partial<InboxPayload>, subjects = true) =>
    inboxMoreText({ unread: 2, more: false, subjects: ["Tea at four"], mail, ...p }, Date.parse("2026-12-07T16:00:00Z"), { locale: "en-US" }, "America/Chicago", subjects);

  it("has who each is from and when, and how many there are besides", () => {
    expect(more({})).toEqual({ mail: [{ sender: "Sam", subject: "Tea at four", at: "9:58 AM" }, { sender: "Unknown sender", subject: "(no subject)", at: null }], rest: null });
    expect(more({ unread: 9 })!.rest).toBe("and 7 more unread");
    expect(more({ unread: 25, more: true })!.rest).toBe("and at least 23 more unread");
  });

  it("is nothing where it is to say its count alone, with nothing unread, or by an older brain", () => {
    expect([more({}, false), more({ unread: 0, mail: [] }), more({ mail: null }), more({ mail: undefined }), more({ mail: [] })]).toEqual([null, null, null, null, null]);
  });
});

describe("the inbox's words", () => {
  it("are how many are unread, and the newest three subjects", () => {
    const p: InboxPayload = { unread: 4, more: false, subjects: ["Tea at four", "Invoice 1042", "Re: the boiler", "Older"] };
    expect(inboxText(p)).toEqual({ count: "4 unread", figure: "4", subjects: ["Tea at four", "Invoice 1042", "Re: the boiler"], empty: null });
    expect(inboxText({ unread: 25, more: true, subjects: ["a"] })).toMatchObject({ count: "25+ unread", figure: "25+" });
    expect(inboxText({ unread: 0, more: false, subjects: [] })).toEqual({ count: null, figure: null, subjects: [], empty: "Nothing unread." });
  });
});

describe("his bells (plan 28, F14)", () => {
  // Monday 7 December 2026, 3 PM in Chicago.
  const NOW = Date.parse("2026-12-07T15:00:20-06:00");
  const US = { locale: "en-US" };
  const bell = (at: string, words = "Tea", again = false): BellPayload => ({ at, words, again });
  const say = (p: Partial<BellsPayload>, now: number | null = NOW, words = true) => bellsText({ next: null, last: null, ...p }, now, US, "America/Chicago", words);

  it("say when the next is, by its day where that isn't today", () => {
    const when = (at: string) => say({ next: bell(at) }).next!.when;
    expect(when("2026-12-07T22:30:00Z")).toBe("4:30 PM");
    expect(when("2026-12-08T05:59:00Z")).toBe("11:59 PM");
    expect(when("2026-12-08T06:00:00Z")).toBe("Tue 12:00 AM");
    expect(when("2026-12-13T15:00:00Z")).toBe("Sun 9:00 AM");
    expect(when("2026-12-14T15:00:00Z")).toBe("Dec 14");
    expect(say({ next: bell("2026-12-07T22:30:00Z", "Take the bread out") })).toEqual({ next: { when: "4:30 PM", words: "Take the bread out" }, last: null, empty: null });
  });

  it("say one that hasn't come though its time has was due, a minute on", () => {
    const next = bell("2026-12-07T20:59:21Z");
    expect(say({ next }).next!.when).toBe("2:59 PM");
    expect(say({ next: bell("2026-12-07T20:59:20Z") }).next!.when).toBe("due 2:59 PM");
    expect(say({ next: bell("2026-12-05T20:59:20Z") }).next!.when).toBe("due Dec 5");
  });

  it("have the last that came, for half a day", () => {
    const last = bell("2026-12-07T20:05:00Z", "Ring the bank");
    expect(say({ last })).toEqual({ next: null, last: { when: "came 2:05 PM", words: "Ring the bank" }, empty: "Nothing more to come." });
    const came = Date.parse(last.at);
    expect(say({ last }, came + RANG_MS - 1).last).not.toBeNull();
    expect(say({ last }, came + RANG_MS)).toEqual({ next: null, last: null, empty: "Nothing to remind you of." });
  });

  it("say when alone, and whether it comes again, where their words aren't to be said", () => {
    const both = { next: bell("2026-12-07T22:30:00Z", "The clinic", true), last: bell("2026-12-07T20:05:00Z", "Ring the bank") };
    const said = say(both, NOW, false);
    expect([said.next, said.last]).toEqual([{ when: "4:30 PM", words: "One that comes again" }, { when: "came 2:05 PM", words: "A reminder" }]);
  });

  it("say what they can before the clock has spoken, and nothing of what is no time", () => {
    expect(say({ next: bell("2026-12-14T15:00:00Z"), last: bell("2026-12-01T20:05:00Z") }, null)).toMatchObject({ next: { when: "9:00 AM" }, last: { when: "came 2:05 PM" } });
    expect(say({ next: bell("soon"), last: bell("") })).toEqual({ next: null, last: null, empty: "Nothing to remind you of." });
  });
});

describe("the day's omen (plan 28, F14)", () => {
  const star: OmenPayload = { day: "2026-12-07", number: "XVII", name: "The Star", reversed: false, says: "Hope, and a clear night for it. Hold out your cup.", picture: "UklG" };
  it("is its name, how it lies, and what it says, short and whole", () => {
    const now = Date.parse("2026-12-07T23:59:59-06:00");
    expect(omenText(star, now, "America/Chicago")).toEqual({ name: "The Star", reversed: false, short: "Hope, and a clear night for it.", says: star.says });
    expect(omenText({ ...star, reversed: true, says: "One" }, null)).toEqual({ name: "The Star", reversed: true, short: "One", says: "One" });
  });

  it("is nobody's on another day", () => {
    expect(omenText(star, Date.parse("2026-12-08T00:00:00-06:00"), "America/Chicago")).toBeNull();
  });
});

describe("the day in Tyria (plan 28, F14)", () => {
  const NOW = Date.parse("2026-12-07T15:00:00-06:00");
  const day: TyriaPayload = { done: 2, of: 4, claimed: false, why: null, resets_at: "2026-12-08T00:00:00Z", read_at: "2026-12-07T20:55:00Z" };
  it("is how many are done of how many, and when the day there resets", () => {
    expect(tyriaText(day, NOW)).toEqual({ pips: { done: 2, of: 4 }, says: "2 of 4 done", resets: "resets in 3 hours", more: null });
    expect(tyriaText({ ...day, done: 4 }, NOW).says).toBe("Done, not claimed yet.");
    expect(tyriaText({ ...day, done: 6 }, NOW).pips).toEqual({ done: 4, of: 4 });
    expect(tyriaText({ ...day, done: 4, claimed: true }, NOW).says).toBe("The vault is claimed.");
    expect(tyriaText({ ...day, done: 0, of: 0 }, NOW).says).toBe("0 of 0 done");
    expect(tyriaText(day, null).resets).toBeNull();
  });

  it("says why he can't look", () => {
    const why = (w: TyriaPayload["why"]) => tyriaText({ ...day, done: 0, of: 0, why: w }, NOW);
    expect(why("key")).toEqual({ pips: null, says: "Needs your key: Settings › About you.", resets: "resets in 3 hours", more: null });
    expect([why("permission").says, why("refused").says]).toEqual(["Your key lacks “progression”.", "ArenaNet refused your key lately."]);
  });

  it("is over once it has reset, with no new look yet", () => {
    const reset = Date.parse(day.resets_at);
    expect(tyriaText({ ...day, claimed: true }, reset - 1).says).toBe("The vault is claimed.");
    expect(tyriaText({ ...day, claimed: true }, reset)).toEqual({ pips: null, says: "A new day there. He hasn't looked yet.", resets: null, more: null });
  });

  const task = (title: string, now: number, of: number, claimed = false, track: string | null = "PvE") => ({ title, track, now, of, claimed });
  const week = { done: 1, of: 6, claimed: false, resets_at: "2026-12-14T07:30:00Z", objectives: [task("Complete 10 Events", 4, 10)] };
  const more = (p: Partial<TyriaPayload>, now: number | null = NOW) => tyriaText({ ...day, daily: [], week, ...p }, now).more;

  it("has the day's objectives, those to claim first and those claimed last", () => {
    const daily = [
      task("Log In", 1, 1, true), task("Complete 3 Events", 1, 3), task("Win a Match", 0, 1, false, "PvP"), task("Mine 5 Ore", 5, 5),
      task("Take a Tower", 1, 1, true, "WvW"), task("Of no number", 0, 0, false, null),
    ];
    expect(more({ daily })).toMatchObject({ none: null, tasks: [
      { title: "Mine 5 Ore", state: "ready", count: "claim it", track: null },
      { title: "Complete 3 Events", state: "open", count: "1/3", track: null },
      { title: "Win a Match", state: "open", count: "0/1", track: "PvP" },
      { title: "Of no number", state: "open", count: null, track: null },
      { title: "Log In", state: "claimed", count: "done", track: null },
      { title: "Take a Tower", state: "claimed", count: "done", track: "WvW" },
    ] });
  });

  it("has the week's too, and when that ends", () => {
    expect(more({})!.week).toEqual({
      pips: { done: 1, of: 6 }, says: "1 of 6 done", resets: "resets in 6 days", none: null,
      tasks: [{ title: "Complete 10 Events", state: "open", count: "4/10", track: null }],
    });
    expect(more({ week: { ...week, done: 6, claimed: true } })!.week.says).toBe("The vault is claimed.");
    expect(more({}, null)!.week.resets).toBeNull();
    const monday = Date.parse(week.resets_at);
    const late = { resets_at: "2026-12-15T00:00:00Z" };
    expect(more(late, monday - 1)!.week.resets).toBe("resets in 1 min");
    expect(more(late, monday)!.week).toEqual({ pips: null, says: "A new week there. He hasn't looked yet.", resets: null, none: null, tasks: [] });
  });

  it("says why there are none of either", () => {
    const none = more({ week: { ...week, done: 0, objectives: [] } })!;
    expect([none.none, none.week.none]).toEqual(["Log in there to see today's.", "Log in there to see this week's."]);
    expect(more({ week: null })!.week).toEqual({ pips: null, says: "The week couldn't be read just now.", resets: null, none: null, tasks: [] });
    // Another day's aren't today's, though the week's are the week's still.
    const over = tyriaText({ ...day, daily: [task("Log In", 1, 1, true)], week }, Date.parse(day.resets_at));
    expect([over.says, over.more!.tasks, over.more!.none, over.more!.week.tasks.length]).toEqual(["A new day there. He hasn't looked yet.", [], null, 1]);
    // An older brain has no more to say, nor one that can't look.
    expect(more({ daily: undefined, week: undefined })).toBeNull();
    expect(more({ daily: null })).toBeNull();
    expect(more({ why: "key" })).toBeNull();
    expect(tyriaText({ ...day, why: "key", daily: [], week }, Date.parse(day.resets_at)).more).toBeNull();
  });

  it("counts a wait of two days and over in days", () => {
    const wait = (minutes: number) => inText(NOW + minutes * 60_000, NOW);
    expect([wait(47 * 60 + 59), wait(48 * 60), wait(60 * 60 - 1), wait(60 * 60), wait(7 * 24 * 60)]).toEqual(["in 48 hours", "in 2 days", "in 2 days", "in 3 days", "in 7 days"]);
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
      if (name === "agenda") {
        for (const now of [null, Date.parse(CLOCK.now)]) {
          expect(() => agendaText(payload as AgendaPayload, now, {}, CLOCK.zone), why).not.toThrow();
        }
      }
      if (name === "inbox") expect(() => inboxText(payload as InboxPayload), why).not.toThrow();
      for (const now of [null, Date.parse(CLOCK.now)]) {
        if (name === "bells") expect(() => bellsText(payload as BellsPayload, now, {}, CLOCK.zone), why).not.toThrow();
        if (name === "omen") expect(() => omenText(payload as OmenPayload, now, CLOCK.zone), why).not.toThrow();
        if (name === "tyria") expect(() => tyriaText(payload as TyriaPayload, now), why).not.toThrow();
      }
    }
    expect(new Set(valid.map((v) => v.name))).toEqual(new Set(WIDGETS));
  });
});
