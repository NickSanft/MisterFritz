import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { render } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import { CARDS_AT_FIRST } from "../../shared/settings";
import { SCREEN_CMD, SCREEN_EVENT, parseScreen, type Screen } from "../screen";
import { EXCHANGE, NOTE, RANG, WEATHER as WEATHER_INK, eventKey, mailKeys, type Ink } from "./ink";
import { DEFAULTS, LARGE_DEFAULTS, WIDGETS, cssPlace, firstPlaces } from "./layout";
import { AWAY_PX, USUAL_PX } from "./measure";
import { Widgets, type WidgetsProps } from "./Widgets";

/** Every card, small whatever room it has. */
const SMALL = { ...CARDS_AT_FIRST, drawings: false, spread: false };
/** Those that wait to be asked for among them (plan 28, F14). */
const ASKED = { bells: true, omen: true, tyria: true };
const FIVE = WIDGETS.filter((n) => CARDS_AT_FIRST[n]);
const PRIMARY: Screen = { primary: true, work: { x: 0, y: 0, width: 1920, height: 1032 }, icons: 0 };
const CLOCK = { now: "2026-11-29T21:41:07-06:00", zone: "America/Chicago" };
const WEATHER = {
  temperature: 51.3, feels_like: 47.9, high: 58.1, low: 39.2, unit: "F", code: 2, summary: "Partly cloudy",
  wind: 7.4, wind_unit: "mph", is_day: true, observed_at: "2026-11-29T15:15-06:00",
};
const DESK = {
  last: { asked: "What's on tonight?", answered: "Nothing at all, sir.", mood: "dry", at: "2026-11-29T21:12:00Z" },
  note: null,
};
// Monday 7 December 2026, 10 AM in Chicago.
const MORNING = { now: "2026-12-07T10:00:00-06:00", zone: "America/Chicago" };
const AGENDA = {
  day: "2026-12-07",
  events: [
    { title: "Standup", start: "2026-12-07T09:30:00-06:00", end: "2026-12-07T09:45:00-06:00", all_day: false },
    { title: "Design review", start: "2026-12-07T09:50:00-06:00", end: "2026-12-07T10:30:00-06:00", all_day: false },
    { title: "Holiday", start: "2026-12-07", end: "2026-12-08", all_day: true },
    { title: "Lunch with Sam", start: "2026-12-07T18:00:00Z", end: "2026-12-07T19:00:00Z", all_day: false },
  ],
  more: false,
};
const INBOX = { unread: 4, more: false, subjects: ["Tea at four", "Invoice 1042", "Re: the boiler"] };
const BELLS = {
  next: { at: "2026-12-07T22:30:00Z", words: "Take the bread out", again: false },
  last: { at: "2026-12-07T15:05:00Z", words: "Ring the bank", again: false },
};
const OMEN = { day: "2026-12-07", number: "XVII", name: "The Star", reversed: false, says: "Hope, and a clear night for it. Hold out your cup.", picture: "UklGRg==" };
const TYRIA = { done: 2, of: 4, claimed: false, why: null, resets_at: "2026-12-08T00:00:00Z", read_at: "2026-12-07T15:55:00Z" };
const cells = (c: HTMLElement) => [...card(c, "agenda")!.querySelectorAll(".agenda-list > span")].map((s) => s.textContent);

function props(more: Partial<WidgetsProps> = {}): WidgetsProps {
  return {
    screen: PRIMARY,
    saved: {},
    cards: SMALL,
    heard: { clock: { payload: CLOCK, at: 0 }, weather: { payload: WEATHER, at: 0 }, desk: { payload: DESK, at: 0 } },
    lit: { clock: true, weather: true, desk: true },
    away: false,
    askKey: "Ctrl+Alt+F",
    tick: 0,
    dpr: 1,
    height: 960,
    text: 1,
    format: { locale: "en-US" },
    ...more,
  };
}

const card = (c: HTMLElement, name: string) => c.querySelector<HTMLElement>(`.widget[data-widget="${name}"]`);
const MIN = 60_000;
/** Each widget heard: the clock a minute before the rest, the inbox a
 * minute after them. */
const everything = (): WidgetsProps["heard"] => ({
  clock: { payload: MORNING, at: 0 }, weather: { payload: WEATHER, at: MIN }, desk: { payload: DESK, at: MIN },
  agenda: { payload: AGENDA, at: MIN }, inbox: { payload: INBOX, at: 2 * MIN },
});
/** And the three that wait to be asked for. */
const everyone = (): WidgetsProps["heard"] => ({
  ...everything(), bells: { payload: BELLS, at: MIN }, omen: { payload: OMEN, at: MIN }, tyria: { payload: TYRIA, at: MIN },
});
/** Each card saying when it was last heard, and what. */
const asOfs = (c: HTMLElement) =>
  Object.fromEntries([...c.querySelectorAll<HTMLElement>(".widget-as-of")].map((e) => [e.closest<HTMLElement>(".widget")!.dataset.widget, e.textContent]));
const aways = (c: HTMLElement) =>
  Object.fromEntries([...c.querySelectorAll<HTMLElement>(".widget-away")].map((e) => [e.closest<HTMLElement>(".widget")!.dataset.widget, e.textContent]));

describe("the widgets on the scene", () => {
  it("are the shell's wire", () => {
    expect(SCREEN_EVENT).toBe(fixture.events.wallpaperScreen);
    expect(SCREEN_CMD).toBe(fixture.commands.wallpaperScreen.name);
    expect(parseScreen(fixture.wallpaperScreenSample)).toEqual(fixture.wallpaperScreenSample);
    expect(parseScreen(null)).toBeNull();
    for (const bad of [undefined, [], { ...PRIMARY, primary: 1 }, { primary: true, icons: 0 },
                       { ...PRIMARY, work: { x: 0, y: 0, width: 0, height: 10 } }, { ...PRIMARY, work: { x: 0.5, y: 0, width: 1, height: 1 } },
                       { primary: true, work: PRIMARY.work }, { ...PRIMARY, icons: -1 }, { ...PRIMARY, icons: 0.5 }, { ...PRIMARY, icons: "9" }]) {
      expect(parseScreen(bad), JSON.stringify(bad)).toBeUndefined();
    }
  });

  it("show each widget's words, on quiet cards, on the primary monitor", () => {
    const { container } = render(() => <Widgets {...props()} />);
    expect(card(container, "clock")?.textContent).toContain("9:41 PM");
    expect(card(container, "clock")?.textContent).toContain("Sun, Nov 29");
    expect(card(container, "weather")?.textContent).toContain("51°F");
    expect(card(container, "weather")?.textContent).toContain("Partly cloudy");
    expect(card(container, "weather")?.textContent).toContain("feels 48°");
    // When it was read, by the clock's zone; no town named by an older brain.
    expect(card(container, "weather")?.querySelector(".weather-at")?.textContent).toBe("as of 3:15 PM");
    expect(card(container, "weather")?.querySelector(".widget-title")?.textContent?.trim()).toBe("Weather");
    expect(card(container, "desk")?.textContent).toContain("What's on tonight?");
    expect(card(container, "desk")?.textContent).toContain("Nothing at all, sir.");
    expect(card(container, "desk")?.querySelector(".widget-title")?.textContent).toBe("His desk");
    // His desk's time by the clock's zone (Chicago): 21:12 UTC is 3:12 PM.
    expect(card(container, "desk")?.querySelector(".desk-at")?.textContent).toBe("3:12 PM");
    expect(container.querySelector(".clock-time")?.classList.contains("mono")).toBe(true);
    expect(asOfs(container)).toEqual({});
    expect(aways(container)).toEqual({});
  });

  it("are nowhere on any other monitor, or before the shell says which this is", () => {
    const other = render(() => <Widgets {...props({ screen: { ...PRIMARY, primary: false } })} />);
    expect(other.container.querySelectorAll(".widget")).toHaveLength(0);
    const unknown = render(() => <Widgets {...props({ screen: null })} />);
    expect(unknown.container.querySelectorAll(".widget")).toHaveLength(0);
  });

  it("are only those the owner has, the others going by the clock's time all the same (plan 28, F9)", () => {
    const names = (c: HTMLElement) => [...c.querySelectorAll<HTMLElement>(".widget")].map((e) => e.dataset.widget);
    for (const name of WIDGETS) {
      const { container, unmount } = render(() => <Widgets {...props({ heard: everyone(), tick: 2 * MIN, cards: { ...SMALL, ...ASKED, [name]: false } })} />);
      expect(names(container), name).toEqual(WIDGETS.filter((n) => n !== name));
      unmount();
    }
    // Heard or not, the last three wait to be asked for (plan 28, F14).
    const first = render(() => <Widgets {...props({ heard: everyone(), tick: 2 * MIN })} />);
    expect(names(first.container)).toEqual(FIVE);
    const { container } = render(() => <Widgets {...props({ heard: everything(), tick: 2 * MIN, cards: { ...SMALL, clock: false } })} />);
    expect(cells(container).slice(0, 2)).toEqual(["now", "Design review"]);
    // Without his brain, the first there says so.
    const out = render(() => <Widgets {...props({ heard: everything(), tick: 2 * MIN, away: true, cards: { ...SMALL, desk: false, clock: false } })} />);
    expect(Object.keys(aways(out.container))).toEqual(["weather"]);
  });

  it("say less of the owner's own words where they are to: his note, the times, the count", () => {
    const less = { ...SMALL, deskWords: false, agendaTitles: false, inboxSubjects: false };
    const heard = everything();
    const { container, unmount } = render(() => <Widgets {...props({ heard, tick: 2 * MIN, lit: Object.fromEntries(WIDGETS.map((n) => [n, true])), cards: less })} />);
    expect(card(container, "desk")!.textContent).toBe("His deskNo note on it just now.");
    expect(cells(container)).toEqual(["all day", "1 event", "now", "until 10:30 AM", "12:00 PM", "until 1:00 PM"]);
    expect(card(container, "inbox")!.textContent).toBe("Inbox4 unread");
    for (const said of ["tonight", "sir", "Lunch", "Holiday", "Tea", "Invoice"]) expect(container.textContent).not.toContain(said);
    unmount();
    const note = { text: "Bins tomorrow.", at: "2026-12-07T15:58:00Z" };
    const noted = render(() => <Widgets {...props({ heard: { ...heard, desk: { payload: { ...DESK, note }, at: MIN } }, tick: 2 * MIN, cards: less })} />);
    expect(card(noted.container, "desk")!.querySelector(".desk-note-text")!.textContent).toBe("Bins tomorrow.");
    expect(card(noted.container, "desk")!.querySelector(".desk-empty, .desk-asked, .desk-at")).toBeNull();
  });

  it("are drawn large where there is the room, with the same facts on them (plan 28, F8)", () => {
    const large = (more: Partial<WidgetsProps>) => {
      const { container, unmount } = render(() => <Widgets {...props({ heard: everything(), tick: 2 * MIN, cards: CARDS_AT_FIRST, ...more })} />);
      const out = { names: [...container.querySelectorAll<HTMLElement>(".widget.large")].map((e) => e.dataset.widget), html: container.innerHTML, tops: FIVE.map((n) => card(container, n)?.style.top) };
      unmount();
      return out;
    };
    const all = large({});
    expect(all.names).toEqual(FIVE);
    expect(large({ heard: everyone(), cards: { ...CARDS_AT_FIRST, ...ASKED } }).names).toEqual([...WIDGETS]);
    // Its figures and their marks apart, its day whole, and what the weather
    // is beside its reading, with when it was read in its head.
    const { container } = render(() => <Widgets {...props({ cards: CARDS_AT_FIRST })} />);
    const [clock, weather] = [card(container, "clock")!, card(container, "weather")!];
    expect([...clock.querySelectorAll(".clock-time > span")].map((s) => [s.textContent, s.className])).toEqual([["9:41", ""], ["PM", "clock-half"]]);
    expect(clock.querySelector(".clock-date")!.textContent).toBe("Sunday, November 29");
    expect(clock.querySelector(".clock-date svg")).not.toBeNull();
    expect([...weather.querySelector(".weather-row")!.children].map((e) => e.textContent)).toEqual(["51°F", "Partly cloudy"]);
    expect(weather.querySelector(".widget-head > .weather-at")!.textContent).toBe("3:15 PM");
    expect(weather.textContent).toContain("feels 48° · 58° / 39° · 7 mph");
    // A short screen, one the owner put them close on, and one told not to.
    const short = large({ height: 720, screen: { ...PRIMARY, work: { x: 0, y: 0, width: 1280, height: 672 } } });
    expect(short.names).toEqual(["desk", "agenda", "inbox"]);
    const near = large({ saved: { clock: { x: 60, y: 3, scale: 1 }, weather: { x: 60, y: 12.5, scale: 1 } } });
    expect(near.names).toEqual(["weather", "desk", "agenda", "inbox"]);
    const none = large({ cards: SMALL });
    expect(none.names).toEqual([]);
    expect(none.tops).not.toEqual(all.tops);
    // One hidden, or with nothing to say, is in no other's way.
    const saved = { clock: { x: 60, y: 3, scale: 1 }, weather: { x: 60, y: 3, scale: 1 } };
    expect(large({ saved }).names).toEqual(["desk", "agenda", "inbox"]);
    expect(large({ saved, cards: { ...CARDS_AT_FIRST, weather: false } }).names).toEqual(["clock", "desk", "agenda", "inbox"]);
    expect(large({ saved, heard: { ...everything(), clock: undefined } }).names).toEqual(["weather", "desk", "agenda", "inbox"]);
  });

  it("has the next twelve hours on a large weather card: a sentence, and their drawing (plan 28, F10)", () => {
    const start = Date.parse("2026-11-29T21:00:00-06:00");
    const hours = Array.from({ length: 14 }, (_, i) => ({ at: new Date(start + i * 3_600_000).toISOString(), temperature: 50 - i, chance: i === 5 ? 70 : 0, code: i === 5 ? 63 : 3 }));
    const heard = (more: object = {}) => ({ clock: { payload: CLOCK, at: 0 }, weather: { payload: { ...WEATHER, observed_at: "2026-11-29T21:30-06:00", hours, ...more }, at: 0 } });
    const drawn = (more: Partial<WidgetsProps> = {}) => {
      const { container, unmount } = render(() => <Widgets {...props({ heard: heard(), cards: CARDS_AT_FIRST, ...more })} />);
      const w = card(container, "weather")!;
      const out = {
        outlook: w.querySelector(".weather-outlook")?.textContent ?? null, bars: w.querySelectorAll(".weather-bar").length,
        words: [...w.querySelectorAll("svg.weather-hours text")].map((t) => t.textContent), hidden: w.querySelector("svg.weather-hours")?.getAttribute("aria-hidden") ?? null,
        mark: w.querySelector(".widget-head .sigil")!.innerHTML,
      };
      unmount();
      return out;
    };
    const now = drawn();
    expect(now.outlook).toBe("Rain from about one");
    expect(now).toMatchObject({ bars: 1, hidden: "true", words: ["51°", "37°", "now", "1 AM", "5 AM", "9 AM"] });
    // By the clock as it keeps the time, between the weather's quarter hours.
    expect(drawn({ tick: 4 * 60 * MIN }).outlook).toBe("Rain until about two");
    // A small one has neither; nor one by an older brain, which sends none.
    expect(drawn({ cards: SMALL })).toMatchObject({ outlook: null, bars: 0, words: [], hidden: null });
    expect(drawn({ heard: heard({ hours: undefined }) })).toMatchObject({ outlook: null, words: [] });
    // Its head's mark is the weather it is, large or small.
    const marks = [2, 3, 63].map((code) => drawn({ cards: SMALL, heard: heard({ code }) }).mark);
    expect(new Set(marks).size).toBe(3);
    expect(marks[0]).toBe(now.mark);
  });

  it("have the day on a large clock and what is left of it on a large agenda (plan 28, F11)", () => {
    const placed = { ...WEATHER, observed_at: "2026-12-07T09:45-06:00", latitude: 36, longitude: -86 };
    const heard = (weather: object | null = placed): WidgetsProps["heard"] => ({
      clock: { payload: MORNING, at: 0 }, agenda: { payload: AGENDA, at: 0 }, ...(weather ? { weather: { payload: weather, at: 0 } } : {}),
    });
    const drawn = (more: Partial<WidgetsProps> = {}) => {
      const { container, unmount } = render(() => <Widgets {...props({ heard: heard(), lit: { agenda: true }, cards: CARDS_AT_FIRST, ...more })} />);
      const [clock, agenda] = [card(container, "clock")!, card(container, "agenda")!];
      const out = {
        day: [...clock.querySelectorAll("svg.clock-day text")].map((t) => t.textContent), up: clock.querySelector(".day-sun")?.classList.contains("up") ?? null,
        events: agenda.querySelectorAll(".agenda-event").length, soon: agenda.querySelector(".agenda-soon")?.textContent ?? null,
        rows: [...agenda.querySelectorAll(".agenda-list > span")].map((s) => s.textContent),
        hidden: [...container.querySelectorAll("svg.drawing")].every((s) => s.getAttribute("aria-hidden") === "true"),
      };
      unmount();
      return out;
    };
    const ten = drawn();
    expect(ten).toMatchObject({ up: true, events: 2, soon: "in 2 h2 left today", hidden: true });
    expect(ten.day).toEqual([expect.stringMatching(/^6:[34]\d$/), expect.stringMatching(/^4:[23]\d$/)]);
    expect(ten.rows).toEqual(["now", "Design review", "all day", "Holiday", "12:00 PM", "Lunch with Sam"]);
    // With the clock, as the minutes go.
    expect(drawn({ tick: 81 * MIN })).toMatchObject({ events: 1, soon: "in 39 min1 left today" });
    expect(drawn({ tick: 8 * 60 * MIN })).toMatchObject({ up: false, events: 0, soon: null });
    // Small ones have the same facts and no drawings.
    expect(drawn({ cards: SMALL })).toMatchObject({ day: [], up: null, events: 0, soon: null, rows: ten.rows });
    // No weather, or one that has no place: no day.
    for (const w of [null, { ...placed, latitude: null }]) expect(drawn({ heard: heard(w) })).toMatchObject({ day: [], up: null, events: 2 });
    // Another day's agenda says so, and nothing else.
    expect(drawn({ heard: { ...heard(), agenda: { payload: { ...AGENDA, day: "2026-12-06" }, at: 0 } } })).toMatchObject({ events: 0, soon: null, rows: [] });
    // Without their names, the drawing still says when.
    expect(drawn({ cards: { ...CARDS_AT_FIRST, agendaTitles: false } })).toMatchObject({ events: 2, soon: ten.soon });
  });

  it("have the count in wax on a large inbox, beside the words, while it holds and there is one (plan 28, F12)", () => {
    const inbox = (more: Partial<WidgetsProps>, payload: object = INBOX) => {
      const { container, unmount } = render(() => <Widgets {...props({ heard: { clock: { payload: MORNING, at: 0 }, inbox: { payload, at: 0 } }, lit: { inbox: true }, cards: CARDS_AT_FIRST, ...more })} />);
      const c = card(container, "inbox")!;
      const out = [c.querySelector("svg.seal[aria-hidden=true] .seal-figure")?.textContent ?? null, c.querySelector(".inbox-count")?.textContent ?? null, c.querySelector(".widget-as-of")?.textContent ?? null];
      const long = c.querySelector(".seal-figure")?.classList.contains("long") ?? null;
      unmount();
      return [...out, long];
    };
    expect(inbox({})).toEqual(["4", "4 unread", null, false]);
    expect(inbox({}, { ...INBOX, unread: 25, more: true })).toEqual(["25+", "25+ unread", null, true]);
    // Nothing unread, a small card, one not heard for a while.
    expect(inbox({}, { unread: 0, more: false, subjects: [] })).toEqual([null, null, null, null]);
    expect(inbox({ cards: SMALL })).toEqual([null, "4 unread", null, null]);
    expect(inbox({ lit: {} })).toEqual([null, "4 unread", "as of 10:00 AM", null]);
    // By the count alone, it still has its seal.
    expect(inbox({ cards: { ...CARDS_AT_FIRST, inboxSubjects: false } })[0]).toBe("4");
  });

  it("have a mark beside each new fact, and beside no other (plan 28, F13)", () => {
    const review = AGENDA.events.find((e) => e.title === "Design review")!;
    const all: [string, "wet" | "drying"][] = [[WEATHER_INK, "wet"], [NOTE, "wet"], [EXCHANGE, "drying"], [eventKey(review), "drying"], [mailKeys(INBOX.subjects)[1]!, "wet"]];
    const heard = Object.fromEntries(Object.entries({ clock: MORNING, weather: WEATHER, desk: { ...DESK, note: { text: "The parcel.", at: "2026-12-07T09:50:00-06:00" } }, agenda: AGENDA, inbox: INBOX }).map(([n, payload]) => [n, { payload, at: 0 }]));
    const marks = (ink: Ink | undefined, cards = CARDS_AT_FIRST) => {
      const { container, unmount } = render(() => <Widgets {...props({ heard, cards, ink })} />);
      const out = [...container.querySelectorAll<HTMLElement>(".ink")].map((i) => {
        expect(i.getAttribute("aria-hidden")).toBe("true");
        const beside = i.nextElementSibling ?? i.parentElement!.nextElementSibling!;
        return [i.closest<HTMLElement>(".widget")!.dataset.widget, beside.textContent, i.classList.contains("drying")];
      });
      unmount();
      return out;
    };
    for (const cards of [CARDS_AT_FIRST, SMALL]) {
      const found = marks(new Map(all), cards);
      expect(found.map((f) => [f[0], f[2]])).toEqual([["weather", false], ["desk", false], ["desk", true], ["agenda", true], ["inbox", false]]);
      expect(found[1]![1]).toMatch(/[Nn]ote/);
      expect(found[2]![1]).toBe(`“${DESK.last!.asked}”`);
      expect(found[3]![1]).toBe("Design review");
      expect(found[4]![1]).toBe(INBOX.subjects[1]);
      expect(marks(new Map(), cards)).toEqual([]);
      expect(marks(undefined, cards)).toEqual([]);
    }
    // With the names unsaid: an event's line keeps its mark, a mail has no line.
    expect(marks(new Map(all), { ...CARDS_AT_FIRST, agendaTitles: false, inboxSubjects: false }).map((f) => f[0])).toEqual(["weather", "desk", "desk", "agenda"]);
  });

  it("are plates: a second edge with its corners cut back, and a mark in each (plan 28, F8)", () => {
    const { container } = render(() => <Widgets {...props({ heard: everyone(), cards: { ...SMALL, ...ASKED } })} />);
    for (const n of WIDGETS) {
      const marks = card(container, n)!.querySelector(":scope > svg.plate-marks")!;
      expect(marks.getAttribute("aria-hidden"), n).toBe("true");
      expect([...marks.children].map((m) => [m.getAttribute("x"), m.getAttribute("y")])).toEqual([["0", "0"], ["100%", "0"], ["0", "100%"], ["100%", "100%"]]);
    }
    const css = readFileSync(join(process.cwd(), "src", "shared", "plate.css"), "utf8").replace(/\r\n/g, "\n");
    expect(css).toMatch(/\n\.plate::before \{\n[^}]*border: 1px solid var\(--gold-line\);\n {2}border-radius: var\(--plate-cut\);\n {2}corner-shape: scoop;\n {2}pointer-events: none;\n\}/);
    expect(css, "nor do the marks take a click from what they lie over").toMatch(/\n\.plate-marks \{\n[^}]*pointer-events: none;\n\}/);
  });

  it("name the weather's town in its card's head (plan 22, R5)", () => {
    const heard = { ...props().heard, weather: { payload: { ...WEATHER, place: "Murfreesboro, Tennessee" }, at: 0 } };
    const { container } = render(() => <Widgets {...props({ heard })} />);
    const title = card(container, "weather")!.querySelector(".widget-title")!;
    expect(title.textContent).toBe("Weather · Murfreesboro");
    expect(title.querySelector(".weather-town")?.textContent).toBe(" · Murfreesboro");
  });

  it("say when the weather was read by the clock's zone, not this PC's", () => {
    // Read at 21:15 UTC: 6:15 AM the next day by a clock kept in Tokyo.
    const heard = { ...props().heard, clock: { payload: { ...CLOCK, zone: "Asia/Tokyo" }, at: 0 } };
    const { container } = render(() => <Widgets {...props({ heard })} />);
    expect(card(container, "weather")!.querySelector(".weather-at")?.textContent).toBe("as of 6:15 AM");
  });

  it("draw a card only once its widget has said something it may say", () => {
    const { container } = render(() => <Widgets {...props({ heard: { clock: { payload: { now: 7 }, at: 0 } } })} />);
    expect(container.querySelectorAll(".widget")).toHaveLength(0);
  });

  it("say when the agenda and the inbox were last heard while they aren't fresh, and nothing of the kind while they are (plan 22, R25)", () => {
    // The clock's 10:00 AM came a minute before the agenda, two before the
    // inbox.
    const stale = render(() => <Widgets {...props({ heard: everything(), lit: { clock: true, weather: true, desk: true }, tick: 40 * MIN })} />);
    expect(asOfs(stale.container)).toEqual({ agenda: "as of 10:01 AM", inbox: "as of 10:02 AM" });
    // At their heads' right, after the count, in the monospace times are in.
    const line = card(stale.container, "inbox")!.querySelector(".widget-as-of")!;
    expect(line.parentElement?.classList.contains("widget-head")).toBe(true);
    expect(line.previousElementSibling?.classList.contains("inbox-count")).toBe(true);
    expect([...line.classList]).toEqual(["widget-small", "mono", "widget-as-of"]);
    const fresh = render(() => <Widgets {...props({ heard: everything(), lit: { agenda: true, inbox: true } })} />);
    expect(asOfs(fresh.container)).toEqual({});
    // A day on, the day; as the owner writes the time before that. Another
    // day's agenda says nothing, so neither when that was read.
    const old = render(() => <Widgets {...props({ heard: everything(), lit: {}, tick: 25 * 60 * MIN })} />);
    expect(asOfs(old.container)).toEqual({ inbox: "as of Dec 7" });
    expect(card(old.container, "agenda")!.textContent).toContain("Today's isn't in yet.");
    expect(card(old.container, "weather")!.querySelector(".weather-at")?.textContent, "the weather's own").toBe("as of Nov 29");
    expect(card(old.container, "desk")!.querySelector(".desk-at")?.textContent, "and his desk's").toBe("Nov 29");
    const own = render(() => <Widgets {...props({ heard: everything(), lit: {}, format: { locale: "en-US", hour12: false } })} />);
    expect(asOfs(own.container).inbox).toBe("as of 10:02");
    // One fresh and the other not: each by its own time.
    const one = render(() => <Widgets {...props({ heard: everything(), lit: { inbox: true } })} />);
    expect(asOfs(one.container)).toEqual({ agenda: "as of 10:01 AM" });
    // By a clock that hasn't spoken, nothing.
    const { clock: _, ...rest } = everything();
    const none = render(() => <Widgets {...props({ heard: rest, lit: {} })} />);
    expect(asOfs(none.container)).toEqual({});
  });

  it("say when the brain read them, not when it sent them again (plan 22, R25)", () => {
    // Read at 9:20 and 9:58, and heard at 10:01 and 10:02: looks since then
    // failed, or the scene came back on.
    const heard = { ...everything(), agenda: { payload: { ...AGENDA, read_at: "2026-12-07T15:20:00+00:00" }, at: MIN },
      inbox: { payload: { ...INBOX, read_at: "2026-12-07T15:58:00+00:00" }, at: 2 * MIN } };
    const { container } = render(() => <Widgets {...props({ heard, lit: {}, tick: 20 * MIN })} />);
    expect(asOfs(container)).toEqual({ agenda: "as of 9:20 AM", inbox: "as of 9:58 AM" });
    // A brain that doesn't know, or says no time: when they were heard.
    const unsaid = { ...heard, agenda: { payload: { ...AGENDA, read_at: null }, at: MIN }, inbox: { payload: { ...INBOX, read_at: "lately" }, at: 2 * MIN } };
    const older = render(() => <Widgets {...props({ heard: unsaid, lit: {}, tick: 20 * MIN })} />);
    expect(asOfs(older.container)).toEqual({ agenda: "as of 10:01 AM", inbox: "as of 10:02 AM" });
  });

  it("say once that he is without his brain, on his desk's card, else the first drawn", () => {
    const { container } = render(() => <Widgets {...props({ heard: everything(), lit: {}, away: true, tick: 5 * MIN })} />);
    // Since the last word of any of them, not the clock's.
    expect(aways(container)).toEqual({ desk: "Without his brain since 10:02 AM" });
    expect(card(container, "desk")!.lastElementChild?.classList.contains("widget-away")).toBe(true);
    const { desk: _, ...rest } = everything();
    const first = render(() => <Widgets {...props({ heard: rest, lit: {}, away: true })} />);
    expect(aways(first.container)).toEqual({ clock: "Without his brain since 10:02 AM" });
    // A payload that isn't the desk's draws no card to say it on.
    const bad = render(() => <Widgets {...props({ heard: { ...rest, desk: { payload: { last: 3 }, at: 0 } }, lit: {}, away: true })} />);
    expect(Object.keys(aways(bad.container))).toEqual(["clock"]);
    // Before the clock has spoken, no time.
    const alone = render(() => <Widgets {...props({ heard: { inbox: { payload: INBOX, at: 0 } }, lit: {}, away: true })} />);
    expect(aways(alone.container)).toEqual({ inbox: "Without his brain" });
    // With his brain, a stale card's time alone.
    const with_ = render(() => <Widgets {...props({ heard: everything(), lit: {} })} />);
    expect(aways(with_.container)).toEqual({});
  });

  it("give up a drawing for that line where it is on a large card, and are kept on the screen with it (plan 28)", () => {
    const heard = { ...everything(), weather: { payload: { ...WEATHER, latitude: 36, longitude: -86, hours: Array.from({ length: 14 }, (_, i) => ({ at: new Date(Date.parse("2026-12-07T10:00:00-06:00") + i * 60 * MIN).toISOString(), temperature: 50, chance: 0, code: 3 })) }, at: 0 } };
    const drawings = (cards: object, away: boolean) => {
      const { container, unmount } = render(() => <Widgets {...props({ heard, lit: {}, away, tick: 5 * MIN, cards: { ...CARDS_AT_FIRST, ...cards } })} />);
      const out = [aways(container), [...container.querySelectorAll("svg.drawing")].map((s) => s.closest<HTMLElement>(".widget")!.dataset.widget)] as const;
      unmount();
      return out;
    };
    expect(drawings({}, true)[1], "his desk has the room for it").toEqual(["clock", "weather", "agenda"]);
    expect(drawings({ desk: false }, true)).toEqual([{ clock: expect.any(String) }, ["weather", "agenda"]]);
    expect(drawings({ desk: false, clock: false }, false)[1]).toEqual(["weather", "agenda"]);
    expect(drawings({ desk: false, clock: false }, true)).toEqual([{ weather: expect.any(String) }, ["agenda"]]);
    expect(drawings({ desk: false, clock: false, weather: false }, true)).toEqual([{ agenda: expect.any(String) }, []]);
    // At the screen's foot: drawn in by the line, and back without it.
    const foot = (name: "clock" | "inbox" | "desk", cards: object, away: boolean) => {
      const saved = { [name]: { x: 40, y: 91, scale: 1 } };
      const { container, unmount } = render(() => <Widgets {...props({ heard, lit: {}, away, saved, cards: { ...CARDS_AT_FIRST, ...cards } })} />);
      const top = Number.parseFloat(card(container, name)!.style.top);
      unmount();
      return top;
    };
    const at = PRIMARY.work.height * 0.91;
    for (const [name, cards] of [["clock", { desk: false }], ["inbox", { desk: false, clock: false, weather: false, agenda: false }]] as const) {
      expect(foot(name, cards, false), name).toBeCloseTo(at, 0);
      expect(foot(name, cards, true), name).toBeLessThanOrEqual(PRIMARY.work.height - USUAL_PX[name].height - AWAY_PX + 0.5);
    }
    expect(foot("desk", {}, true), "as it is put").toBeCloseTo(at, 0);
  });

  it("have the seal under the inbox's edge where the screen ends at it (plan 28, F12)", () => {
    const low = (y: number, scale = 1, more: object = {}) => {
      const { container, unmount } = render(() => <Widgets {...props({ heard: everything(), lit: { inbox: true }, cards: CARDS_AT_FIRST, saved: { inbox: { x: 60, y, scale } }, ...more })} />);
      const seal = card(container, "inbox")!.querySelector(".seal")!.classList.contains("low");
      unmount();
      return seal;
    };
    expect([low(0), low(0.9), low(1), low(1, 1.5), low(2, 1.5), low(40)]).toEqual([true, true, false, true, false, false]);
    // Or at a taskbar up there.
    const bar = { screen: { ...PRIMARY, work: { ...PRIMARY.work, y: 48 } } };
    expect([low(0, 1, bar), low(1, 1, bar), low(0, 1, { ...bar, dpr: 1.5 }), low(2, 1, { ...bar, dpr: 1.5 })]).toEqual([true, false, true, false]);
  });

  it("are never faded, the clock least of all, and their small print can be read", () => {
    const { container } = render(() => <Widgets {...props({ heard: everyone(), lit: {}, away: true, cards: { ...CARDS_AT_FIRST, ...ASKED } })} />);
    for (const n of WIDGETS) {
      expect([...card(container, n)!.classList], n).toEqual(["widget", "plate", "large", ...(n === "clock" ? ["opens"] : [])]);
      expect(card(container, n)!.style.opacity, n).toBe("");
    }
    const css = readFileSync(join(process.cwd(), "src", "wallpaper", "widgets", "widgets.css"), "utf8").replace(/\r\n/g, "\n");
    const rules = css.replace(/\/\*[\s\S]*?\*\//g, "");
    expect(rules).not.toContain("opacity");
    // 12 pixels at the least, and --text-mid at the faintest.
    expect(rules).not.toMatch(/--t-xs|--text-lo|--text-dim/);
    expect(rules).toContain("--card-small: 12px;");
    expect(rules).toContain(".widget-small {\n  font-size: var(--card-small);\n  color: var(--text-mid);\n}");
  });

  it("write the time as the owner does", () => {
    const { container } = render(() => <Widgets {...props({ format: { locale: "en-US", hour12: false } })} />);
    expect(card(container, "clock")?.querySelector(".clock-time")?.textContent).toBe("21:41");
    expect(card(container, "desk")?.querySelector(".desk-at")?.textContent).toBe("15:12");
  });

  it("put his desk's time in the clock's zone, whatever this machine's", () => {
    // Kathmandu is 5:45 ahead of UTC: 21:12 UTC is 02:57 there.
    const clock = { now: "2026-11-30T03:26:07+05:45", zone: "Asia/Kathmandu" };
    const heard = { clock: { payload: clock, at: 0 }, desk: { payload: DESK, at: 0 } };
    const { container } = render(() => <Widgets {...props({ heard, format: { locale: "en-US", hour12: false } })} />);
    expect(card(container, "clock")?.querySelector(".clock-time")?.textContent).toBe("03:26");
    expect(card(container, "desk")?.querySelector(".desk-at")?.textContent).toBe("02:57");
  });

  it("say how to ask him when nothing has been asked at his desk yet", () => {
    const { container } = render(() => <Widgets {...props({ heard: { desk: { payload: { last: null, note: null }, at: 0 } } })} />);
    expect(card(container, "desk")?.querySelector(".desk-empty")?.textContent).toBe("Nothing asked of him here yet. Press Ctrl+Alt+F.");
    const keyless = render(() => <Widgets {...props({ askKey: null, heard: { desk: { payload: { last: null, note: null }, at: 0 } } })} />);
    expect(card(keyless.container, "desk")?.querySelector(".desk-empty")?.textContent).toBe("Nothing asked of him here yet.");
    expect(card(container, "desk")?.querySelector(".desk-note")).toBeNull();
  });

  it("show the note he left himself first on his desk, before the exchange, by the clock's time", () => {
    const note = { text: "Mind the kettle at four.", at: "2026-11-29T21:20:00Z" };
    // The clock in Kathmandu, 5:45 ahead of UTC (no machine's own zone, so
    // the card's wiring of the clock's zone shows): 21:20 UTC is 3:05 AM.
    const clock = { now: "2026-11-30T03:26:07+05:45", zone: "Asia/Kathmandu" };
    const heard = { clock: { payload: clock, at: 0 }, desk: { payload: { ...DESK, note }, at: 0 } };
    const { container } = render(() => <Widgets {...props({ heard })} />);
    const line = card(container, "desk")?.querySelector(".desk-note");
    // Its label in the small print, in the monospace times are in; six
    // minutes old, it is a new one.
    expect([...(line?.children ?? [])].map((e) => [e.className, e.textContent])).toEqual([
      ["widget-small mono", "New note · 3:05 AM"],
      ["desk-note-text", "Mind the kettle at four."],
    ]);
    // In the owner's own format, as the clock and the exchange are.
    const own = render(() => <Widgets {...props({ heard, format: { locale: "en-US", hour12: false } })} />);
    expect(card(own.container, "desk")?.querySelector(".desk-note .mono")?.textContent).toBe("New note · 03:05");
    expect([...(line?.parentElement?.children ?? [])].map((e) => e.getAttribute("class"))).toEqual(["plate-marks", "widget-head", "desk-note", "desk-asked", "desk-answered"]);
    // What was asked, in the marks a page has for it, and not slanted.
    expect(card(container, "desk")?.querySelector(".desk-asked")?.textContent).toBe("“What's on tonight?”");
    // An hour on, by the clock as it keeps the time, it is a note like any.
    const later = render(() => <Widgets {...props({ heard, tick: 60 * MIN })} />);
    expect(card(later.container, "desk")?.querySelector(".desk-note .mono")?.textContent).toBe("Note · 3:05 AM");
    // With nothing asked yet, the note still shows.
    const alone = render(() => <Widgets {...props({ heard: { desk: { payload: { last: null, note }, at: 0 } } })} />);
    expect(card(alone.container, "desk")?.textContent).toContain("Nothing asked of him here yet.");
    expect(card(alone.container, "desk")?.querySelector(".desk-note")?.textContent).toMatch(/^Note · \d{1,2}:\d{2} [AP]MMind the kettle at four\.$/);
  });

  it("begin past the desktop's icons, which draw over them, unless they were placed", () => {
    // The owner's own: 3840x2400 at 200%, a column of icons 152 across.
    const { container } = render(() => (
      <Widgets {...props({ saved: { weather: { x: 1, y: 25, scale: 1 } }, dpr: 2, height: 1200,
                           screen: { primary: true, work: { x: 0, y: 0, width: 3840, height: 2400 }, icons: 152 } })} />
    ));
    expect(parseFloat(card(container, "clock")!.style.left)).toBeCloseTo(86.4, 9);
    expect(parseFloat(card(container, "weather")!.style.left)).toBeCloseTo(19.2, 9);
  });

  it("sit at their saved places, scaled with the monitor", () => {
    const { container } = render(() => (
      <Widgets {...props({ saved: { weather: { x: 50, y: 25, scale: 1.5 } }, dpr: 1.5, height: 1600,
                           screen: { primary: true, work: { x: 0, y: 72, width: 3840, height: 2328 }, icons: 0 } })} />
    ));
    const w = card(container, "weather")!;
    expect(w.style.left).toBe("1280px");
    expect(w.style.top).toBe(`${(72 + 2328 * 0.25) / 1.5}px`);
    expect(w.style.transform).toBe(`scale(${1.5 * (1600 / 960)})`);
  });

  it("stay on the screen as Text size grows them", () => {
    const left = (text: number) => {
      const { container, unmount } = render(() => <Widgets {...props({ text, saved: { desk: { x: 80, y: 10, scale: 1 } } })} />);
      const x = card(container, "desk")!.style.left;
      unmount();
      return parseFloat(x);
    };
    const { x, width } = PRIMARY.work;
    expect(left(1)).toBeCloseTo(x + width * 0.8, 6);
    expect(left(1.3)).toBeLessThan(x + width * 0.8);
    expect(left(1.3) + 300 * 1.3).toBeLessThanOrEqual(x + width);
  });

  it("grow with Text size: a placed one where it is, the rest where they go at that size", () => {
    const at = (text: number) => {
      const { container, unmount } = render(() => (
        <Widgets {...props({ text, heard: everything(), lit: { clock: true, weather: true, desk: true, agenda: true, inbox: true }, saved: { weather: { x: 50, y: 25, scale: 1.5 } }, dpr: 1.5, height: 1600,
                             screen: { primary: true, work: { x: 0, y: 72, width: 3840, height: 2328 }, icons: 300 } })} />
      ));
      const of = (name: string) => {
        const { left, top, transform } = card(container, name)!.style;
        return { left, top, transform };
      };
      const all = { weather: of("weather"), agenda: of("agenda") };
      unmount();
      return all;
    };
    const plain = at(1);
    const large = at(1.3);
    expect(large.weather).toEqual({ ...plain.weather, transform: `scale(${1.5 * ((1600 / 960) * 1.3)})` });
    // One not placed is where firstPlaces puts it at that size.
    const placed = (text: number) => firstPlaces({ width: 3840, height: 2328 }, 300, 1.5, 1600, text, true);
    const first = placed(1.3);
    expect(first.agenda.x).toBeGreaterThan(placed(1).agenda.x);
    expect(large.agenda.left).toBe(`${cssPlace(first.agenda, { x: 0, y: 72, width: 3840, height: 2328 }, 1.5, 1600, 1.3).left}px`);
  });

  it("go to the places large ones have room in, unless one was placed before there were any, drawn or not (plan 28, F8)", () => {
    const tops = (cards: object) => {
      const { container, unmount } = render(() => <Widgets {...props({ heard: everything(), lit: {}, cards: { ...CARDS_AT_FIRST, ...cards } })} />);
      const all = ["weather", "desk"].map((n) => Number.parseFloat(card(container, n)!.style.top) - PRIMARY.work.y);
      unmount();
      return all.map((y) => Math.round((y / PRIMARY.work.height) * 1000) / 10);
    };
    const [far, near] = [LARGE_DEFAULTS, DEFAULTS].map((d) => [d.weather.y, d.desk.y]);
    expect([tops({}), tops({ drawings: false })]).toEqual([far, far]);
    expect([tops({ spread: false }), tops({ spread: false, drawings: false })]).toEqual([near, near]);
  });

  it("show the owner's agenda: what is left of today, by the clock's time", () => {
    const heard = { clock: { payload: MORNING, at: 0 }, agenda: { payload: AGENDA, at: 0 } };
    const { container } = render(() => <Widgets {...props({ heard, lit: { clock: true, agenda: true } })} />);
    const agenda = card(container, "agenda")!;
    expect(agenda.querySelector(".widget-title")?.textContent).toBe("Agenda");
    expect(agenda.querySelector(".widget-head svg")).not.toBeNull();
    // The standup ended at 9:45; the review is under way.
    expect(cells(container)).toEqual(["now", "Design review", "all day", "Holiday", "12:00 PM", "Lunch with Sam"]);
    expect(agenda.querySelector(".agenda-when")?.classList.contains("mono")).toBe(true);
    expect(agenda.querySelector(".agenda-more")).toBeNull();
    expect(agenda.querySelector(".agenda-empty")).toBeNull();
  });

  it("leave an event off the agenda once it has ended, by the minute the clock keeps", () => {
    const heard = { clock: { payload: MORNING, at: 0 }, agenda: { payload: AGENDA, at: 0 } };
    // An hour on: the review ended at 10:30.
    const { container } = render(() => <Widgets {...props({ heard, tick: 60 * 60_000 })} />);
    expect(cells(container)).toEqual(["all day", "Holiday", "12:00 PM", "Lunch with Sam"]);
  });

  it("write the agenda's times as the owner does, in the clock's zone", () => {
    // Kathmandu, 5:45 ahead of UTC: the same moment, 9:45 PM there.
    const clock = { now: "2026-12-07T21:45:00+05:45", zone: "Asia/Kathmandu" };
    const heard = { clock: { payload: clock, at: 0 }, agenda: { payload: AGENDA, at: 0 } };
    const { container } = render(() => <Widgets {...props({ heard, format: { locale: "en-US", hour12: false } })} />);
    expect(cells(container)).toEqual(["now", "Design review", "all day", "Holiday", "23:45", "Lunch with Sam"]);
  });

  it("say when the agenda has more than these, or nothing more", () => {
    const more = { clock: { payload: MORNING, at: 0 }, agenda: { payload: { ...AGENDA, more: true }, at: 0 } };
    const shown = render(() => <Widgets {...props({ heard: more })} />);
    expect(card(shown.container, "agenda")?.querySelector(".agenda-more")?.textContent).toBe("and more today");
    const empty = { clock: { payload: MORNING, at: 0 }, agenda: { payload: { ...AGENDA, events: [] }, at: 0 } };
    const none = render(() => <Widgets {...props({ heard: empty })} />);
    expect(card(none.container, "agenda")?.querySelector(".agenda-empty")?.textContent).toBe("Nothing more today.");
    expect(card(none.container, "agenda")?.querySelector(".agenda-list")).toBeNull();
    expect(card(none.container, "agenda")?.querySelector(".agenda-more")).toBeNull();
  });

  it("show the owner's unread post: how many, and the newest subjects", () => {
    const { container } = render(() => <Widgets {...props({ heard: { inbox: { payload: INBOX, at: 0 } }, lit: { inbox: true } })} />);
    const inbox = card(container, "inbox")!;
    expect(inbox.querySelector(".widget-title")?.textContent).toBe("Inbox");
    // Its count in its head, in the monospace figures are in.
    const count = inbox.querySelector(".widget-head .inbox-count");
    expect(count?.textContent).toBe("4 unread");
    expect(count?.classList.contains("mono")).toBe(true);
    expect([...inbox.querySelectorAll(".inbox-subject")].map((s) => s.textContent)).toEqual(INBOX.subjects);
    const full = render(() => <Widgets {...props({ heard: { inbox: { payload: { ...INBOX, unread: 25, more: true }, at: 0 } } })} />);
    expect(card(full.container, "inbox")?.querySelector(".inbox-count")?.textContent).toBe("25+ unread");
    const none = render(() => <Widgets {...props({ heard: { inbox: { payload: { unread: 0, more: false, subjects: [] }, at: 0 } } })} />);
    expect(card(none.container, "inbox")?.querySelector(".inbox-empty")?.textContent).toBe("Nothing unread.");
    expect(card(none.container, "inbox")?.querySelector(".inbox-count")).toBeNull();
  });

  /** The last three alone, at 10:02 AM by the clock. */
  const three = (more: Partial<WidgetsProps> = {}, off: object = { drawings: false, spread: false }) => {
    const cards = { ...CARDS_AT_FIRST, ...ASKED, ...off };
    return render(() => <Widgets {...props({ heard: everyone(), tick: 2 * MIN, lit: { clock: true, bells: true, omen: true, tyria: true }, cards, ...more })} />).container;
  };

  it("have what he will remind them of next, and the last reminder that came (plan 28, F14)", () => {
    const words = (c: HTMLElement) => [...card(c, "bells")!.querySelectorAll(".bell > span")].map((s) => s.textContent);
    expect(words(three())).toEqual(["4:30 PM", "Take the bread out", "came 9:05 AM", "Ring the bank"]);
    expect(words(three({}, { bellWords: false }))).toEqual(["4:30 PM", "A reminder", "came 9:05 AM", "A reminder"]);
    const none = three({ heard: { ...everyone(), bells: { payload: { next: null, last: null }, at: MIN } } });
    expect(card(none, "bells")!.textContent).toBe("BellsNothing to remind you of.");
    // One that has come is new, by the line that says so.
    const inked = card(three({ ink: new Map([[RANG, "wet"]]) }), "bells")!;
    expect(inked.querySelectorAll(".ink")).toHaveLength(1);
    expect(inked.querySelector(".bell.came > .ink")).not.toBeNull();
  });

  it("have the day's omen: in a line or two, or with its picture and the whole of it (plan 28, F14)", () => {
    expect(card(three(), "omen")!.textContent).toBe("Today's omenThe Star. Hope, and a clear night for it.");
    expect(card(three(), "omen")!.querySelector("img")).toBeNull();
    const omen = (more: object, w: Partial<WidgetsProps> = {}) => card(three({ heard: { ...everyone(), omen: { payload: { ...OMEN, ...more }, at: MIN } }, ...w }, {}), "omen")!;
    const large = omen({});
    expect(large.textContent).toBe(`The Star${OMEN.says}`);
    const picture = large.querySelector("img")!;
    expect([picture.getAttribute("src"), picture.getAttribute("alt"), picture.classList.contains("reversed")]).toEqual(["data:image/webp;base64,UklGRg==", "", false]);
    const over = omen({ reversed: true });
    expect(over.querySelector(".widget-head")!.textContent).toBe("The Starreversed");
    expect(card(three({ heard: { ...everyone(), omen: { payload: { ...OMEN, reversed: true }, at: MIN } } }), "omen")!.querySelector(".omen-name")!.textContent).toBe("The Star, reversed.");
    expect(over.querySelector("img")!.classList.contains("reversed")).toBe(true);
    // Only a picture in base64 is put in the page; and yesterday's omen is
    // nobody's today.
    expect(omen({ picture: 'x" onerror="alert(1)' }).querySelector("img")).toBeNull();
    const old = omen({ day: "2026-12-06" });
    expect([old.textContent, old.querySelector("img")]).toEqual(["Today's omenToday's isn't drawn yet.", null]);
  });

  it("have how far their day in Guild Wars 2 is, a pip an objective (plan 28, F14)", () => {
    const tyria = (more: object, w: Partial<WidgetsProps> = {}) => card(three({ heard: { ...everyone(), tyria: { payload: { ...TYRIA, ...more }, at: MIN } }, ...w }), "tyria")!;
    const pips = (c: HTMLElement) => [...c.querySelectorAll(".pip")].map((p) => p.classList.contains("done"));
    expect(tyria({}).textContent).toBe("Tyriaresets in 8 hours2 of 4 done");
    expect(pips(tyria({}))).toEqual([true, true, false, false]);
    expect(tyria({}).querySelector("svg.pips")!.getAttribute("aria-hidden")).toBe("true");
    expect(pips(tyria({ done: 4, claimed: true }))).toEqual([true, true, true, true]);
    // No row of them where there is none to draw, or more than a card has
    // room for.
    for (const of of [0, 9]) expect(tyria({ of }).querySelector(".pips")).toBeNull();
    const why = tyria({ why: "key", done: 0, of: 0 });
    expect([why.textContent, why.querySelector(".pips")]).toEqual(["Tyriaresets in 8 hoursNeeds your key: Settings › About you.", null]);
    // While it isn't fresh, when he looked; and nothing of a day that is over.
    expect(tyria({}, { lit: {} }).querySelector(".widget-as-of")!.textContent).toBe("as of 9:55 AM");
    const over = tyria({}, { lit: {}, tick: 9 * 60 * MIN });
    expect(over.textContent).toBe("TyriaA new day there. He hasn't looked yet.");
  });

  describe("opened, the standard five", () => {
    const at = (h: number, m = 0) => `2026-12-07T${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:00-06:00`;
    /** Each as a brain of now tells it, Monday 7 December at ten. */
    const TOLD = {
      clock: MORNING,
      weather: { ...WEATHER, observed_at: "2026-12-07T09:45-06:00", latitude: 42, longitude: -88,
        days: [{ day: "2026-12-07", high: 58.1, low: 39.2, chance: 80, code: 61 }, { day: "2026-12-08", high: 45, low: 30, chance: 10, code: 3 }] },
      desk: { ...DESK, last: { ...DESK.last, at: "2026-12-07T15:12:00Z" }, whole: "Nothing at all, sir.\nI looked twice.",
        earlier: [{ asked: "Is it cold?", answered: "It is, sir.", mood: null, at: "2026-12-07T15:02:00Z" }] },
      agenda: { ...AGENDA, more: true, coming: [{ title: "Dinner", start: at(19), end: at(20, 30), all_day: false }, { title: "Boiler service", start: "2026-12-08T09:00:00-06:00", end: "2026-12-08T10:00:00-06:00", all_day: false }], coming_more: false },
      inbox: { ...INBOX, mail: [
        { sender: "Sam", subject: "Tea at four", at: "2026-12-07T15:58:00Z" }, { sender: "Holloway & Sons", subject: "Invoice 1042", at: "2026-12-05T15:00:00Z" },
        { sender: "", subject: "Re: the boiler", at: null }] },
    };
    const NAMES = Object.keys(TOLD) as (keyof typeof TOLD)[];
    const cards = (off: object = {}, more: Partial<WidgetsProps> = {}, told: object = {}) => {
      const heard = Object.fromEntries(Object.entries({ ...TOLD, ...told }).map(([n, payload]) => [n, { payload, at: 0 }]));
      return render(() => <Widgets {...props({ heard, lit: { clock: true, weather: true, desk: true, agenda: true, inbox: true }, cards: { ...SMALL, ...off }, ...more })} />).container;
    };
    const one = (name: keyof typeof TOLD, off: object = {}, more: Partial<WidgetsProps> = {}, told: object = {}) => card(cards({ open: [name], ...off }, more, told), name)!;
    const texts = (c: HTMLElement, of: string) => [...c.querySelectorAll(of)].map((e) => e.textContent);
    const has = (c: HTMLElement) => [c.classList.contains("opens"), c.classList.contains("open"), c.querySelector(".card-fold") !== null];

    it("have the month, and the sun and the moon, on the clock", () => {
      const c = one("clock");
      expect(has(c)).toEqual([true, true, true]);
      expect(texts(c, ".month-title")).toEqual(["December 2026"]);
      expect(texts(c, ".month-week").join("")).toBe("SMTWTFS");
      const days = texts(c, ".month-days > span:not(.month-week)");
      expect([days.slice(0, 3), days.at(-1), texts(c, ".month-today")]).toEqual([["", "", "1"], "31", ["7"]]);
      const lines = texts(c, ".sky-lines > span");
      expect(lines.filter((_, i) => i % 2 === 0)).toEqual(["Sun", "Daylight", "Moon"]);
      expect(lines[5]).toBe("Waning crescent, new on Dec 8");
    });

    it("have the week on the weather, and on a small card its next hours", () => {
      const hours = Array.from({ length: 13 }, (_, i) => ({ at: new Date(Date.parse(at(9)) + i * 60 * MIN).toISOString(), temperature: 50, chance: 0, code: 3 }));
      // No room for a large one, with the clock right under it.
      const saved = { weather: { x: 0, y: 0, scale: 1 }, clock: { x: 0, y: 13, scale: 1 } };
      const c = one("weather", { drawings: true, spread: false }, { saved }, { weather: { ...TOLD.weather, hours } });
      expect([c.classList.contains("large"), ...has(c)]).toEqual([false, true, true, true]);
      expect(texts(c, ".week > span")).toEqual(["Today", "80%", "39°", "58°", "Tue", "", "30°", "45°"]);
      expect([...c.querySelectorAll<SVGElement>(".week-warm")].map((r) => r.getAttribute("x"))).toEqual(["32.7", "0"]);
      expect(c.querySelector(".weather-hours")).not.toBeNull();
      // Without the drawings, the week alone; and it is there while shut in neither.
      expect(one("weather", {}, {}, { weather: { ...TOLD.weather, hours } }).querySelector(".weather-hours")).toBeNull();
      expect(one("weather", { open: [] }).querySelector(".week")).toBeNull();
    });

    it("have the whole of his answer on his desk, line by line, and what was said before it", () => {
      const c = one("desk");
      expect(texts(c, ".widget > .desk-answered")).toEqual(["Nothing at all, sir.\nI looked twice."]);
      expect(texts(c, ".card-part")).toEqual(["Before that"]);
      expect(texts(c, ".desk-earlier")).toEqual(["“Is it cold?” · 9:02 AMIt is, sir."]);
      const none = one("desk", {}, {}, { desk: { ...TOLD.desk, earlier: [] } });
      expect([has(none), texts(none, ".card-part")]).toEqual([[true, true, true], []]);
      expect(texts(one("desk", { open: [] }), ".desk-answered")).toEqual(["Nothing at all, sir."]);
    });

    it("have the days to come on the agenda, and how long each event is", () => {
      const c = one("agenda");
      expect(texts(c, ".card-part")).toEqual(["Tomorrow"]);
      expect([...c.querySelectorAll(".agenda-list")].map((l) => [...l.children].map((e) => e.textContent))).toEqual([
        ["now", "Design review", "until 10:30 AM", "all day", "Holiday", "", "12:00 PM", "Lunch with Sam", "1 h", "7:00 PM", "Dinner", "1 h 30 min"],
        ["9:00 AM", "Boiler service", "1 h"],
      ]);
      expect(texts(c, ".agenda-more")).toEqual([]);
      expect(texts(one("agenda", { open: [] }), ".agenda-more")).toEqual(["and more today"]);
      expect(texts(one("agenda", {}, {}, { agenda: { ...TOLD.agenda, coming: [] } }), ".card-part")).toEqual(["Nothing in the six days after."]);
      // Not where there are some that it has no word of, or no room for.
      const cut = one("agenda", {}, {}, { agenda: { ...TOLD.agenda, coming: [], coming_more: true } });
      expect([texts(cut, ".card-part"), texts(cut, ".agenda-more")]).toEqual([[], ["and more this week"]]);
      // By their times alone, still.
      const less = one("agenda", { agendaTitles: false }).textContent!;
      for (const title of ["Design review", "Dinner", "Boiler", "Holiday", "Lunch"]) expect(less).not.toContain(title);
      expect(less).toContain("until 8:30 PM");
    });

    it("have who each mail is from in the inbox, and when", () => {
      const ink: Ink = new Map([[mailKeys(INBOX.subjects)[0]!, "wet"]]);
      const c = one("inbox", {}, { ink });
      expect(texts(c, ".inbox-mail")).toEqual(["Sam9:58 AMTea at four", "Holloway & SonsDec 5Invoice 1042", "Unknown senderRe: the boiler"]);
      expect([...c.querySelectorAll(".inbox-mail")].map((m) => m.querySelector(".ink.wet, .ink") !== null)).toEqual([true, false, false]);
      expect(texts(c, ".agenda-more")).toEqual(["and 1 more unread"]);
      expect([one("inbox", { open: [] }).querySelector(".inbox-mail"), texts(one("inbox", { open: [] }), ".inbox-subject")]).toEqual([null, INBOX.subjects]);
    });

    it("say while shut that they open, and nothing more", () => {
      const c = cards();
      for (const name of NAMES) expect(has(card(c, name)!), name).toEqual([true, false, true]);
      const bare = cards({}, {}, { ...Object.fromEntries(NAMES.map((n) => [n, everything()[n]!.payload])) });
      expect(NAMES.map((n) => [n, ...has(card(bare, n)!)])).toEqual([["clock", true, false, true], ...["weather", "desk", "agenda", "inbox"].map((n) => [n, false, false, false])]);
      const words = (all: HTMLElement) => NAMES.map((n) => card(all, n)!.textContent);
      // The weather was another day's, and his desk another time's, there.
      expect([words(c)[0], words(c)[4]]).toEqual([words(bare)[0], words(bare)[4]]);
    });

    it("stay shut where they are to say less, or know no more, with no mark that they open", () => {
      for (const [name, off, told] of [["desk", { deskWords: false }, {}], ["inbox", { inboxSubjects: false }, {}], ["inbox", {}, { inbox: { ...TOLD.inbox, mail: null } }],
        ["agenda", {}, { agenda: AGENDA }], ["weather", {}, { weather: { ...TOLD.weather, days: null } }], ["desk", {}, { desk: DESK }]] as const) {
        const c = one(name, off, {}, told);
        expect(has(c), `${name} ${JSON.stringify(off)}`).toEqual([false, false, false]);
        expect(c.querySelector(".card-part, .inbox-mail, .week")).toBeNull();
      }
    });

    it("lie over the others, the last opened over the rest", () => {
      const over = (open: string[]) => { const c = cards({ open }); return NAMES.map((n) => card(c, n)!.style.zIndex); };
      expect(over([])).toEqual(["", "", "", "", ""]);
      expect(over(["inbox", "clock", "agenda"])).toEqual(["2", "", "", "3", "1"]);
      expect(over(["clock", "inbox"])).toEqual(["1", "", "", "", "2"]);
    });

    it("aren't the bells or the omen, which have said all they know", () => {
      const c = render(() => <Widgets {...props({ heard: everyone(), tick: MIN, cards: { ...SMALL, ...ASKED, open: ["bells", "omen"] } })} />).container;
      for (const name of ["bells", "omen"]) expect(has(card(c, name)!), name).toEqual([false, false, false]);
    });
  });

  describe("Tyria, opened", () => {
    const DAILY = [
      { title: "Log In", track: "PvE", now: 1, of: 1, claimed: true },
      { title: "Win a Match", track: "PvP", now: 0, of: 1, claimed: false },
    ];
    const WEEK = { done: 1, of: 6, claimed: false, resets_at: "2026-12-14T07:30:00Z", objectives: [{ title: "Complete 10 Events", track: "PvE", now: 10, of: 10, claimed: false }] };
    const tyria = (more: object = {}, off: object = {}, w: Partial<WidgetsProps> = {}) =>
      card(three({ heard: { ...everyone(), tyria: { payload: { ...TYRIA, daily: DAILY, week: WEEK, ...more }, at: MIN } }, ...w }, { drawings: false, spread: false, open: ["tyria"], ...off }), "tyria")!;
    const rows = (c: HTMLElement) => [...c.querySelectorAll(".tyria-task")].map((r) => [r.className.split(" ")[1], ...[...r.querySelectorAll(":scope > span")].map((s) => s.textContent)]);

    it("has the day's objectives and the week's", () => {
      const open = tyria();
      expect(open.classList.contains("open")).toBe(true);
      expect(rows(open)).toEqual([["open", "Win a Match · PvP", "0/1"], ["claimed", "Log In", "done"], ["ready", "Complete 10 Events", "claim it"]]);
      expect(open.querySelector(".card-part")!.textContent).toBe("This weekresets in 7 days");
      expect([...open.querySelectorAll(".tyria-vault")].map((v) => [v.textContent, v.querySelectorAll(".pip.done").length, v.querySelectorAll(".pip").length]))
        .toEqual([["2 of 4 done", 2, 4], ["1 of 6 done", 1, 6]]);
      expect([...open.querySelectorAll(".card-fold, .tyria-mark, .pips")].every((s) => s.getAttribute("aria-hidden") === "true")).toBe(true);
    });

    it("is as it was while shut, but for the mark that it opens", () => {
      const shut = tyria({}, { open: ["clock"] });
      expect([shut.classList.contains("open"), shut.textContent, rows(shut)]).toEqual([false, "Tyriaresets in 8 hours2 of 4 done", []]);
      const fold = (c: HTMLElement) => c.querySelector(".card-fold path")?.getAttribute("d");
      expect(fold(shut)).toBeTruthy();
      expect(fold(tyria())).toBeTruthy();
      expect(fold(shut)).not.toBe(fold(tyria()));
    });

    it("stays shut, with no such mark, where he knows no more", () => {
      for (const more of [{ daily: undefined, week: undefined }, { why: "key", daily: null, week: null }]) {
        const c = tyria(more);
        expect([c.classList.contains("open"), c.classList.contains("opens"), c.querySelector(".card-fold"), rows(c)], JSON.stringify(more)).toEqual([false, false, null, []]);
      }
    });

    it("is drawn in from an edge it would reach past, by its own size", () => {
      const at = { x: 80, y: 70, scale: 1.5 };
      const [open, shut] = [["tyria"], []].map((which) => tyria({}, { open: which }, { saved: { tyria: at } }));
      expect(shut!.style.transform).toBe("scale(1.5)");
      // 1920 by 1032: a fifth of the one to its right, three tenths of the
      // other below it.
      expect(open!.style.transform).toBe(
        "translate(max(-1536.00px, min(0px, calc(384.00px - 150.000%))), max(-722.40px, min(0px, calc(309.60px - 150.000%)))) scale(1.5)");
      expect([open!.style.left, open!.style.top]).toEqual([shut!.style.left, shut!.style.top]);
    });

    it("leaves the others as they were, large or small", () => {
      const large = (open: string[]) => {
        const c = three({ heard: { ...everyone(), tyria: { payload: { ...TYRIA, daily: DAILY, week: WEEK }, at: MIN } } }, { open });
        return [...c.querySelectorAll<HTMLElement>(".widget.large")].map((e) => [e.dataset.widget, e.style.left, e.style.top]);
      };
      expect(large(["tyria", "clock", "inbox"])).toEqual(large([]));
      expect(large(["tyria"]).length).toBeGreaterThan(0);
    });
  });

  it("are kept on the screen with the line that he is without his brain, where it is on one of the three", () => {
    const low = { bells: { x: 30, y: 90, scale: 1 } };
    const alone = { ...Object.fromEntries(FIVE.map((n) => [n, false])), drawings: false, spread: false };
    const top = (away: boolean) => Number.parseFloat(card(three({ away, saved: low }, alone), "bells")!.style.top);
    expect(aways(three({ away: true, saved: low }, alone))).toHaveProperty("bells");
    expect(top(false)).toBeCloseTo(PRIMARY.work.height * 0.9, 0);
    expect(top(true)).toBeLessThanOrEqual(PRIMARY.work.height - USUAL_PX.bells.height - AWAY_PX + 0.5);
  });

  it("draw the owner's cards only once the brain has fed them", () => {
    const unfed = render(() => <Widgets {...props()} />);
    expect(card(unfed.container, "agenda")).toBeNull();
    expect(card(unfed.container, "inbox")).toBeNull();
    const heard = { clock: { payload: MORNING, at: 0 }, agenda: { payload: AGENDA, at: 0 }, inbox: { payload: INBOX, at: 0 } };
    const { container } = render(() => <Widgets {...props({ heard, lit: { clock: true } })} />);
    expect(card(container, "agenda")).not.toBeNull();
    expect(card(container, "inbox")).not.toBeNull();
  });

  it("show the agenda as it came before the clock has spoken", () => {
    const { container } = render(() => <Widgets {...props({ heard: { agenda: { payload: AGENDA, at: 0 } } })} />);
    const agenda = card(container, "agenda")!;
    expect(agenda.querySelector(".agenda-empty")).toBeNull();
    expect([...agenda.querySelectorAll(".agenda-title")].map((s) => s.textContent)).toEqual(AGENDA.events.map((e) => e.title));
  });

  it("tick the clock on with the page's time", () => {
    const { container } = render(() => <Widgets {...props({ tick: 60_000 })} />);
    expect(card(container, "clock")?.textContent).toContain("9:42 PM");
  });
});
