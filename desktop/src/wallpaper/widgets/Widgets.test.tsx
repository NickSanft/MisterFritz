import { describe, expect, it } from "vitest";
import { render } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import { SCREEN_CMD, SCREEN_EVENT, parseScreen, type Screen } from "../screen";
import { Widgets, type WidgetsProps } from "./Widgets";

const PRIMARY: Screen = { primary: true, work: { x: 0, y: 0, width: 1920, height: 1032 } };
const CLOCK = { now: "2026-11-29T21:41:07-06:00", zone: "America/Chicago" };
const WEATHER = {
  temperature: 51.3, feels_like: 47.9, high: 58.1, low: 39.2, unit: "F", code: 2, summary: "Partly cloudy",
  wind: 7.4, wind_unit: "mph", is_day: true, observed_at: "2026-11-29T15:15-06:00",
};
const DESK = {
  last: { asked: "What's on tonight?", answered: "Nothing at all, sir.", mood: "dry", at: "2026-11-29T21:12:00Z" },
  note: null,
};

function props(more: Partial<WidgetsProps> = {}): WidgetsProps {
  return {
    screen: PRIMARY,
    saved: {},
    heard: { clock: { payload: CLOCK, at: 0 }, weather: { payload: WEATHER, at: 0 }, desk: { payload: DESK, at: 0 } },
    lit: { clock: true, weather: true, desk: true },
    tick: 0,
    dpr: 1,
    height: 960,
    format: { locale: "en-US" },
    ...more,
  };
}

const card = (c: HTMLElement, name: string) => c.querySelector<HTMLElement>(`.widget[data-widget="${name}"]`);

describe("the widgets on the scene", () => {
  it("are the shell's wire", () => {
    expect(SCREEN_EVENT).toBe(fixture.events.wallpaperScreen);
    expect(SCREEN_CMD).toBe(fixture.commands.wallpaperScreen.name);
    expect(parseScreen({ primary: true, work: { x: 0, y: 48, width: 10, height: 10 } })).toEqual({
      primary: true, work: { x: 0, y: 48, width: 10, height: 10 },
    });
    expect(parseScreen(null)).toBeNull();
    for (const bad of [undefined, [], { primary: 1, work: PRIMARY.work }, { primary: true },
                       { primary: true, work: { x: 0, y: 0, width: 0, height: 10 } }, { primary: true, work: { x: 0.5, y: 0, width: 1, height: 1 } }]) {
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
    expect(card(container, "desk")?.textContent).toContain("What's on tonight?");
    expect(card(container, "desk")?.textContent).toContain("Nothing at all, sir.");
    expect(card(container, "desk")?.querySelector(".widget-title")?.textContent).toBe("His desk");
    // His desk's time by the clock's zone (Chicago): 21:12 UTC is 3:12 PM.
    expect(card(container, "desk")?.querySelector(".desk-at")?.textContent).toBe("3:12 PM");
    expect(container.querySelector(".clock-time")?.classList.contains("mono")).toBe(true);
    for (const n of ["clock", "weather", "desk"]) expect(card(container, n)!.classList.contains("stale"), n).toBe(false);
  });

  it("are nowhere on any other monitor, or before the shell says which this is", () => {
    const other = render(() => <Widgets {...props({ screen: { ...PRIMARY, primary: false } })} />);
    expect(other.container.querySelectorAll(".widget")).toHaveLength(0);
    const unknown = render(() => <Widgets {...props({ screen: null })} />);
    expect(unknown.container.querySelectorAll(".widget")).toHaveLength(0);
  });

  it("draw a card only once its widget has said something it may say", () => {
    const { container } = render(() => <Widgets {...props({ heard: { clock: { payload: { now: 7 }, at: 0 } } })} />);
    expect(container.querySelectorAll(".widget")).toHaveLength(0);
  });

  it("dim a card while its widget isn't fresh", () => {
    const { container } = render(() => <Widgets {...props({ lit: { clock: true } })} />);
    expect(card(container, "clock")!.classList.contains("stale")).toBe(false);
    expect(card(container, "weather")!.classList.contains("stale")).toBe(true);
    expect(card(container, "desk")!.classList.contains("stale")).toBe(true);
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

  it("say so when nothing has been asked at a desk yet", () => {
    const { container } = render(() => <Widgets {...props({ heard: { desk: { payload: { last: null, note: null }, at: 0 } } })} />);
    expect(card(container, "desk")?.textContent).toContain("Nothing asked at a desk yet.");
    expect(card(container, "desk")?.querySelector(".desk-note")).toBeNull();
  });

  it("show the note he left himself on his desk, under the exchange, by the clock's time", () => {
    const note = { text: "Mind the kettle at four.", at: "2026-11-29T21:20:00Z" };
    // The clock in Kathmandu, 5:45 ahead of UTC (no machine's own zone, so
    // the card's wiring of the clock's zone shows): 21:20 UTC is 3:05 AM.
    const clock = { now: "2026-11-30T03:26:07+05:45", zone: "Asia/Kathmandu" };
    const heard = { clock: { payload: clock, at: 0 }, desk: { payload: { ...DESK, note }, at: 0 } };
    const { container } = render(() => <Widgets {...props({ heard })} />);
    const line = card(container, "desk")?.querySelector(".desk-note");
    expect(line?.textContent).toBe("Note, 3:05 AM Mind the kettle at four.");
    // Its label in the note's own colour, not the small print's (--text-lo
    // is under 4.5:1 at this size), in the monospace times are in.
    const label = line?.querySelector("span");
    expect(label?.textContent).toBe("Note, 3:05 AM");
    expect([...(label?.classList ?? [])]).toEqual(["mono"]);
    // In the owner's own format, as the clock and the exchange are.
    const own = render(() => <Widgets {...props({ heard, format: { locale: "en-US", hour12: false } })} />);
    expect(card(own.container, "desk")?.querySelector(".desk-note span")?.textContent).toBe("Note, 03:05");
    expect(line?.previousElementSibling?.classList.contains("desk-answered")).toBe(true);
    // With nothing asked yet, the note still shows.
    const alone = render(() => <Widgets {...props({ heard: { desk: { payload: { last: null, note }, at: 0 } } })} />);
    expect(card(alone.container, "desk")?.textContent).toContain("Nothing asked at a desk yet.");
    expect(card(alone.container, "desk")?.querySelector(".desk-note")?.textContent).toMatch(/^Note, \d{1,2}:\d{2} [AP]M Mind the kettle at four\.$/);
  });

  it("sit at their saved places, scaled with the monitor", () => {
    const { container } = render(() => (
      <Widgets {...props({ saved: { weather: { x: 50, y: 25, scale: 1.5 } }, dpr: 1.5, height: 1600,
                           screen: { primary: true, work: { x: 0, y: 72, width: 3840, height: 2328 } } })} />
    ));
    const w = card(container, "weather")!;
    expect(w.style.left).toBe("1280px");
    expect(w.style.top).toBe(`${(72 + 2328 * 0.25) / 1.5}px`);
    expect(w.style.transform).toBe(`scale(${1.5 * (1600 / 960)})`);
  });

  it("tick the clock on with the page's time", () => {
    const { container } = render(() => <Widgets {...props({ tick: 60_000 })} />);
    expect(card(container, "clock")?.textContent).toContain("9:42 PM");
  });
});
