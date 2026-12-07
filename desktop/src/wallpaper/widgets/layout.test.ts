import { describe, expect, it } from "vitest";
import { WIDGET_NAMES } from "../../shared/protocol";
import { DEFAULTS, MAX_SCALE, MIN_SCALE, WIDGETS, cssPlace, placeOf, savedLayout, uiScale, type WidgetName } from "./layout";

describe("the widgets laid out", () => {
  it("are the brain's widgets", () => {
    for (const name of WIDGETS) expect(WIDGET_NAMES).toContain(name);
  });

  it("sit down the left by default, apart, away from his corner", () => {
    const ys = WIDGETS.map((n) => DEFAULTS[n].y);
    expect([...ys].sort((a, b) => a - b)).toEqual(ys);
    for (const n of WIDGETS) {
      expect(DEFAULTS[n].x).toBeLessThan(20);
      expect(DEFAULTS[n].scale).toBe(1);
    }
    for (let i = 1; i < ys.length; i++) expect(ys[i]! - ys[i - 1]!).toBeGreaterThanOrEqual(10);
  });

  it("leave room for each card by default, on a short screen too", () => {
    // Each card's height at scale 1 in CSS pixels, from widgets.css and
    // tokens.css (jsdom lays nothing out; the live check measures them),
    // his desk's at its tallest: the question at its two lines, the answer
    // at its four, his note at its three. Below 960 pixels a card keeps its size while the gaps
    // shrink with the screen; above, both grow together.
    const TALL: Record<WidgetName, number> = { clock: 81, weather: 122, desk: 210 };
    for (const work of [480, 569, 720, 912]) {
      for (let i = 1; i < WIDGETS.length; i++) {
        const above = WIDGETS[i - 1]!;
        const gap = ((DEFAULTS[WIDGETS[i]!].y - DEFAULTS[above].y) * work) / 100;
        expect(gap, `below the ${above}, on ${work}`).toBeGreaterThanOrEqual(TALL[above] + 8);
      }
      const last = WIDGETS[WIDGETS.length - 1]!;
      expect((DEFAULTS[last].y * work) / 100 + TALL[last], `on ${work}`).toBeLessThanOrEqual(work);
    }
  });

  it("read the saved places strictly, by name", () => {
    expect(savedLayout({ widgetLayout: { clock: { x: 50, y: 10, scale: 1.5, vertical: false }, stranger: { x: 1, y: 1, scale: 1 } } }))
      .toEqual({ clock: { x: 50, y: 10, scale: 1.5 } });
    for (const bad of [null, {}, { widgetLayout: [] }, { widgetLayout: { clock: { x: "1", y: 1, scale: 1 } } },
                       { widgetLayout: { clock: { x: 1, y: Number.NaN, scale: 1 } } }, { widgetLayout: { clock: null } }]) {
      expect(savedLayout(bad), JSON.stringify(bad)).toEqual({});
    }
  });

  it("place each at its saved place, kept on the work area, else its default", () => {
    expect(placeOf("weather", {})).toEqual(DEFAULTS.weather);
    expect(placeOf("weather", { weather: { x: 40, y: 60, scale: 2 } })).toEqual({ x: 40, y: 60, scale: 2 });
    expect(placeOf("clock", { clock: { x: -5, y: 120, scale: 9 } })).toEqual({ x: 0, y: 99, scale: 2.5 });
    expect(placeOf("clock", { clock: { x: 5, y: 5, scale: 0 } }).scale).toBe(0.5);
    expect([MIN_SCALE, MAX_SCALE]).toEqual([0.5, 2.5]);
  });

  it("grow with a tall monitor, within bounds", () => {
    expect(uiScale(800)).toBe(1);
    expect(uiScale(960)).toBe(1);
    expect(uiScale(1600)).toBeCloseTo(1600 / 960, 9);
    expect(uiScale(5000)).toBe(2.2);
    expect(uiScale(Number.NaN)).toBe(1);
  });

  it("go on the page in its own pixels, from the work area's corner", () => {
    // A 3840x2400 monitor at 150%, its taskbar 72 px at the bottom.
    const work = { x: 0, y: 0, width: 3840, height: 2328 };
    expect(cssPlace({ x: 50, y: 50, scale: 1 }, work, 1.5, 1600)).toEqual({ left: 1280, top: 776, scale: 1600 / 960 });
    // A taskbar at the top: the corner is below it.
    const top = { x: 0, y: 48, width: 1920, height: 1032 };
    expect(cssPlace({ x: 0, y: 0, scale: 2 }, top, 1, 800)).toEqual({ left: 0, top: 48, scale: 2 });
    expect(cssPlace({ x: 10, y: 10, scale: 1 }, top, 0, 800).left).toBeCloseTo(192, 9);
  });
});
