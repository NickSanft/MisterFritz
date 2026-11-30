import { describe, expect, it } from "vitest";
import fixture from "../../avatar/wire.fixture.json";
import { MAX_SCALE, MIN_SCALE, PLACE_MAX, WIDGETS } from "./layout";
import { SIZES_CMD, measuredOn, sameScreen, sameSizes, sizeOf, sizesArgs } from "./measure";

const WORK = { x: 0, y: 0, width: 1920, height: 1032 };

describe("the cards measured for Settings › Layout", () => {
  it("are the shell's wire, and its bounds", () => {
    expect(SIZES_CMD).toBe(fixture.commands.widgetSizesSeen.name);
    expect(Object.keys(sizesArgs({}, fixture.measuredSample))).toEqual(fixture.commands.widgetSizesSeen.args);
    // The screen as the shell reads it (widget_layout.rs's Measured).
    expect(Object.keys(measuredOn(WORK, 2, 1200)).sort()).toEqual(Object.keys(fixture.measuredSample).sort());
    expect([...WIDGETS]).toEqual(fixture.widgetLayout.widgets);
    expect(PLACE_MAX).toBe(fixture.widgetLayout.placeMax);
    expect(MIN_SCALE).toBe(fixture.widgetLayout.scaleMin);
    expect(MAX_SCALE).toBe(fixture.widgetLayout.scaleMax);
  });

  it("are each card's size at scale 1, as a share of the work area, the monitor's scale in it", () => {
    // 1080 CSS pixels tall: the monitor's own scale is 1.125.
    expect(sizeOf({ width: 150, height: 80 }, WORK, 1, 1080)).toEqual({ w: 8.79, h: 8.72 });
    // At 200%, twice the physical pixels of the same work area.
    expect(sizeOf({ width: 150, height: 80 }, WORK, 2, 1080)).toEqual({ w: 17.58, h: 17.44 });
    // Shorter than 960, the card keeps its size.
    expect(sizeOf({ width: 192, height: 103.2 }, WORK, 1, 700)).toEqual({ w: 10, h: 10 });
    // A bad scale is 1.
    expect(sizeOf({ width: 192, height: 103.2 }, WORK, Number.NaN, 700)).toEqual({ w: 10, h: 10 });
    expect(sizeOf({ width: 192, height: 103.2 }, WORK, 0, 700)).toEqual({ w: 10, h: 10 });
    expect(sizeOf({ width: 192, height: 103.2 }, WORK, -2, 700)).toEqual({ w: 10, h: 10 });
    expect(sizeOf({ width: 192, height: 103.2 }, WORK, Number.POSITIVE_INFINITY, 700)).toEqual({ w: 10, h: 10 });
    // Never more than the screen, and nothing while not laid out.
    expect(sizeOf({ width: 4000, height: 2000 }, WORK, 1, 700)).toEqual({ w: 100, h: 100 });
    expect(sizeOf({ width: 0, height: 80 }, WORK, 1, 1080)).toBeNull();
    expect(sizeOf({ width: 150, height: 0 }, WORK, 1, 1080)).toBeNull();
    expect(sizeOf({ width: 0.001, height: 80 }, WORK, 1, 1080)).toBeNull();
  });

  it("say the screen they were measured on", () => {
    expect(measuredOn({ x: 0, y: 48, width: 3840, height: 2352 }, 2, 1200)).toEqual(fixture.measuredSample);
    expect(measuredOn(WORK, Number.NaN, 1080).dpr).toBe(1);
    const a = measuredOn(WORK, 1, 1080);
    expect(sameScreen(a, { ...a })).toBe(true);
    for (const k of ["width", "height", "pageHeight", "dpr"] as const) expect(sameScreen(a, { ...a, [k]: a[k] + 1 }), k).toBe(false);
  });

  it("are said again only when they change", () => {
    const a = { clock: { w: 8.79, h: 8.72 }, desk: { w: 15.6, h: 13.1 } };
    expect(sameSizes(a, { desk: { w: 15.6, h: 13.1 }, clock: { w: 8.79, h: 8.72 } })).toBe(true);
    expect(sameSizes({}, {})).toBe(true);
    expect(sameSizes(a, { ...a, clock: { w: 8.8, h: 8.72 } })).toBe(false);
    expect(sameSizes(a, { ...a, desk: { w: 15.6, h: 13 } })).toBe(false);
    expect(sameSizes(a, { clock: a.clock })).toBe(false);
    expect(sameSizes({ clock: a.clock }, a)).toBe(false);
  });
});
