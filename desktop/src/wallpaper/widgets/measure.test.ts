import { describe, expect, it } from "vitest";
import fixture from "../../avatar/wire.fixture.json";
import { MAX_SCALE, MIN_SCALE, PLACE_MAX, WIDGETS, type Place, type WidgetName } from "./layout";
import { LARGE_PX, SIZES_CMD, USUAL_PX, held, largeOnes, measuredOn, reach, rectOf, sameRects, sameScreen, sameSizes, sizeOf, sizesArgs } from "./measure";

const WORK = { x: 0, y: 0, width: 1920, height: 1032 };

describe("the cards' places, for his hop to one", () => {
  it("are in the monitor's own pixels, rounded outward so all of the card is in", () => {
    expect(rectOf({ left: 10.7, top: 20.7, right: 160.2, bottom: 100.1 }, 1)).toEqual({ left: 10, top: 20, right: 161, bottom: 101, opens: false });
    expect(rectOf({ left: 10.2, top: 20.7, right: 160.2, bottom: 100.1 }, 1.5)).toEqual({ left: 15, top: 31, right: 241, bottom: 151, opens: false });
    // Whole pixels stay whole, a float's error under a pixel not making one more.
    expect(rectOf({ left: 0, top: 0, right: 116 / 7, bottom: 10 }, 1.75)).toEqual({ left: 0, top: 0, right: 29, bottom: 18, opens: false });
    expect(rectOf({ left: 244 / 7, top: 0, right: 100, bottom: 10 }, 1.75)).toEqual({ left: 61, top: 0, right: 175, bottom: 18, opens: false });
    // Off the page's corner, as a card half off the screen is.
    expect(rectOf({ left: -40.5, top: -3, right: 20, bottom: 7 }, 2)).toEqual({ left: -81, top: -6, right: 40, bottom: 14, opens: false });
    // A bad scale is 1.
    for (const dpr of [0, -2, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(rectOf({ left: 1, top: 2, right: 3, bottom: 4 }, dpr), String(dpr)).toEqual({ left: 1, top: 2, right: 3, bottom: 4, opens: false });
    }
    // No area, or not a box at all: no place.
    for (const box of [
      { left: 10, top: 20, right: 10, bottom: 100 },
      { left: 10, top: 20, right: 160, bottom: 20 },
      { left: 10, top: 20, right: 5, bottom: 100 },
      { left: Number.NaN, top: 20, right: 160, bottom: 100 },
      { left: 10, top: 20, right: Number.POSITIVE_INFINITY, bottom: 100 },
    ]) {
      expect(rectOf(box, 1), JSON.stringify(box)).toBeNull();
    }
  });

  it("are the same only when every card is where it was", () => {
    const a = { left: 1, top: 2, right: 3, bottom: 4, opens: false };
    expect(sameRects({}, {})).toBe(true);
    expect(sameRects({ clock: a }, { clock: { ...a } })).toBe(true);
    for (const k of ["left", "top", "right", "bottom"] as const) {
      expect(sameRects({ clock: a }, { clock: { ...a, [k]: a[k] + 1 } }), k).toBe(false);
    }
    expect(sameRects({ clock: a }, { clock: { ...a, opens: true } }), "and opens as it did").toBe(false);
    expect(sameRects({ clock: a }, {})).toBe(false);
    expect(sameRects({}, { desk: a })).toBe(false);
    expect(sameRects({ clock: a }, { desk: a })).toBe(false);
  });
});

describe("the cards measured for Settings › Layout", () => {
  it("are the shell's wire, and its bounds", () => {
    expect(SIZES_CMD).toBe(fixture.commands.widgetSizesSeen.name);
    expect(Object.keys(sizesArgs({}, {}, fixture.measuredSample))).toEqual(fixture.commands.widgetSizesSeen.args);
    // A place as the shell reads it (widget_layout.rs's Rect).
    expect(rectOf({ left: 1428.2, top: 70.6, right: 1864.3, bottom: 323.9 }, 2, true)).toEqual(fixture.rectSample);
    // The screen as the shell reads it (widget_layout.rs's Measured).
    expect(Object.keys(measuredOn(WORK, 2, 1200, 1)).sort()).toEqual(Object.keys(fixture.measuredSample).sort());
    expect([...WIDGETS]).toEqual(fixture.widgetLayout.widgets);
    expect(PLACE_MAX).toBe(fixture.widgetLayout.placeMax);
    expect(MIN_SCALE).toBe(fixture.widgetLayout.scaleMin);
    expect(MAX_SCALE).toBe(fixture.widgetLayout.scaleMax);
  });

  it("are each card's size at scale 1, as a share of the work area, the monitor's scale in it", () => {
    // 1080 CSS pixels tall: the monitor's own scale is 1.125.
    expect(sizeOf({ width: 150, height: 80 }, WORK, 1, 1080, 1)).toEqual({ w: 8.79, h: 8.72 });
    // At 200%, twice the physical pixels of the same work area.
    expect(sizeOf({ width: 150, height: 80 }, WORK, 2, 1080, 1)).toEqual({ w: 17.58, h: 17.44 });
    // At Text size 130%, its text and all of it 1.3 times as large.
    expect(sizeOf({ width: 150, height: 80 }, WORK, 1, 1080, 1.3)).toEqual({ w: 11.43, h: 11.34 });
    // Shorter than 960, the card keeps its size.
    expect(sizeOf({ width: 192, height: 103.2 }, WORK, 1, 700, 1)).toEqual({ w: 10, h: 10 });
    // A bad scale is 1.
    expect(sizeOf({ width: 192, height: 103.2 }, WORK, Number.NaN, 700, 1)).toEqual({ w: 10, h: 10 });
    expect(sizeOf({ width: 192, height: 103.2 }, WORK, 0, 700, 1)).toEqual({ w: 10, h: 10 });
    expect(sizeOf({ width: 192, height: 103.2 }, WORK, -2, 700, 1)).toEqual({ w: 10, h: 10 });
    expect(sizeOf({ width: 192, height: 103.2 }, WORK, Number.POSITIVE_INFINITY, 700, 1)).toEqual({ w: 10, h: 10 });
    // Never more than the screen, and nothing while not laid out.
    expect(sizeOf({ width: 4000, height: 2000 }, WORK, 1, 700, 1)).toEqual({ w: 100, h: 100 });
    expect(sizeOf({ width: 0, height: 80 }, WORK, 1, 1080, 1)).toBeNull();
    expect(sizeOf({ width: 150, height: 0 }, WORK, 1, 1080, 1)).toBeNull();
    expect(sizeOf({ width: 0.001, height: 80 }, WORK, 1, 1080, 1)).toBeNull();
  });

  it("keep a placed card on the screen as larger text grows it, its place as it was", () => {
    // His desk against the right and bottom edges, as Layout kept it at 100%.
    const edge = { x: 82.4, y: 75, scale: 1 };
    const size = (text: number) => sizeOf(USUAL_PX.desk, WORK, 1, 1080, text)!;
    expect(edge).toMatchObject(reach(edge, size(1)));
    expect(held("desk", edge, WORK, 1, 1080, 1)).toBe(edge);
    for (const text of [1.15, 1.3]) {
      const p = held("desk", edge, WORK, 1, 1080, text);
      expect(p).toEqual({ ...edge, ...reach(edge, size(text)) });
      expect(p.x + size(text).w, `${text}`).toBeLessThanOrEqual(100);
      expect(p.y + size(text).h, `${text}`).toBeLessThanOrEqual(100);
      expect(p.x + size(text).w, "no further in than it must be").toBeGreaterThan(99.8);
    }
    // One with room stays, and each way is by itself; its own scale counts.
    const inside = { x: 40, y: 12.5, scale: 1 };
    expect(held("desk", inside, WORK, 1, 1080, 1.3)).toEqual(inside);
    expect(held("desk", { ...inside, x: 82.4 }, WORK, 1, 1080, 1.3)).toEqual({ ...inside, x: 77.1 });
    expect(held("desk", { x: 60, y: 0, scale: 2 }, WORK, 1, 1080, 1.3).x).toBe(54.3);
    // Larger than the screen: at its corner.
    expect(held("desk", { x: 50, y: 50, scale: 2.5 }, { ...WORK, width: 600, height: 400 }, 1, 1080, 1.3)).toEqual({ x: 0, y: 0, scale: 2.5 });
  });

  it("are large where that leaves them on the screen and over no other, each in its turn (plan 28, F8)", () => {
    const work = { x: 0, y: 0, width: 1920, height: 912 };
    // A work area of 912 of the cards' own pixels, 19.2 of them to a percent
    // across and 9.12 down.
    const ones = (places: Partial<Record<WidgetName, Partial<Place>>>, text = 1) => {
      const at = Object.fromEntries(Object.entries(places).map(([n, p]) => [n, { x: 3, y: 3, scale: 1, ...p }])) as Record<WidgetName, Place>;
      return [...largeOnes(WIDGETS.filter((n) => n in places), at, work, 1, 960, text)];
    };
    expect(ones({ clock: {} })).toEqual(["clock"]);
    const foot = (n: WidgetName, large = true) => 100 - ((large ? LARGE_PX : USUAL_PX)[n].height / 9.12);
    // Right against the foot of the screen, and a hair lower.
    expect(ones({ desk: { y: foot("desk") - 0.01 } })).toEqual(["desk"]);
    expect(ones({ desk: { y: foot("desk") + 0.1 } })).toEqual([]);
    expect(ones({ clock: { x: 100 - 300 / 19.2 + 0.1 } })).toEqual([]);
    // Sized up, it needs the more room.
    expect(ones({ desk: { y: foot("desk") - 0.01, scale: 1.1 } })).toEqual([]);
    // One close under it as they were: neither covers the other. The first
    // has the room where only one can.
    const under = 3 + (USUAL_PX.clock.height + 8) / 9.12;
    expect(ones({ clock: {}, weather: { y: under } })).toEqual(["weather"]);
    expect(ones({ clock: {}, inbox: { x: 3 + (USUAL_PX.clock.width + 8) / 19.2 } })).toEqual(["inbox"]);
    expect(ones({ clock: {}, inbox: { x: 3 + 308 / 19.2 } })).toEqual(["clock", "inbox"]);
    // Where the owner has laid one over another, they stay as they were.
    expect(ones({ clock: {}, weather: {} })).toEqual([]);
    // Larger text wants more of it; and a page with no size, none.
    expect(ones({ desk: { y: foot("desk") - 0.01 } }, 1.3)).toEqual([]);
    expect([...largeOnes(["clock"], { clock: { x: 3, y: 3, scale: 1 } } as Record<WidgetName, Place>, work, 1, 960, 0)]).toEqual([]);
    for (const n of WIDGETS) {
      expect(LARGE_PX[n].width, n).toBeGreaterThanOrEqual(USUAL_PX[n].width);
      expect(LARGE_PX[n].height, n).toBeGreaterThan(USUAL_PX[n].height);
    }
  });

  it("say the screen they were measured on", () => {
    expect(measuredOn({ x: 0, y: 48, width: 3840, height: 2352 }, 2, 1200, 1)).toEqual(fixture.measuredSample);
    expect(measuredOn(WORK, Number.NaN, 1080, 1).dpr).toBe(1);
    expect(measuredOn(WORK, 1, 1080, 1.3).text).toBe(1.3);
    const a = measuredOn(WORK, 1, 1080, 1);
    expect(sameScreen(a, { ...a })).toBe(true);
    for (const k of ["width", "height", "pageHeight", "dpr", "text"] as const) expect(sameScreen(a, { ...a, [k]: a[k] + 1 }), k).toBe(false);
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
