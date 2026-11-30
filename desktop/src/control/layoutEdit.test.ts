import { describe, expect, it } from "vitest";
import { MAX_SCALE, MIN_SCALE, PLACE_MAX } from "../wallpaper/widgets/layout";
import { sizeOf } from "../wallpaper/widgets/measure";
import {
  SHIFT_STEP, STEP, USUAL_ASPECT, USUAL_PX, chipBox, dragged, fitScale, kept, nudged, percentAt, reach, roomOf, samePlace, scaled,
  sizeAt,
} from "./layoutEdit";

const AT = { x: 40, y: 12.5, scale: 1.25 };

describe("Settings › Layout's arithmetic", () => {
  it("sizes a chip as the scene measured its card, or by its usual size as the scene would draw it", () => {
    // 1920x1080 at 150%: a page 720 CSS pixels tall, a work area 1008 high.
    const laptop = { work: { width: 1920, height: 1008 }, page: { height: 720, dpr: 1.5 }, sizes: { desk: { w: 9.75, h: 13.5 } } };
    expect(sizeAt("desk", laptop)).toEqual({ w: 9.75, h: 13.5 });
    // Unmeasured: its usual pixels, as measure.ts would measure them there.
    const work = { x: 0, y: 0, width: 1920, height: 1008 };
    expect(sizeAt("clock", laptop)).toEqual(sizeOf(USUAL_PX.clock, work, 1.5, 720));
    expect(sizeAt("clock", laptop)).toEqual({ w: 15.63, h: 12.05 });
    // 3840x2400 at 200%: a page 1200 tall, so the monitor's own scale is 1.25.
    const big = { work: { width: 3840, height: 2352 }, page: { height: 1200, dpr: 2 }, sizes: {} };
    expect(sizeAt("weather", big)).toEqual({ w: 16.93, h: 12.97 });
    // No monitor known: as on a 16:10 screen 960 CSS pixels tall.
    const none = sizeAt("desk", { work: null, page: null, sizes: {} });
    expect(none.w).toBeCloseTo((USUAL_PX.desk.width / 960 / USUAL_ASPECT) * 100, 9);
    expect(none.h).toBeCloseTo((USUAL_PX.desk.height / 960) * 100, 9);
    expect(sizeAt("desk", null)).toEqual(none);
  });

  it("puts a chip at its card's corner, at its card's size times its scale", () => {
    expect(chipBox(AT, { w: 8, h: 4 })).toEqual({ left: 40, top: 12.5, width: 10, height: 5 });
  });

  it("keeps a place on the screen, rounded as it is saved", () => {
    expect(kept({ x: 12.345, y: 7.06, scale: 1.234 })).toEqual({ x: 12.3, y: 7.1, scale: 1.23 });
    expect(kept({ x: -3, y: 120, scale: 9 })).toEqual({ x: 0, y: PLACE_MAX, scale: MAX_SCALE });
    expect(kept({ x: 99.96, y: 0, scale: 0.1 })).toEqual({ x: PLACE_MAX, y: 0, scale: MIN_SCALE });
  });

  it("keeps a card on the screen by the larger of its size and its usual one", () => {
    const big = { work: { width: 3840, height: 2352 }, page: { height: 1200, dpr: 2 }, sizes: { clock: { w: 30, h: 2 } } };
    // The clock measured wide and short: its width as measured, its height its usual.
    const usual = sizeAt("clock", { ...big, sizes: {} });
    expect(roomOf("clock", big)).toEqual({ w: 30, h: usual.h });
    // Unmeasured, its usual size; his desk's usual is its tallest.
    expect(roomOf("desk", { ...big, sizes: {} })).toEqual(sizeAt("desk", { ...big, sizes: {} }));
    expect(USUAL_PX.desk.height).toBe(159);
    expect(roomOf("weather", null)).toEqual(sizeAt("weather", null));
  });

  it("never sizes a card past the screen", () => {
    // His desk on a portrait 1080x1920 at 100%: 300 CSS pixels at the
    // monitor's scale of 2 is 55.56% of the width.
    const desk = { w: 55.56, h: 16.9 };
    expect(fitScale(desk)).toBe(1.79);
    expect(fitScale({ w: 10, h: 10 })).toBe(MAX_SCALE);
    // Its height can be what stops it.
    expect(fitScale({ w: 10, h: 60 })).toBe(1.66);
    expect(fitScale({ w: 300, h: 10 })).toBe(MIN_SCALE);
    expect(kept({ x: 40, y: 10, scale: 2.5 }, desk)).toEqual({ x: 0.5, y: 10, scale: 1.79 });
    expect(scaled({ x: 0, y: 10, scale: 1 }, 2.5, desk).scale).toBe(1.79);
    expect(kept({ x: 0, y: 0, scale: 2.5 })).toEqual({ x: 0, y: 0, scale: 2.5 });
  });

  it("keeps a card wholly on the screen, given its size", () => {
    const desk = { w: 9.75, h: 13.5 };
    expect(reach({ x: 0, y: 0, scale: 1 }, desk)).toEqual({ x: 90.2, y: 86.5 });
    expect(reach({ x: 0, y: 0, scale: 2 }, desk)).toEqual({ x: 80.5, y: 73 });
    // Never past 99, nor before 0, however small or big.
    expect(reach({ x: 0, y: 0, scale: 1 }, { w: 0.1, h: 0.2 })).toEqual({ x: PLACE_MAX, y: PLACE_MAX });
    expect(reach({ x: 0, y: 0, scale: 2.5 }, { w: 60, h: 50 })).toEqual({ x: 0, y: 0 });
    expect(kept({ x: 95, y: 95, scale: 1 }, desk)).toEqual({ x: 90.2, y: 86.5, scale: 1 });
    expect(kept({ x: 95, y: 95, scale: 1 })).toEqual({ x: 95, y: 95, scale: 1 });
    // Within reach, a place is as it was.
    expect(kept({ x: 40.04, y: 12.5, scale: 1 }, desk)).toEqual({ x: 40, y: 12.5, scale: 1 });
    // The scale bounded first, and the reach worked out at it.
    expect(kept({ x: 95, y: 95, scale: 9 }, desk)).toEqual({ x: 75.6, y: 66.2, scale: MAX_SCALE });
    expect(dragged({ x: 0, y: 0, scale: 1 }, { x: 0, y: 0 }, { x: 100, y: 100 }, desk)).toEqual({ x: 90.2, y: 86.5, scale: 1 });
    expect(nudged({ x: 90, y: 86, scale: 1 }, "ArrowRight", true, desk)).toEqual({ x: 90.2, y: 86, scale: 1 });
    expect(scaled({ x: 90, y: 50, scale: 1 }, 2, desk)).toEqual({ x: 80.5, y: 50, scale: 2 });
  });

  it("reads a point on the copy in percent of it", () => {
    const rect = { left: 100, top: 50, width: 400, height: 250 };
    expect(percentAt(rect, 300, 175)).toEqual({ x: 50, y: 50 });
    expect(percentAt(rect, 100, 50)).toEqual({ x: 0, y: 0 });
    expect(percentAt(rect, 0, 0)).toEqual({ x: -25, y: -20 });
    expect(percentAt({ left: 0, top: 0, width: 0, height: 0 }, 5, 5)).toEqual({ x: 0, y: 0 });
  });

  it("drags a card by where it was taken hold of, on the screen, its scale kept", () => {
    expect(dragged(AT, { x: 2, y: 3 }, { x: 50, y: 20 })).toEqual({ x: 48, y: 17, scale: 1.25 });
    expect(dragged(AT, { x: 2, y: 3 }, { x: 1, y: 140 })).toEqual({ x: 0, y: PLACE_MAX, scale: 1.25 });
    expect(dragged(AT, { x: 0, y: 0 }, { x: 33.333, y: 66.666 })).toEqual({ x: 33.3, y: 66.7, scale: 1.25 });
  });

  it("moves a card with the arrow keys, further with Shift, on the screen", () => {
    expect(STEP).toBe(1);
    expect(SHIFT_STEP).toBe(5);
    expect(nudged(AT, "ArrowRight", false)).toEqual({ x: 41, y: 12.5, scale: 1.25 });
    expect(nudged(AT, "ArrowLeft", false)).toEqual({ x: 39, y: 12.5, scale: 1.25 });
    expect(nudged(AT, "ArrowUp", true)).toEqual({ x: 40, y: 7.5, scale: 1.25 });
    expect(nudged(AT, "ArrowDown", true)).toEqual({ x: 40, y: 17.5, scale: 1.25 });
    expect(nudged({ x: 0, y: 98, scale: 1 }, "ArrowLeft", true)).toEqual({ x: 0, y: 98, scale: 1 });
    expect(nudged({ x: 0, y: 98, scale: 1 }, "ArrowDown", true)).toEqual({ x: 0, y: PLACE_MAX, scale: 1 });
    for (const key of ["Enter", " ", "a", "Home", "arrowright"]) expect(nudged(AT, key, false), key).toBeNull();
  });

  it("sizes a card within bounds, its corner kept", () => {
    expect(scaled(AT, 1.5)).toEqual({ x: 40, y: 12.5, scale: 1.5 });
    expect(scaled(AT, 4)).toEqual({ x: 40, y: 12.5, scale: MAX_SCALE });
    expect(scaled(AT, 0)).toEqual({ x: 40, y: 12.5, scale: MIN_SCALE });
    expect(scaled(AT, Number.NaN)).toEqual(AT);
  });

  it("tells one place from another", () => {
    expect(samePlace(AT, { ...AT })).toBe(true);
    expect(samePlace(AT, { ...AT, x: 41 })).toBe(false);
    expect(samePlace(AT, { ...AT, y: 12 })).toBe(false);
    expect(samePlace(AT, { ...AT, scale: 1 })).toBe(false);
  });
});
