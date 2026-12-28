import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { MAX_SCALE, MIN_SCALE, PLACE_MAX, firstPlaces } from "../wallpaper/widgets/layout";
import { sizeOf } from "../wallpaper/widgets/measure";
import {
  FINE_STEP, SHIFT_STEP, STEP, USUAL_ASPECT, USUAL_PX, chipBox, dragged, drawnAt, firstOn, fitScale, gapOn, kept, nudged, overlaps, percentAt, reach, roomOf, sameOwn, samePlace, scaled,
  snapped, stepOf,
  sizeAt,
} from "./layoutEdit";

const AT = { x: 40, y: 12.5, scale: 1.25 };

describe("Settings › Layout's arithmetic", () => {
  it("sizes a chip as the scene measured its card, or by its usual size as the scene would draw it", () => {
    // 1920x1080 at 150%: a page 720 CSS pixels tall, a work area 1008 high.
    const laptop = { work: { width: 1920, height: 1008 }, page: { height: 720, dpr: 1.5, text: 1 }, icons: 0, him: null, sizes: { desk: { w: 9.75, h: 13.5 } } };
    expect(sizeAt("desk", laptop)).toEqual({ w: 9.75, h: 13.5 });
    // Unmeasured: its usual pixels, as measure.ts would measure them there.
    const work = { x: 0, y: 0, width: 1920, height: 1008 };
    expect(sizeAt("clock", laptop)).toEqual(sizeOf(USUAL_PX.clock, work, 1.5, 720, 1));
    expect(sizeAt("clock", laptop)).toEqual({ w: 15.63, h: 12.05 });
    // 3840x2400 at 200%: a page 1200 tall, so the monitor's own scale is 1.25.
    const big = { work: { width: 3840, height: 2352 }, page: { height: 1200, dpr: 2, text: 1 }, icons: 0, him: null, sizes: {} };
    expect(sizeAt("weather", big)).toEqual({ w: 17.32, h: 13.07 });
    // At a larger Text size: that much larger, as the scene draws it.
    const larger = sizeAt("weather", { ...big, page: { ...big.page, text: 1.3 } });
    expect(larger).toEqual(sizeOf(USUAL_PX.weather, { x: 0, y: 0, ...big.work }, 2, 1200, 1.3));
    expect(larger.w).toBeCloseTo(17.32 * 1.3, 1);
    // And a card not placed yet goes where the scene puts it at that size.
    const icons = { ...big, icons: 152, him: null, page: { ...big.page, text: 1.3 } };
    for (const large of [true, false]) {
      expect(firstOn(icons, large)).toEqual(firstPlaces(icons.work!, 152, 2, 1200, 1.3, large));
      expect(firstOn(icons, large)).not.toEqual(firstOn({ ...icons, page: big.page }, large));
    }
    expect(firstOn(big, true)).not.toEqual(firstOn(big, false));
    // No monitor known: as on a 16:10 screen 960 CSS pixels tall.
    const none = sizeAt("desk", { work: null, page: null, icons: 0, him: null, sizes: {} });
    expect(none.w).toBeCloseTo((USUAL_PX.desk.width / 960 / USUAL_ASPECT) * 100, 9);
    expect(none.h).toBeCloseTo((USUAL_PX.desk.height / 960) * 100, 9);
    expect(sizeAt("desk", null)).toEqual(none);
  });

  it("has a card where the scene draws it, and leaves one put there where it is", () => {
    const view = { work: { width: 1920, height: 1032 }, page: { height: 1080, dpr: 1, text: 1.3 }, icons: 0, him: null, sizes: { desk: { w: 22.85, h: 20.1 } } };
    const edge = { x: 82.4, y: 74.2, scale: 1 };
    expect(drawnAt("desk", edge, view)).toEqual({ x: 77.1, y: 67.5, scale: 1 });
    expect(drawnAt("desk", edge, { ...view, page: { ...view.page, text: 1 } })).toEqual(edge);
    expect(drawnAt("desk", edge, null)).toEqual(edge);
    // Dragged as far as it goes at that size: no further in as it is saved.
    for (const scale of [0.5, 1, 1.37, 2.5]) {
      const put = dragged({ ...edge, scale }, { x: 0, y: 0 }, { x: 99, y: 99 }, roomOf("desk", view));
      expect(drawnAt("desk", put, view), `${scale}`).toEqual(put);
    }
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
    const big = { work: { width: 3840, height: 2352 }, page: { height: 1200, dpr: 2, text: 1 }, icons: 0, him: null, sizes: { clock: { w: 30, h: 2 } } };
    // The clock measured wide and short: its width as measured, its height its usual.
    const usual = sizeAt("clock", { ...big, sizes: {} });
    expect(roomOf("clock", big)).toEqual({ w: 30, h: usual.h });
    // Unmeasured, its usual size; his desk's usual is its tallest.
    expect(roomOf("desk", { ...big, sizes: {} })).toEqual(sizeAt("desk", { ...big, sizes: {} }));
    expect(USUAL_PX.desk.height).toBe(229);
    expect(roomOf("weather", null)).toEqual(sizeAt("weather", null));
  });

  it("has his desk's usual height from its card's lines at their most", () => {
    // widgets.css (jsdom lays nothing out): a 1-pixel border and 12 pixels
    // of padding top and bottom; the head (--t-h3, 16 pixels) and 6 below
    // it; the note's label (the cards' small print, 12) and its words at
    // three lines (--t-body, 14), 8 below them; the question at one line and
    // the answer at three (--t-sm, 12.5), 4 between; the line saying he is without his brain (.widget-small, 12), 6 above
    // it; lines at 1.35.
    const css = readFileSync(join(process.cwd(), "src", "wallpaper", "widgets", "widgets.css"), "utf8");
    // Without a note they have two lines and four, which come to less.
    // Every rule whose selector list ends with it, together:
    // `.desk-note-text {` and the shared
    // `.desk-asked,\n.desk-answered,\n.desk-note-text {` for
    // .desk-note-text; `.desk-answered {` alone for .desk-answered.
    const rule = (sel: string): string =>
      [...css.matchAll(new RegExp(`(?:^|\\n)${sel.replace(".", "\\.")} \\{([^}]*)\\}`, "g"))].map((m) => m[1]).join("\n");
    expect(rule(".widget")).toMatch(/padding: 12px 14px;[\s\S]*border: 1px solid[\s\S]*font-size: var\(--t-sm\);\s*line-height: 1\.35;/);
    expect(rule(".widget-head")).toMatch(/margin-bottom: 6px;/);
    expect(rule(".widget-title")).toMatch(/font-size: var\(--t-h3\);/);
    expect(rule(".desk-asked")).toMatch(/-webkit-line-clamp: 2;[\s\S]*margin-bottom: 4px;/);
    expect(css, "none slanted: no such face is shipped").not.toContain("italic");
    expect(rule(".desk-answered")).toMatch(/-webkit-line-clamp: 4;/);
    // A long word breaks rather than running wide, so the clamps hold.
    for (const sel of [".desk-asked", ".desk-answered", ".desk-note-text"]) {
      expect(css, sel).toMatch(new RegExp(`${sel.replace(".", "\\.")}[,\\s][^{]*\\{[^}]*overflow-wrap: anywhere;`));
    }
    expect(rule(".desk-note")).toMatch(/^\s*margin-bottom: 8px;\s*$/);
    expect(rule(".desk-note-text")).toMatch(/-webkit-line-clamp: 3;\s*font-size: var\(--t-body\);/);
    expect(rule(".desk-note ~ .desk-asked")).toMatch(/^\s*-webkit-line-clamp: 1;\s*$/);
    expect(rule(".desk-note ~ .desk-answered")).toMatch(/^\s*-webkit-line-clamp: 3;\s*$/);
    expect(rule(".widget-away")).toMatch(/^\s*margin-top: 6px;\s*$/);
    expect(rule(".widget-small")).toMatch(/font-size: var\(--card-small\);/);
    expect(rule(".widget")).toContain("--card-small: 12px;");
    const tokens = readFileSync(join(process.cwd(), "src", "divora", "tokens.css"), "utf8");
    for (const [t, px] of [["h3", 16], ["body", 14], ["sm", 12.5]] as const) expect(tokens).toContain(`--t-${t}: ${px}px;`);
    const line = 1.35;
    const [frame, away] = [2 * 1 + 2 * 12 + 16 * line + 6, 6 + 12 * line];
    const noted = frame + 12 * line + 3 * 14 * line + 8 + 12.5 * line + 4 + 3 * 12.5 * line + away;
    const plain = frame + 2 * 12.5 * line + 4 + 4 * 12.5 * line + away;
    const tallest = Math.max(noted, plain);
    expect(USUAL_PX.desk.height).toBe(Math.ceil(tallest));
  });

  it("has the agenda's, the inbox's and the last three's usual sizes from their cards' lines at their most", () => {
    // widgets.css, as his desk's: a 1-pixel border, 12 pixels of padding
    // top and bottom, and the head (--t-h3, 16 pixels) and 6 below it; the
    // agenda's five events a line each (--t-sm, 12.5), and 4 above its
    // line saying there are more (.widget-small, 12); the inbox's three
    // subjects a line each, its count in its head, where when each was last
    // heard goes too, so neither grows as it goes stale; both as wide as
    // his desk, a long title or subject cut short on its line. So are his
    // bells, the next and the last a line each, and the omen's two lines;
    // Tyria has one, and room over.
    const css = readFileSync(join(process.cwd(), "src", "wallpaper", "widgets", "widgets.css"), "utf8");
    const rule = (sel: string): string =>
      [...css.matchAll(new RegExp(`(?:^|\\n)${sel.replace(".", "\\.")} \\{([^}]*)\\}`, "g"))].map((m) => m[1]).join("\n");
    expect(css).toMatch(/\.widget\[data-widget="agenda"\],\s*\.widget\[data-widget="inbox"\],\s*\.widget\[data-widget="bells"\],\s*\.widget\[data-widget="omen"\],\s*\.widget\[data-widget="tyria"\] \{\s*width: 300px;\s*\}/);
    expect(css).toMatch(/\.agenda-title,\s*\.inbox-subject \{\s*white-space: nowrap;\s*overflow: hidden;\s*text-overflow: ellipsis;\s*\}/);
    expect(rule(".agenda-more")).toMatch(/margin-top: 4px;/);
    expect(rule(".widget-small")).toMatch(/font-size: var\(--card-small\);/);
    expect(rule(".widget-as-of")).toMatch(/white-space: nowrap;/);
    expect(rule(".inbox-count")).toMatch(/white-space: nowrap;/);
    const line = 1.35;
    const head = 2 * 1 + 2 * 12 + 16 * line + 6;
    expect(USUAL_PX.agenda).toEqual({ width: 300, height: Math.ceil(head + 5 * 12.5 * line + 4 + 12 * line) });
    expect(USUAL_PX.inbox).toEqual({ width: 300, height: Math.ceil(head + 3 * 12.5 * line) });
    expect(rule(".bell-words")).toMatch(/overflow: hidden;\s*text-overflow: ellipsis;\s*white-space: nowrap;/);
    expect(rule(".omen-says")).toMatch(/-webkit-line-clamp: 2;/);
    for (const [name, lines] of [["bells", 2], ["omen", 2], ["tyria", 1]] as const) {
      expect(USUAL_PX[name].width, name).toBe(300);
      expect(USUAL_PX[name].height, name).toBeGreaterThanOrEqual(Math.ceil(head + lines * 12.5 * line));
    }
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
    expect(nudged({ x: 90, y: 86, scale: 1 }, "ArrowRight", SHIFT_STEP, desk)).toEqual({ x: 90.2, y: 86, scale: 1 });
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
    expect(nudged(AT, "ArrowRight", STEP)).toEqual({ x: 41, y: 12.5, scale: 1.25 });
    expect(nudged(AT, "ArrowLeft", STEP)).toEqual({ x: 39, y: 12.5, scale: 1.25 });
    expect(nudged(AT, "ArrowUp", SHIFT_STEP)).toEqual({ x: 40, y: 7.5, scale: 1.25 });
    expect(nudged(AT, "ArrowDown", SHIFT_STEP)).toEqual({ x: 40, y: 17.5, scale: 1.25 });
    expect(nudged({ x: 0, y: 98, scale: 1 }, "ArrowLeft", SHIFT_STEP)).toEqual({ x: 0, y: 98, scale: 1 });
    expect(nudged({ x: 0, y: 98, scale: 1 }, "ArrowDown", SHIFT_STEP)).toEqual({ x: 0, y: PLACE_MAX, scale: 1 });
    for (const key of ["Enter", " ", "a", "Home", "arrowright"]) expect(nudged(AT, key, STEP), key).toBeNull();
  });

  it("steps by five with Shift, and by a tenth with Alt, whatever else is held", () => {
    expect(stepOf({ shiftKey: false, altKey: false })).toBe(STEP);
    expect(stepOf({ shiftKey: true, altKey: false })).toBe(SHIFT_STEP);
    expect([stepOf({ shiftKey: false, altKey: true }), stepOf({ shiftKey: true, altKey: true })]).toEqual([FINE_STEP, FINE_STEP]);
    expect(nudged(AT, "ArrowRight", FINE_STEP)).toEqual({ x: 40.1, y: 12.5, scale: 1.25 });
  });

  it("keeps the first places' gap between cards", () => {
    // Eight CSS pixels at the monitor's 1.25 and its 200%, on 3840 by 2352.
    const view = { work: { width: 3840, height: 2352 }, page: { height: 1200, dpr: 2, text: 1 }, icons: 0, him: null, sizes: {} };
    expect(gapOn(view).x).toBeCloseTo((8 * 1.25 * 2 * 100) / 3840, 9);
    expect(gapOn(view).y).toBeCloseTo((8 * 1.25 * 2 * 100) / 2352, 9);
    expect(gapOn({ ...view, page: { ...view.page, text: 1.3 } }).x).toBeCloseTo((8 * 1.25 * 1.3 * 2 * 100) / 3840, 9);
    expect(gapOn(null).x).toBeCloseTo(gapOn(null).y / USUAL_ASPECT, 9);
  });

  describe("puts a dragged card on a line", () => {
    const size = { w: 10, h: 20 };
    const on = { icons: 0, him: null, gap: { x: 1, y: 2 }, near: { x: 1.5, y: 1.5 } };
    const other = { left: 50, top: 40, width: 15, height: 25 };
    const to = (x: number, y: number, more: Partial<typeof on> = {}, others = [other], scale = 1) => snapped({ x, y, scale }, size, size, others, { ...on, ...more });

    it("the screen's edges, from inside and no nearer than so near", () => {
      expect(to(1.5, 1.4)).toEqual({ place: { x: 0, y: 0, scale: 1 }, lines: { x: 0, y: 0 } });
      expect(to(1.6, 1.6)).toEqual({ place: { x: 1.6, y: 1.6, scale: 1 }, lines: { x: null, y: null } });
      expect(to(88.6, 78.6)).toEqual({ place: { x: 90, y: 80, scale: 1 }, lines: { x: 100, y: 100 } });
      // At the size it is drawn, its scale and all.
      expect(to(78.8, 5, {}, [], 2)).toMatchObject({ place: { x: 80 }, lines: { x: 100 } });
      // Smaller than its room, it stops short of the edge: no line there.
      const small = snapped({ x: 85, y: 70, scale: 1 }, size, { w: 15, h: 30 }, [], on);
      expect(small).toEqual({ place: { x: 85, y: 70, scale: 1 }, lines: { x: null, y: null } });
      // Nor on another card's that is past where it may go.
      const past = [{ left: 86, top: 71, width: 5, height: 5 }];
      expect(snapped({ x: 85, y: 70, scale: 1 }, size, { w: 15, h: 30 }, past, on)).toEqual(small);
      expect(snapped({ x: 85, y: 70, scale: 1 }, size, { w: 12, h: 25 }, past, on)).toEqual({ place: { x: 86, y: 71, scale: 1 }, lines: { x: 86, y: 71 } });
      // Its reach is a tenth's worth, so short of the edge by less than one.
      expect(snapped({ x: 89, y: 5, scale: 1 }, { w: 10.05, h: 20 }, { w: 10.05, h: 20 }, [], on)).toMatchObject({ place: { x: 89.9 }, lines: { x: 100 } });
    });

    it("the icons' band, with a gap, while there is one", () => {
      expect(to(9, 5, { icons: 7, him: null })).toEqual({ place: { x: 8, y: 5, scale: 1 }, lines: { x: 8, y: null } });
      expect(to(2, 5).lines.x).toBeNull();
    });

    it("another card's edges, wherever it is down the screen", () => {
      expect(to(51, 5)).toMatchObject({ place: { x: 50 }, lines: { x: 50 } });
      // Its right edge on the other's: 65 less its own width.
      expect(to(54, 5)).toMatchObject({ place: { x: 55 }, lines: { x: 65 } });
      expect(to(20, 41)).toMatchObject({ place: { y: 40 }, lines: { y: 40 } });
      expect(to(20, 46)).toMatchObject({ place: { y: 45 }, lines: { y: 65 } });
    });

    it("a gap beside a card it is level with, and only then", () => {
      expect(to(65, 50)).toMatchObject({ place: { x: 66 }, lines: { x: 66 } });
      expect(to(40, 50)).toMatchObject({ place: { x: 39 }, lines: { x: 49 } });
      expect(to(52, 66)).toMatchObject({ place: { y: 67 }, lines: { y: 67 } });
      expect(to(52, 19)).toMatchObject({ place: { y: 18 }, lines: { y: 38 } });
      expect(to(66.5, 5).lines.x, "above it").toBeNull();
      expect(to(20, 67.5).lines.y, "left of it").toBeNull();
      expect(to(66.5, 20.1).place.x, "level by a tenth").toBe(66);
      expect(to(66.5, 20).place.x, "just above it").toBe(66.5);
    });

    it("to a tenth, as every place is saved, the line where the edge is", () => {
      expect(to(65, 50, { gap: { x: 1.04, y: 2 } })).toEqual({ place: { x: 66, y: 50, scale: 1 }, lines: { x: 66.04, y: null } });
    });

    it("the nearest of two, and none off the screen", () => {
      const near = [{ left: 30, top: 0, width: 5, height: 5 }, { left: 32, top: 0, width: 5, height: 5 }];
      expect(to(31.2, 50, {}, near).place.x).toBe(32);
      expect(to(30.8, 50, {}, near).place.x).toBe(30);
      expect(to(90, 5, {}, [{ left: 91, top: 50, width: 9, height: 9 }]).place.x).toBe(90);
      expect(to(0.2, 5, {}, [{ left: 5, top: 50, width: 4, height: 9 }]).lines.x).toBe(0);
    });
  });

  it("has cards over one another by more than a place's rounding, both ways", () => {
    const a = { left: 10, top: 10, width: 10, height: 10 };
    expect(overlaps(a, { ...a })).toBe(true);
    expect(overlaps(a, { ...a, left: 19.8 })).toBe(true);
    expect(overlaps(a, { ...a, left: 19.95 })).toBe(false);
    expect(overlaps(a, { ...a, top: 19.95 })).toBe(false);
    expect(overlaps({ ...a, left: 19.95 }, a)).toBe(false);
    expect(overlaps(a, { left: 0, top: 0, width: 100, height: 100 }), "one inside another").toBe(true);
    expect(overlaps(a, { ...a, left: 40, top: 40 })).toBe(false);
  });

  it("tells a card's own place from none", () => {
    expect(sameOwn(null, null)).toBe(true);
    expect(sameOwn(AT, { ...AT })).toBe(true);
    expect(sameOwn(AT, null) || sameOwn(null, AT) || sameOwn(AT, { ...AT, x: 1 })).toBe(false);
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
