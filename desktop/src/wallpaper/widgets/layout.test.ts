import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { HEADROOM } from "../../avatar/framing";
import { WIDGET_NAMES } from "../../shared/protocol";
import { USUAL_PX } from "../../control/layoutEdit";
import { NODES, NODE_R, nodeAngles, nodeAt, openArc, radiusFor } from "../circle";
import { DEFAULTS, MAX_SCALE, MIN_SCALE, WIDGETS, cssPlace, placeOf, savedLayout, uiScale, type WidgetName } from "./layout";

/** The default columns, top to bottom: the clock, the weather and his desk
 * down the first, the owner's agenda and inbox down the second. */
const COLUMNS: readonly (readonly WidgetName[])[] = [["clock", "weather", "desk"], ["agenda", "inbox"]];

describe("the widgets laid out", () => {
  it("are the brain's widgets", () => {
    for (const name of WIDGETS) expect(WIDGET_NAMES).toContain(name);
  });

  it("sit in two columns at the left by default, apart, away from his corner", () => {
    expect(COLUMNS.flat().sort()).toEqual([...WIDGETS].sort());
    for (const column of COLUMNS) {
      const ys = column.map((n) => DEFAULTS[n].y);
      expect([...ys].sort((a, b) => a - b)).toEqual(ys);
      for (const n of column) {
        expect(DEFAULTS[n].x, n).toBe(DEFAULTS[column[0]!].x);
        expect(DEFAULTS[n].scale, n).toBe(1);
      }
      for (let i = 1; i < ys.length; i++) expect(ys[i]! - ys[i - 1]!).toBeGreaterThanOrEqual(10);
    }
    expect(DEFAULTS.clock.x).toBeLessThan(20);
    expect(DEFAULTS.agenda.x).toBeLessThan(40);
  });

  it("leave room for each card by default, on a short screen too", () => {
    // Each card's height at scale 1 in CSS pixels: its usual size
    // (layoutEdit.ts, from widgets.css and tokens.css; jsdom lays nothing
    // out, and the live check measures them), his desk, the agenda and the
    // inbox at their tallest. Below 960 pixels a card keeps its size while
    // the gaps shrink with the screen; above, both grow together.
    const tall = (n: WidgetName): number => USUAL_PX[n].height;
    for (const work of [480, 569, 720, 912]) {
      for (const column of COLUMNS) {
        for (let i = 1; i < column.length; i++) {
          const above = column[i - 1]!;
          const gap = ((DEFAULTS[column[i]!].y - DEFAULTS[above].y) * work) / 100;
          expect(gap, `below the ${above}, on ${work}`).toBeGreaterThanOrEqual(tall(above) + 8);
        }
        const last = column[column.length - 1]!;
        expect((DEFAULTS[last].y * work) / 100 + tall(last), `the ${last} on ${work}`).toBeLessThanOrEqual(work);
      }
    }
  });

  it("keep every card apart, on the screen, and clear of him and his circle on a landscape one 1280 CSS pixels wide or more", () => {
    // Monitors as the page sees them, in CSS pixels, a 48-pixel taskbar at
    // their foot: 1920x1080 at 150%, 125% and 100%; 1920x1200 at 125% and
    // 100%; 1280x800; 1366x768; a 2736x1824 laptop at its 200%; 1440x900;
    // 1600x900; 2560x1440 at 125% and 100%; an ultrawide 3440x1440; and
    // 3840x2160. Each card at its usual size (fixed for his desk, the
    // agenda and the inbox) at the monitor's scale; Fritz at his first
    // spot (the shell's FIRST_SIZE at the work area's bottom right,
    // FIRST_MARGIN in), and his circle's five nodes where the scene puts
    // them (main.ts's drawStudyCircle, his core as the shell's core_of).
    const lib = readFileSync(join(process.cwd(), "src-tauri", "src", "lib.rs"), "utf8");
    const first = /FIRST_SIZE: \(f64, f64\) = \(([\d.]+), ([\d.]+)\);/.exec(lib);
    const margin = /const FIRST_MARGIN: f64 = ([\d.]+);/.exec(lib);
    expect(first, "FIRST_SIZE").not.toBeNull();
    expect(margin, "FIRST_MARGIN").not.toBeNull();
    const [width0, height0, m] = [Number(first![1]), Number(first![2]), Number(margin![1])];
    type Box = { l: number; t: number; r: number; b: number };
    const meet = (a: Box, b: Box): boolean => a.l < b.r && b.l < a.r && a.t < b.b && b.t < a.b;
    const screens = [
      [1280, 720], [1536, 864], [1920, 1080], [1536, 960], [1920, 1200], [1280, 800], [1366, 768], [1368, 912], [1440, 900],
      [1600, 900], [2048, 1152], [2560, 1440], [3440, 1440], [3840, 2160],
    ] as const;
    for (const [width, height] of screens) {
      const on = `on ${width}x${height}`;
      const work = height - 48;
      const scale = uiScale(height);
      const cards = WIDGETS.map((n): [WidgetName, Box] => {
        const [l, t] = [(DEFAULTS[n].x * width) / 100, (DEFAULTS[n].y * work) / 100];
        return [n, { l, t, r: l + USUAL_PX[n].width * scale, b: t + USUAL_PX[n].height * scale }];
      });
      const [w, h] = [Math.min(width0, width - 2 * m), Math.min(height0, work - 2 * m)];
      const him: Box = { l: width - m - w, t: work - m - h, r: width - m, b: work - m };
      const core = { x: him.l + w / 2, y: him.t + Math.round(h * (HEADROOM + (1 - HEADROOM) / 2)), r: radiusFor(h) };
      const arc = openArc(core.x, core.y, core.r, width, height) ?? [-Math.PI, Math.PI];
      const nodes = nodeAngles(NODES.length, arc).map((a) => nodeAt(core, a));
      for (const [n, c] of cards) {
        expect(c.r <= width && c.b <= work, `the ${n} ${on}`).toBe(true);
        expect(meet(c, him), `the ${n} and him ${on}`).toBe(false);
        for (const p of nodes) {
          const node = { l: p.x - NODE_R, t: p.y - NODE_R, r: p.x + NODE_R, b: p.y + NODE_R };
          expect(meet(c, node), `the ${n} and a node ${on}`).toBe(false);
        }
        for (const [o, d] of cards) if (o !== n) expect(meet(c, d), `the ${n} and the ${o} ${on}`).toBe(false);
      }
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
