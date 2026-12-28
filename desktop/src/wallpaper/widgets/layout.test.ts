import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { HEADROOM } from "../../avatar/framing";
import { WIDGET_NAMES } from "../../shared/protocol";
import { USUAL_PX } from "../../control/layoutEdit";
import { NODES, NODE_R, nodeAngles, nodeAt, openArc, radiusFor } from "../circle";
import { LARGE_PX, largeOnes, sizeOf } from "./measure";
import { CARDS_AT_FIRST } from "../../shared/settings";
import { DEFAULTS, LARGE_DEFAULTS, LARGE_FROM, MAX_SCALE, MIN_SCALE, WIDGETS, cardScale, cssPlace, firstPlaces, placeOf, savedLayout, uiScale, type WidgetName } from "./layout";

/** The default columns, top to bottom: the clock, the weather and his desk
 * down the first, the owner's agenda and inbox down the second. */
const COLUMNS: readonly (readonly WidgetName[])[] = [["clock", "weather", "desk"], ["agenda", "inbox"]];
/** With the three that wait to be asked for (plan 28, F14): where there is
 * the room, all under the inbox; on a shorter screen the omen under his desk. */
const LONGER: Readonly<Record<"short" | "tall", readonly (readonly WidgetName[])[]>> = {
  short: [["clock", "weather", "desk", "omen"], ["agenda", "inbox", "bells", "tyria"]],
  tall: [["clock", "weather", "desk"], ["agenda", "inbox", "bells", "tyria", "omen"]],
};
/** The cards there are at first. */
const FIVE = WIDGETS.filter((n) => CARDS_AT_FIRST[n]);

describe("the widgets laid out", () => {
  it("are the brain's widgets", () => {
    for (const name of WIDGETS) expect(WIDGET_NAMES).toContain(name);
  });

  it("sit in two columns at the left by default, apart, away from his corner", () => {
    expect(COLUMNS.flat().sort()).toEqual([...FIVE].sort());
    for (const [places, columns] of [[DEFAULTS, LONGER.short], [LARGE_DEFAULTS, LONGER.tall]] as const) {
      expect(columns.flat().sort()).toEqual([...WIDGETS].sort());
      for (const column of columns) {
        const ys = column.map((n) => places[n].y);
        expect([...ys].sort((a, b) => a - b)).toEqual(ys);
        for (const n of column) {
          expect(places[n].x, n).toBe(DEFAULTS[column[0]!].x);
          expect(places[n].scale, n).toBe(1);
        }
        for (let i = 1; i < ys.length; i++) expect(ys[i]! - ys[i - 1]!).toBeGreaterThanOrEqual(10);
      }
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

  it("leave room for the three that wait to be asked for: small, and large on 1920x1080 (plan 28, F14)", () => {
    const apart = (work: number, places: typeof DEFAULTS, columns: readonly (readonly WidgetName[])[], tall: (n: WidgetName) => number) => {
      for (const column of columns) for (const [i, n] of column.entries()) {
        const below = column[i + 1];
        const foot = (places[n].y * work) / 100 + tall(n);
        expect(foot, `the ${n} on ${work}`).toBeLessThanOrEqual(below ? (places[below].y * work) / 100 - 8 : work);
      }
    };
    const small = (n: WidgetName) => USUAL_PX[n].height;
    // On the shortest there is room for all but the omen, which starts over
    // his desk's foot; from 672 (1280x720) there is for it too.
    for (const work of [480, 569, 672, 720, 912]) apart(work, DEFAULTS, [work < 672 ? LONGER.short[0]!.slice(0, 3) : LONGER.short[0]!, LONGER.short[1]!], small);
    for (const work of [LARGE_FROM, 816, 917]) apart(work, LARGE_DEFAULTS, LONGER.tall, (n) => (FIVE.includes(n) ? LARGE_PX[n].height : small(n)));
    for (const work of [917, 921, 2000]) apart(work, LARGE_DEFAULTS, LONGER.tall, (n) => LARGE_PX[n].height);
  });

  it("leave room for each to be large on a taller one (plan 28, F8)", () => {
    for (const work of [LARGE_FROM, 720, 816, 917, 2000]) {
      for (const column of COLUMNS) {
        for (const [i, n] of column.entries()) {
          const foot = (LARGE_DEFAULTS[n].y * work) / 100 + LARGE_PX[n].height;
          const below = column[i + 1];
          expect(foot, `the ${n} on ${work}`).toBeLessThanOrEqual(below ? (LARGE_DEFAULTS[below].y * work) / 100 - 8 : work - 8);
        }
      }
    }
    // Which are which: by the height of the work area in a card's pixels, and
    // only where they may be spread.
    const first = (height: number, text: number, spread: boolean) => firstPlaces({ width: 1920, height }, 0, 1, height + 48, text, spread);
    expect(first(LARGE_FROM, 1, true)).toBe(LARGE_DEFAULTS);
    expect(first(LARGE_FROM - 1, 1, true)).toBe(DEFAULTS);
    expect(first(1032, 1, true)).toBe(LARGE_DEFAULTS);
    expect(first(1032, 1, false)).toBe(DEFAULTS);
    expect(first(816, 1.15, true)).toBe(LARGE_DEFAULTS);
    expect(first(816, 1.3, true)).toBe(DEFAULTS);
  });

  it("are the closer ones where two columns don't stand beside one another, so none starts over more than before (plan 28, F8)", () => {
    const over = (width: number, height: number, icons: number, text: number, spread: boolean): string[] => {
      const work = { x: 0, y: 0, width, height };
      const places = firstPlaces(work, icons, 1, height + 48, text, spread);
      const box = (n: WidgetName) => {
        const size = sizeOf(USUAL_PX[n], work, 1, height + 48, text)!;
        return { l: places[n].x, t: places[n].y, r: places[n].x + size.w, b: places[n].y + size.h };
      };
      return FIVE.flatMap((n, i) => FIVE.slice(i + 1).filter((m) => {
        const [a, b] = [box(n), box(m)];
        return a.l < b.r && b.l < a.r && a.t < b.b && b.t < a.b;
      }).map((m) => `${n} ${m}`));
    };
    for (const [width, height] of [[1080, 1872], [1200, 1872], [864, 1488], [1440, 2512], [1152, 2000], [1024, 720], [900, 1552]] as const) {
      for (const icons of [0, 76, 228]) for (const text of [1, 1.15, 1.3]) {
        const [now, before] = [over(width, height, icons, text, true), over(width, height, icons, text, false)];
        expect(now.filter((p) => !before.includes(p)), `${width}x${height}, ${icons} of icons, text ${text}`).toEqual([]);
      }
    }
    expect(firstPlaces({ width: 1080, height: 1872 }, 0, 1, 1920, 1, true)).toBe(DEFAULTS);
    expect(firstPlaces({ width: 1440, height: 2512 }, 0, 1, 1200, 1, true)).toBe(LARGE_DEFAULTS);
  });

  // By how many columns of icons, 76 CSS pixels each (Windows' usual).
  it.each([0, 1, 2, 3, 9, 40])("keep every card apart, on the screen, and clear of him and his circle on a landscape one 1280 CSS pixels wide or more, with %i columns of icons", (columns) => {
    // Monitors as the page sees them, in CSS pixels, a 48-pixel taskbar at
    // their foot: 1920x1080 at 150%, 125% and 100%; 1920x1200 at 125% and
    // 100%; 1280x800; 1366x768; a 2736x1824 laptop at its 200%; 1440x900;
    // 1600x900; 2560x1440 at 125% and 100%; an ultrawide 3440x1440; and
    // 3840x2160. Each card at its size, large where there is room, at the
    // monitor's scale; Fritz at his first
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
    // At each Text size, on the screens with room for the cards at it: at
    // 130% a card is 390 pixels wide.
    const at = ([[1, 1280], [1.15, 1368], [1.3, 1536]] as const).flatMap(([text, least]) =>
      screens.filter(([width]) => width >= least).map(([width, height]) => [width, height, text] as const));
    for (const [width, height, text] of at) {
      const on = `on ${width}x${height} at ${text}`;
      const work = height - 48;
      const scale = cardScale(height, text);
      const first = firstPlaces({ width, height: work }, columns * 76, 1, height, text, true);
      const large = largeOnes(WIDGETS, first, { x: 0, y: 0, width, height: work }, 1, height, text);
      if (work / scale >= LARGE_FROM) expect([...large], on).toEqual(work / scale >= 916 ? [...WIDGETS] : expect.arrayContaining([...FIVE]));
      const cards = WIDGETS.map((n): [WidgetName, Box] => {
        const [l, t] = [(first[n].x * width) / 100, (first[n].y * work) / 100];
        const px = (large.has(n) ? LARGE_PX : USUAL_PX)[n];
        return [n, { l, t, r: l + px.width * scale, b: t + px.height * scale }];
      });
      const [w, h] = [Math.min(width0, width - 2 * m), Math.min(height0, work - 2 * m)];
      const him: Box = { l: width - m - w, t: work - m - h, r: width - m, b: work - m };
      const core = { x: him.l + w / 2, y: him.t + Math.round(h * (HEADROOM + (1 - HEADROOM) / 2)), r: radiusFor(h) };
      const arc = openArc(core.x, core.y, core.r, width, height) ?? [-Math.PI, Math.PI];
      const nodes = nodeAngles(NODES.length, arc).map((a) => nodeAt(core, a));
      for (const [n, c] of cards) {
        expect(c.r <= width && c.b <= work, `the ${n} ${on}`).toBe(true);
        // One column of icons is clear on every such screen, two on all but
        // the three narrowest, three on those from 1440 across.
        if ((columns <= 1 && (text === 1 || width >= 1600)) || (text === 1 && ((columns === 2 && width > 1370) || (columns === 3 && width >= 1440)))) {
          expect(c.l, `the ${n} and the icons ${on}`).toBeGreaterThanOrEqual(columns * 76);
        }
        expect(meet(c, him), `the ${n} and him ${on}`).toBe(false);
        for (const p of nodes) {
          const node = { l: p.x - NODE_R, t: p.y - NODE_R, r: p.x + NODE_R, b: p.y + NODE_R };
          expect(meet(c, node), `the ${n} and a node ${on}`).toBe(false);
        }
        // But for the omen, which has none of its own on the shortest.
        const crowded = work / scale < 672;
        for (const [o, d] of cards) if (o !== n && !(crowded && (o === "omen" || n === "omen"))) expect(meet(c, d), `the ${n} and the ${o} ${on}`).toBe(false);
      }
    }
  });

  it("move across past the desktop's icons, no further, and no nearer him", () => {
    const x = (width: number, icons: number, dpr: number, height: number, text = 1) => {
      const first = firstPlaces({ width, height: height * 0.96 }, icons, dpr, height, text, true);
      return [first.clock.x, first.agenda.x];
    };
    // The owner's own: 3840x2400 at 200%, a column of icons 152 across, the
    // cards at 1.25: past them and 8 pixels of the card's own.
    expect(x(3840, 152, 2, 1200)).toEqual([4.5, 30]);
    // Four columns: the second column makes way too, by a card and a gap.
    expect(x(3840, 4 * 152, 2, 1200)).toEqual([16.4, 36.5]);
    // The whole of a column goes across, and nothing else changes.
    for (const [large, places] of [[true, LARGE_DEFAULTS], [false, DEFAULTS]] as const) {
      const moved = firstPlaces({ width: 3840, height: 2304 }, 4 * 152, 2, 1200, 1, large);
      for (const n of WIDGETS) {
        expect(moved[n]).toEqual({ ...places[n], x: LONGER[large ? "tall" : "short"][0]!.includes(n) ? 16.4 : 36.5 });
      }
    }
    // A narrow icon column, already clear: as they were.
    expect(x(3840, 60, 2, 1200)).toEqual([3, 30]);
    // As far as there is room, however many there are.
    expect(x(1920, 5000, 1, 1080)).toEqual(x(1920, 1920, 1, 1080));
    expect(x(1920, 5000, 1, 1080)[1]! * 19.2).toBeLessThanOrEqual(1920 - 894 * (1080 / 960));
    // Under 1280 across the second column stays, and the first goes as
    // near it as leaves the gap.
    expect(x(1200, 76, 1, 675)).toEqual([4.3, 30]);
    // No room for two columns and him: where they always were.
    expect(x(1093, 76, 1, 614)).toEqual([3, 30]);
    expect(x(1080, 76, 1, 1920)).toEqual([3, 30]);
    // No icons, or no screen.
    for (const none of [[1920, 0], [0, 76], [Number.NaN, 76], [1920, Number.NaN]] as const) {
      expect(firstPlaces({ width: none[0], height: 1032 }, none[1], 1, 1080, 1, false), String(none)).toBe(DEFAULTS);
    }
    expect(x(1920, 76, 0, 1080)).toEqual(x(1920, 76, 1, 1080));
    // Larger cards need more room between the columns, and he no more.
    expect(x(3840, 4 * 152, 2, 1200, 1.3)).toEqual([9.8, 35.9]);
    expect(x(1920, 5000, 1, 1080, 1.3)[1]! * 19.2).toBeLessThanOrEqual(1920 - (300 * 1.3 + 594) * (1080 / 960));
    expect(x(1920, 5000, 1, 1080, 1.3)[1]! * 19.2).toBeGreaterThan(1920 - (300 * 1.3 + 594) * (1080 / 960) - 2);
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
    const first = firstPlaces({ width: 3840, height: 2304 }, 152, 2, 1200, 1, true);
    expect(placeOf("weather", {}, first)).toEqual(first.weather);
    expect(placeOf("weather", { weather: { x: 1, y: 60, scale: 2 } }, first).x).toBe(1);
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
    // And Text size on top of it, even at its most.
    expect(cardScale(960, 1.15)).toBe(1.15);
    expect(cardScale(5000, 1.3)).toBeCloseTo(2.2 * 1.3, 9);
    expect(cssPlace({ x: 0, y: 0, scale: 2 }, { x: 0, y: 0, width: 1920, height: 1040 }, 1, 800, 1.3).scale).toBeCloseTo(2.6, 9);
  });

  it("go on the page in its own pixels, from the work area's corner", () => {
    // A 3840x2400 monitor at 150%, its taskbar 72 px at the bottom.
    const work = { x: 0, y: 0, width: 3840, height: 2328 };
    expect(cssPlace({ x: 50, y: 50, scale: 1 }, work, 1.5, 1600, 1)).toEqual({ left: 1280, top: 776, scale: 1600 / 960 });
    // A taskbar at the top: the corner is below it.
    const top = { x: 0, y: 48, width: 1920, height: 1032 };
    expect(cssPlace({ x: 0, y: 0, scale: 2 }, top, 1, 800, 1)).toEqual({ left: 0, top: 48, scale: 2 });
    expect(cssPlace({ x: 10, y: 10, scale: 1 }, top, 0, 800, 1).left).toBeCloseTo(192, 9);
  });
});
