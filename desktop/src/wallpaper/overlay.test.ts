import { describe, expect, it } from "vitest";
import { Overlay, STEP, patchAround, type Sheet } from "./overlay";

/** A canvas and its context that write down what is done to them. */
function fake(): { sheet: Sheet; ctx: Pick<CanvasRenderingContext2D, "setTransform" | "clearRect">; log: string[] } {
  const log: string[] = [];
  let [w, h] = [0, 0];
  const style = new Proxy({ visibility: "", width: "", height: "", transform: "" }, {
    set(t, k: string, v: string) {
      log.push(`${k}: ${v}`);
      return Reflect.set(t, k, v);
    },
  });
  return {
    log,
    sheet: {
      get width() { return w; },
      set width(v) { w = v; log.push(`w=${v}`); },
      get height() { return h; },
      set height(v) { h = v; log.push(`h=${v}`); },
      style,
    },
    ctx: {
      setTransform: (...a: unknown[]) => void log.push(`at(${a.join()})`),
      clearRect: (...a: unknown[]) => void log.push(`clear(${a.join()})`),
    } as Pick<CanvasRenderingContext2D, "setTransform" | "clearRect">,
  };
}

describe("where a small canvas goes", () => {
  it("holds all within its reach, on the page's own pixels, wherever it is and at any scale", () => {
    for (const dpr of [1, 1.25, 1.5, 2, 2.5]) {
      for (const [x, y, reach] of [[960, 600, 120], [0, 0, 409], [-30.7, 1200.3, 57.2], [33.33, 66.67, 0]] as const) {
        const p = patchAround(x, y, reach, dpr);
        const why = `${x},${y} ${reach} at ${dpr}`;
        for (const v of [p.left, p.top, p.side]) expect(Number.isInteger(v), why).toBe(true);
        expect(p.side % STEP, why).toBe(0);
        expect(p.left, why).toBeLessThanOrEqual((x - reach) * dpr);
        expect(p.top, why).toBeLessThanOrEqual((y - reach) * dpr);
        expect(p.left + p.side, why).toBeGreaterThanOrEqual((x + reach) * dpr);
        expect(p.top + p.side, why).toBeGreaterThanOrEqual((y + reach) * dpr);
        // And no more than it needs, but for the steps it grows by.
        expect(p.side, why).toBeLessThan(2 * reach * dpr + 2 + STEP);
      }
    }
    expect(patchAround(100, 100, 50, Number.NaN), "a bad scale counts as one").toEqual(patchAround(100, 100, 50, 1));
    expect(patchAround(100, 100, 50, 0)).toEqual(patchAround(100, 100, 50, 1));
    expect(patchAround(100, 100, -5, 1)).toEqual(patchAround(100, 100, 0, 1));
  });

  it("keeps its size while what it holds grows a little", () => {
    const sides = new Set(Array.from({ length: 30 }, (_, i) => patchAround(500, 500, 100 + i / 10, 2).side));
    expect(sides.size).toBeLessThanOrEqual(2);
  });
});

describe("a small canvas", () => {
  it("shows once it is drawn, in the page's own pixels", () => {
    const { sheet, ctx, log } = fake();
    const o = new Overlay(sheet, ctx);
    expect(o.side).toBe(0);
    o.draw(200, 100, 30, 2, () => void log.push("paint"));
    // 2 × 30 × 2 + 2 = 122: 128 pixels, from (400 − 64, 200 − 64).
    expect(log).toEqual([
      "w=128", "h=128", "width: 64px", "height: 64px", "transform: translate(168px, 68px)",
      "at(2,0,0,2,-336,-136)", "paint", "visibility: visible",
    ]);
    expect(o.side).toBe(128);
  });

  it("is cleared, and no more, where it stays; moved where it moves; made anew only for another size", () => {
    const { sheet, ctx, log } = fake();
    const o = new Overlay(sheet, ctx);
    const paint = (): void => void log.push("paint");
    o.draw(200, 100, 30, 2, paint);
    log.length = 0;
    o.draw(200, 100, 30, 2, paint);
    expect(log).toEqual(["at(1,0,0,1,0,0)", "clear(0,0,128,128)", "at(2,0,0,2,-336,-136)", "paint"]);
    log.length = 0;
    o.draw(210, 100, 30, 2, paint);
    expect(log).toEqual([
      "at(1,0,0,1,0,0)", "clear(0,0,128,128)", "transform: translate(178px, 68px)", "at(2,0,0,2,-356,-136)", "paint",
    ]);
    log.length = 0;
    o.draw(210, 100, 60, 2, paint);
    expect(log.slice(0, 2)).toEqual(["w=256", "h=256"]);
    expect(log).toContain("width: 128px");
    expect(log.at(-1)).toBe("paint");
    // The same pixels at another scale of the page's are another size on it.
    log.length = 0;
    o.draw(420, 200, 120, 1, paint);
    expect(log).toContain("width: 256px");
    expect(log).toContain("height: 256px");
    expect(log).toContain("transform: translate(292px, 72px)");
  });

  it("goes with what was on it, once, and comes back", () => {
    const { sheet, ctx, log } = fake();
    const o = new Overlay(sheet, ctx);
    o.clear();
    expect(log, "nothing to clear").toEqual([]);
    o.draw(200, 100, 30, 2, () => undefined);
    log.length = 0;
    o.clear();
    o.clear();
    expect(log).toEqual(["visibility: hidden", "w=0", "h=0"]);
    expect(o.side).toBe(0);
    log.length = 0;
    o.draw(200, 100, 30, 2, () => undefined);
    expect(log[0]).toBe("w=128");
    expect(log.at(-1)).toBe("visibility: visible");
  });

  it("is hidden while its context is lost, and is made anew once it is back", () => {
    const { sheet, ctx, log } = fake();
    const o = new Overlay(sheet, ctx);
    o.draw(200, 100, 30, 2, () => undefined);
    log.length = 0;
    o.setLost(true);
    expect(log, "never resized while it is lost").toEqual(["visibility: hidden"]);
    o.draw(200, 100, 30, 2, () => void log.push("paint"));
    expect(log).toEqual(["visibility: hidden"]);
    o.setLost(false);
    log.length = 0;
    o.draw(200, 100, 30, 2, () => void log.push("paint"));
    expect(log.slice(0, 2)).toEqual(["w=128", "h=128"]);
    expect(log.slice(-2)).toEqual(["paint", "visibility: visible"]);
  });

  it("draws nothing without a context", () => {
    const { sheet, log } = fake();
    const o = new Overlay(sheet, null);
    o.draw(200, 100, 30, 2, () => void log.push("paint"));
    expect(log).toEqual([]);
  });
});
