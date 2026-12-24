import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import type { Ink } from "./circle";
import { IN_S, OPEN, OUT_S, PEAK, PORTAL_EVENT, PORTAL_S, Portal, SPOTLIGHT_EVENT, drawPortal, parsePortal, ringAt } from "./portal";

const here = path.dirname(fileURLToPath(import.meta.url));
const AT = { x: 600, y: 300, size: 400 };
const INK: Ink = { line: "#111", lineStrong: "#222", glow: "#333", accent: "#7c5cff", dim: "#444" };

describe("the summoning ring", () => {
  it("is told by the shell's name for it, as the shell sends it", () => {
    expect(PORTAL_EVENT).toBe(fixture.events.wallpaperPortal);
    expect(SPOTLIGHT_EVENT).toBe(fixture.events.wallpaperSpotlight);
    expect(parsePortal(fixture.portalSample)).toEqual(fixture.portalSample);
  });

  it("takes only a place, in whole pixels, with a size", () => {
    for (const bad of [null, undefined, 3, "x", [1, 2, 3], {}, { ...AT, x: 1.5 }, { ...AT, y: "2" }, { ...AT, size: 0 },
      { ...AT, size: -4 }, { x: 1, y: 2 }, { ...AT, x: Number.NaN }, { ...AT, size: 2 ** 60 }]) {
      expect(parsePortal(bad), JSON.stringify(bad)).toBeUndefined();
    }
    expect(parsePortal({ ...AT, x: -20, extra: true })).toEqual({ ...AT, x: -20 });
  });

  it("flares where he will be, round his middle, opening a little, then fades", () => {
    const first = ringAt(AT, 0, 2)!;
    expect([first.x, first.y, first.alpha]).toEqual([300, 150, 0]);
    expect(first.r).toBeCloseTo(200 * OPEN[0]);
    const strongest = ringAt(AT, IN_S, 2)!;
    expect(strongest.alpha).toBeCloseTo(PEAK);
    expect(ringAt(AT, IN_S / 2, 2)!.alpha).toBeCloseTo(PEAK / 2);
    expect(ringAt(AT, PORTAL_S - OUT_S, 2)!.alpha).toBeCloseTo(PEAK);
    expect(ringAt(AT, PORTAL_S - OUT_S / 2, 2)!.alpha).toBeCloseTo(PEAK / 2);
    expect(ringAt(AT, PORTAL_S - 1e-6, 2)!.r).toBeCloseTo(200 * OPEN[1], 3);
    // Quickly at first, then slowly: three quarters open half way.
    expect(ringAt(AT, PORTAL_S / 2, 2)!.r).toBeCloseTo(200 * (OPEN[0] + (OPEN[1] - OPEN[0]) * 0.75));
    let r = 0;
    for (let t = 0; t < PORTAL_S; t += 0.05) {
      const ring = ringAt(AT, t, 1)!;
      expect(ring.r, `${t}`).toBeGreaterThanOrEqual(r);
      expect(ring.alpha).toBeLessThanOrEqual(PEAK);
      r = ring.r;
    }
    expect(ringAt(AT, PORTAL_S, 1)).toBeNull();
    expect(ringAt(AT, -0.1, 1)).toBeNull();
    expect(ringAt(AT, Number.NaN, 1)).toBeNull();
  });

  it("shows for its time from each flare, by the page's clock, at the page's scale", () => {
    const p = new Portal();
    expect(p.ring(1000)).toBeNull();
    p.setScale(1.5);
    p.flare(AT, 1000);
    expect(p.ring(1000)).toMatchObject({ x: 400, y: 200, alpha: 0 });
    expect(p.ring(1000 + IN_S * 1000)!.alpha).toBeCloseTo(PEAK);
    expect(p.ring(1000 + PORTAL_S * 1000 - 500)).not.toBeNull();
    p.flare({ x: 30, y: 60, size: 90 }, 2500);
    expect(p.ring(2500 + PORTAL_S * 1000 - 100), "a new one has its own time").toMatchObject({ x: 20, y: 40 });
    expect(p.ring(2500 + PORTAL_S * 1000)).toBeNull();
    expect(p.ring(2600), "gone for good").toBeNull();
    // Cut short (nothing drawn for hours): never back.
    p.flare(AT, 0);
    expect(p.ring(200)).not.toBeNull();
    expect(p.ring(3_600_000)).toBeNull();
    expect(p.ring(300)).toBeNull();
    p.setScale(0);
    p.flare(AT, 0);
    expect(p.ring(0)).toMatchObject({ x: 600, y: 300 });
    p.setScale(Number.NaN);
    expect(p.ring(0)).toMatchObject({ x: 600, y: 300 });
  });

  it("is drawn in the accent, and not at all while it can't be seen", () => {
    const calls: string[] = [];
    const c = new Proxy({} as Record<string, unknown>, {
      get: (_t, k: string) => (k in INK ? undefined : (...args: unknown[]) => void calls.push(`${k}(${args.length})`)),
      set: (_t, k: string, v: unknown) => {
        calls.push(`${k}=${String(v)}`);
        return true;
      },
    }) as unknown as CanvasRenderingContext2D;
    drawPortal(c, { x: 10, y: 20, r: 0, alpha: 0.5, turn: 0 }, INK);
    drawPortal(c, { x: 10, y: 20, r: 30, alpha: 0, turn: 0 }, INK);
    expect(calls).toEqual([]);
    drawPortal(c, { x: 10, y: 20, r: 30, alpha: 0.5, turn: 0 }, INK);
    expect(calls[0]).toBe("save(0)");
    expect(calls.at(-1)).toBe("restore(0)");
    expect(calls).toContain(`strokeStyle=${INK.accent}`);
    expect(calls).toContain("globalAlpha=0.5");
    expect(calls).toContain("arc(5)");
    expect(calls.filter((k) => k === "stroke(0)").length).toBe(3);
    const arc = vi.fn();
    drawPortal({ ...stub(), arc } as unknown as CanvasRenderingContext2D, { x: 10, y: 20, r: 30, alpha: 1, turn: 0 }, INK);
    expect(arc.mock.calls[0]).toEqual([10, 20, 30, 0, Math.PI * 2]);
  });

  it("flares on the page only while its scene may move, and keeps it running till it has gone", () => {
    const main = readFileSync(path.join(here, "main.ts"), "utf8").replace(/\r\n/g, "\n");
    // His hop's ring, and the tour's round a card (plan 20, T4), alike.
    for (const event of ["PORTAL_EVENT", "SPOTLIGHT_EVENT"]) {
      const at = main.indexOf(`me.listen<unknown>(${event}`);
      expect(at, event).toBeGreaterThan(0);
      const body = main.slice(at, main.indexOf("});", at));
      expect(body).toContain('const at = parsePortal(e.payload);\n    if (at === undefined || !run.lively) return;\n    portal.flare(at, performance.now());\n    run.stir();\n    loop.setFps(MOVING_FPS);');
    }
    // The scene resting, as he goes easy on the PC: it runs for the ring.
    expect(main).toContain("const stirring = (): boolean => follow.moving || portal.ring(performance.now()) !== null;\n");
    expect(main).toContain("}, loop, stirring);\n");
    expect(main).toContain("  const ring = looping ? portal.ring(performance.now()) : null;\n");
    expect(main).toContain("  if (ink && ring) {\n    const k = ink;\n    flare.draw(");
    expect(main).toContain("loop.setFps(follow.travelling || ring ? MOVING_FPS : SCENE_FPS);");
    expect(main).toContain("  follow.setScale(window.devicePixelRatio || 1);\n  portal.setScale(window.devicePixelRatio || 1);");
  });
});

/** A context that takes everything and draws nothing. */
function stub(): Record<string, unknown> {
  const none = () => undefined;
  return { save: none, restore: none, beginPath: none, stroke: none, moveTo: none, lineTo: none };
}
