import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { invoke } from "@tauri-apps/api/core";
import { afterEach, describe, expect, it, vi } from "vitest";
import fixture from "./wire.fixture.json";
import { MAX_PIXEL_RATIO, pixelRatio } from "./stage";
import { HANDSHAKE_CMD, RENDERER_CMD, drawnWith, sendRenderer } from "./status";
import {
  LOOPS,
  MAGENTA,
  PLAIN,
  REST_S,
  RENDER_GLOBAL,
  Rehearsal,
  describe as describeRender,
  loopedWork,
  parseRender,
  rendererLine,
  speakingMouth,
  type GlInfo,
  type Render,
} from "./render";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));

const here = path.dirname(fileURLToPath(import.meta.url));

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("how his page is drawn, for measuring it", () => {
  it("is drawn as ever with nothing set, and says what was set wrong", () => {
    expect(RENDER_GLOBAL).toBe(fixture.debug.renderGlobal);
    expect(PLAIN).toEqual({ fps: null, pixelRatio: null, antialias: true, wisps: true, loop: null, magenta: false, cloak: true });
    expect(Object.isFrozen(PLAIN)).toBe(true);
    for (const raw of [undefined, null, {}, { cloak: true }, { else: 1 }, { fps: null, loop: null }]) {
      expect(parseRender(raw), JSON.stringify(raw)).toEqual({ render: PLAIN, wrong: [] });
    }
    for (const raw of ["fps", 30, true, [1]]) {
      expect(parseRender(raw), JSON.stringify(raw)).toEqual({ render: PLAIN, wrong: ["diagnostics.render"] });
    }
    const all = { fps: 60, pixelRatio: 1.5, antialias: false, wisps: false, loop: "conjure", magenta: true, cloak: false };
    expect(parseRender(all)).toEqual({
      render: { fps: 60, pixelRatio: 1.5, antialias: false, wisps: false, loop: "conjure", magenta: true, cloak: false },
      wrong: [],
    });
    const bad = { fps: "30", pixelRatio: 3, antialias: "no", wisps: 0, loop: "dance", magenta: 1, cloak: "off" };
    expect(parseRender(bad)).toEqual({
      render: PLAIN,
      wrong: ["fps", "pixelRatio", "antialias", "wisps", "loop", "magenta", "cloak"],
    });
    // Each one's own.
    const r = parseRender({ fps: 15, antialias: false });
    expect(r.render).toEqual({ ...PLAIN, fps: 15, antialias: false });
    expect(parseRender({}).render, "a copy").not.toBe(PLAIN);
  });

  it("takes a frame rate from 10 to 60 and a pixel ratio from 0.5 to 2", () => {
    const fps = (v: unknown) => parseRender({ fps: v }).render.fps;
    expect([10, 15, 60].map(fps)).toEqual([10, 15, 60]);
    expect([9, 1, 0, 61, 30.5, -1, Number.NaN, Infinity].map(fps)).toEqual([null, null, null, null, null, null, null, null]);
    const ratio = (v: unknown) => parseRender({ pixelRatio: v }).render.pixelRatio;
    expect([0.5, 1, 1.25, 2].map(ratio)).toEqual([0.5, 1, 1.25, 2]);
    expect([0.49, 2.01, Number.NaN, "1"].map(ratio)).toEqual([null, null, null, null]);
  });

  it("loops a work that loops, his speaking or a hop, and nothing else", () => {
    expect(LOOPS).toEqual(["read", "write", "conjure", "speak", "hop"]);
    const loop = (v: unknown) => parseRender({ loop: v }).render.loop;
    expect(LOOPS.map(loop)).toEqual(LOOPS);
    expect(["listen", "watch", "snap", "bow", "READ", "", 1].map(loop)).toEqual([null, null, null, null, null, null, null]);
    const r = (loop: Render["loop"]): Render => ({ ...PLAIN, loop });
    expect([r("read"), r("conjure"), r("speak"), r("hop"), r(null)].map(loopedWork)).toEqual(["read", "conjure", null, null, null]);
  });

  it("says what is set in a few words", () => {
    expect(describeRender(PLAIN)).toBe("none");
    expect(describeRender({ fps: 30, pixelRatio: 1.5, antialias: false, wisps: false, loop: "hop", magenta: true, cloak: false }))
      .toBe("30 fps, pixel ratio at most 1.5, no antialiasing, no wisps, hop looped, magenta before a move, no cloak");
    expect(describeRender({ ...PLAIN, wisps: false })).toBe("no wisps");
  });

  it("moves his mouth four times a second as if he spoke, never quite shut", () => {
    expect(speakingMouth(0)).toBeCloseTo(0.5);
    expect(speakingMouth(1 / 16)).toBeCloseTo(0.9);
    expect(speakingMouth(3 / 16)).toBeCloseTo(0.1);
    expect(speakingMouth(1 / 16 + 0.25)).toBeCloseTo(0.9);
    for (let t = 0; t < 1; t += 0.01) {
      expect(speakingMouth(t)).toBeGreaterThan(0.09);
      expect(speakingMouth(t)).toBeLessThan(0.91);
    }
  });

  it("gives each looped hop a turn of its own, once he has been home and still a while", () => {
    const r = new Rehearsal();
    const step = 0.5;
    const turns: (string | null)[] = [];
    for (let i = 0; i < REST_S / step - 1; i++) turns.push(r.tick(step, false));
    expect(turns.every((t) => t === null), "none before the first").toBe(true);
    expect(r.tick(step, false)).toBe("rehearsal-1");
    expect(r.tick(step, true), "the same through the hop").toBe("rehearsal-1");
    expect(r.tick(REST_S - 0.1, false)).toBe("rehearsal-1");
    expect(r.tick(0.05, true), "busy again: the rest begins again").toBe("rehearsal-1");
    expect(r.tick(REST_S - 0.1, false)).toBe("rehearsal-1");
    expect(r.tick(Number.NaN, false), "a bad frame time is no time").toBe("rehearsal-1");
    expect(r.tick(-5, false)).toBe("rehearsal-1");
    expect(r.tick(0.1, false)).toBe("rehearsal-2");
    expect(r.tick(REST_S * 3, false), "one at a time").toBe("rehearsal-3");
  });

  it("caps the pixel ratio where it is told to, and at 2 where it isn't", () => {
    expect(MAX_PIXEL_RATIO).toBe(2);
    vi.stubGlobal("window", { devicePixelRatio: 2.5 });
    expect([pixelRatio(), pixelRatio(1.5), pixelRatio(0.5)]).toEqual([2, 1.5, 0.5]);
    vi.stubGlobal("window", { devicePixelRatio: 1.25 });
    expect([pixelRatio(), pixelRatio(1.5)]).toEqual([1.25, 1.25]);
    vi.stubGlobal("window", { devicePixelRatio: 0 });
    expect(pixelRatio(1.5)).toBe(1);
  });

  it("sends its line to the shell, and a refusal is only warned of", async () => {
    vi.mocked(invoke).mockResolvedValueOnce(undefined);
    await sendRenderer("ANGLE (Intel)");
    expect(vi.mocked(invoke)).toHaveBeenLastCalledWith(RENDERER_CMD, { line: "ANGLE (Intel)" });
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    vi.mocked(invoke).mockRejectedValueOnce("only Fritz's own window may do that");
    await expect(sendRenderer("x")).resolves.toBeUndefined();
    expect(warn).toHaveBeenCalledTimes(1);
  });

  it("tells the shell when there is no WebGL for him, and goes no further", async () => {
    vi.mocked(invoke).mockReset();
    vi.mocked(invoke).mockResolvedValue(undefined);
    const made = {};
    expect(drawnWith(3, () => made)).toBe(made);
    expect(vi.mocked(invoke)).not.toHaveBeenCalled();
    const why = new Error("Error creating WebGL context.");
    expect(() => drawnWith(3, () => { throw why; })).toThrow(why);
    expect(vi.mocked(invoke).mock.calls).toEqual([
      [RENDERER_CMD, { line: "none: Error creating WebGL context." }],
      [HANDSHAKE_CMD, { instance: 3, stage: "noGraphics" }],
    ]);
    // The shell gone meanwhile: still only that he can't be drawn.
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    vi.mocked(invoke).mockRejectedValue("gone");
    expect(() => drawnWith(3, () => { throw why; })).toThrow(why);
    await Promise.resolve();
  });

  it("writes one line on its renderer: which GPU, with what, and what was set", () => {
    const gl = (named: unknown, ext: boolean, attrs: WebGLContextAttributes | null, samples: unknown): GlInfo => ({
      RENDERER: 1,
      SAMPLES: 2,
      getParameter: (p: number) => (p === 1 ? "WebKit WebGL" : p === 2 ? samples : p === 9 ? named : undefined),
      getExtension: (name: string) => (ext && name === "WEBGL_debug_renderer_info" ? { UNMASKED_RENDERER_WEBGL: 9 } : null),
      getContextAttributes: () => attrs,
    });
    const attrs: WebGLContextAttributes = { antialias: true, alpha: true, premultipliedAlpha: true, powerPreference: "low-power" };
    expect(rendererLine(gl("ANGLE (Intel, Arc)", true, attrs, 4), 2, PLAIN)).toBe(
      "ANGLE (Intel, Arc); antialias true, 4 samples; alpha true, premultiplied true, low-power; pixel ratio 2; diagnostics.render: none");
    expect(rendererLine(gl("unused", false, { antialias: false }, Number.NaN), 1.333333, { ...PLAIN, antialias: false })).toBe(
      "WebKit WebGL; antialias false, 0 samples; alpha false, premultiplied false, default; pixel ratio 1.33; diagnostics.render: no antialiasing");
    expect(rendererLine(gl("", true, null, 0), 1.5, PLAIN)).toBe(
      "an unnamed renderer; no context attributes; pixel ratio 1.5; diagnostics.render: none");
    expect(rendererLine(gl("R", true, null, 0), 2, { ...PLAIN, fps: 30 }, ["loop", "pixelRatio"])).toBe(
      "R; no context attributes; pixel ratio 2; diagnostics.render: 30 fps; couldn't use loop, pixelRatio");
    expect(rendererLine(gl("R", true, null, 0), 2, PLAIN, [])).toBe("R; no context attributes; pixel ratio 2; diagnostics.render: none");
  });
});

describe("his page's use of it", () => {
  const main = readFileSync(path.join(here, "main.ts"), "utf8").replace(/\r\n/g, "\n");
  const of = (start: string, end: string) => {
    const at = main.indexOf(start);
    expect(at, start).toBeGreaterThanOrEqual(0);
    return main.slice(at, main.indexOf(end, at));
  };
  const tick = of("const loop = new PacedLoop((dt) => {", "\n}, FPS);");

  it("reads it once, before the renderer is made with its antialiasing", () => {
    const read = main.indexOf("const told = parseRender((window as unknown as Record<string, unknown>)[RENDER_GLOBAL]);");
    expect(read).toBeGreaterThan(0);
    expect(read).toBeLessThan(main.indexOf("const renderer = drawnWith(instance, () => new THREE.WebGLRenderer({"));
    expect(main.split("parseRender(").length - 1).toBe(1);
    expect(of("const renderer = drawnWith(instance, () => new THREE.WebGLRenderer({", "}));")).toContain("  antialias: render.antialias,\n");
    expect(main).toContain("if (told.wrong.length > 0) console.warn(");
    expect(main).toContain("const ratioCap = render.pixelRatio ?? MAX_PIXEL_RATIO;");
    expect(of("function fit(): void {", "\n}\n")).toContain(
      "  if (renderer.getPixelRatio() !== pixelRatio(ratioCap)) renderer.setPixelRatio(pixelRatio(ratioCap));");
    expect(main.split("pixelRatio()").length - 1, "never the uncapped one").toBe(0);
  });

  it("paints the frames a move might carry magenta, only when asked, and clear again after", () => {
    const at = tick.indexOf("  if (render.magenta) {\n    const pink = vanished && (render.cloak ? hop.leaving : hop.firstGone);\n" +
      "    renderer.setClearColor(pink ? MAGENTA : 0x000000, pink ? 1 : 0);\n  }\n  renderer.render(scene, camera);");
    expect(at).toBeGreaterThan(tick.indexOf("const vanished = dissolve?.vanished ?? false;"));
    expect(main).toContain("renderer.setClearColor(0x000000, 0);");
    expect(MAGENTA).toBe(0xff00ff);
  });

  it("gives looped hops their turns from the frame drawn, and logs its renderer once", () => {
    const rehearsed = tick.indexOf("  rehearsed = rehearsal?.tick(dt, hop.busy) ?? null;\n  hop.tick({");
    expect(rehearsed).toBeGreaterThan(tick.indexOf("hits.keep();"));
    expect(main.split("rehearsed = ").length - 1, "set in one place").toBe(1);
    expect(main).toContain('const rehearsal = render.loop === "hop" ? new Rehearsal() : null;');
    expect(main).toContain("const work = loopedWork(render);");
    const logged = main.split("void sendRenderer(rendererLine(renderer.getContext(), pixelRatio(ratioCap), render, told.wrong));");
    expect(logged.length - 1).toBe(1);
    expect(main.indexOf("void sendRenderer(")).toBeGreaterThan(main.indexOf("\n}, FPS);"));
    expect(main.indexOf("void sendRenderer(")).toBeLessThan(main.indexOf("function onStatus("));
  });
});
