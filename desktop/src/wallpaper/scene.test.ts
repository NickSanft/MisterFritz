import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import { COVERED_CMD, COVERED_EVENT, SCENE_FPS, SceneRun, drawing, type Loop } from "./scene";

const here = path.dirname(fileURLToPath(import.meta.url));

class FakeLoop implements Loop {
  running = false;
  starts = 0;
  start(): void {
    if (!this.running) this.starts += 1;
    this.running = true;
  }
  stop(): void {
    this.running = false;
  }
}

function scene() {
  const loop = new FakeLoop();
  const painted: number[] = [];
  const run = new SceneRun((t) => void painted.push(t), loop);
  return { loop, painted, run };
}

describe("the study scene's wire", () => {
  it("is the shell's", () => {
    expect(COVERED_EVENT).toBe(fixture.events.wallpaperCovered);
    expect(COVERED_CMD).toBe(fixture.commands.wallpaperCovered.name);
    expect(fixture.commands.wallpaperCovered.args).toEqual([]);
  });

  it("is drawn slowly", () => {
    expect(SCENE_FPS).toBeGreaterThan(0);
    expect(SCENE_FPS).toBeLessThanOrEqual(15);
  });
});

describe("when the study scene draws", () => {
  it("runs while seen and moving, rests at functional, and stops when no one can see it", () => {
    expect(drawing(true, false, 0.6)).toBe("loop");
    expect(drawing(true, false, 1)).toBe("loop");
    expect(drawing(true, false, 0)).toBe("still");
    expect(drawing(false, false, 1)).toBe("none");
    expect(drawing(true, true, 1)).toBe("none");
    expect(drawing(false, true, 0)).toBe("none");
    // Held still, it rests at any motion, where it can be seen.
    expect(drawing(true, false, 1, true)).toBe("still");
    expect(drawing(true, false, 0, true)).toBe("still");
    expect(drawing(true, true, 1, true)).toBe("none");
    expect(drawing(false, false, 1, true)).toBe("none");
  });

  it("draws nothing before the first theme", () => {
    const { loop, painted, run } = scene();
    run.setDisplay(true);
    run.setCovered(false);
    run.redraw();
    expect(loop.running).toBe(false);
    expect(painted).toEqual([]);
    expect(run.now).toBe("none");
    run.setTheme(0.6);
    expect(loop.running).toBe(true);
    expect(painted).toEqual([0]);
  });

  it("stops while its monitor is covered and picks up where it was", () => {
    const { loop, painted, run } = scene();
    run.setTheme(1);
    run.tick(0.1);
    run.tick(0.1);
    run.setCovered(true);
    expect(loop.running).toBe(false);
    const before = painted.length;
    run.redraw();
    expect(painted.length, "nothing drawn while covered").toBe(before);
    run.setCovered(false);
    expect(loop.running).toBe(true);
    expect(loop.starts).toBe(2);
    run.tick(0.1);
    expect(run.time).toBeCloseTo(0.3, 9);
  });

  it("stops while the display is off, whatever else changes", () => {
    const { loop, run } = scene();
    run.setTheme(1);
    run.setDisplay(false);
    expect(loop.running).toBe(false);
    run.setCovered(false);
    run.setTheme(0.6);
    expect(loop.running, "no event restarts it while the display is off").toBe(false);
    run.setDisplay(true);
    expect(loop.running).toBe(true);
    run.setCovered(true);
    run.setDisplay(true);
    expect(loop.running, "the display back, the monitor still covered").toBe(false);
  });

  it("moves at the owner's motion: slower at ambient than rich", () => {
    const rich = scene();
    rich.run.setTheme(1);
    const ambient = scene();
    ambient.run.setTheme(0.6);
    for (let i = 0; i < 10; i++) {
      rich.run.tick(0.1);
      ambient.run.tick(0.1);
    }
    expect(rich.run.time).toBeCloseTo(1, 9);
    expect(ambient.run.time).toBeCloseTo(0.6, 9);
  });

  it("rests as one still frame at functional, drawn when it is seen again or resized", () => {
    const { loop, painted, run } = scene();
    run.setTheme(1);
    run.tick(0.5);
    run.setTheme(0);
    expect(loop.running).toBe(false);
    expect(painted.at(-1), "the frame it got to").toBeCloseTo(0.5, 9);
    run.tick(0.5); // a stray frame doesn't move it
    expect(run.time).toBeCloseTo(0.5, 9);
    const n = painted.length;
    run.redraw();
    expect(painted.length).toBe(n + 1);
    run.setCovered(true);
    expect(painted.length, "the frame kept under the cover").toBe(n + 2);
    run.redraw();
    expect(painted.length, "not while covered").toBe(n + 2);
    run.setCovered(false);
    expect(painted.length, "drawn again when uncovered").toBe(n + 3);
    expect(loop.running).toBe(false);
  });

  it("tells the painter the real time a frame took, and none for one out of turn", () => {
    const loop = new FakeLoop();
    const seen: [number, number][] = [];
    const run = new SceneRun((t, dt) => void seen.push([t, dt]), loop);
    run.setTheme(0.6);
    run.tick(0.1);
    run.redraw();
    run.tick(Number.NaN);
    expect(seen.map(([, dt]) => dt)).toEqual([0, 0.1, 0, 0]);
    expect(seen[1]![0]).toBeCloseTo(0.06, 9);
    expect(seen[3]![0]).toBeCloseTo(0.06, 9);
  });

  it("paints the kept frame when his place changes under a cover", () => {
    const { loop, painted, run } = scene();
    run.setTheme(1);
    run.setCovered(true);
    const n = painted.length;
    run.redraw();
    expect(painted.length, "a redraw draws nothing while covered").toBe(n);
    expect(run.placed()).toBe("covered");
    expect(painted.length).toBe(n + 1);
    expect(loop.running, "the loop stays stopped").toBe(false);
  });

  it("paints it once the display is back, if it changed while the display was off", () => {
    const { painted, run } = scene();
    run.setTheme(1);
    run.setCovered(true);
    run.setDisplay(false);
    const n = painted.length;
    expect(run.placed()).toBe("covered");
    expect(painted.length, "not with the display off").toBe(n);
    run.setDisplay(true);
    expect(painted.length, "once it is back, still covered").toBe(n + 1);
    run.setDisplay(true);
    expect(painted.length, "and only once").toBe(n + 1);
  });

  /** Windows can go dark by itself behind a game or the lock screen, and
   * *Same as Windows* with it: the cards change by their CSS, the canvas
   * only if it is drawn (plan 22, R35). */
  it("paints the kept frame in a new theme's colours under a cover, or owes it to the display", () => {
    const { loop, painted, run } = scene();
    run.setTheme(1);
    run.setCovered(true);
    const n = painted.length;
    run.setTheme(1);
    expect(painted.length).toBe(n + 1);
    expect(loop.running, "the loop stays stopped").toBe(false);
    run.setDisplay(false);
    run.setTheme(0);
    expect(painted.length, "not with the display off").toBe(n + 1);
    run.setDisplay(true);
    expect(painted.length, "once it is back").toBe(n + 2);
    run.setCovered(false);
    const seen = painted.length;
    run.setTheme(0);
    expect(painted.length, "in the open, a still scene's one frame").toBe(seen + 1);
  });

  it("paints none before the first theme, and leaves an uncovered scene to its loop", () => {
    const { painted, run } = scene();
    run.setCovered(true);
    expect(run.placed()).toBe("covered");
    expect(painted).toEqual([]);
    run.setTheme(1);
    expect(painted, "the frame kept, now that it has its colours").toHaveLength(1);
    run.setCovered(false);
    const n = painted.length;
    expect(run.placed()).toBe("loop");
    expect(painted.length, "the loop draws it").toBe(n);
    run.setTheme(0);
    expect(run.placed()).toBe("still");
    run.setDisplay(false);
    expect(run.placed()).toBe("none");
  });

  it("forgets a missed change once uncovered", () => {
    const { painted, run } = scene();
    run.setTheme(0);
    run.setCovered(true);
    run.setDisplay(false);
    run.placed();
    run.setCovered(false);
    const n = painted.length;
    run.setDisplay(true);
    expect(painted.length, "the still frame, once: nothing owed").toBe(n + 1);
  });

  it("draws the frame it keeps as the cover comes, a fade on its way put in place", () => {
    const { loop, painted, run } = scene();
    run.setTheme(1);
    run.tick(0.1);
    const n = painted.length;
    run.setCovered(true);
    expect(painted.length).toBe(n + 1);
    expect(loop.running).toBe(false);
    run.setCovered(true);
    expect(painted.length, "once for the cover, not for each word of it").toBe(n + 1);
    // The cover coming while the display is off is owed.
    const dark = scene();
    dark.run.setTheme(1);
    dark.run.setDisplay(false);
    const m = dark.painted.length;
    dark.run.setCovered(true);
    expect(dark.painted.length).toBe(m);
    dark.run.setDisplay(true);
    expect(dark.painted.length).toBe(m + 1);
  });

  it("rests while he is to go easy on the PC, where it is, and goes on from there", () => {
    const { loop, painted, run } = scene();
    run.setTheme(1);
    run.tick(0.1);
    const n = painted.length;
    run.setEasy(true);
    expect([loop.running, run.now, run.lively]).toEqual([false, "still", true]);
    expect(painted.length, "at rest, as things are").toBe(n + 1);
    run.setEasy(true);
    expect(painted.length, "said again").toBe(n + 1);
    run.redraw();
    expect(painted.length, "and drawn as something changes").toBe(n + 2);
    // A cover, the display and a theme leave it resting.
    run.setCovered(true);
    expect([run.now, run.lively]).toEqual(["none", false]);
    run.setCovered(false);
    run.setDisplay(false);
    expect([run.now, run.lively]).toEqual(["none", false]);
    run.setDisplay(true);
    run.setTheme(0.6);
    expect([loop.running, run.now]).toEqual([false, "still"]);
    run.setEasy(false);
    expect([loop.running, run.now]).toEqual([true, "loop"]);
    expect(run.time).toBeCloseTo(0.1, 9);
    // It may begin so, before there is a theme.
    const late = scene();
    late.run.setEasy(true);
    expect([late.painted.length, late.run.now, late.run.lively]).toEqual([0, "none", false]);
    late.run.setTheme(1);
    expect([late.loop.running, late.painted.length]).toEqual([false, 1]);
    // At functional nothing moves, easy or not.
    late.run.setTheme(0);
    late.run.setEasy(false);
    expect([late.run.now, late.run.lively]).toEqual(["still", false]);
  });

  it("runs, resting so, until what set out has got there", () => {
    const loop = new FakeLoop();
    const painted: number[] = [];
    let stirring = false;
    const run = new SceneRun((_, dt) => void painted.push(dt), loop, () => stirring);
    run.setTheme(1);
    run.setEasy(true);
    // The ring flares, or he has moved.
    for (const begin of [() => run.stir(), () => expect(run.placed()).toBe("loop")]) {
      run.stir();
      expect(loop.running, "nothing has set out").toBe(false);
      expect(run.placed()).toBe("still");
      stirring = true;
      begin();
      expect(loop.running).toBe(true);
      painted.length = 0;
      run.tick(0.1);
      run.tick(0.1);
      expect(loop.running).toBe(true);
      stirring = false;
      run.tick(0.1);
      expect(loop.running, "it has got there").toBe(false);
      expect(painted, "and one more, at rest").toEqual([0.1, 0.1, 0.1, 0]);
    }
    // Under way as he is told to go easy: not left there.
    run.setEasy(false);
    stirring = true;
    run.setEasy(true);
    expect(loop.running).toBe(true);
    // Never where nobody can see it.
    run.setCovered(true);
    run.stir();
    expect(loop.running).toBe(false);
    expect(run.placed()).toBe("covered");
    expect(loop.running).toBe(false);
    run.setCovered(false);
    expect(loop.running, "seen again, it goes on").toBe(true);
    stirring = false;
    run.tick(0.1);
    expect(loop.running).toBe(false);
  });

  it("has no spark run along a thread for as long as a ring alone", () => {
    const main = readFileSync(path.join(here, "main.ts"), "utf8").replace(/\r\n/g, "\n");
    expect(main).toContain("spark: looping && !easy ? t / SPARK_S : null,");
  });

  it("is told by the page whenever his place comes", () => {
    const main = readFileSync(path.join(here, "main.ts"), "utf8").replace(/\r\n/g, "\n");
    const at = main.indexOf("me.listen<unknown>(FRITZ_EVENT");
    const body = main.slice(at, main.indexOf("});", at));
    // Under a cover, only once he has stayed put: he can be dragged about on
    // a maximised window, and each move would draw what nobody sees.
    expect(body).toContain("if (covered) {\n      keepSoon();\n      return;\n    }\n    const now = run.placed();");
    expect(body.indexOf("follow.set(place);")).toBeLessThan(body.indexOf("keepSoon();"));
    const soon = main.slice(main.indexOf("function keepSoon(): void {"), main.indexOf("}, SETTLED_MS);"));
    for (const step of ["if (settling !== null) clearTimeout(settling);", "settling = null;", "if (!covered) return;", "snapNext = true;", "run.placed();"]) {
      expect(soon, step).toContain(step);
    }
    expect(soon.indexOf("if (!covered) return;")).toBeLessThan(soon.indexOf("run.placed();"));
    expect(main).toContain("const SETTLED_MS = 300;");
    // A thread gone stale, a card moved or a node gone, likewise: he stands
    // in the open on a maximised window, so his circle is there to be seen
    // the moment it goes.
    expect(main).toContain("function redrawSoon(): void {\n  if (covered) {\n    keepSoon();\n    return;\n  }\n");
    expect(main).toContain("staleTimer = setTimeout(redrawSoon, delayOf(left + 50));");
    // And what a page that starts under one asks for.
    expect(main).toContain("  if (place !== undefined) {\n    follow.set(place);\n    drawAgain();\n  }");
    expect(main).toContain("  if (screen !== undefined) widgets.setScreen(screen);\n  drawAgain();");
    expect(main.match(/run\.redraw\(\)/g), "only where nothing is covered").toHaveLength(2);
    const cover = main.slice(main.indexOf("me.listen<unknown>(COVERED_EVENT"));
    expect(cover.slice(0, cover.indexOf("});"))).toContain("if (covered !== e.payload) snapNext = true;");
  });

  it("ignores a bad frame time and a bad factor", () => {
    const { run } = scene();
    run.setTheme(Number.NaN);
    expect(run.now).toBe("still");
    run.setTheme(1);
    run.tick(Number.NaN);
    run.tick(-1);
    run.tick(Number.POSITIVE_INFINITY);
    expect(run.time).toBe(0);
    run.setTheme(-3);
    expect(run.now).toBe("still");
  });
});
