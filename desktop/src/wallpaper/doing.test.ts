/**
 * The light near Fritz by what he is doing (plan 28, F5): the words for it,
 * the same to his page, the shell and the scene; its colours; and that it
 * comes slowly and then rests.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import { DOINGS, DOING_CMD, DOING_EVENT, TELL_DOING_CMD, doingArgs, doingOf, parseDoing } from "../shared/doing";
import { TURN_STATE_VALUES } from "../shared/protocol";
import { Aura, CHANGE_MS, atCore, changing, inRoom, tintOf, type Shape, type Tint } from "./doing";
import { Follow } from "./follow";
import { Overlay } from "./overlay";
import { feetOf } from "./study/shadow";
import { testPen } from "./study/testPen";

describe("what he is doing, in a word", () => {
  it("is the shell's word", () => {
    expect(DOINGS).toEqual(fixture.doings);
    expect([TELL_DOING_CMD, Object.keys(doingArgs("nothing"))]).toEqual([fixture.commands.avatarDoing.name, fixture.commands.avatarDoing.args]);
    expect([DOING_CMD, []]).toEqual([fixture.commands.wallpaperDoing.name, fixture.commands.wallpaperDoing.args]);
    expect(DOING_EVENT).toBe(fixture.events.wallpaperDoing);
    for (const d of DOINGS) expect(parseDoing(d)).toBe(d);
    for (const odd of ["idle", "", null, undefined, 1, true, ["speaking"], { doing: "speaking" }]) expect(parseDoing(odd)).toBeUndefined();
  });

  it("is his turn's, and his voice's after that", () => {
    const told = (aloud: boolean, ended = false): string[] => TURN_STATE_VALUES.map((phase) => doingOf({ phase, ended }, aloud));
    expect(TURN_STATE_VALUES).toEqual(["listening", "transcribing", "thinking", "speaking", "idle"]);
    expect(told(false)).toEqual(["listening", "thinking", "thinking", "speaking", "nothing"]);
    // He may think of the next while he says the last; but he hears nobody
    // out while he talks: asked, he is listening.
    expect(told(true)).toEqual(["listening", "speaking", "speaking", "speaking", "speaking"]);
    expect(told(false, true)).toEqual(Array(5).fill("nothing"));
    expect(told(true, true)).toEqual(Array(5).fill("speaking"));
  });
});

describe("the light's colours", () => {
  it("are three that can be told apart, with every accent, light or dark, and none while he does nothing", () => {
    for (const accent of ["brand", "abyssal", "ember"] as const) for (const light of [false, true]) {
      const tints = (["listening", "thinking", "speaking"] as const).map((d) => tintOf(d, accent, light));
      for (const [i, a] of tints.entries()) {
        expect(a.strength).toBeGreaterThan(0.1);
        for (const b of tints.slice(i + 1)) expect(Math.hypot(...a.colour.map((v, k) => v - b.colour[k]!)), `${accent} ${light}`).toBeGreaterThan(60);
      }
      expect(tintOf("nothing", accent, light).strength).toBe(0);
    }
  });

  it("come and go in their own colour, and pass one into the other", () => {
    const [blue, gold]: Tint[] = [{ colour: [0, 0, 200], strength: 0.2 }, { colour: [200, 200, 0], strength: 0.4 }];
    const none: Tint = { colour: [9, 9, 9], strength: 0 };
    expect(changing(none, blue!, 0.5)).toEqual({ colour: [0, 0, 200], strength: 0.1 });
    const going = changing(blue!, none, 0.75);
    expect([going.colour, going.strength.toFixed(6)]).toEqual([[0, 0, 200], "0.050000"]);
    const half = changing(blue!, gold!, 0.5);
    expect(half.colour).toEqual([100, 100, 100]);
    expect(half.strength).toBeCloseTo(0.3);
  });
});

describe("the light's shape", () => {
  const him = { x: 900, y: 700, size: 460 };
  const inside = ({ x, y, reach, paint }: Shape): { width: number; height: number; middle: number } => {
    const { pen, seen } = testPen();
    paint(pen, { colour: [200, 100, 50], strength: 0.3 });
    expect(seen.marks).toBe(1);
    for (const [v, low, high] of [[seen.left, x - reach, x], [seen.right, x, x + reach], [seen.top, y - reach, y], [seen.bottom, y, y + reach]] as const) {
      expect(v).toBeGreaterThanOrEqual(low - 1e-6);
      expect(v).toBeLessThanOrEqual(high + 1e-6);
    }
    return { width: seen.right - seen.left, height: seen.bottom - seen.top, middle: (seen.top + seen.bottom) / 2 };
  };

  it("is round his core in the plain scene, and a pool at his feet in a room", () => {
    const core = inside(atCore(him, 250));
    expect([core.width, core.height, core.middle]).toEqual([500, 500, 700]);
    const pool = inside(inRoom(him, 1));
    expect(pool.middle).toBeCloseTo(feetOf(him).y);
    expect(pool.width / pool.height).toBeGreaterThan(3);
  });

  it("is behind him where he stands on no floor", () => {
    const halo = inside(inRoom(him, 0));
    expect(halo.middle).toBeCloseTo(700);
    expect(halo.width).toBeCloseTo(halo.height);
  });
});

describe("the light", () => {
  let lively = true;
  let paints: { at: number; strength: number }[] = [];
  let aura: Aura;
  let him: Follow;
  let overlay: Overlay<CanvasRenderingContext2D>;
  const sheet = { width: 0, height: 0, style: { visibility: "hidden", width: "", height: "", transform: "" } };

  beforeEach(() => {
    vi.useFakeTimers({ toFake: ["performance"] });
    lively = true;
    paints = [];
    him = new Follow();
    him.set({ x: 900, y: 700, size: 460, shown: true });
    him.step(0, true);
    overlay = new Overlay(sheet, testPen().pen as CanvasRenderingContext2D);
    aura = new Aura({
      overlay, him, dpr: () => 1, lively: () => lively,
      tint: (d) => tintOf(d, "brand", false),
      shape: () => ({ x: him.x, y: him.y, reach: 100, paint: (_, t) => void paints.push({ at: performance.now(), strength: t.strength }) }),
    });
  });
  afterEach(() => vi.useRealTimers());

  /** The scene's timer for `ms`: the layer drawn whenever it is due. */
  const run = (ms: number): void => {
    const until = performance.now() + ms;
    for (let n = 0; ; n++) {
      if (n > 500) throw new Error("it never rests");
      const wait = Math.max(0, aura.layer.due() - performance.now(), n ? 1 : 0);
      if (performance.now() + wait > until) break;
      vi.advanceTimersByTime(wait);
      aura.layer.draw();
    }
    vi.advanceTimersByTime(until - performance.now());
  };

  it("comes over most of a second, never by a leap, and then draws nothing for as long as he goes on", () => {
    run(5000);
    expect([paints, aura.level(performance.now())]).toEqual([[], 0]);
    const from = performance.now();
    expect(aura.set("speaking")).toBe(true);
    expect(aura.set("speaking")).toBe(false);
    run(2000);
    const full = tintOf("speaking", "brand", false).strength;
    expect(paints.at(-1)!.strength).toBeCloseTo(full);
    // At a third of a second it isn't yet what it is to be.
    expect(paints.filter((p) => p.at - from <= 333).at(-1)!.strength).toBeLessThan(full / 2);
    const steps = paints.map((p, i) => p.strength - (paints[i - 1]?.strength ?? 0));
    expect(Math.min(...steps)).toBeGreaterThan(0);
    expect(Math.max(...steps)).toBeLessThan(full / 4);
    expect(paints.length).toBeLessThanOrEqual(CHANGE_MS / 100 + 1);
    expect(aura.level(performance.now())).toBe(1);
    paints = [];
    run(600_000);
    expect(paints).toEqual([]);
    expect(aura.layer.due()).toBe(Infinity);
  });

  it("takes ten steps over it however often the page looks", () => {
    aura.set("speaking");
    for (let i = 0; i < 200; i++) {
      if (aura.layer.due() <= performance.now()) aura.layer.draw();
      vi.advanceTimersByTime(7);
    }
    expect(paints.length).toBeGreaterThan(5);
    expect(paints.length).toBeLessThanOrEqual(CHANGE_MS / 100 + 1);
  });

  it("goes the same way, and gives its canvas back", () => {
    aura.set("thinking");
    run(2000);
    expect(overlay.side).toBeGreaterThan(0);
    paints = [];
    aura.set("nothing");
    run(400);
    expect(paints.length).toBeGreaterThan(1);
    expect(overlay.side).toBeGreaterThan(0);
    run(2000);
    expect([overlay.side, aura.level(performance.now()), aura.layer.due()]).toEqual([0, 0, Infinity]);
  });

  it("turns from where it had come to, when he turns to another thing halfway", () => {
    aura.set("listening");
    run(450);
    const level = aura.level(performance.now());
    expect(level).toBeCloseTo(0.5);
    aura.set("nothing");
    expect(aura.level(performance.now()), "nor do the flames leap").toBeCloseTo(level);
    paints = [];
    run(300);
    for (const p of paints) expect(p.strength).toBeLessThanOrEqual(level * tintOf("listening", "brand", false).strength + 1e-9);
    expect(paints.length).toBeGreaterThan(1);
    run(2000);
    expect(overlay.side).toBe(0);
  });

  it("goes with him, and fades as he does", () => {
    aura.set("speaking");
    run(2000);
    paints = [];
    him.set({ x: 1200, y: 700, size: 460, shown: true });
    for (let i = 0; i < 40; i++) {
      him.step(1 / 30, false);
      run(1000 / 30);
    }
    expect(paints.length).toBeGreaterThan(15);
    expect(paints.length).toBeLessThanOrEqual(41);
    him.set({ x: 1200, y: 700, size: 460, shown: false });
    him.step(0.4, false);
    run(200);
    expect(paints.at(-1)!.strength).toBeLessThan(0.2);
    him.step(0, true);
    run(100);
    expect(overlay.side).toBe(0);
    paints = [];
    run(60_000);
    expect(paints).toEqual([]);
  });

  it("keeps up with him where he is moved at once, as in his room", () => {
    him.close = true;
    aura.set("speaking");
    run(2000);
    paints = [];
    for (let i = 1; i <= 30; i++) {
      him.set({ x: 900 + 20 * i, y: 700, size: 460, shown: true });
      him.step(1 / 30, false);
      run(1000 / 30);
    }
    expect(paints.length).toBeGreaterThan(25);
    paints = [];
    run(60_000);
    expect(paints.length).toBeLessThan(2);
    expect(aura.layer.due()).toBe(Infinity);
  });

  it("isn't there while the scene is held still", () => {
    aura.set("speaking");
    run(2000);
    lively = false;
    run(10);
    expect([overlay.side, aura.layer.due()]).toEqual([0, Infinity]);
    // Told of another meanwhile, it is that once it goes on, whole at once if
    // that was a while ago.
    aura.set("thinking");
    run(5000);
    expect(overlay.side).toBe(0);
    lively = true;
    run(200);
    expect(paints.at(-1)!.strength).toBeCloseTo(tintOf("thinking", "brand", false).strength);
  });
});
