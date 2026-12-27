/**
 * The study scene's page itself, main.ts, run whole with a stand-in shell and
 * canvases that only note what is drawn on them: when it draws, and how much
 * of the screen that changes, which is what the scene costs (plan 28, F1).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import wire from "../avatar/wire.fixture.json";
import protocol from "../shared/protocol.fixtures.json";
import { radiusFor, spinWait } from "./circle";

const shell = vi.hoisted(() => ({
  answers: new Map<string, unknown>(),
  heard: new Map<string, ((e: { payload: unknown }) => void)[]>(),
  /** What it listens to as any window would. */
  plain: new Map<string, ((e: { payload: unknown }) => void)[]>(),
}));
const { answers, heard, plain } = shell;
vi.mock("@tauri-apps/api/core", () => ({
  invoke: async (cmd: string) => {
    if (!shell.answers.has(cmd)) throw new Error(`no answer for ${cmd}`);
    return shell.answers.get(cmd);
  },
}));
const listen = vi.hoisted(() => (all: boolean) => async (event: string, cb: (e: { payload: unknown }) => void) => {
  for (const by of all ? [shell.heard, shell.plain] : [shell.heard]) by.set(event, [...(by.get(event) ?? []), cb]);
  return () => undefined;
});
vi.mock("@tauri-apps/api/event", () => ({ listen: listen(true) }));
vi.mock("@tauri-apps/api/webviewWindow", () => ({ getCurrentWebviewWindow: () => ({ listen: listen(false) }) }));

/** The shell tells this page, or every page. */
const say = (event: string, payload: unknown): void => heard.get(event)?.forEach((cb) => cb({ payload }));
/** The shell tells another window alone: Tauri has a plain listen hear that
 * as well, and a window's own not. */
const sayElsewhere = (event: string, payload: unknown): void => plain.get(event)?.forEach((cb) => cb({ payload }));

/** The owner's screen, in CSS pixels, two of the canvas's to one. */
const [WIDE, HIGH, DPR] = [1886, 1103, 2];
/** Fritz as he first stands: 460 tall, bottom right. */
const HIM = { x: 1650 * DPR, y: 860 * DPR, size: 460 * DPR, shown: true };

interface Box {
  left: number;
  top: number;
  right: number;
  bottom: number;
}
/** What was drawn: when, on which canvas, and where on the page. */
let work: { at: number; id: string; box: Box }[] = [];

const boxOf = (c: HTMLCanvasElement): Box => {
  if (c.id === "backdrop") return { left: 0, top: 0, right: WIDE, bottom: HIGH };
  const [, left = "0", top = "0"] = /translate\(([-\d.]+)px, ([-\d.]+)px\)/.exec(c.style.transform) ?? [];
  return { left: +left, top: +top, right: +left + c.width / DPR, bottom: +top + c.height / DPR };
};

/** A context that draws nothing, and notes that it was drawn on. */
function pretend(c: HTMLCanvasElement): CanvasRenderingContext2D {
  const DRAWS = new Set(["fill", "stroke", "fillRect", "clearRect"]);
  return new Proxy({} as Record<string, unknown>, {
    get: (own, k: string) => {
      if (k in own) return own[k];
      if (k === "createRadialGradient") return () => ({ addColorStop() {} });
      if (k === "createPattern") return () => ({ setTransform() {} });
      return () => {
        if (DRAWS.has(k)) work.push({ at: performance.now(), id: c.id, box: boxOf(c) });
      };
    },
    set: (own, k: string, v) => {
      own[k] = v;
      return true;
    },
  }) as unknown as CanvasRenderingContext2D;
}

/** The frames in `seen`: what each changed of the screen, as Chromium counts
 * it (one box round all of it), and on which canvases. */
function framesOf(seen: typeof work): { at: number; ids: string[]; pixels: number }[] {
  const frames = new Map<number, typeof work>();
  for (const w of seen) frames.set(w.at, [...(frames.get(w.at) ?? []), w]);
  return [...frames].map(([at, all]) => {
    const side = (k: keyof Box, pick: (...n: number[]) => number): number => pick(...all.map((w) => w.box[k]));
    const wide = Math.min(WIDE, side("right", Math.max)) - Math.max(0, side("left", Math.min));
    const high = Math.min(HIGH, side("bottom", Math.max)) - Math.max(0, side("top", Math.min));
    return { at, ids: [...new Set(all.map((w) => w.id))].sort(), pixels: Math.max(0, wide) * Math.max(0, high) * DPR ** 2 };
  });
}

/** What the scene costs over `seconds`: frames, and megapixels changed, a
 * second. */
async function cost(seconds: number): Promise<{ frames: number; megapixels: number; ids: Map<string, number> }> {
  work = [];
  await vi.advanceTimersByTimeAsync(seconds * 1000);
  const frames = framesOf(work);
  const ids = new Map<string, number>();
  for (const f of frames) for (const id of f.ids) ids.set(id, (ids.get(id) ?? 0) + 1);
  return { frames: frames.length / seconds, megapixels: frames.reduce((n, f) => n + f.pixels, 0) / 1e6 / seconds, ids };
}

const settings = (motion: number) => ({ theme: { ...wire.themeDefaults, theme: "dark", motion } });

/** The page, started, with his widgets fresh and him on it unless `him` is
 * null. */
async function open(motion: number, him: unknown = HIM): Promise<void> {
  answers.set("get_settings", settings(motion));
  answers.set("wallpaper_fritz", him);
  await import("./main");
  await vi.advanceTimersByTimeAsync(500);
}

beforeEach(() => {
  vi.resetModules();
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "Date", "performance"], now: new Date("2026-12-27T21:41:07Z") });
  heard.clear();
  plain.clear();
  answers.clear();
  work = [];
  document.body.innerHTML = ["backdrop", "circle", "spark", "ring"].map((id) => `<canvas id="${id}" width="0" height="0"></canvas>`).join("") + '<div id="widgets"></div>';
  Object.assign(window, { innerWidth: WIDE, innerHeight: HIGH, devicePixelRatio: DPR });
  const add = window.addEventListener.bind(window);
  vi.spyOn(window, "addEventListener").mockImplementation((event: string, cb: unknown) => {
    put.push([event, cb as EventListener]);
    add(event, cb as EventListener);
  });
  vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
  vi.stubGlobal("Path2D", class {});
  vi.stubGlobal("DOMMatrix", class { scale() { return this; } });
  vi.stubGlobal("ImageData", class {});
  const made = new Map<HTMLCanvasElement, CanvasRenderingContext2D>();
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockImplementation(function (this: HTMLCanvasElement) {
    if (!made.has(this)) made.set(this, pretend(this));
    return made.get(this) as never;
  });
  vi.spyOn(window, "getComputedStyle").mockReturnValue({ getPropertyValue: () => "rgba(1, 2, 3, 0.5)" } as never);
  answers.set("power_display", true);
  answers.set("power_easy", false);
  answers.set("wallpaper_covered", false);
  answers.set("companion_status", { ...wire.companionStatusSamples.hearing });
  const payload = (name: string): unknown => protocol.widgets.valid.find((w) => w.name === name)!.payload;
  answers.set("widgets_now", ["clock", "weather", "desk", "agenda", "inbox"].map((name) => ({ name, payload: payload(name), ttlS: 0, ageMs: 0 })));
  answers.set("wallpaper_screen", null);
});

/** What a page put on the window, which outlives it: taken off again. */
const put: [string, EventListener][] = [];

afterEach(() => {
  for (const [event, cb] of put.splice(0)) window.removeEventListener(event, cb);
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const place = (x: number, y: number, shown = true): unknown => ({ ...HIM, x: x * DPR, y: y * DPR, shown });
const canvasOf = (id: string): HTMLCanvasElement => document.getElementById(id) as HTMLCanvasElement;
/** What is drawn over the next `ms`. */
async function over(ms: number): Promise<ReturnType<typeof framesOf>> {
  work = [];
  await vi.advanceTimersByTimeAsync(ms);
  return framesOf(work);
}

/** What the page cost until plan 28, counted by this same test (his first
 * size, 3772 by 2206 pixels): ten frames a second, and this many megapixels
 * changed in one, by the motion level. The scene keeps to half of it,
 * whatever is put on it; round a larger Fritz the ticks have further to go,
 * so it draws more often, and keeps to half the pixels. */
const WAS = { frames: 10, megapixels: { 1: 13.2, 0.6: 12.6 } } as const;

describe("what the scene costs", () => {
  it.each([1, 0.6] as const)("is under half of what it was, at motion %d", async (motion) => {
    await open(motion);
    const now = await cost(300);
    expect(now.frames).toBeLessThan(WAS.frames / 2);
    expect(now.megapixels).toBeLessThan(WAS.megapixels[motion] / 2);
    // And all of it still goes: the ticks, the spark, and the light by the minute.
    expect(now.ids.get("circle")! / 300).toBeGreaterThan(1);
    expect(now.ids.get("spark")! / 300).toBeGreaterThan(1);
    expect(now.ids.get("backdrop")).toBe(5);
  });

  it("is under half of what it was round a Fritz twice the size, too", async () => {
    await open(1, { ...HIM, x: 950 * DPR, y: 560 * DPR, size: 920 * DPR });
    const now = await cost(300);
    const one = (await over(20_000)).find((f) => `${f.ids}` === "circle")!;
    expect(now.megapixels).toBeLessThan((WAS.frames * one.pixels) / 1e6 / 2);
  });

  it("is one light a minute on a monitor he isn't on", async () => {
    await open(1, null);
    const now = await cost(300);
    expect([...now.ids]).toEqual([["backdrop", 5]]);
    expect(now.frames * 300).toBe(5);
  });

  it("is one light a minute once he has gone from it, and nothing of him is left", async () => {
    await open(1);
    await over(12_000);
    for (const id of ["circle", "spark"]) expect(canvasOf(id).width, id).toBeGreaterThan(0);
    say("wallpaper:fritz", place(1650, 860, false));
    await over(5000);
    for (const id of ["circle", "spark"]) expect([id, canvasOf(id).width, canvasOf(id).style.visibility]).toEqual([id, 0, "hidden"]);
    expect([...(await cost(300)).ids]).toEqual([["backdrop", 5]]);
  });

  it("is nothing under a cover, with the display off, and before its colours come", async () => {
    await open(1);
    say("wallpaper:covered", true);
    await over(1000);
    // But for the frame it keeps, true to the hour.
    const kept = await over(3_600_000);
    expect(kept.length).toBeGreaterThanOrEqual(5);
    expect(kept.length).toBeLessThanOrEqual(6);
    for (const f of kept) expect(f.ids).toEqual(["backdrop", "circle"]);
    say("power:display", false);
    expect(await over(3_600_000)).toEqual([]);
    say("wallpaper:covered", false);
    expect(await over(3_600_000)).toEqual([]);
    say("power:display", true);
    expect((await over(1000)).length).toBeGreaterThan(1);
  });
});

describe("the light", () => {
  it("is drawn with something that moves, a little before its minute, not in a frame of its own", async () => {
    await open(1);
    const lights = (await over(300_000)).filter((f) => f.ids.includes("backdrop"));
    expect(lights).toHaveLength(5);
    for (const f of lights) expect(f.ids.length, `${f.ids}`).toBeGreaterThan(1);
  });

  it("is drawn as the display comes on, whatever the page's clock says: it may have stood while the PC slept", async () => {
    await open(1);
    await over(9000);
    say("power:display", false);
    await over(3000);
    work = [];
    say("power:display", true);
    await vi.advanceTimersByTimeAsync(1);
    expect(framesOf(work)[0]?.ids).toContain("backdrop");
  });
});

/** The brain's clock, as the shell passes it on to every page each minute. */
const minute = (ttlS = 90): void => say("widget:seen", { ...(answers.get("widgets_now") as { name: string }[]).find((w) => w.name === "clock")!, ttlS });

describe("what comes of the brain's word", () => {
  it.each(["covered", "at rest", "without him"])("is no frame, while it changes nothing drawn: %s", async (how) => {
    await open(1, how === "without him" ? null : HIM);
    if (how === "covered") say("wallpaper:covered", true);
    else say("power:easy", true);
    await over(5000);
    const seen: ReturnType<typeof framesOf> = [];
    for (let i = 0; i < 60; i++) {
      minute();
      seen.push(...(await over(60_000)));
    }
    // Its own six in the hour.
    expect(seen).toHaveLength(6);
  });

  it.each(["covered", "at rest"])("is a thread gone dark once a widget isn't heard in its time, and lit as it is again: %s", async (how) => {
    await open(1);
    say(how === "covered" ? "wallpaper:covered" : "power:easy", true);
    await over(5000);
    for (let i = 0; i < 3; i++) {
      minute();
      expect(await over(60_000)).toEqual([]);
    }
    // Ninety seconds after the last.
    expect(await over(29_000)).toEqual([]);
    expect((await over(2000)).map((f) => f.ids.includes("circle"))).toEqual([true]);
    minute();
    expect((await over(2000)).map((f) => f.ids.includes("circle"))).toEqual([true]);
  });
});

describe("the scene at rest", () => {
  it.each(["motion at functional", "told to go easy"])("is one frame, and another every ten minutes: %s", async (why) => {
    await open(why.startsWith("motion") ? 0 : 1);
    if (why.startsWith("told")) say("power:easy", true);
    // Not till he has faded in.
    await over(5000);
    // No spark is left hanging on a thread.
    expect(canvasOf("spark").width).toBe(0);
    const day = await over(3_600_000);
    expect(day).toHaveLength(6);
    for (const f of day) expect(f.ids).toEqual(["backdrop", "circle"]);
    expect(day[1]!.at - day[0]!.at).toBeCloseTo(600_000, -3);
    // None with the display off, and no timer goes round for them.
    say("power:display", false);
    const set = vi.spyOn(window, "setTimeout");
    expect(await over(3_600_000)).toEqual([]);
    expect(set.mock.calls.length + vi.getTimerCount()).toBeLessThan(200);
  });

  it("hears what it is told itself, not what his page is: on battery he goes on as he was", async () => {
    await open(1);
    sayElsewhere("power:easy", true);
    expect((await over(10_000)).length).toBeGreaterThan(15);
    say("power:easy", true);
    await over(5000);
    // Somebody is back, and the PC still on battery: his page's news alone.
    sayElsewhere("power:easy", false);
    sayElsewhere("wallpaper:covered", true);
    sayElsewhere("wallpaper:fritz", place(300, 300));
    expect(await over(60_000)).toEqual([]);
  });

  it("goes on after a GPU reset in the middle of a ring, held still at the time", async () => {
    await open(1);
    say("power:easy", true);
    await over(5000);
    say("wallpaper:portal", { x: 200 * DPR, y: 200 * DPR, size: 300 * DPR });
    await over(300);
    canvasOf("backdrop").dispatchEvent(new Event("contextlost"));
    await over(10_000);
    canvasOf("backdrop").dispatchEvent(new Event("contextrestored"));
    await over(5000);
    say("power:easy", false);
    expect((await over(10_000)).length).toBeGreaterThan(15);
  });

  it("keeps the light under a cover within ten minutes of the hour, for the moment it goes", async () => {
    await open(1);
    say("wallpaper:covered", true);
    await over(5000);
    const lights = (seen: ReturnType<typeof framesOf>): number => seen.filter((f) => f.ids.includes("backdrop")).length;
    expect(lights(await over(26 * 60_000))).toBe(2);
    // Not with the display off, and then as it comes on.
    say("power:display", false);
    expect(await over(3_600_000)).toEqual([]);
    work = [];
    say("power:display", true);
    expect(lights(framesOf(work))).toBe(1);
    expect(lights(await over(26 * 60_000))).toBe(2);
  });

  it("goes on once it needn't go easy any more", async () => {
    await open(1);
    say("power:easy", true);
    await over(60_000);
    say("power:easy", false);
    expect((await over(10_000)).length).toBeGreaterThan(15);
  });

  it("flares its ring for him while it goes easy, and sends out no spark meanwhile", async () => {
    await open(1);
    await over(12_000);
    expect(canvasOf("spark").width).toBeGreaterThan(0);
    say("power:easy", true);
    await over(1000);
    say("wallpaper:portal", { x: 200 * DPR, y: 200 * DPR, size: 300 * DPR });
    const flare = await over(3000);
    expect(flare.filter((f) => f.ids.includes("ring")).length).toBeGreaterThan(20);
    expect(flare.some((f) => f.ids.includes("spark"))).toBe(false);
  });

  it("still sets its circle after him, and rests again", async () => {
    await open(1);
    say("power:easy", true);
    await over(1000);
    say("wallpaper:fritz", place(700, 500));
    expect((await over(500)).length).toBeGreaterThan(10);
    await over(5000);
    expect(await over(60_000)).toEqual([]);
  });
});

describe("what moves on the scene", () => {
  it("is his circle after him, thirty times a second, from where it was", async () => {
    await open(1, place(1650, 860));
    // A while since its last frame: it must not leap the time since.
    await over(20_300);
    const from = canvasOf("circle").style.transform;
    const x = (): number => +/translate\(([-\d.]+)px/.exec(canvasOf("circle").style.transform)![1]!;
    const was = x();
    say("wallpaper:fritz", place(1000, 860));
    await vi.advanceTimersByTimeAsync(1);
    expect(canvasOf("circle").style.transform).not.toBe(from);
    expect(was - x(), "of the 650 it is to go").toBeLessThan(230);
    const way = await over(1000);
    expect(way.length).toBeGreaterThanOrEqual(28);
    expect(way.length).toBeLessThanOrEqual(33);
    await over(3000);
    expect(was - x()).toBeCloseTo(650, 0);
    expect((await over(10_000)).length).toBeLessThan(100);
  });

  it("keeps to thirty a second though its timers are late, as the PC's are: his circle, and a ring", async () => {
    await open(1);
    await over(20_000);
    const set = window.setTimeout;
    vi.spyOn(window, "setTimeout").mockImplementation(((cb: () => void, ms = 0) => set(cb, ms > 1 ? ms + 12 : ms)) as never);
    say("wallpaper:fritz", place(300, 500));
    const rate = (seen: { at: number }[]): number => ((seen.length - 1) * 1000) / (seen[seen.length - 1]!.at - seen[0]!.at);
    const way = (await over(1000)).filter((f) => f.ids.includes("circle"));
    expect(way.length).toBeGreaterThan(20);
    expect(rate(way)).toBeGreaterThan(28);
    expect(rate(way)).toBeLessThan(32);
    await over(5000);
    say("wallpaper:portal", { x: 1500 * DPR, y: 200 * DPR, size: 300 * DPR });
    const flare = (await over(1000)).filter((f) => f.ids.includes("ring"));
    expect(flare.length).toBeGreaterThan(20);
    // A few of its frames give way to the ticks' and the spark's, far from it.
    expect(rate(flare)).toBeGreaterThan(23);
  });

  it("is one thing at a time, where drawing two would redraw all that is between them", async () => {
    await open(1);
    await over(11_000);
    // A ring on a card at the other end of the screen, a spark on its way.
    say("wallpaper:portal", { x: 200 * DPR, y: 200 * DPR, size: 300 * DPR });
    const flare = await over(1200);
    const rings = flare.filter((f) => f.ids.includes("ring"));
    expect(rings.length).toBeGreaterThan(20);
    for (const f of rings) expect(f.ids).toEqual(["ring"]);
    expect(flare.some((f) => f.ids.includes("circle"))).toBe(true);
    // Two frames are never so near that the screen would show them as one.
    for (const [i, f] of flare.entries()) if (i) expect(f.at - flare[i - 1]!.at).toBeGreaterThanOrEqual(20);
    await over(3000);
    expect(canvasOf("ring").width).toBe(0);
    expect((await over(3000)).some((f) => f.ids.includes("ring"))).toBe(false);
  });

  it.each([1, 0.6])("turns its circle as slowly as the motion level has it, at %d", async (motion) => {
    await open(motion);
    await over(5000);
    const due = (60 * motion) / spinWait(radiusFor(HIM.size / DPR));
    const drawn = (await cost(60)).ids.get("circle")!;
    // Some are drawn a little early, with the spark.
    expect(drawn / due).toBeGreaterThan(0.95);
    expect(drawn / due).toBeLessThan(1.35);
  });

  it("shows a thread go dark at once, and its spark with it", async () => {
    await open(1);
    await over(12_000);
    expect(canvasOf("spark").width).toBeGreaterThan(0);
    // At any moment of the ticks' own steps, half a second apart.
    for (const [i, link] of ["offline", "online", "offline", "online"].entries()) {
      say("companion:status", { ...wire.companionStatusSamples.hearing, link });
      expect((await over(60)).some((f) => f.ids.includes("circle")), `${link}, ${i}`).toBe(true);
      await over(110);
    }
    await over(20_000);
    say("companion:status", { ...wire.companionStatusSamples.hearing, link: "offline" });
    const next = await over(60);
    expect(next.some((f) => f.ids.includes("circle"))).toBe(true);
    expect(canvasOf("spark").width).toBe(0);
    expect([...(await cost(60)).ids.keys()].sort()).toEqual(["backdrop", "circle"]);
  });

  it("draws again after a theme, a size and a lost context, the light with it", async () => {
    await open(1);
    for (const change of [
      () => say("settings:changed", settings(1)),
      () => window.dispatchEvent(new Event("resize")),
      () => {
        canvasOf("backdrop").dispatchEvent(new Event("contextlost"));
        canvasOf("backdrop").dispatchEvent(new Event("contextrestored"));
      },
    ]) {
      await over(5000);
      work = [];
      change();
      expect(framesOf(work)[0]?.ids).toEqual(expect.arrayContaining(["backdrop", "circle"]));
      // And it goes on from there.
      expect((await over(10_000)).length).toBeGreaterThan(15);
    }
    canvasOf("backdrop").dispatchEvent(new Event("contextlost"));
    expect(await over(60_000), "nothing to draw on").toEqual([]);
  });
});
