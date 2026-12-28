/**
 * The study scene's page itself, main.ts, run whole with a stand-in shell and
 * canvases that only note what is drawn on them: when it draws, and how much
 * of the screen that changes, which is what the scene costs (plan 28, F1).
 */
import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi } from "vitest";
import wire from "../avatar/wire.fixture.json";
import protocol from "../shared/protocol.fixtures.json";
import { radiusFor, spinWait } from "./circle";
import { stubCanvases } from "./study/testPen";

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
  if (c.id === "backdrop" || c.id === "ghost") return { left: 0, top: 0, right: WIDE, bottom: HIGH };
  const [, left = "0", top = "0"] = /translate\(([-\d.]+)px, ([-\d.]+)px\)/.exec(c.style.transform) ?? [];
  return { left: +left, top: +top, right: +left + c.width / DPR, bottom: +top + c.height / DPR };
};

/** Where the bob of the study's clock was, each time it was drawn. */
let swung: number[] = [];

/** A context that draws nothing, and notes that it was drawn on. */
function pretend(c: HTMLCanvasElement): CanvasRenderingContext2D {
  const DRAWS = new Set(["fill", "stroke", "fillRect", "clearRect", "drawImage"]);
  return new Proxy({ canvas: c } as Record<string, unknown>, {
    get: (own, k: string) => {
      if (k in own) return own[k];
      if (/^create(Radial|Linear|Conic)Gradient$/.test(k)) return () => ({ addColorStop() {} });
      if (k === "createPattern") return () => ({ setTransform() {} });
      return (...a: number[]) => {
        if (k === "lineTo" && c.id === "study-pendulum") swung.push(a[0]!);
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

const settings = (motion: number, scene?: string, theme: object = {}, cards: object = {}, rare: object = {}) => ({ cards: { ...wire.cardsDefaults, ...cards }, theme: { ...wire.themeDefaults, theme: "dark", motion, ...theme }, ...(scene && { wallpaper: { on: true, scene, offer: false, moments: "all", visitor: true, ...rare } }) });

/** The page, started, with his widgets fresh and him on it unless `him` is
 * null. */
async function open(motion: number, him: unknown = HIM, scene?: string): Promise<void> {
  answers.set("get_settings", settings(motion, scene));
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
  swung = [];
  document.body.innerHTML = '<canvas id="backdrop"></canvas>' + ["ghost", "aura"].map((id) => `<canvas id="${id}" width="0" height="0"></canvas>`).join("") + '<div id="study"></div>' + ["circle", "bead", "spark", "ring"].map((id) => `<canvas id="${id}" width="0" height="0"></canvas>`).join("") + '<div id="widgets"></div>';
  Object.assign(window, { innerWidth: WIDE, innerHeight: HIGH, devicePixelRatio: DPR });
  const add = window.addEventListener.bind(window);
  vi.spyOn(window, "addEventListener").mockImplementation((event: string, cb: unknown) => {
    put.push([event, cb as EventListener]);
    add(event, cb as EventListener);
  });
  vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
  stubCanvases();
  vi.stubGlobal("DOMMatrix", class { scale() { return this; } });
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

  it("has no thread for a card the owner has hidden, nor a spark with none left, at rest too", async () => {
    await open(1);
    await over(12_000);
    expect(canvasOf("spark").width).toBeGreaterThan(0);
    const nodes = vi.spyOn(await import("./circle"), "nodeAngles");
    /** How many are on his circle once the settings have come. */
    const left = (cards: object): number => {
      nodes.mockClear();
      say("settings:changed", settings(1, "quiet", {}, cards));
      return nodes.mock.lastCall![0];
    };
    const none = Object.fromEntries(["clock", "weather", "desk", "agenda", "inbox"].map((n) => [n, false]));
    expect(left({ agenda: false })).toBe(4);
    expect(left(none)).toBe(0);
    expect(canvasOf("spark").width).toBe(0);
    // His circle turns on without them.
    expect([...(await cost(60)).ids.keys()].sort()).toEqual(["backdrop", "circle"]);
    expect(left({ clock: false, desk: false })).toBe(3);
    expect((await over(20_000)).some((f) => f.ids.includes("spark"))).toBe(true);
    say("power:easy", true);
    await over(1000);
    expect(left(none)).toBe(0);
  });

  it("has the weather's node marked with what the weather is, and drawn again when that is another (plan 28, F10)", async () => {
    await open(1);
    await over(12_000);
    const circle = vi.spyOn(await import("./circle"), "drawCircle");
    const seen = async (ev: string, payload: unknown): Promise<(string | undefined)[]> => {
      circle.mockClear();
      say(ev, payload);
      await over(1000);
      return [...new Set(circle.mock.calls.map(([, f]) => f.nodes.find((n) => n.name === "weather")?.sigil))];
    };
    const is = (payload: object) => seen("widget:seen", { name: "weather", payload: { ...(protocol.widgets.valid.find((w) => w.name === "weather")!.payload as object), ...payload }, ttlS: 3600, ageMs: 0 });
    expect(await is({ code: 63 })).toContain("skyRain");
    expect(await is({ code: 0, is_day: true })).toContain("skyClear");
    expect(await is({ code: 0, is_day: false })).toContain("skyNight");
    // One from before it, come late, leaves it, as it leaves the card.
    const snow = { ...(protocol.widgets.valid.find((w) => w.name === "weather")!.payload as object), code: 73 };
    expect(await seen("widget:seen", { name: "weather", payload: snow, ttlS: 3600, ageMs: 60_000 })).not.toContain("skySnow");
    // One that isn't the weather's leaves it.
    expect(await is({ code: "wet" })).not.toContain("skyUnknown");
    circle.mockRestore();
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

/** Plan 28, F5: the light near him goes by what he is doing (doing.ts). */
describe("what he is doing", () => {
  const aura = (): HTMLCanvasElement => canvasOf("aura");
  const there = (): boolean => aura().style.visibility === "visible" && aura().width > 0;
  const does = (doing: string): void => say("wallpaper:doing", doing);

  it.each(["quiet", "study"])("lights the place he stands on for as long as he is at it, and draws nothing for that: %s", async (scene) => {
    await open(1, HIM, scene);
    await over(5000);
    expect(there()).toBe(false);
    const before = await cost(60);
    does("speaking");
    const coming = (await over(2000)).filter((f) => f.ids.includes("aura"));
    expect(coming.length).toBeGreaterThan(5);
    expect(coming.length).toBeLessThan(12);
    expect(there()).toBe(true);
    // About him: his core in the one, his feet in the other.
    const [, left, top] = /translate\(([-\d.]+)px, ([-\d.]+)px\)/.exec(aura().style.transform)!;
    const middle = [+left! + aura().width / DPR / 2, +top! + aura().height / DPR / 2];
    expect(Math.abs(middle[0]! - 1650)).toBeLessThan(2);
    if (scene === "quiet") expect(Math.abs(middle[1]! - 860)).toBeLessThan(2);
    else expect(middle[1]! - 860).toBeGreaterThan(100);
    // A long answer: no frame more than there were, and none of the light's own.
    const during = await cost(60);
    expect(during.ids.get("aura") ?? 0).toBe(0);
    expect(during.megapixels).toBeLessThan(before.megapixels * 1.05);
    does("nothing");
    await over(2000);
    expect([there(), aura().width]).toEqual([false, 0]);
  });

  it("is what the shell says as the page starts, and no word of its own it doesn't know changes it", async () => {
    answers.set("wallpaper_doing", "thinking");
    await open(1);
    await over(2000);
    expect(there()).toBe(true);
    for (const odd of ["idle", null, { doing: "nothing" }, true]) does(odd as string);
    sayElsewhere("wallpaper:doing", "nothing");
    await over(3000);
    expect(there()).toBe(true);
  });

  it.each([
    ["held still, for the battery", () => say("power:easy", true)],
    ["with motion at functional", () => say("settings:changed", settings(0))],
    ["as he is hidden", () => say("wallpaper:fritz", place(1650, 860, false))],
    ["as he goes to another monitor", () => say("wallpaper:fritz", null)],
  ])("isn't there: %s", async (_, then) => {
    await open(1);
    does("speaking");
    await over(3000);
    expect(there()).toBe(true);
    then();
    await over(4000);
    expect(there()).toBe(false);
    does("thinking");
    await over(3000);
    expect(there()).toBe(false);
  });

  it("isn't in the frame a covered page keeps: he may have done long before the cover goes", async () => {
    await open(1);
    does("speaking");
    await over(3000);
    say("wallpaper:covered", true);
    await over(1000);
    expect(there()).toBe(false);
    does("nothing");
    await over(60_000);
    say("wallpaper:covered", false);
    await over(3000);
    expect(there()).toBe(false);
  });
});

/** Plan 28, F3 and F4: another scene, his study (study/room.ts). */
describe("his study", () => {
  const LIFE = ["embers", "flames", "glow", "hands", "motes", "pendulum"].map((name) => `study-${name}`);
  interface State {
    scene: string;
    room: { hour: { candles: number; weather: string } | null; fall: { across: number; down: number }; gold: { kind: string; place: { box: Box } }[]; parts: string[] } | null;
    drawn: Record<string, number>;
  }
  const state = (): State => (window as unknown as { __fritzScene(): State }).__fritzScene();
  const candles = (): number => state().room!.hour!.candles;
  const pictures = (seen: ReturnType<typeof framesOf>): number => seen.filter((f) => f.ids.includes("backdrop")).length;
  const weather = (code: number): unknown => ({ name: "weather", payload: { ...(protocol.widgets.valid.find((w) => w.name === "weather")!.payload as object), code }, ttlS: 3600, ageMs: 0 });
  const link = (to: string): void => say("companion:status", { ...wire.companionStatusSamples.hearing, link: to });
  const showing = (): string[] => [...document.querySelectorAll<HTMLCanvasElement>("canvas")].filter((c) => c.style.visibility === "visible").map((c) => c.id).sort();

  it.each([1, 0.6] as const)("costs a seventh of what the first scene did, at motion %d, and a third in the rain", async (motion) => {
    await open(motion, HIM, "study");
    for (const code of [0, 65]) {
      say("widget:seen", weather(code));
      await over(5000);
      const now = await cost(300);
      expect(now.megapixels, String(code)).toBeLessThan(WAS.megapixels[motion] / (code ? 3 : 7));
      expect(now.frames, String(code)).toBeLessThan(WAS.frames);
      if (!code) expect(now.frames).toBeLessThan(8.5);
      // All of it goes, with the picture anew every five minutes.
      expect([...now.ids.keys()]).toEqual(expect.arrayContaining([...LIFE.filter((id) => !/glow|embers/.test(id)), "backdrop"]));
      expect(now.ids.has("study-fall")).toBe(code === 65);
      expect(now.ids.get("backdrop")).toBeLessThanOrEqual(2);
      expect(now.ids.get("study-hands")).toBeLessThanOrEqual(7);
      // The candles and the clock are never one frame: all between them would be.
      const both = framesOf(work).filter((f) => !f.ids.includes("backdrop") && ["study-flames", "study-pendulum"].every((id) => f.ids.includes(id)));
      expect(both).toEqual([]);
    }
  });

  it("is one picture, once all it asked for has come: the candles lit, the light round his feet", async () => {
    await open(1, HIM, "study");
    expect(state().drawn).toMatchObject({ light: 1, circle: 0, spark: 0 });
    expect(candles()).toBe(1);
    const him = state().room!.fall;
    expect(document.documentElement.dataset.scene).toBe("study");
    expect(showing()).toEqual(["backdrop", ...LIFE, "study-shadow"].sort());
    // Wherever he stands, it falls there once he has stood for two seconds.
    say("wallpaper:fritz", place(900, 860));
    expect(pictures(await over(1900))).toBe(0);
    expect(pictures(await over(400))).toBe(1);
    expect(state().room!.fall.across).toBeLessThan(him.across);
    // Not for a hair's breadth, nor on a wall.
    for (const [x, y] of [[904, 861], [700, 300]] as const) {
      say("wallpaper:fritz", place(x, y));
      expect(pictures(await over(6000)), `${x}, ${y}`).toBe(0);
    }
  });

  describe("with the owner's legendaries (F6)", () => {
    const tyria = (gold: string[] | null, ageMs = 0): unknown => ({ name: "tyria", payload: { ...(protocol.widgets.valid.find((w) => w.name === "tyria")!.payload as object), gold }, ttlS: 1800, ageMs });
    const card = (on: boolean): void => say("settings:changed", settings(1, "study", {}, { tyria: on }));
    const OURS = ["ring", "greatsword", "helm"];
    /** How often it was painted for that, and what is on its shelves then. */
    const after = async (...did: (() => void)[]): Promise<[number, string[]]> => {
      const was = state().drawn.light!;
      for (const it of did) {
        it();
        await over(1500);
      }
      return [state().drawn.light! - was, state().room!.gold.map((g) => g.kind)];
    };
    const theirs = async (on = true): Promise<void> => {
      answers.set("wallpaper_screen", { ...wire.wallpaperScreenSample, primary: true });
      await open(1, HIM, "study");
      if (on) await after(() => card(true), () => say("widget:seen", tyria(OURS)));
    };

    it("has them on its shelves in gold while the Tyria card is shown, painted once for each word that changes them", async () => {
      await theirs(false);
      expect(await after(() => say("widget:seen", tyria(OURS))), "the card is off at first").toEqual([0, []]);
      expect(await after(() => card(true))).toEqual([1, ["greatsword", "helm", "ring"]]);
      expect((await after(() => say("widget:seen", tyria(OURS)), () => say("widget:seen", tyria([...OURS].reverse()))))[0]).toBe(0);
      expect(await after(() => say("widget:seen", tyria([...OURS, "back"])))).toEqual([1, ["greatsword", "helm", "ring", "back"]]);
      expect(await after(() => card(false))).toEqual([1, []]);
    });

    it("has them in its first picture, on a desk that starts with all of it there", async () => {
      answers.set("wallpaper_screen", { ...wire.wallpaperScreenSample, primary: true });
      answers.set("widgets_now", [...(answers.get("widgets_now") as unknown[]), tyria(OURS)]);
      answers.set("get_settings", settings(1, "study", {}, { tyria: true }));
      answers.set("wallpaper_fritz", HIM);
      await import("./main");
      expect(await after(() => undefined), "one picture").toEqual([1, ["greatsword", "helm", "ring"]]);
      // Drawn, and not only known: seven strokes each.
      const strokes = async (on: boolean): Promise<number> => {
        work = [];
        card(on);
        await vi.advanceTimersByTimeAsync(1500);
        return work.filter((w) => w.id === "backdrop").length;
      };
      expect(-(await strokes(false)) + (await strokes(true))).toBe(21);
    });

    it("has each where it was still when the page comes back, or is another size for a while", async () => {
      await theirs();
      await after(() => say("widget:seen", tyria([...OURS, "axe"])));
      const where = (): string[] => state().room!.gold.map((g) => `${g.kind} ${g.place.box.left}, ${g.place.box.top}`);
      const was = where();
      expect(was).toHaveLength(4);
      for (const [wide, high] of [[window.innerWidth, window.innerHeight], [1366, 768], [window.innerWidth, window.innerHeight]] as const) {
        vi.stubGlobal("innerWidth", wide);
        vi.stubGlobal("innerHeight", high);
        await after(() => window.dispatchEvent(new Event("resize")));
        expect(where(), String(wide)).toEqual(was);
      }
      canvasOf("backdrop").dispatchEvent(new Event("contextlost"));
      await after(() => canvasOf("backdrop").dispatchEvent(new Event("contextrestored")));
      expect(where()).toEqual(was);
    });

    it("has them on the main screen alone, where the cards are", async () => {
      await theirs();
      const sample = { ...wire.wallpaperScreenSample };
      expect(await after(() => say("wallpaper:screen", { ...sample, primary: false }))).toEqual([1, []]);
      expect(await after(() => say("wallpaper:screen", { ...sample, primary: true }))).toEqual([1, ["greatsword", "helm", "ring"]]);
    });

    it("has none once he doesn't know of any, nor by a word from before that", async () => {
      await theirs();
      for (const gone of [() => say("widget:seen", tyria(null)), () => say("widget:gone", ["tyria"])]) {
        expect((await after(() => say("widget:seen", tyria(OURS))))[1]).toHaveLength(3);
        expect(await after(gone)).toEqual([1, []]);
        // Since the last that told of them, and before that.
        expect(await after(() => say("widget:seen", tyria(OURS, 2_000)))).toEqual([0, []]);
      }
      // One from a brain that says nothing of them, and one that isn't a word.
      const { gold: _, ...payload } = (tyria(OURS) as { payload: { gold: unknown } }).payload;
      expect((await after(() => say("widget:seen", tyria(OURS))))[1]).toHaveLength(3);
      expect((await after(() => say("widget:seen", { name: "tyria", payload: { gold: ["axe"] }, ttlS: 1800, ageMs: 0 })))[1]).toHaveLength(3);
      expect(await after(() => say("widget:seen", { name: "tyria", payload, ttlS: 1800, ageMs: 0 }))).toEqual([1, []]);
    });

    it("has one step out from under a card that grows over it, and the others stay", async () => {
      const grown: (() => void)[] = [];
      vi.stubGlobal("ResizeObserver", class {
        constructor(cb: () => void) {
          grown.push(cb);
        }
        observe(): void {}
        unobserve(): void {}
      });
      await theirs();
      const [first, ...others] = state().room!.gold;
      const unit = HIGH / 1200;
      const { box } = first!.place;
      const over_ = new DOMRect(0.6 * WIDE + (box.left - 1152) * unit + 12, box.top * unit + 12, 10, 10);
      const rects = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
        return this.dataset.widget === "clock" ? over_ : new DOMRect();
      });
      expect((await after(() => grown.forEach((cb) => cb())))[0]).toBe(1);
      const now = state().room!.gold;
      expect(now.slice(0, 2)).toEqual(others);
      expect([now[2]!.kind, now[2]!.place.box.left === box.left && now[2]!.place.box.top === box.top]).toEqual([first!.kind, false]);
      // The card small again, it stays where it is now.
      rects.mockReturnValue(new DOMRect());
      expect((await after(() => grown.forEach((cb) => cb())))[0]).toBe(0);
    });

    it("has them where its shelves are on a page of another size, and none where they aren't on it", async () => {
      await theirs();
      const wide = (w: number) => (): void => {
        Object.assign(window, { innerWidth: w });
        window.dispatchEvent(new Event("resize"));
      };
      expect((await after(wide(700)))[1]).toEqual([]);
      expect((await after(wide(WIDE)))[1]).toEqual(["greatsword", "helm", "ring"]);
    });
  });

  it("fades from one picture to the next, in most of a second", async () => {
    await open(1, HIM, "study");
    const ghost = canvasOf("ghost");
    await over(5000);
    expect(ghost.style.visibility).not.toBe("visible");
    say("widget:seen", weather(3));
    await over(40);
    const seen: number[] = [];
    for (let i = 0; i < 12; i++) {
      if (ghost.style.visibility === "visible") seen.push(+ghost.style.opacity);
      await over(100);
    }
    expect(seen.length).toBeGreaterThanOrEqual(7);
    expect(seen).toEqual([...seen].sort((a, b) => b - a));
    expect(seen.at(-1)).toBeLessThan(0.3);
    expect([ghost.style.visibility, ghost.width]).toEqual(["hidden", 0]);
    // The same sky again is no new picture.
    say("widget:seen", weather(3));
    expect(pictures(await over(3000))).toBe(0);
  });

  it("has its candles out ten seconds after his brain has gone, and lit as it is back", async () => {
    await open(1, HIM, "study");
    link("offline");
    await over(9000);
    expect(candles(), "a link that drops and mends").toBe(1);
    link("online");
    await over(20_000);
    expect(candles()).toBe(1);
    link("offline");
    await over(10_500);
    expect(candles()).toBe(0);
    for (const id of ["study-flames", "study-glow"]) expect([id, canvasOf(id).width, canvasOf(id).style.visibility]).toEqual([id, 0, "hidden"]);
    link("online");
    await over(300);
    expect(candles()).toBe(1);
    expect(showing()).toContain("study-flames");
  });

  it("has them out from the first, on a desk that has not had him yet", async () => {
    answers.set("companion_status", { ...wire.companionStatusSamples.hearing, link: "offline" });
    await open(1, HIM, "study");
    expect(candles()).toBe(0);
    await over(15_000);
    expect(candles()).toBe(0);
  });

  it("at rest is one frame a minute, for its clock, all in one", async () => {
    await open(1, HIM, "study");
    for (const rest of [() => say("power:easy", true), () => say("settings:changed", settings(0, "study"))]) {
      rest();
      await over(3000);
      // At 21:41:10 or so: the next as the minute turns.
      const frames = await over(300_000);
      expect(frames).toHaveLength(5);
      // The hour's own light no more often than it changes, and the rest with it.
      expect(pictures(frames)).toBeLessThanOrEqual(2);
      for (const f of frames) {
        expect(f.ids).toContain("study-hands");
        if (!f.ids.includes("backdrop")) expect(f.ids).toEqual(["study-hands"]);
      }
      say("power:easy", false);
      say("settings:changed", settings(1, "study"));
      expect((await over(10_000)).length, "it goes on").toBeGreaterThan(30);
    }
  });

  it("at rest shows its next picture at once, and lets a ring flare without stirring itself", async () => {
    await open(1, HIM, "study");
    say("power:easy", true);
    await over(5000);
    say("widget:seen", weather(3));
    expect(pictures(await over(200))).toBe(1);
    expect(showing()).not.toContain("ghost");
    await over(5000);
    say("wallpaper:portal", { x: 200 * DPR, y: 200 * DPR, size: 300 * DPR });
    const flare = await over(3000);
    expect(flare.filter((f) => f.ids.includes("ring")).length).toBeGreaterThan(20);
    expect(flare.filter((f) => f.ids.includes("study-flames")).length).toBeLessThanOrEqual(2);
  });

  it("is painted for the hour as the display comes on, whatever the page's clock says, and for the grain", async () => {
    await open(1, HIM, "study");
    await over(9000);
    for (const change of [
      () => {
        say("power:display", false);
        say("power:display", true);
      },
      () => say("settings:changed", settings(1, "study", { grain: false })),
    ]) {
      work = [];
      change();
      await vi.advanceTimersByTimeAsync(9000);
      expect(pictures(framesOf(work))).toBe(1);
    }
  });

  it("is painted once more for another mood, and for another accent", async () => {
    await open(1, HIM, "study");
    await over(5000);
    let theme: object = {};
    for (const news of [{ mood: "midnight" }, { accent: "ember" }, { mood: "ink" }, { accent: "abyssal" }]) {
      theme = { ...theme, ...news };
      work = [];
      say("settings:changed", settings(1, "study", theme));
      await vi.advanceTimersByTimeAsync(2000);
      expect(pictures(framesOf(work)), JSON.stringify(news)).toBe(1);
    }
  });

  it("goes on after a picture painted while it was held still, whose pendulum hangs plumb", async () => {
    await open(1, HIM, "study");
    await over(9000);
    expect(new Set(swung.map(Math.round)).size).toBeGreaterThan(2);
    say("settings:changed", settings(0, "study"));
    await over(1250);
    swung = [];
    say("widget:seen", weather(3));
    expect(pictures(await over(2000))).toBe(1);
    expect(swung).toEqual([1702]);
    say("settings:changed", settings(1, "study"));
    const on = await cost(10);
    for (const id of ["study-flames", "study-motes", "study-pendulum"]) expect(on.ids.get(id), id).toBeGreaterThan(15);
  });

  it("looks north, where the sun goes by on the south half of the earth", async () => {
    await open(1, HIM, "study");
    const sunAt = (): number => (state().room!.hour as unknown as { sun: [number, number] }).sun[0];
    // In the morning, at either.
    for (const [latitude, longitude] of [[-34, 120], [34, 165]]) {
      const w = weather(0) as { payload: object };
      say("widget:seen", { ...w, payload: { ...w.payload, latitude, longitude } });
      await over(1000);
      expect(sunAt() > 1250, String(latitude)).toBe(latitude! < 0);
    }
  });

  it("held still, draws his shadow after him and nothing else", async () => {
    await open(1, HIM, "study");
    let lit = 0;
    for (const rest of [() => say("power:easy", true), () => say("settings:changed", settings(0, "study"))]) {
      say("power:easy", false);
      rest();
      await over(3000);
      const seen = new Map<string, number>();
      for (let x = 1600; x >= 1100; x -= 10) {
        say("wallpaper:fritz", place(x, 860));
        for (const f of await over(34)) for (const id of f.ids) seen.set(id, (seen.get(id) ?? 0) + 1);
      }
      expect(seen.get("study-shadow")).toBeGreaterThan(20);
      expect(seen.get("study-shadow")).toBeLessThan(60);
      expect([...seen.keys()].filter((id) => id !== "study-shadow" && id !== "study-hands"), "that moved").toEqual([]);
      await over(40);
      const [, left] = /translate\(([-\d.]+)px/.exec(canvasOf("study-shadow").style.transform)!;
      expect(Math.abs(+left! + canvasOf("study-shadow").width / DPR / 2 - 1100)).toBeLessThan(2);
      // Then the light comes round to him, but where it was already.
      expect(pictures(await over(3000))).toBe(lit++ ? 0 : 1);
    }
  });

  it("is painted once as it becomes the scene, and not for a setting that isn't its own", async () => {
    await open(1, HIM, "quiet");
    await over(5000);
    const quietLights = state().drawn.light!;
    say("settings:changed", settings(1, "study"));
    await over(20);
    expect(showing()).not.toContain("ghost");
    await over(5000);
    expect(state().drawn.light).toBe(1 + quietLights);
    for (const covered of [false, true]) {
      say("wallpaper:covered", covered);
      await over(1000);
      const was = state().drawn.light!;
      for (let i = 0; i < 5; i++) {
        say("settings:changed", { ...settings(1, "study"), audio: { muted: i % 2 > 0 } });
        await over(200);
      }
      expect(state().drawn.light! - was, `covered: ${covered}`).toBe(0);
    }
  });

  it("has no picture to fade from once the page has another size, or its context back", async () => {
    await open(1, HIM, "study");
    for (const change of [
      () => window.dispatchEvent(new Event("resize")),
      () => {
        canvasOf("backdrop").dispatchEvent(new Event("contextlost"));
        canvasOf("backdrop").dispatchEvent(new Event("contextrestored"));
      },
    ]) {
      await over(5000);
      work = [];
      change();
      expect(framesOf(work)[0]!.ids).toContain("backdrop");
      expect(showing()).not.toContain("ghost");
      await over(200);
      expect(showing()).not.toContain("ghost");
    }
  });

  it("is nothing with the display off, and under a cover no more than the frame it keeps", async () => {
    await open(1, HIM, "study");
    say("wallpaper:covered", true);
    await over(1000);
    expect((await over(3_600_000)).length).toBeLessThanOrEqual(6);
    say("power:display", false);
    expect(await over(3_600_000)).toEqual([]);
    say("wallpaper:covered", false);
    say("power:display", true);
    // The hour has gone on meanwhile.
    expect(pictures(await over(1000))).toBeGreaterThan(0);
    expect((await over(5000)).length).toBeGreaterThan(15);
  });

  it("has no shadow without him, nor on a monitor he isn't on", async () => {
    await open(1, null, "study");
    expect(showing()).toEqual(["backdrop", ...LIFE].sort());
    say("wallpaper:fritz", place(1650, 860));
    await over(3000);
    expect(showing()).toContain("study-shadow");
    say("wallpaper:fritz", place(1650, 860, false));
    await over(3000);
    expect(showing()).not.toContain("study-shadow");
    expect((await cost(30)).ids.has("study-shadow")).toBe(false);
  });

  it("moves his shadow with him, thirty times a second and no more of it than that", async () => {
    await open(1, HIM, "study");
    await over(5000);
    // Dragged, his place comes as often as the mouse moves.
    let drawn = 0;
    for (let x = 1600; x >= 1100; x -= 5) {
      say("wallpaper:fritz", place(x, 860));
      drawn += (await over(10)).filter((f) => f.ids.includes("study-shadow")).length;
    }
    expect(drawn).toBeGreaterThan(24);
    expect(drawn).toBeLessThan(33);
    // It is at his feet all along, not on its way to them.
    await over(70);
    const [, left] = /translate\(([-\d.]+)px/.exec(canvasOf("study-shadow").style.transform)!;
    expect(Math.abs(+left! + canvasOf("study-shadow").width / DPR / 2 - 1100)).toBeLessThan(2);
    await over(3000);
    expect((await cost(20)).ids.get("study-shadow") ?? 0).toBeLessThanOrEqual(1);
  });

  it("gives way to the quiet scene and comes back, and neither leaves anything of itself", async () => {
    await open(1, HIM, "study");
    say("settings:changed", settings(1, "quiet"));
    await over(12_000);
    expect(state()).toMatchObject({ scene: "quiet", room: null });
    expect(showing()).toEqual(["backdrop", "circle", "spark"]);
    expect([...document.querySelectorAll<HTMLCanvasElement>("#study canvas")].map((c) => c.width)).toEqual(Array(11).fill(0));
    expect(canvasOf("ghost").width).toBe(0);
    expect([...(await cost(60)).ids.keys()].sort()).toEqual(["backdrop", "circle", "spark"]);
    say("settings:changed", settings(1, "study"));
    await over(3000);
    expect(showing()).toEqual(["backdrop", ...LIFE, "study-shadow"].sort());
    expect([...(await cost(60)).ids.keys()].some((id) => /circle|spark/.test(id))).toBe(false);
  });

  /** Plan 28, F6: a new moon's evening, on the main screen (study/moments.ts). */
  describe("on a night something may pass", () => {
    const VISITOR = "study-visitor";
    const passes = async (minutes: number): Promise<{ at: number; ids: string[] }[]> => (await over(minutes * 60_000)).filter((f) => f.ids.includes(VISITOR));
    const store = new Map<string, string>();
    beforeEach(() => {
      vi.setSystemTime(new Date("2026-10-10T23:30:00Z"));
      store.clear();
      vi.stubGlobal("localStorage", { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => store.set(k, v) });
      answers.set("wallpaper_screen", wire.wallpaperScreenSample);
      answers.set("avatar_quiet", false);
      const here = weather(3) as { payload: object };
      answers.set("widgets_now", [{ ...here, payload: { ...here.payload, latitude: 36, longitude: 0 } }]);
    });

    it("has it pass once, for its fifteen seconds, and leaves nothing of it", async () => {
      await open(1, HIM, "study");
      expect(await passes(0.18)).toEqual([]);
      const seen = await passes(1);
      const [from, to] = [seen[0]!.at, seen.at(-1)!.at];
      expect((to - from) / 1000).toBeGreaterThan(14.5);
      expect((to - from) / 1000).toBeLessThan(15.1);
      expect(seen.length).toBeGreaterThan(230);
      expect(seen.length).toBeLessThan(310);
      expect([canvasOf(VISITOR).width, canvasOf(VISITOR).style.visibility]).toEqual([0, "hidden"]);
      // Nor for a page opened anew, that evening or the next two.
      expect(store.size).toBe(1);
    });

    it("has it pass no second time, in the three hours after", async () => {
      await open(1, HIM, "study");
      expect((await passes(1.2)).length).toBeGreaterThan(230);
      for (let i = 0; i < 12; i++) expect(await passes(15)).toEqual([]);
      expect(store.size).toBe(1);
    }, 30_000);

    it("has the fox come as it first snows, by day too", async () => {
      vi.setSystemTime(new Date("2026-12-01T12:00:00Z"));
      answers.set("widgets_now", [weather(73)]);
      await open(1, HIM, "study");
      expect((await over(70_000)).filter((f) => f.ids.includes("study-fox")).length).toBeGreaterThan(120);
      expect(JSON.parse(store.get("fritz.moments")!)).toMatchObject({ winter: 2026 });
    });

    it("lets it be when it turns out to be day there, or was chosen before that was known", async () => {
      await open(1, HIM, "study");
      await over(3000);
      const here = weather(3) as { payload: object };
      say("widget:seen", { ...here, payload: { ...here.payload, latitude: 36, longitude: 180 } });
      expect(await passes(12)).toEqual([]);
      expect(store.size).toBe(0);
    });

    it("has none once one has passed, on a desk started again", async () => {
      store.set("fritz.moments", JSON.stringify({ day: Math.floor((Date.now() - new Date().getTimezoneOffset() * 60_000) / 864e5) - 1, winter: null }));
      await open(1, HIM, "study");
      expect(await passes(30)).toEqual([]);
    });

    it.each([
      ["with the still ones only", () => answers.set("get_settings", settings(1, "study", {}, {}, { moments: "still" }))],
      ["with the still ones only, as it first snows", () => {
        vi.setSystemTime(new Date("2026-12-01T12:00:00Z"));
        answers.set("widgets_now", [weather(73)]);
        answers.set("get_settings", settings(1, "study", {}, {}, { moments: "still" }));
      }],
      ["with none", () => answers.set("get_settings", settings(1, "study", {}, {}, { moments: "none" }))],
      ["without the visitor", () => answers.set("get_settings", settings(1, "study", {}, {}, { visitor: false }))],
      ["while he is quiet", () => answers.set("avatar_quiet", true)],
      ["on battery", () => answers.set("power_easy", true)],
      ["on another screen", () => answers.set("wallpaper_screen", { ...wire.wallpaperScreenSample, primary: false })],
      ["under a cover", () => answers.set("wallpaper_covered", true)],
    ] as const)("has nothing pass %s", async (_how, set) => {
      answers.set("get_settings", settings(1, "study"));
      set();
      answers.set("wallpaper_fritz", HIM);
      await import("./main");
      expect(await passes(20)).toEqual([]);
      expect(store.size).toBe(0);
    });

    it.each([
      ["he is to be quiet", () => say("avatar:quiet", true), () => say("avatar:quiet", false)],
      ["the scene goes easy", () => say("power:easy", true), () => say("power:easy", false)],
      ["it is covered", () => say("wallpaper:covered", true), () => say("wallpaper:covered", false)],
      ["the owner wants none", () => say("settings:changed", settings(1, "study", {}, {}, { moments: "none" })), () => say("settings:changed", settings(1, "study"))],
    ] as const)("breaks off at once when %s, and doesn't begin again", async (_when, stop, go) => {
      await open(1, HIM, "study");
      let began = false;
      for (let i = 0; i < 120 && !began; i++) began = (await over(500)).some((f) => f.ids.includes(VISITOR));
      expect(began).toBe(true);
      await over(4000);
      expect(canvasOf(VISITOR).width).toBeGreaterThan(0);
      stop();
      await over(700);
      expect([canvasOf(VISITOR).width, canvasOf(VISITOR).style.visibility]).toEqual([0, "hidden"]);
      go();
      expect(await passes(20)).toEqual([]);
    });

    it.each([1, 3, 6, 9])("comes soon after the scene is uncovered, when it may be looked at, were that %d minutes later", async (later) => {
      vi.setSystemTime(new Date("2026-10-10T18:20:00Z"));
      await open(1, HIM, "study");
      await over(60_000);
      say("wallpaper:covered", true);
      // Meanwhile it has grown dark.
      await over((70 + later) * 60_000);
      say("wallpaper:covered", false);
      expect((await passes(1.1)).length).toBeGreaterThan(200);
    });
  });

  it("has the tree outside by the season, unless the owner wants none of it", async () => {
    await open(1, HIM, "study");
    const season = (): unknown => (state().room!.hour as unknown as { season: unknown }).season;
    expect(season()).toBe("winter");
    for (const [moments, is] of [["none", null], ["still", "winter"], ["all", "winter"]] as const) {
      say("settings:changed", settings(1, "study", {}, {}, { moments }));
      await over(1000);
      expect(season(), moments).toBe(is);
    }
  });

  it("flares the summoning ring in it as well", async () => {
    await open(1, HIM, "study");
    say("wallpaper:portal", { x: 200 * DPR, y: 200 * DPR, size: 300 * DPR });
    expect((await over(3000)).filter((f) => f.ids.includes("ring")).length).toBeGreaterThan(20);
    await over(1000);
    expect(canvasOf("ring").width).toBe(0);
  });

  it("is drawn again after a theme, a size and a lost context, each of its canvases too", async () => {
    await open(1, HIM, "study");
    for (const change of [
      () => say("settings:changed", settings(1, "study", { mood: "midnight", accent: "ember" })),
      () => window.dispatchEvent(new Event("resize")),
      () => {
        canvasOf("backdrop").dispatchEvent(new Event("contextlost"));
        canvasOf("backdrop").dispatchEvent(new Event("contextrestored"));
      },
    ]) {
      await over(5000);
      work = [];
      change();
      await over(100);
      expect(showing()).toEqual(expect.arrayContaining(["backdrop", ...LIFE, "study-shadow"]));
      expect((await over(10_000)).length).toBeGreaterThan(30);
    }
    for (const id of [...LIFE, "study-shadow"]) {
      canvasOf(id).dispatchEvent(new Event("contextlost"));
      await over(3000);
      expect(showing(), id).not.toContain(id);
      canvasOf(id).dispatchEvent(new Event("contextrestored"));
      await over(200);
      expect(showing(), id).toContain(id);
    }
  });

  it("is the quiet scene for a settings file that names neither, or none it can read", async () => {
    await open(1, HIM, "attic");
    expect(state().scene).toBe("quiet");
  });
});

/** Plan 28, F3: the third scene, the orrery (orrery/orrery.ts). */
describe("the orrery", () => {
  interface State {
    scene: string;
    room: unknown;
    orrery: { dial: { x: number; y: number; r: number }; way: number; place: { latitude: number; longitude: number } | null; twelves: boolean } | null;
    drawn: Record<string, number>;
    small: Record<string, number>;
  }
  const state = (): State => (window as unknown as { __fritzScene(): State }).__fritzScene();
  const dial = (): { x: number; y: number; r: number } => state().orrery!.dial;
  const pictures = (seen: ReturnType<typeof framesOf>): number => seen.filter((f) => f.ids.includes("backdrop")).length;
  const showing = (): string[] => [...document.querySelectorAll<HTMLCanvasElement>("canvas")].filter((c) => c.style.visibility === "visible").map((c) => c.id).sort();
  /** How wide what is on the threads' canvas may be: the ring of his cards'
   * marks, or the Sun alone. */
  const wide = (): number => canvasOf("circle").width / DPR / dial().r;
  const weather = (more: object): unknown => ({ name: "weather", payload: { ...(protocol.widgets.valid.find((w) => w.name === "weather")!.payload as object), ...more }, ttlS: 3600, ageMs: 0 });

  it.each([1, 0.6] as const)("costs a tenth of what the first scene did, at motion %d: a bead, a spark, a picture every four minutes", async (motion) => {
    await open(motion, HIM, "orrery");
    await over(5000);
    const now = await cost(300);
    expect(now.megapixels).toBeLessThan(WAS.megapixels[motion] / 10);
    expect(now.frames).toBeLessThan(WAS.frames / 2);
    expect(now.ids.get("bead")).toBe(300);
    expect(now.ids.get("spark")! / 300).toBeGreaterThan(0.8);
    expect(now.ids.get("backdrop")).toBeGreaterThanOrEqual(1);
    expect(now.ids.get("backdrop")).toBeLessThanOrEqual(2);
    // The threads stand still.
    expect(now.ids.get("circle") ?? 0).toBeLessThanOrEqual(2);
  });

  it("is one picture round him once all it asked for has come, with nothing of the others", async () => {
    await open(1, HIM, "orrery");
    // His threads come as gently as his circle does, and then stand still.
    expect((await over(7000)).filter((f) => f.ids.includes("circle")).length).toBeGreaterThan(20);
    expect((await over(2000)).some((f) => f.ids.includes("circle"))).toBe(false);
    expect(state()).toMatchObject({ scene: "orrery", room: null, drawn: { light: 1 } });
    expect(document.documentElement.dataset.scene).toBe("orrery");
    expect(dial()).toMatchObject({ x: 1650, y: 860 });
    expect(state().orrery!.place).toEqual({ latitude: expect.any(Number), longitude: expect.any(Number) });
    expect((await over(12_000)).filter((f) => f.ids.includes("spark")).length).toBeGreaterThan(5);
    expect(showing().filter((id) => id !== "spark")).toEqual(["backdrop", "bead", "circle"]);
    expect(wide()).toBeGreaterThan(1.4);
  });

  it("comes round him once he has stood somewhere for two seconds, fading, with the Sun where he was meanwhile", async () => {
    await open(1, HIM, "orrery");
    await over(5000);
    say("wallpaper:fritz", place(1000, 600));
    await over(1500);
    expect(dial()).toMatchObject({ x: 1650, y: 860 });
    expect(wide(), "the Sun in his place").toBeLessThan(0.6);
    expect(canvasOf("circle").style.visibility).toBe("visible");
    const seen = await over(900);
    expect(pictures(seen)).toBe(1);
    expect(dial()).toMatchObject({ x: 1000, y: 600 });
    expect(showing()).toContain("ghost");
    await over(1500);
    expect(showing()).not.toContain("ghost");
    expect(wide()).toBeGreaterThan(1.4);
    // Not for a hair's breadth.
    say("wallpaper:fritz", place(1008, 604));
    expect(pictures(await over(5000))).toBe(0);
    expect(wide()).toBeGreaterThan(1.4);
  });

  it("stays where it is while he is hidden or at a card, with the Sun in his place", async () => {
    await open(1, HIM, "orrery");
    await over(5000);
    say("wallpaper:fritz", place(400, 300, false));
    expect(pictures(await over(6000))).toBe(0);
    expect(dial()).toMatchObject({ x: 1650, y: 860 });
    expect(wide()).toBeLessThan(0.6);
    expect(canvasOf("spark").width).toBe(0);
    // And with nothing of him to follow, only the bead goes on.
    expect([...(await cost(60)).ids.keys()].sort()).toEqual(["bead"]);
    say("wallpaper:fritz", place(1650, 860));
    expect(pictures(await over(4000))).toBe(0);
    expect(wide()).toBeGreaterThan(1.4);
  });

  it("has the Sun at its middle on a monitor he isn't on, towards the right", async () => {
    await open(1, null, "orrery");
    await over(3000);
    expect(dial().x).toBeGreaterThan(WIDE / 2);
    expect(showing()).toEqual(["backdrop", "bead", "circle"]);
    expect(wide()).toBeLessThan(0.6);
    say("wallpaper:fritz", place(1650, 860));
    await over(4000);
    expect(dial()).toMatchObject({ x: 1650, y: 860 });
    expect(wide()).toBeGreaterThan(1.4);
  });

  it("at rest has no bead, and is one frame in four minutes", async () => {
    await open(1, HIM, "orrery");
    for (const rest of [() => say("power:easy", true), () => say("settings:changed", settings(0, "orrery"))]) {
      await over(5000);
      rest();
      await over(3000);
      expect(showing()).toEqual(["backdrop", "circle"]);
      expect(canvasOf("bead").width).toBe(0);
      const frames = await over(16 * 60_000);
      expect(frames.length).toBeGreaterThanOrEqual(3);
      expect(frames.length).toBeLessThanOrEqual(5);
      expect(pictures(frames)).toBeGreaterThanOrEqual(3);
      // No copy of the one before is so much as made.
      for (const f of frames) expect(f.ids).not.toContain("ghost");
      say("power:easy", false);
      say("settings:changed", settings(1, "orrery"));
      expect((await over(10_000)).filter((f) => f.ids.includes("bead")).length, "it goes on").toBeGreaterThan(7);
    }
  });

  it("at rest is no older than that for having been drawn for something else meanwhile", async () => {
    await open(1, HIM, "orrery");
    await over(5000);
    say("power:easy", true);
    await over(5000);
    // From one picture to the next, with a thread gone dark between.
    while (pictures(await over(1000)) === 0);
    await over(200_000);
    say("companion:status", { ...wire.companionStatusSamples.hearing, link: "offline" });
    const seen = await over(10_000);
    expect([seen.some((f) => f.ids.includes("circle")), pictures(seen)]).toEqual([true, 0]);
    expect(pictures(await over(32_000))).toBe(1);
  });

  it("has a thread go dark as what is on its card is too old", async () => {
    await open(1, HIM, "orrery");
    say("widget:seen", { ...(weather({}) as object), ttlS: 20 });
    await over(12_000);
    expect((await over(5000)).some((f) => f.ids.includes("circle"))).toBe(false);
    expect((await over(6000)).some((f) => f.ids.includes("circle"))).toBe(true);
  });

  it("is painted for the hour as the display comes on, whatever the page's clock says", async () => {
    await open(1, HIM, "orrery");
    await over(30_000);
    say("power:display", false);
    await over(1000);
    // Its own has stood while the PC slept: by that, the picture is new.
    vi.setSystemTime(Date.now() + 6 * 3600e3);
    work = [];
    say("power:display", true);
    await vi.advanceTimersByTimeAsync(500);
    expect(pictures(framesOf(work))).toBe(1);
  });

  it("goes by the place the weather is for, and not by the weather there", async () => {
    await open(1, HIM, "orrery");
    await over(5000);
    say("widget:seen", weather({ latitude: 36, longitude: -86 }));
    expect(pictures(await over(1000))).toBe(1);
    expect(state().orrery!.place).toEqual({ latitude: 36, longitude: -86 });
    say("widget:seen", weather({ latitude: 36, longitude: -86, code: 65, temperature: 12 }));
    expect(pictures(await over(1000)), "rain there").toBe(0);
    say("widget:gone", ["weather"]);
    expect(pictures(await over(1000)), "no weather any more").toBe(1);
    expect(state().orrery!.place).toBeNull();
  });

  it("writes its hours as the owner's clock does", async () => {
    for (const [hour12, twelves] of [[false, false], [true, true]] as const) {
      vi.resetModules();
      answers.set("wallpaper_clock", { locale: "en-US", hour12 });
      await open(1, HIM, "orrery");
      expect(state().orrery!.twelves).toBe(twelves);
      expect(state().drawn.light).toBe(1);
      for (const [event, cb] of put.splice(0)) window.removeEventListener(event, cb);
      heard.clear();
    }
  });

  it("is drawn again once what it is written in has come", async () => {
    let come = (): void => undefined;
    Object.defineProperty(document, "fonts", { configurable: true, value: { load: () => new Promise<void>((done) => (come = done)) } });
    onTestFinished(() => void Reflect.deleteProperty(document, "fonts"));
    await open(1, HIM, "orrery");
    await over(3000);
    expect(state().drawn.light).toBe(1);
    come();
    expect(pictures(await over(500))).toBe(1);
  });

  it("is painted once for another mood or accent, and for no setting that isn't its own", async () => {
    await open(1, HIM, "orrery");
    await over(5000);
    for (const [theme, n] of [[{ mood: "midnight" }, 1], [{ mood: "midnight", accent: "ember" }, 1], [{ mood: "midnight", accent: "ember", theme: "light" }, 0]] as const) {
      work = [];
      say("settings:changed", settings(1, "orrery", theme));
      await vi.advanceTimersByTimeAsync(3000);
      expect(pictures(framesOf(work)), JSON.stringify(theme)).toBe(n);
    }
    say("settings:changed", { ...settings(1, "orrery", { mood: "midnight", accent: "ember", theme: "light" }), audio: { muted: true } });
    expect(pictures(await over(3000))).toBe(0);
  });

  it("has no thread for a card the owner has hidden, and one goes dark without his brain", async () => {
    await open(1, HIM, "orrery");
    await over(12_000);
    expect(showing()).toContain("spark");
    say("companion:status", { ...wire.companionStatusSamples.hearing, link: "offline" });
    expect((await over(400)).some((f) => f.ids.includes("circle"))).toBe(true);
    await over(2000);
    expect(showing(), "no lit thread to run along").not.toContain("spark");
  });

  it("gives way to either of the others and comes back, and none leaves anything of itself", async () => {
    await open(1, HIM, "orrery");
    for (const other of ["quiet", "study"] as const) {
      await over(5000);
      say("settings:changed", settings(1, other));
      await over(12_000);
      expect(state()).toMatchObject({ scene: other, orrery: null, small: { bead: 0 } });
      expect(showing()).not.toContain("bead");
      if (other === "study") expect([canvasOf("circle").width, canvasOf("spark").width]).toEqual([0, 0]);
      say("settings:changed", settings(1, "orrery"));
      await over(20);
      expect(showing()).not.toContain("ghost");
      expect((await over(12_000)).filter((f) => f.ids.includes("spark")).length).toBeGreaterThan(5);
      expect(showing().filter((id) => id !== "spark")).toEqual(["backdrop", "bead", "circle"]);
      expect([...document.querySelectorAll<HTMLCanvasElement>("#study canvas")].every((c) => c.width === 0)).toBe(true);
    }
  });

  it("is lighter near him while he speaks, and flares the summoning ring", async () => {
    await open(1, HIM, "orrery");
    await over(3000);
    say("wallpaper:doing", "speaking");
    await over(2000);
    const [, left, top] = /translate\(([-\d.]+)px, ([-\d.]+)px\)/.exec(canvasOf("aura").style.transform)!;
    const half = canvasOf("aura").width / DPR / 2;
    expect(Math.hypot(+left! + half - 1650, +top! + half - 860)).toBeLessThan(3);
    say("wallpaper:portal", { x: 200 * DPR, y: 200 * DPR, size: 300 * DPR });
    expect((await over(3000)).filter((f) => f.ids.includes("ring")).length).toBeGreaterThan(20);
  });

  it("is drawn again after a size and a lost context, each of its canvases too, and is nothing with the display off", async () => {
    await open(1, HIM, "orrery");
    for (const change of [
      () => window.dispatchEvent(new Event("resize")),
      () => {
        canvasOf("backdrop").dispatchEvent(new Event("contextlost"));
        canvasOf("backdrop").dispatchEvent(new Event("contextrestored"));
      },
    ]) {
      await over(5000);
      change();
      await over(200);
      expect(dial()).toMatchObject({ x: 1650, y: 860 });
      expect(showing()).toEqual(expect.arrayContaining(["backdrop", "bead", "circle"]));
      expect(showing()).not.toContain("ghost");
    }
    for (const id of ["bead", "circle"]) {
      canvasOf(id).dispatchEvent(new Event("contextlost"));
      await over(3000);
      expect(showing(), id).not.toContain(id);
      canvasOf(id).dispatchEvent(new Event("contextrestored"));
      await over(1200);
      expect(showing(), id).toContain(id);
    }
    say("power:display", false);
    expect(await over(3_600_000)).toEqual([]);
    say("power:display", true);
    expect(pictures(await over(1000))).toBe(1);
    say("wallpaper:covered", true);
    await over(1000);
    expect((await over(3_600_000)).length).toBeLessThanOrEqual(6);
  });
});
