import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { createSignal } from "solid-js";
import { fireEvent, render } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import { DEFAULTS, type Place, type WidgetName } from "../../wallpaper/widgets/layout";
import type { CardStates, LayoutView } from "../api";
import { sizeAt } from "../layoutEdit";
import { CARD_NAMES } from "../cardStates";
import { DRAG_AFTER_PX, Layout, PLACE_STEP, SAVE_AFTER_MS, SCALE_STEP, STATES_EVERY_MS, tenths } from "./Layout";
import { waits } from "../waits";

type Saved = Partial<Record<WidgetName, Place>> | null;

/** A save the test answers when it likes. */
interface Asked {
  name: WidgetName;
  place: Place | null;
  sized?: boolean;
  answer: (ok: boolean) => void;
}

function setup(init: {
  saved?: Saved; view?: LayoutView | null; sceneOn?: boolean | null; states?: CardStates | null; online?: boolean | null;
} = {}) {
  const [states, setStates] = createSignal<CardStates | null>(init.states ?? null);
  const [online, setOnline] = createSignal<boolean | null>(init.online === undefined ? true : init.online);
  const [saved, setSaved] = createSignal<Saved>(init.saved === undefined ? {} : init.saved);
  const [view, setView] = createSignal<LayoutView | null>(init.view === undefined ? { ...(fixture.layoutViewSample as LayoutView), icons: 0 } : init.view);
  const [sceneOn, setSceneOn] = createSignal<boolean | null>(init.sceneOn === undefined ? true : init.sceneOn);
  const asked: Asked[] = [];
  const ask = (name: WidgetName, place: Place | null, sized?: boolean) =>
    new Promise<boolean>((resolve) => asked.push({ name, place, sized, answer: resolve }));
  const r = render(() => (
    <Layout
      saved={saved()}
      view={view()}
      sceneOn={sceneOn()}
      states={states()}
      online={online()}
      his={{ here: false, signedIn: null }}
      place={(name, p, sized) => ask(name, p, sized)}
      reset={(name) => ask(name, null)}
    />
  ));
  const copy = r.container.querySelector<HTMLElement>(".layout-copy")!;
  // jsdom lays nothing out: the copy is drawn 402 by 252 pixels at (99, 49),
  // its 1-pixel border round a 400 by 250 inside at (100, 50), where the
  // chips are placed (and the pointer measured).
  copy.getBoundingClientRect = () => ({ left: 99, top: 49, width: 402, height: 252, right: 501, bottom: 301, x: 99, y: 49, toJSON() {} });
  for (const [k, v] of [["clientLeft", 1], ["clientTop", 1], ["clientWidth", 400], ["clientHeight", 250]] as const) {
    Object.defineProperty(copy, k, { value: v, configurable: true });
  }
  const chip = (name: WidgetName) => r.container.querySelector<HTMLButtonElement>(`.layout-chip[data-widget="${name}"]`)!;
  return { ...r, copy, chip, asked, setSaved, setView, setSceneOn, setStates, setOnline };
}

/** A pointer event as Chromium sends one (jsdom has no PointerEvent). */
function pointer(type: string, at: { x: number; y: number }, button = 0, id = 7): MouseEvent {
  const e = new MouseEvent(type, { clientX: at.x, clientY: at.y, button, bubbles: true, cancelable: true });
  Object.defineProperty(e, "pointerId", { value: id });
  return e;
}

/** Where on the screen (client pixels) a point in percent of the copy's
 * inside is. */
const onCopy = (x: number, y: number) => ({ x: 100 + (x * 400) / 100, y: 50 + (y * 250) / 100 });

/** A chip's box: its card's corner (control.css draws it there from --x
 * and --y) and its size. */
const at = (el: HTMLElement) => ({
  left: el.style.getPropertyValue("--x"),
  top: el.style.getPropertyValue("--y"),
  width: el.style.width,
  height: el.style.height,
});

/** Let the saving's awaits run. */
const settle = async () => {
  for (let i = 0; i < 5; i++) await Promise.resolve();
};

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
});

describe("Settings › Layout", () => {
  it("shows a chip for each card where the scene draws it, at its size", () => {
    const t = setup({ saved: { desk: { x: 40, y: 12.5, scale: 1.25 } } });
    const sample = fixture.layoutViewSample;
    expect(t.chip("clock").textContent).toBe(CARD_NAMES.clock);
    expect(t.chip("weather").textContent).toBe("Weather");
    expect(t.chip("desk").textContent).toBe("His desk");
    expect(t.chip("agenda").textContent).toBe("Agenda");
    expect(t.chip("inbox").textContent).toBe("Inbox");
    // The agenda and the inbox at their defaults, in the second column.
    expect([at(t.chip("agenda")).left, at(t.chip("inbox")).left]).toEqual([`${DEFAULTS.agenda.x}%`, `${DEFAULTS.inbox.x}%`]);
    // The clock at its default, at the size the scene measured.
    expect(at(t.chip("clock"))).toEqual({
      left: `${DEFAULTS.clock.x}%`, top: `${DEFAULTS.clock.y}%`, width: `${sample.sizes.clock.w}%`, height: `${sample.sizes.clock.h}%`,
    });
    // His desk where it was put, its measured size times its scale.
    expect(at(t.chip("desk"))).toEqual({ left: "40%", top: "12.5%", width: `${9.75 * 1.25}%`, height: `${13.5 * 1.25}%` });
    // The weather isn't drawn yet: its usual size.
    const aspect = sample.work.width / sample.work.height;
    expect(t.chip("weather").style.width).toBe(`${sizeAt("weather", { ...(sample as LayoutView), sizes: {} }).w}%`);
    // The copy is the primary monitor's work area's shape.
    expect(t.copy.style.aspectRatio).toBe(String(aspect));
    expect(t.chip("desk").getAttribute("aria-label")).toBe("His desk: 40% across, 12.5% down");
    // The clock is chosen to begin with.
    expect(t.chip("clock").getAttribute("aria-pressed")).toBe("true");
    expect(t.chip("desk").getAttribute("aria-pressed")).toBe("false");
  });

  it("shows a card at the edge drawn in as larger text needs, and saves nothing for it", async () => {
    const sample = { ...(fixture.layoutViewSample as LayoutView), sizes: {} };
    const t = setup({ saved: { desk: { x: 80, y: 40, scale: 1 } }, view: sample });
    expect(at(t.chip("desk")).left).toBe("80%");
    t.setView({ ...sample, page: { ...sample.page!, text: 1.3 } });
    const { left, top, width } = at(t.chip("desk"));
    expect(parseFloat(left)).toBeLessThan(80);
    expect(parseFloat(left) + parseFloat(width)).toBeLessThanOrEqual(100);
    expect(top).toBe("40%");
    vi.advanceTimersByTime(1000);
    await settle();
    expect(t.asked).toEqual([]);
    t.setView(sample);
    expect(at(t.chip("desk")).left).toBe("80%");
  });

  it("begins the cards after the desktop's icons, in a band it says the meaning of", () => {
    const says = /icons are usually in the faint band/;
    const t = setup({ saved: { inbox: { x: 2, y: 38, scale: 1 } }, view: fixture.layoutViewSample as LayoutView });
    const band = () => t.copy.querySelector<HTMLElement>(".layout-icons");
    // 152 of 3840 pixels; the clock past them and a gap of 8 at the
    // monitor's 2.5, and the second column where it was.
    expect(parseFloat(band()!.style.width)).toBeCloseTo((152 / 3840) * 100, 9);
    expect(band()!.getAttribute("aria-hidden")).toBe("true");
    expect(t.getByText(says).id, "not said of every chip").toBe("");
    for (const n of ["clock", "weather", "desk"] as const) expect(at(t.chip(n)).left, n).toBe("4.5%");
    expect([at(t.chip("agenda")).left, at(t.chip("inbox")).left], "placed, it stays").toEqual(["30%", "2%"]);
    // Put back, a card has its place past them again.
    t.setSaved({ clock: { x: 50, y: 50, scale: 1 } });
    fireEvent.click(t.getByRole("button", { name: "Put back the clock" }));
    expect(at(t.chip("clock")).left).toBe("4.5%");
    t.setView({ ...(fixture.layoutViewSample as LayoutView), icons: 0 });
    expect(band()).toBeNull();
    expect(t.queryByText(says)).toBeNull();
    t.setView(null);
    expect(band()).toBeNull();
  });

  it("follows the scene's sizes and the monitor as the shell says them", () => {
    const t = setup({ view: null });
    expect(t.copy.style.aspectRatio).toBe(String(16 / 10));
    t.setView({ work: { width: 1000, height: 1000 }, page: { height: 1000, dpr: 1, text: 1 }, icons: 0, sizes: { clock: { w: 20, h: 10 } } });
    expect(t.copy.style.aspectRatio).toBe("1");
    expect(t.chip("clock").style.width).toBe("20%");
  });

  it("waits for the settings", () => {
    const t = setup({ saved: null, sceneOn: null });
    expect(t.queryByText("The study scene is off"), "not before it is known").toBeNull();
    for (const n of ["clock", "weather", "desk", "agenda", "inbox"] as const) expect(t.chip(n).disabled, n).toBe(true);
    const sliders = t.getAllByRole("slider");
    expect(sliders).toHaveLength(3);
    for (const s of sliders) expect(s.hasAttribute("disabled")).toBe(true);
    expect(waits(t.getByRole("button", { name: /^Put back / }))).toBe(true);
    t.chip("clock").dispatchEvent(pointer("pointerdown", onCopy(4, 4)));
    fireEvent.keyDown(t.chip("clock"), { key: "ArrowRight" });
    vi.advanceTimersByTime(SAVE_AFTER_MS * 2);
    expect(t.asked).toHaveLength(0);
  });

  it("drags a card, shows it at once, and saves it once let go", async () => {
    const t = setup();
    const desk = t.chip("desk");
    // Taken hold of 2% right of and 2% below its corner.
    desk.dispatchEvent(pointer("pointerdown", onCopy(DEFAULTS.desk.x + 2, DEFAULTS.desk.y + 2)));
    expect(desk.getAttribute("aria-pressed")).toBe("true");
    expect(desk.classList.contains("dragging")).toBe(true);
    expect(document.activeElement).toBe(desk);
    desk.dispatchEvent(pointer("pointermove", onCopy(50, 20)));
    expect(at(desk).left).toBe("48%");
    expect(at(desk).top).toBe("18%");
    // Settings that arrive meanwhile leave it where the pointer has it.
    t.setSaved({ clock: { x: 9, y: 9, scale: 1 } });
    expect(at(desk).left).toBe("48%");
    desk.dispatchEvent(pointer("pointermove", onCopy(51, 20)));
    expect(t.asked, "not while it moves").toHaveLength(0);
    desk.dispatchEvent(pointer("pointerup", onCopy(51, 20)));
    expect(desk.classList.contains("dragging")).toBe(false);
    expect(t.asked.map((a) => [a.name, a.place])).toEqual([["desk", { x: 49, y: 18, scale: 1 }]]);
    // Shown where it was let go of until the save is answered, then where
    // the settings say.
    t.setSaved({ clock: { x: 9, y: 9, scale: 1 }, desk: { x: 49, y: 18, scale: 1 } });
    t.asked[0]!.answer(true);
    await settle();
    expect(at(desk).left).toBe("49%");
    // Moves after the let-go aren't the drag's.
    desk.dispatchEvent(pointer("pointermove", onCopy(80, 80)));
    vi.advanceTimersByTime(SAVE_AFTER_MS * 2);
    expect(t.asked).toHaveLength(1);
    expect(at(desk).left).toBe("49%");
  });

  it("chooses the card pressed, even when its window gives no focus", () => {
    const t = setup();
    const desk = t.chip("desk");
    desk.focus = () => {};
    desk.dispatchEvent(pointer("pointerdown", onCopy(4, 51)));
    expect(desk.getAttribute("aria-pressed")).toBe("true");
    expect(t.chip("clock").getAttribute("aria-pressed")).toBe("false");
    desk.dispatchEvent(pointer("pointerup", onCopy(4, 51)));
  });

  it("drags with one pointer at a time", () => {
    const t = setup();
    const desk = t.chip("desk");
    desk.dispatchEvent(pointer("pointerdown", onCopy(DEFAULTS.desk.x + 2, DEFAULTS.desk.y + 2)));
    // A second finger on the same chip is no second drag, and its moves aren't the drag's.
    const second = (type: string, x: number, y: number) => pointer(type, onCopy(x, y), 0, 8);
    desk.dispatchEvent(second("pointerdown", 10, 60));
    desk.dispatchEvent(second("pointermove", 80, 80));
    expect(at(desk).left).toBe(`${DEFAULTS.desk.x}%`);
    desk.dispatchEvent(pointer("pointermove", onCopy(50, 20)));
    expect(at(desk)).toMatchObject({ left: "48%", top: "18%" });
    // Its lifting doesn't end the drag.
    desk.dispatchEvent(second("pointerup", 80, 80));
    expect(desk.classList.contains("dragging")).toBe(true);
    desk.dispatchEvent(pointer("pointermove", onCopy(52, 20)));
    expect(at(desk).left).toBe("50%");
    desk.dispatchEvent(pointer("pointerup", onCopy(52, 20)));
    expect(desk.classList.contains("dragging")).toBe(false);
    expect(t.asked.map((a) => a.place)).toEqual([{ x: 50, y: 18, scale: 1 }]);
  });

  it("lets a change made while a save is out wait its moment too", async () => {
    const t = setup();
    const clock = t.chip("clock");
    fireEvent.keyDown(clock, { key: "ArrowRight" });
    vi.advanceTimersByTime(SAVE_AFTER_MS);
    expect(t.asked).toHaveLength(1);
    vi.advanceTimersByTime(20);
    fireEvent.keyDown(clock, { key: "ArrowRight" });
    t.asked[0]!.answer(true);
    await settle();
    expect(t.asked, "not at once").toHaveLength(1);
    vi.advanceTimersByTime(SAVE_AFTER_MS - 1);
    expect(t.asked).toHaveLength(1);
    vi.advanceTimersByTime(1);
    expect(t.asked.map((a) => a.place)).toEqual([{ x: 4, y: 3, scale: 1 }, { x: 5, y: 3, scale: 1 }]);
  });

  it("lets a card waiting behind another card's save wait its moment again when changed", async () => {
    const t = setup();
    fireEvent.keyDown(t.chip("clock"), { key: "ArrowRight" });
    vi.advanceTimersByTime(10);
    fireEvent.keyDown(t.chip("weather"), { key: "ArrowRight" });
    vi.advanceTimersByTime(SAVE_AFTER_MS);
    // The clock's save is out; the weather is ready behind it.
    expect(t.asked.map((a) => a.name)).toEqual(["clock"]);
    vi.advanceTimersByTime(5);
    fireEvent.keyDown(t.chip("weather"), { key: "ArrowRight" });
    t.asked[0]!.answer(true);
    await settle();
    expect(t.asked.map((a) => a.name), "the weather changed again: it waits").toEqual(["clock"]);
    vi.advanceTimersByTime(SAVE_AFTER_MS);
    expect(t.asked.map((a) => [a.name, a.place])).toEqual([
      ["clock", { x: 4, y: 3, scale: 1 }],
      ["weather", { x: 5, y: 22, scale: 1 }],
    ]);
  });

  it("lays a smaller chip over a bigger one, and the dragged one over all", () => {
    const t = setup({ saved: { clock: { x: 30, y: 30, scale: 2.5 }, desk: { x: 35, y: 35, scale: 0.5 } } });
    const z = (n: WidgetName) => Number(t.chip(n).style.zIndex);
    // His desk at half its size is now the smallest; the clock, at two and a half, the biggest.
    expect(z("desk")).toBeGreaterThan(z("weather"));
    expect(z("weather")).toBeGreaterThan(z("clock"));
    // Choosing doesn't raise it over a smaller one.
    fireEvent.click(t.chip("clock"));
    expect(z("clock")).toBeLessThan(z("desk"));
    t.chip("clock").dispatchEvent(pointer("pointerdown", onCopy(31, 31)));
    expect(z("clock")).toBeGreaterThan(z("desk"));
    t.chip("clock").dispatchEvent(pointer("pointerup", onCopy(31, 31)));
    expect(z("clock")).toBeLessThan(z("desk"));
  });

  it("leaves the sliders' values to the sliders, for a screen reader", () => {
    const t = setup();
    const slider = t.getByRole("slider", { name: "Size of the clock" });
    expect(slider.getAttribute("aria-valuetext")).toBe("100%");
    const shown = t.getByText("100%");
    expect(shown.getAttribute("aria-hidden")).toBe("true");
    expect(t.container.querySelector("output")).toBeNull();
  });

  it("takes a press with a pixel's drift as a choice, not a drag", () => {
    const t = setup();
    const clock = t.chip("clock");
    const from = onCopy(DEFAULTS.clock.x + 1, DEFAULTS.clock.y + 1);
    clock.dispatchEvent(pointer("pointerdown", from));
    clock.dispatchEvent(pointer("pointermove", { x: from.x + 1, y: from.y + 1 }));
    clock.dispatchEvent(pointer("pointerup", { x: from.x + 1, y: from.y + 1 }));
    vi.advanceTimersByTime(SAVE_AFTER_MS * 2);
    expect(t.asked).toHaveLength(0);
    expect(at(clock).left).toBe(`${DEFAULTS.clock.x}%`);
    expect(clock.getAttribute("aria-pressed")).toBe("true");
    // Past the dead zone it is a drag, from where it was taken hold of.
    clock.dispatchEvent(pointer("pointerdown", from));
    clock.dispatchEvent(pointer("pointermove", { x: from.x + DRAG_AFTER_PX, y: from.y }));
    expect(at(clock).left).toBe(`${DEFAULTS.clock.x + 1}%`);
    clock.dispatchEvent(pointer("pointerup", { x: from.x + DRAG_AFTER_PX, y: from.y }));
    expect(t.asked.map((a) => a.place)).toEqual([{ ...DEFAULTS.clock, x: DEFAULTS.clock.x + 1 }]);
  });

  it("keeps a card on the copy as it is moved or sized, at the larger of its size and its usual one", async () => {
    // His desk is drawn 9.75% by 13.5% at scale 1 (the fixture's sizes),
    // but kept on the screen at its usual size there, at its tallest:
    // 300 by 236 CSS pixels, 19.53% by 25.09%. So no further than 80.4%
    // across and 74.9% down.
    const t = setup();
    const desk = t.chip("desk");
    desk.dispatchEvent(pointer("pointerdown", onCopy(DEFAULTS.desk.x + 1, DEFAULTS.desk.y + 1)));
    desk.dispatchEvent(pointer("pointermove", onCopy(120, 140)));
    expect(at(desk)).toMatchObject({ left: "80.4%", top: "74.9%" });
    desk.dispatchEvent(pointer("pointerup", onCopy(120, 140)));
    expect(t.asked.map((a) => a.place)).toEqual([{ x: 80.4, y: 74.9, scale: 1 }]);
    t.setSaved({ desk: { x: 80.4, y: 74.9, scale: 1 } });
    t.asked[0]!.answer(true);
    await settle();
    // Its Across slider ends there too.
    const across = t.getByRole("slider", { name: "How far across his desk sits" }) as HTMLInputElement;
    expect(across.max).toBe("80.4");
    // Bigger, it is drawn in as far as it must be.
    fireEvent.input(t.getByRole("slider", { name: "Size of his desk" }), { target: { value: "2" } });
    expect(at(desk)).toMatchObject({ left: "60.9%", top: "49.8%" });
    expect(across.max).toBe("60.9");
    // The arrow keys stop at the edges.
    fireEvent.keyDown(desk, { key: "ArrowRight", shiftKey: true });
    expect(at(desk).left).toBe("60.9%");
    fireEvent.keyDown(t.chip("clock"), { key: "ArrowLeft", shiftKey: true });
    expect(at(t.chip("clock")).left).toBe("0%");
  });

  it("sets each slider's ends before its value, so another card's ends never clamp it", async () => {
    const t = setup({ saved: { clock: { x: 88, y: 3, scale: 1 } } });
    for (const [name, times] of [["desk", 1], ["weather", 2]] as const) {
      for (let i = 0; i < times; i++) {
        fireEvent.keyDown(t.chip(name), { key: "ArrowDown" });
        vi.advanceTimersByTime(SAVE_AFTER_MS);
        t.asked.at(-1)!.answer(true);
        await settle();
      }
    }
    fireEvent.click(t.chip("clock"));
    const across = t.getByRole("slider", { name: "How far across the clock sits" }) as HTMLInputElement;
    expect(across.value).toBe("88");
    expect(Number(across.max)).toBeGreaterThanOrEqual(88);
    expect(across.getAttribute("aria-valuetext")).toBe("88% across");
  });

  it("takes a card put past its reach hold of again as it is drawn in, so it follows at once", () => {
    // A portrait 1080x1920 primary: the weather, saved at 84.7% on a wider
    // screen, can be kept no further than 50.7% here.
    const t = setup({
      saved: { weather: { x: 84.7, y: 22, scale: 1 } },
      view: { work: { width: 1080, height: 1872 }, page: { height: 1920, dpr: 1, text: 1 }, icons: 0, sizes: {} },
    });
    const weather = t.chip("weather");
    weather.dispatchEvent(pointer("pointerdown", onCopy(90, 25)));
    weather.dispatchEvent(pointer("pointermove", onCopy(91, 25)));
    expect(at(weather).left).toBe("50.7%");
    // From there it follows the pointer: 10% left is 10% left.
    weather.dispatchEvent(pointer("pointermove", onCopy(81, 25)));
    expect(at(weather).left).toBe("40.7%");
    // Taken hold of again that once only: pushed past the edge again and
    // back, it waits at the edge until the pointer is where it took hold.
    weather.dispatchEvent(pointer("pointermove", onCopy(120, 25)));
    expect(at(weather).left).toBe("50.7%");
    weather.dispatchEvent(pointer("pointermove", onCopy(95, 25)));
    expect(at(weather).left).toBe("50.7%");
    weather.dispatchEvent(pointer("pointerup", onCopy(95, 25)));
  });

  it("keeps where it was taken hold of through a drag past the edge and back", () => {
    // His desk can go no further than 80.4% across (the fixture's screen).
    const t = setup();
    const desk = t.chip("desk");
    desk.dispatchEvent(pointer("pointerdown", onCopy(DEFAULTS.desk.x + 1, DEFAULTS.desk.y + 1)));
    desk.dispatchEvent(pointer("pointermove", onCopy(30, DEFAULTS.desk.y + 1)));
    desk.dispatchEvent(pointer("pointermove", onCopy(120, DEFAULTS.desk.y + 1)));
    expect(at(desk).left).toBe("80.4%");
    // Coming back, it waits at the edge until the pointer is back where it
    // took hold of it, a percent in: then it follows again.
    desk.dispatchEvent(pointer("pointermove", onCopy(85, DEFAULTS.desk.y + 1)));
    expect(at(desk).left).toBe("80.4%");
    desk.dispatchEvent(pointer("pointermove", onCopy(70, DEFAULTS.desk.y + 1)));
    expect(at(desk).left).toBe("69%");
    desk.dispatchEvent(pointer("pointerup", onCopy(70, DEFAULTS.desk.y + 1)));
  });

  it("keeps where it was taken hold of when a drag starts by pushing a card flush at an edge", () => {
    // His desk saved at its reach across (80.4%), pressed a percent in from
    // its left edge and pushed on past the copy: it stays, and coming back
    // it waits until the pointer is where it took hold.
    const t = setup({ saved: { desk: { x: 80.4, y: 50, scale: 1 } } });
    const desk = t.chip("desk");
    desk.dispatchEvent(pointer("pointerdown", onCopy(81.4, 51)));
    for (const x of [90, 110, 130]) desk.dispatchEvent(pointer("pointermove", onCopy(x, 51)));
    expect(at(desk).left).toBe("80.4%");
    desk.dispatchEvent(pointer("pointermove", onCopy(100, 51)));
    expect(at(desk).left).toBe("80.4%");
    desk.dispatchEvent(pointer("pointermove", onCopy(71.4, 51)));
    expect(at(desk).left).toBe("70.4%");
    desk.dispatchEvent(pointer("pointerup", onCopy(71.4, 51)));
  });

  it("moves the chosen card a percent with the place sliders' arrow keys, five with Shift, each said", () => {
    const t = setup();
    fireEvent.click(t.chip("weather"));
    const across = t.getByRole("slider", { name: "How far across the weather sits" }) as HTMLInputElement;
    fireEvent.keyDown(across, { key: "ArrowRight" });
    expect(at(t.chip("weather")).left).toBe("4%");
    expect(across.getAttribute("aria-valuetext")).toBe("4% across");
    fireEvent.keyDown(across, { key: "ArrowRight", shiftKey: true });
    expect(at(t.chip("weather")).left).toBe("9%");
    fireEvent.keyDown(across, { key: "ArrowLeft" });
    expect(at(t.chip("weather")).left).toBe("8%");
    const down = t.getByRole("slider", { name: "How far down the weather sits" }) as HTMLInputElement;
    fireEvent.keyDown(down, { key: "ArrowUp" });
    expect(at(t.chip("weather")).top).toBe("23%");
    // To the edge and no further, and saved a moment after the last.
    for (let i = 0; i < 30; i++) fireEvent.keyDown(across, { key: "ArrowRight", shiftKey: true });
    expect(across.value).toBe(across.max);
    vi.advanceTimersByTime(SAVE_AFTER_MS);
    expect(t.asked).toHaveLength(1);
    // Its words to a tenth.
    expect([tenths(40), tenths(40.25), tenths(3.14)]).toEqual(["40", "40.3", "3.1"]);
  });

  it("reads a place saved by hand on the editor's grid", () => {
    const t = setup({ saved: { weather: { x: 50.05, y: 22.04, scale: 1.234 } } });
    fireEvent.click(t.chip("weather"));
    expect(at(t.chip("weather"))).toMatchObject({ left: "50.1%", top: "22%" });
    const on = (v: number, min: number, step: number) => Math.abs((v - min) / step - Math.round((v - min) / step)) < 1e-6;
    for (const s of t.getAllByRole("slider") as HTMLInputElement[]) {
      const [min, max, step, value] = [s.min, s.max, s.step, s.value].map(Number);
      expect(on(max, min, step) && on(value, min, step), s.getAttribute("aria-label")!).toBe(true);
    }
  });

  it("puts every slider's ends and values on its step", () => {
    // Off the grid, a range input holds a value to the step below: the end
    // could not be reached, and the thumb would disagree with its words.
    const t = setup({ view: { work: { width: 1080, height: 1872 }, page: { height: 1920, dpr: 1, text: 1 }, icons: 0, sizes: {} } });
    fireEvent.click(t.chip("desk"));
    const on = (v: number, min: number, step: number) => Math.abs((v - min) / step - Math.round((v - min) / step)) < 1e-6;
    for (const s of t.getAllByRole("slider") as HTMLInputElement[]) {
      const [min, max, step, value] = [s.min, s.max, s.step, s.value].map(Number);
      expect(on(max, min, step), `${s.getAttribute("aria-label")} max ${max} on ${step}`).toBe(true);
      expect(on(value, min, step), `${s.getAttribute("aria-label")} value ${value} on ${step}`).toBe(true);
    }
    expect([PLACE_STEP, SCALE_STEP]).toEqual([0.1, 0.01]);
  });

  it("stops the size slider at the largest size that fits the screen", () => {
    // A portrait 1080x1920 primary at 100%: his desk, 300 CSS pixels at the
    // monitor's scale of 2, is 55.56% of the width, and fits up to 1.79.
    const t = setup({ view: { work: { width: 1080, height: 1872 }, page: { height: 1920, dpr: 1, text: 1 }, icons: 0, sizes: {} } });
    fireEvent.click(t.chip("desk"));
    const size = t.getByRole("slider", { name: "Size of his desk" }) as HTMLInputElement;
    expect(size.max).toBe("1.79");
    fireEvent.input(size, { target: { value: "2.5" } });
    fireEvent.pointerUp(size);
    // 99.45% wide at 1.79: its corner drawn in to 0.5%.
    expect(t.asked.map((a) => a.place)).toEqual([{ x: 0.5, y: DEFAULTS.desk.y, scale: 1.79 }]);
  });

  it("gives a card sized up and back down its corner back, and sizes a moved card from where it is", async () => {
    const t = setup({ saved: { desk: { x: 75, y: 60, scale: 1 } } });
    fireEvent.click(t.chip("desk"));
    const size = t.getByRole("slider", { name: "Size of his desk" }) as HTMLInputElement;
    // Sized up, it is drawn in to stay on the screen...
    fireEvent.input(size, { target: { value: "2.5" } });
    const drawnIn = at(t.chip("desk"));
    expect(parseFloat(drawnIn.left)).toBeLessThan(75);
    expect(parseFloat(drawnIn.top)).toBeLessThan(60);
    // ...and saved there, let go of...
    fireEvent.pointerUp(size);
    const big = t.asked[0]!.place!;
    t.asked[0]!.answer(true);
    t.setSaved({ desk: big });
    await settle();
    // ...and sized back down, its corner is where it was.
    fireEvent.input(size, { target: { value: "1" } });
    expect(at(t.chip("desk"))).toMatchObject({ left: "75%", top: "60%" });
    fireEvent.pointerUp(size);
    expect(t.asked.map((a) => a.place)).toEqual([big, { x: 75, y: 60, scale: 1 }]);
    // Moved by anything else, it is sized from where it is then.
    fireEvent.keyDown(t.chip("desk"), { key: "ArrowLeft" });
    fireEvent.input(size, { target: { value: "2.5" } });
    fireEvent.input(size, { target: { value: "1" } });
    expect(at(t.chip("desk"))).toMatchObject({ left: "74%", top: "60%" });
  });

  it("forgets the size slider's corner once the card is moved, even back to where the slider put it", () => {
    const t = setup({ saved: { desk: { x: 75, y: 60, scale: 1 } } });
    fireEvent.click(t.chip("desk"));
    const size = t.getByRole("slider", { name: "Size of his desk" }) as HTMLInputElement;
    fireEvent.input(size, { target: { value: "2.5" } });
    const drawnIn = at(t.chip("desk"));
    // A step left and back: where the slider put it, but put there by the
    // keys, so the slider works from there.
    fireEvent.keyDown(t.chip("desk"), { key: "ArrowLeft" });
    fireEvent.keyDown(t.chip("desk"), { key: "ArrowRight" });
    expect(at(t.chip("desk"))).toEqual(drawnIn);
    fireEvent.input(size, { target: { value: "1" } });
    expect(at(t.chip("desk"))).toMatchObject({ left: drawnIn.left, top: drawnIn.top });
  });

  it("forgets the size slider's corner once another card is chosen, not as its own is pressed again", () => {
    const t = setup({ saved: { desk: { x: 75, y: 60, scale: 1 } } });
    fireEvent.click(t.chip("desk"));
    fireEvent.input(t.getByRole("slider", { name: "Size of his desk" }), { target: { value: "2.5" } });
    // Pressed again, chosen already: nothing moved, so its corner comes back.
    fireEvent.click(t.chip("desk"));
    fireEvent.input(t.getByRole("slider", { name: "Size of his desk" }), { target: { value: "1" } });
    expect(at(t.chip("desk"))).toMatchObject({ left: "75%", top: "60%" });
    fireEvent.input(t.getByRole("slider", { name: "Size of his desk" }), { target: { value: "2.5" } });
    const drawnIn = at(t.chip("desk"));
    fireEvent.click(t.chip("clock"));
    fireEvent.click(t.chip("desk"));
    fireEvent.input(t.getByRole("slider", { name: "Size of his desk" }), { target: { value: "1" } });
    expect(at(t.chip("desk"))).toMatchObject({ left: drawnIn.left, top: drawnIn.top });
  });

  it("sizes a card from where its settings now say, once they no longer have it where the slider put it", async () => {
    const t = setup({ saved: { desk: { x: 75, y: 60, scale: 1 } } });
    fireEvent.click(t.chip("desk"));
    const size = t.getByRole("slider", { name: "Size of his desk" }) as HTMLInputElement;
    fireEvent.input(size, { target: { value: "2.5" } });
    fireEvent.pointerUp(size);
    t.asked[0]!.answer(true);
    // Its settings changed elsewhere since.
    t.setSaved({ desk: { x: 10, y: 20, scale: 2.5 } });
    await settle();
    fireEvent.input(size, { target: { value: "1" } });
    expect(at(t.chip("desk"))).toMatchObject({ left: "10%", top: "20%" });
  });

  it("shows a card saved by hand past the edge where it is, its sliders' ends not short of it", () => {
    const t = setup({ saved: { weather: { x: 99, y: 99, scale: 1 } } });
    expect(at(t.chip("weather"))).toMatchObject({ left: "99%", top: "99%" });
    fireEvent.click(t.chip("weather"));
    const down = t.getByRole("slider", { name: "How far down the weather sits" }) as HTMLInputElement;
    expect([down.max, down.value]).toEqual(["99", "99"]);
    // Moved, it comes back on to the screen.
    fireEvent.keyDown(t.chip("weather"), { key: "ArrowUp" });
    expect(Number(at(t.chip("weather")).top.replace("%", ""))).toBeLessThan(90);
    // The copy's frame lights while a chip in it has the focus, for a chip
    // showing too little of itself for its own ring (jsdom matches no :has).
    const css = readFileSync(join(process.cwd(), "src", "control", "control.css"), "utf8");
    expect(css).toMatch(/\.layout-copy:has\(\.layout-chip:focus-visible\) \{\s*outline: 2px solid var\(--text-hi\);/);
  });

  it("lays a chip mostly past an edge over one showing more of itself", () => {
    // His desk, saved by hand at 99% across, shows a sliver there; the
    // clock, at 95%, lies over that sliver, but shows more of itself.
    const t = setup({ saved: { desk: { x: 99, y: 50, scale: 1 }, clock: { x: 95, y: 50, scale: 1.75 } } });
    const z = (n: WidgetName) => Number(t.chip(n).style.zIndex);
    expect(z("desk")).toBeGreaterThan(z("clock"));
  });

  it("names its place sliders Across and Down, as their labels say", () => {
    const t = setup();
    for (const [name, label] of [["Across", "How far across the clock sits"], ["Down", "How far down the clock sits"]]) {
      const slider = t.getByRole("slider", { name: label });
      const shown = slider.parentElement!.querySelector(".layout-slider-name")!;
      expect(shown.textContent).toBe(name);
      expect(label.toLowerCase()).toContain(name.toLowerCase());
    }
  });

  it("saves nothing for a press that doesn't move, or another button's", () => {
    const t = setup();
    t.chip("weather").dispatchEvent(pointer("pointerdown", onCopy(4, 23)));
    t.chip("weather").dispatchEvent(pointer("pointerup", onCopy(4, 23)));
    expect(t.chip("weather").getAttribute("aria-pressed")).toBe("true");
    t.chip("desk").dispatchEvent(pointer("pointerdown", onCopy(4, 51), 2));
    t.chip("desk").dispatchEvent(pointer("pointermove", onCopy(60, 60), 2));
    vi.advanceTimersByTime(SAVE_AFTER_MS * 2);
    expect(t.asked).toHaveLength(0);
    expect(at(t.chip("desk")).left).toBe(`${DEFAULTS.desk.x}%`);
  });

  it("moves the chosen card with the arrow keys, saving a moment after the last, one save at a time", async () => {
    const t = setup();
    const clock = t.chip("clock");
    fireEvent.keyDown(clock, { key: "ArrowRight" });
    fireEvent.keyDown(clock, { key: "ArrowRight" });
    fireEvent.keyDown(clock, { key: "ArrowDown", shiftKey: true });
    expect(at(clock)).toMatchObject({ left: "5%", top: "8%" });
    vi.advanceTimersByTime(SAVE_AFTER_MS - 1);
    expect(t.asked).toHaveLength(0);
    vi.advanceTimersByTime(1);
    expect(t.asked.map((a) => a.place)).toEqual([{ x: 5, y: 8, scale: 1 }]);
    // Moved again while that save is out: shown, and saved after it.
    fireEvent.keyDown(clock, { key: "ArrowLeft" });
    fireEvent.keyDown(t.chip("weather"), { key: "ArrowUp" });
    expect(at(clock).left).toBe("4%");
    expect(t.chip("weather").getAttribute("aria-pressed")).toBe("true");
    vi.advanceTimersByTime(SAVE_AFTER_MS * 2);
    expect(t.asked, "never two at once").toHaveLength(1);
    t.asked[0]!.answer(true);
    await settle();
    expect(t.asked.map((a) => [a.name, a.place])).toEqual([
      ["clock", { x: 5, y: 8, scale: 1 }],
      ["clock", { x: 4, y: 8, scale: 1 }],
    ]);
    // The first answered with the settings of its time: the newer is still
    // shown.
    expect(at(clock).left).toBe("4%");
    t.asked[1]!.answer(true);
    await settle();
    expect(t.asked.map((a) => [a.name, a.place]).slice(2)).toEqual([["weather", { x: 3, y: 21, scale: 1 }]]);
    // Other keys move nothing.
    fireEvent.keyDown(clock, { key: "Enter" });
    fireEvent.keyDown(clock, { key: "a" });
    vi.advanceTimersByTime(SAVE_AFTER_MS * 2);
    expect(t.asked).toHaveLength(3);
  });

  it("puts a refused card back where the settings have it", async () => {
    const t = setup({ saved: { clock: { x: 30, y: 30, scale: 1 } } });
    fireEvent.keyDown(t.chip("clock"), { key: "ArrowRight" });
    vi.advanceTimersByTime(SAVE_AFTER_MS);
    expect(at(t.chip("clock")).left).toBe("31%");
    t.asked[0]!.answer(false);
    await settle();
    expect(at(t.chip("clock")).left).toBe("30%");
  });

  it("sizes the chosen card with the slider, saving once it is let go", async () => {
    const t = setup();
    fireEvent.click(t.chip("weather"));
    expect(t.chip("weather").getAttribute("aria-pressed")).toBe("true");
    const slider = t.getByRole("slider", { name: "Size of the weather" }) as HTMLInputElement;
    expect(slider.value).toBe("1");
    expect(t.getByText("100%")).toBeTruthy();
    const width = parseFloat(t.chip("weather").style.width);
    fireEvent.input(slider, { target: { value: "1.5" } });
    expect(parseFloat(t.chip("weather").style.width)).toBeCloseTo(width * 1.5, 9);
    expect(t.getByText("150%")).toBeTruthy();
    expect(t.asked).toHaveLength(0);
    fireEvent.pointerUp(slider);
    expect(t.asked.map((a) => [a.name, a.place])).toEqual([["weather", { ...DEFAULTS.weather, scale: 1.5 }]]);
  });

  it("waits its moment after the slider's key steps, as after the chips'", () => {
    const t = setup();
    const slider = t.getByRole("slider", { name: "Size of the clock" }) as HTMLInputElement;
    for (const v of ["1.05", "1.1", "1.15"]) {
      fireEvent.input(slider, { target: { value: v } });
      fireEvent.change(slider, { target: { value: v } });
      vi.advanceTimersByTime(SAVE_AFTER_MS - 10);
    }
    expect(t.asked).toHaveLength(0);
    vi.advanceTimersByTime(10);
    expect(t.asked.map((a) => a.place)).toEqual([{ ...DEFAULTS.clock, scale: 1.15 }]);
  });

  it("puts the chosen card across and down with sliders, no drag needed", () => {
    const t = setup();
    fireEvent.click(t.chip("desk"));
    const across = t.getByRole("slider", { name: "How far across his desk sits" }) as HTMLInputElement;
    const down = t.getByRole("slider", { name: "How far down his desk sits" }) as HTMLInputElement;
    expect([across.value, down.value]).toEqual([String(DEFAULTS.desk.x), String(DEFAULTS.desk.y)]);
    expect(across.getAttribute("aria-valuetext")).toBe(`${DEFAULTS.desk.x}% across`);
    fireEvent.input(across, { target: { value: "70" } });
    fireEvent.input(down, { target: { value: "15" } });
    expect(at(t.chip("desk"))).toMatchObject({ left: "70%", top: "15%" });
    expect(down.getAttribute("aria-valuetext")).toBe("15% down");
    fireEvent.pointerUp(down);
    expect(t.asked.map((a) => [a.name, a.place])).toEqual([["desk", { x: 70, y: 15, scale: 1 }]]);
    expect(t.getByText("Where his desk sits")).toBeTruthy();
  });

  it("chooses a card when it is pressed, not as the focus passes it", () => {
    const t = setup();
    // Tabbing past the weather and his desk to the sliders chooses neither.
    t.chip("weather").focus();
    t.chip("desk").focus();
    expect(t.chip("clock").getAttribute("aria-pressed")).toBe("true");
    expect(t.getByRole("slider", { name: "Size of the clock" })).toBeTruthy();
    // Space or Enter on a button is its click.
    fireEvent.click(t.chip("weather"));
    expect(t.chip("weather").getAttribute("aria-pressed")).toBe("true");
    expect(t.getByRole("slider", { name: "Size of the weather" })).toBeTruthy();
    // Each chip says how it is moved.
    const hint = t.container.querySelector(`#${t.chip("clock").getAttribute("aria-describedby")}`);
    expect(hint?.textContent).toContain("arrow keys");
  });

  it("puts the chosen card back where it sat at first, at once", async () => {
    const t = setup({ saved: { desk: { x: 60, y: 70, scale: 2 } } });
    const back = t.getByRole("button", { name: /^Put back / });
    // The clock has no place of its own to forget.
    expect(waits(back)).toBe(true);
    fireEvent.click(t.chip("desk"));
    expect(t.getByText("Put his desk back")).toBeTruthy();
    // Its name says which card it puts back.
    expect(back.getAttribute("aria-label")).toBe("Put back his desk");
    expect(waits(back)).toBe(false);
    expect(t.getByText("Where it sat at first, at its first size.")).toBeTruthy();
    back.focus();
    fireEvent.click(back);
    expect(t.asked.map((a) => [a.name, a.place])).toEqual([["desk", null]]);
    // Nothing more for it to do: the focus goes to his desk's chip.
    expect(document.activeElement).toBe(t.chip("desk"));
    expect(at(t.chip("desk"))).toMatchObject({ left: `${DEFAULTS.desk.x}%`, top: `${DEFAULTS.desk.y}%` });
    expect(waits(back)).toBe(true);
    expect(t.getByText("It is where it sat at first, at its first size.")).toBeTruthy();
    t.setSaved({});
    t.asked[0]!.answer(true);
    await settle();
    expect(at(t.chip("desk")).left).toBe(`${DEFAULTS.desk.x}%`);
    expect(waits(back)).toBe(true);
  });

  it("says when the study scene is off, and keeps working", () => {
    const t = setup({ sceneOn: false });
    expect(t.getByText("The study scene is off")).toBeTruthy();
    expect(t.copy.classList.contains("off")).toBe(false);
    // Still placed and saved while it is off: where it goes is kept.
    expect(t.chip("clock").disabled).toBe(false);
    fireEvent.keyDown(t.chip("clock"), { key: "ArrowDown" });
    vi.advanceTimersByTime(SAVE_AFTER_MS);
    expect(t.asked.map((a) => [a.name, a.place])).toEqual([["clock", { x: 3, y: 4, scale: 1 }]]);
    t.setSceneOn(true);
    expect(t.queryByText("The study scene is off")).toBeNull();
  });

  it("says how the cards stand, as that changes and as time passes, while the scene is on (plan 22, R25)", () => {
    const t = setup();
    const said = () => t.queryByText("What they show")?.parentElement?.querySelector(".row-desc")?.textContent ?? null;
    expect(said(), "not before the shell has said").toBeNull();
    const now = performance.now();
    t.setStates({ fed: ["clock", "desk", "weather"], heard: { clock: { ttlS: 120, at: now }, desk: { ttlS: 0, at: now }, weather: { ttlS: 1800, at: now } } });
    expect(said()).toBe("Clock, Weather, His desk: up to date. Agenda, Inbox: need Google, on your own desk.");
    // The clock's two minutes pass with nothing heard: no event says so.
    vi.advanceTimersByTime(120_000 + STATES_EVERY_MS);
    expect(said()).toBe("Clock: last heard 2 min ago. Weather, His desk: up to date. Agenda, Inbox: need Google, on your own desk.");
    t.setOnline(false);
    expect(said()).toBe("He is without his brain. The cards keep what he last said, and say when that was.");
    t.setSceneOn(false);
    expect(said(), "no cards to say it of").toBeNull();
  });

  it("stops looking once it closes", () => {
    const t = setup();
    expect(vi.getTimerCount()).toBe(1);
    t.unmount();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("saves a change still waiting when it closes", () => {
    const t = setup();
    fireEvent.keyDown(t.chip("clock"), { key: "ArrowDown" });
    t.unmount();
    expect(t.asked.map((a) => a.place)).toEqual([{ x: 3, y: 4, scale: 1 }]);
  });
});
