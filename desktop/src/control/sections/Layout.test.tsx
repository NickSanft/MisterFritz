import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { createSignal } from "solid-js";
import { fireEvent, render, within } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import { DEFAULTS, LARGE_DEFAULTS, WIDGETS, type Place, type WidgetName } from "../../wallpaper/widgets/layout";
import { CARDS_AT_FIRST, type Cards, type Scene } from "../../shared/settings";
import type { CardStates, CardWords, LayoutView } from "../api";
import { sizeAt } from "../layoutEdit";
import { CARD_NAMES } from "../cardStates";
import { DRAG_AFTER_PX, Layout, PLACE_STEP, RUN_MS, SAVE_AFTER_MS, SCALE_STEP, STATES_EVERY_MS, UNDO_MAX, tenths } from "./Layout";
import { waits } from "../waits";

type Saved = Partial<Record<WidgetName, Place>> | null;

/** Every card, small: their first places are `DEFAULTS`. */
const SMALL: Cards = { ...CARDS_AT_FIRST, drawings: false, spread: false };

/** A save the test answers when it likes. */
interface Asked {
  name: WidgetName;
  place: Place | null;
  sized?: boolean;
  answer: (ok: boolean) => void;
}

function setup(init: {
  saved?: Saved; view?: LayoutView | null; sceneOn?: boolean | null; scene?: Scene; states?: CardStates | null; online?: boolean | null;
  words?: CardWords; cards?: Partial<Cards> | null;
} = {}) {
  const [cards, setCards] = createSignal<Cards | null>(init.cards === null ? null : { ...SMALL, ...init.cards });
  const set = vi.fn();
  const [states, setStates] = createSignal<CardStates | null>(init.states ?? null);
  const [online, setOnline] = createSignal<boolean | null>(init.online === undefined ? true : init.online);
  const [saved, setSaved] = createSignal<Saved>(init.saved === undefined ? {} : init.saved);
  const [view, setView] = createSignal<LayoutView | null>(init.view === undefined ? { ...(fixture.layoutViewSample as LayoutView), icons: 0 } : init.view);
  const [sceneOn, setSceneOn] = createSignal<boolean | null>(init.sceneOn === undefined ? true : init.sceneOn);
  const [words, setWords] = createSignal<CardWords>(init.words ?? {});
  const peek = vi.fn();
  const asked: Asked[] = [];
  const ask = (name: WidgetName, place: Place | null, sized?: boolean) =>
    new Promise<boolean>((resolve) => asked.push({ name, place, sized, answer: resolve }));
  const r = render(() => (
    <Layout
      saved={saved()}
      cards={cards()}
      set={set}
      view={view()}
      sceneOn={sceneOn()}
      scene={init.scene ?? "quiet"}
      states={states()}
      words={words()}
      askKey="Ctrl+Alt+F"
      format={{ locale: "en-US", hour12: true, hourDigits: 1 }}
      online={online()}
      his={{ here: false, signedIn: null }}
      place={(name, p, sized) => ask(name, p, sized)}
      reset={(name) => ask(name, null)}
      peek={peek}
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
  return { ...r, copy, chip, asked, setSaved, setView, setSceneOn, setStates, setOnline, setWords, setCards: (c: Partial<Cards>) => setCards({ ...SMALL, ...c }), set, peek };
}

/** A pointer event as Chromium sends one (jsdom has no PointerEvent), with
 * Alt held but where `free` is false: a card goes where the pointer has it,
 * and on no line. */
function pointer(type: string, at: { x: number; y: number }, button = 0, id = 7, free = true): MouseEvent {
  const e = new MouseEvent(type, { clientX: at.x, clientY: at.y, button, altKey: free, bubbles: true, cancelable: true });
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
    expect(t.chip("desk").getAttribute("aria-label")).toBe("His desk: 40% across, 12.5% down, over another card");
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
    t.setView({ work: { width: 1000, height: 1000 }, page: { height: 1000, dpr: 1, text: 1 }, icons: 0, him: null, sizes: { clock: { w: 20, h: 10 } } });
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
    // 300 by 229 CSS pixels, 19.53% by 24.34%. So no further than 80.4%
    // across and 75.6% down.
    const t = setup();
    const desk = t.chip("desk");
    desk.dispatchEvent(pointer("pointerdown", onCopy(DEFAULTS.desk.x + 1, DEFAULTS.desk.y + 1)));
    desk.dispatchEvent(pointer("pointermove", onCopy(120, 140)));
    expect(at(desk)).toMatchObject({ left: "80.4%", top: "75.6%" });
    desk.dispatchEvent(pointer("pointerup", onCopy(120, 140)));
    expect(t.asked.map((a) => a.place)).toEqual([{ x: 80.4, y: 75.6, scale: 1 }]);
    t.setSaved({ desk: { x: 80.4, y: 75.6, scale: 1 } });
    t.asked[0]!.answer(true);
    await settle();
    // Its Across slider ends there too.
    const across = t.getByRole("slider", { name: "How far across his desk sits" }) as HTMLInputElement;
    expect(across.max).toBe("80.4");
    // Bigger, it is drawn in as far as it must be.
    fireEvent.input(t.getByRole("slider", { name: "Size of his desk" }), { target: { value: "2" } });
    expect(at(desk)).toMatchObject({ left: "60.9%", top: "51.3%" });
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
      view: { work: { width: 1080, height: 1872 }, page: { height: 1920, dpr: 1, text: 1 }, icons: 0, him: null, sizes: {} },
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
    const t = setup({ view: { work: { width: 1080, height: 1872 }, page: { height: 1920, dpr: 1, text: 1 }, icons: 0, him: null, sizes: {} } });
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
    const t = setup({ view: { work: { width: 1080, height: 1872 }, page: { height: 1920, dpr: 1, text: 1 }, icons: 0, him: null, sizes: {} } });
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
    const of = (card: string) => t.getByText(card, { selector: ".row-title" }).parentElement!.querySelector(".row-desc")!.textContent;
    expect(of("Clock"), "not before the shell has said").toBe("The time and the date.");
    expect(said()).toBeNull();
    const now = performance.now();
    t.setStates({ fed: ["clock", "desk", "weather"], heard: { clock: { ttlS: 120, at: now }, desk: { ttlS: 0, at: now }, weather: { ttlS: 1800, at: now } } });
    expect(of("Clock")).toBe("The time and the date. Up to date.");
    expect(of("Agenda")).toBe("What is left of your day, from your Google calendar. Needs Google, on your own desk.");
    // The clock's two minutes pass with nothing heard: no event says so.
    vi.advanceTimersByTime(120_000 + STATES_EVERY_MS);
    expect(of("Clock")).toBe("The time and the date. Last heard 2 min ago.");
    expect(of("His desk")).toMatch(/ Up to date\.$/);
    expect(said()).toBeNull();
    t.setOnline(false);
    expect(of("Clock")).toBe("The time and the date.");
    expect(said()).toBe("He is without his brain. The cards keep what he last said, and say when that was.");
    t.setSceneOn(false);
    expect(said(), "no cards to say it of").toBeNull();
    t.setOnline(true);
    expect(of("Clock")).toBe("The time and the date.");
  });

  describe("which cards show, and how much they say (plan 28, F9)", () => {
    const toggle = (t: ReturnType<typeof setup>, name: string) => t.getByRole("switch", { name });
    const radio = (t: ReturnType<typeof setup>, name: string) => t.getByRole("radio", { name });

    it("is a switch for each, by its name", () => {
      const t = setup({ cards: { inbox: false } });
      const switches = t.getAllByRole("switch");
      expect(switches.map((s) => [s.getAttribute("aria-label"), s.getAttribute("aria-checked")])).toEqual([
        ["Show the clock", "true"], ["Show the weather", "true"], ["Show his desk", "true"], ["Show your agenda", "true"], ["Show your inbox", "false"],
        ["Show his bells", "false"], ["Show the omen", "false"], ["Show Tyria", "false"], ["Drawings on the cards", "false"],
      ]);
      for (const s of switches) fireEvent.click(s);
      expect(t.set.mock.calls).toEqual([["cards.clock", false], ["cards.weather", false], ["cards.desk", false], ["cards.agenda", false], ["cards.inbox", true],
        ["cards.bells", true], ["cards.omen", true], ["cards.tyria", true], ["cards.drawings", true]]);
      // As the settings say, not as it was pressed.
      expect(toggle(t, "Show the clock").getAttribute("aria-checked")).toBe("true");
      t.setCards({ clock: false });
      expect(toggle(t, "Show the clock").getAttribute("aria-checked")).toBe("false");
    });

    it("has a quieter way for the three with the owner's own words, while they show", () => {
      const t = setup({ cards: { agendaTitles: false } });
      const chosen = () => t.getAllByRole("radio").filter((r) => r.getAttribute("aria-checked") === "true").map((r) => r.textContent);
      expect(chosen()).toEqual(["All of it", "Times only", "Subjects"]);
      for (const less of ["His note only", "Titles", "Count only"]) fireEvent.click(radio(t, less));
      expect(t.set.mock.calls).toEqual([["cards.deskWords", false], ["cards.agendaTitles", true], ["cards.inboxSubjects", false]]);
      t.setCards({ desk: false, inbox: false, deskWords: false });
      expect(chosen()).toEqual(["Titles"]);
      t.setCards({ deskWords: false });
      expect(chosen(), "kept while it was hidden").toEqual(["His note only", "Titles", "Subjects"]);
      // His bells have one too, once they are there.
      t.setCards({ bells: true });
      expect(chosen()).toEqual(["All of it", "Titles", "Subjects", "Words"]);
      fireEvent.click(t.getAllByRole("radio").filter((r) => r.textContent === "Times only").at(-1)!);
      expect(t.set.mock.calls.at(-1)).toEqual(["cards.bellWords", false]);
    });

    it("has each card open or shut, as a click on it has, and shut until then", () => {
      const t = setup();
      const all = () => within(t.getByRole("group", { name: "Cards that are open" })).getAllByRole<HTMLButtonElement>("button");
      const open = () => all().filter((b) => b.getAttribute("aria-pressed") === "true").map((b) => b.textContent);
      const press = (name: string) => fireEvent.click(all().find((b) => b.textContent === name)!);
      expect([all().map((b) => b.textContent), open()]).toEqual([["Clock", "Weather", "His desk", "Agenda", "Inbox"], []]);
      press("Agenda");
      t.setCards({ tyria: true, bells: true, omen: true, open: ["agenda", "clock"] });
      expect([all().at(-1)!.textContent, all().length, open()], "the bells and the omen don't").toEqual(["Tyria", 6, ["Clock", "Agenda"]]);
      // The last opened is over the others; one shut leaves them as they are.
      press("Tyria");
      press("Agenda");
      expect(t.set.mock.calls).toEqual([["cards.open", ["agenda"]], ["cards.open", ["agenda", "clock", "tyria"]], ["cards.open", ["clock"]]]);
      // One that is to say less can't be opened, and says why.
      t.setCards({ deskWords: false, inboxSubjects: false, agendaTitles: false, open: ["desk", "agenda"] });
      expect([all().filter((b) => b.disabled).map((b) => [b.textContent, b.title]), open()]).toEqual([
        [["His desk", "It says his note only, as you chose above."], ["Inbox", "It says the count only, as you chose above."]], ["Agenda"]]);
      t.setCards({ clock: false, weather: false, desk: false, agenda: false, inbox: false, omen: true });
      expect(t.queryByRole("group", { name: "Cards that are open" })).toBeNull();
    });

    it("has their drawings, and the first places that leave room for them (plan 28, F8)", () => {
      const t = setup();
      const tops = () => WIDGETS.map((n) => at(t.chip(n)).top);
      expect(tops()).toEqual(WIDGETS.map((n) => `${DEFAULTS[n].y}%`));
      // Round places chosen before there were any, the rest stay.
      t.setCards({ drawings: true });
      expect(tops()).toEqual(WIDGETS.map((n) => `${DEFAULTS[n].y}%`));
      t.setCards({ spread: true });
      expect(tops()).toEqual(WIDGETS.map((n) => `${LARGE_DEFAULTS[n].y}%`));
      // And none moves for being small.
      t.setCards({ drawings: false, spread: true });
      expect(tops()).toEqual(WIDGETS.map((n) => `${LARGE_DEFAULTS[n].y}%`));
    });

    it("waits for the settings", () => {
      const t = setup({ cards: null });
      for (const s of t.getAllByRole("switch")) expect((s as HTMLButtonElement).disabled).toBe(true);
      for (const r of t.getAllByRole("radio")) expect((r as HTMLButtonElement).disabled).toBe(true);
    });

    it("leaves a hidden card its chip, a broken edge with why in it, and out of what lies over what", () => {
      const t = setup({ saved: { inbox: { x: 30, y: 4, scale: 1 } }, cards: { inbox: false } });
      expect(t.chip("inbox").textContent).toBe("Inboxhidden");
      expect(t.chip("inbox").classList.contains("absent")).toBe(true);
      expect(t.chip("inbox").getAttribute("aria-label")).toBe("Inbox: 30% across, 4% down, not on your desktop: hidden");
      expect(t.container.querySelector(".layout-chip.over")).toBeNull();
      // The three that wait to be asked for are hidden as it is.
      expect(t.container.querySelectorAll(".layout-chip.absent")).toHaveLength(4);
      // It is still placed, for when it is back.
      fireEvent.keyDown(t.chip("inbox"), { key: "ArrowDown" });
      vi.advanceTimersByTime(SAVE_AFTER_MS);
      expect(t.asked.map((a) => a.name)).toEqual(["inbox"]);
      t.setCards({});
      expect(t.chip("inbox").textContent).toBe("Inbox");
      expect(t.container.querySelectorAll(".layout-chip.over")).toHaveLength(2);
      // One he has nothing for says what it needs.
      t.setStates({ fed: ["clock", "weather", "desk"], heard: {} });
      expect(t.chip("agenda").textContent).toBe("Agendaneeds Google");
      const css = readFileSync(join(process.cwd(), "src/control/control.css"), "utf8").replace(/\r\n/g, "\n");
      expect(css).toMatch(/\n\.layout-chip\.absent \{\n {2}border-style: dashed;/);
      expect(css).toMatch(/\n\.layout-why::before \{\n {2}content: "\\00b7";/);
    });
  });

  describe("the study itself, and a peek at it (plan 22, R27)", () => {
    let told: (() => void)[] = [];
    beforeEach(() => {
      told = [];
      vi.stubGlobal("ResizeObserver", class {
        constructor(tell: () => void) { told.push(tell); }
        observe() {}
        disconnect() { told = []; }
      });
    });
    afterEach(() => void vi.unstubAllGlobals());
    const CLOCK = { payload: { now: "2026-12-07T10:00:00-06:00", zone: "America/Chicago" }, at: 0, ttlS: 0 };
    const DESK = { payload: { last: null, note: null }, at: 0, ttlS: 0 };
    const wide = (t: ReturnType<typeof setup>, width: number) => {
      Object.defineProperty(t.copy, "clientWidth", { value: width, configurable: true });
      told.forEach((tell) => tell());
    };
    const drawn = (t: ReturnType<typeof setup>) => [...t.copy.querySelectorAll<HTMLElement>(".layout-cards .widget")].map((e) => e.dataset.widget);
    const peeks = (t: ReturnType<typeof setup>) => t.getByRole("button", { name: "Peek" });

    it("draws none of a card the owner has hidden, whatever it has to say, and puts its chip under the rest", () => {
      const t = setup({ words: { clock: CLOCK, desk: DESK }, cards: { desk: false } });
      wide(t, 1200);
      expect(drawn(t)).toEqual(["clock"]);
      expect([t.chip("clock").textContent, t.chip("desk").textContent]).toEqual(["", "His deskhidden"]);
      const z = (n: WidgetName) => Number(t.chip(n).style.zIndex);
      expect(z("desk")).toBeLessThan(Number(t.copy.querySelector<HTMLElement>(".layout-cards")!.style.zIndex));
      expect(z("desk")).toBeLessThan(z("clock"));
      t.setCards({ clock: false });
      expect(drawn(t)).toEqual(["desk"]);
    });

    it("draws the cards heard under chips with no name, where there is room to read them", () => {
      const t = setup({ words: { clock: CLOCK, desk: DESK, weather: { payload: { temperature: "hot" }, at: 0, ttlS: 0 } } });
      expect(drawn(t)).toEqual([]);
      wide(t, 400);
      expect(drawn(t), "too small to read").toEqual([]);
      expect(t.chip("clock").textContent).toBe("Clock");
      wide(t, 640);
      expect(drawn(t)).toEqual(["clock", "desk"]);
      expect(t.copy.querySelector(".desk-empty")!.textContent).toContain("Ctrl+Alt+F");
      const names = (["clock", "weather", "desk"] as const).map((n) => [t.chip(n).textContent, t.chip(n).classList.contains("real")]);
      expect(names).toEqual([["", true], ["Weather", false], ["", true]]);
      expect(t.chip("clock").getAttribute("aria-label")).toBe("Clock: 3% across, 3% down");
      t.setWords({ desk: DESK });
      expect([drawn(t), t.chip("clock").textContent]).toEqual([["desk"], "Clock"]);
      // With the scene off its words are nowhere, here either.
      t.setSceneOn(false);
      expect([drawn(t), t.chip("desk").textContent]).toEqual([[], "His desk"]);
      t.setSceneOn(true);
      expect(drawn(t)).toEqual(["desk"]);
      t.setView(null);
      expect(drawn(t)).toEqual([]);
      expect(told).toHaveLength(1);
      t.unmount();
      expect(told, "watches the copy no more").toHaveLength(0);
    });

    it("names a card made too small to read, and a clock the scene can't tell the time by", () => {
      const t = setup({ words: { clock: CLOCK, desk: DESK } });
      wide(t, 640);
      fireEvent.click(t.chip("desk"));
      const size = t.getByRole("slider", { name: "Size of his desk" });
      const named = () => [t.chip("desk").textContent, t.chip("desk").classList.contains("real"), t.chip("clock").textContent];
      expect(named()).toEqual(["", true, ""]);
      fireEvent.input(size, { target: { value: "0.5" } });
      expect(named()).toEqual(["His desk", false, ""]);
      // Large enough again; and it alone, on a copy too small for the rest.
      fireEvent.input(size, { target: { value: "1.75" } });
      wide(t, 400);
      expect(named()).toEqual(["", true, "Clock"]);
      wide(t, 640);
      t.setWords({ clock: { ...CLOCK, payload: { ...CLOCK.payload, zone: "Mars/Olympus" } } });
      expect([drawn(t), t.chip("clock").textContent]).toEqual([[], "Clock"]);
    });

    it("takes the card that is seen where two lie over one another, one inside another all the same", () => {
      const at = (x: number, y: number, scale = 1): Place => ({ x, y, scale });
      const z = (t: ReturnType<typeof setup>, n: WidgetName) => Number(t.chip(n).style.zIndex);
      const sizes = { weather: { w: 10, h: 10 }, desk: { w: 20, h: 20 } };
      const view = { work: { width: 1920, height: 1040 }, page: { height: 1080, dpr: 1, text: 1 }, icons: 0, him: null, sizes };
      const WEATHER = { temperature: 51.3, feels_like: 47.9, high: 58.1, low: 39.2, unit: "F", code: 2, summary: "Partly cloudy", wind: 7.4,
        wind_unit: "mph", is_day: true, observed_at: "2026-12-07T09:45-06:00" };
      const words = { clock: CLOCK, desk: DESK, weather: { payload: WEATHER, at: 0, ttlS: 0 } };
      const t = setup({ view, words, saved: { weather: at(35, 35), desk: at(40, 40) } });
      // Named, the smaller is on top; drawn, his desk is painted over it.
      expect(z(t, "weather")).toBeGreaterThan(z(t, "desk"));
      wide(t, 700);
      expect(drawn(t)).toEqual(["clock", "weather", "desk"]);
      // Out past any one of its sides, there is some of it to press.
      for (const [x, y] of [[35, 35], [35, 45], [55, 45], [45, 35], [45, 55]] as const) {
        t.setSaved({ weather: at(x, y), desk: at(40, 40) });
        expect(z(t, "weather"), `${x}, ${y}`).toBeLessThan(z(t, "desk"));
      }
      // Under his desk altogether, it could be pressed nowhere.
      t.setSaved({ weather: at(45, 45), desk: at(40, 40) });
      expect(z(t, "weather")).toBeGreaterThan(z(t, "desk"));
      // Put on its far edges, and past them by what its place is rounded.
      t.setSaved({ weather: at(50.1, 50.1), desk: at(40, 40) });
      expect(z(t, "weather")).toBeGreaterThan(z(t, "desk"));
      // One too small to read has its name over any drawn.
      t.setSaved({ weather: at(35, 35, 0.5), desk: at(38, 38) });
      expect([t.chip("weather").textContent, z(t, "weather") > z(t, "desk")]).toEqual(["Weather", true]);
    });

    it("has the cards drawn over the chips of those the scene doesn't draw", () => {
      const saved = { clock: { x: 40, y: 40, scale: 1 }, agenda: { x: 39, y: 39, scale: 2 } };
      const t = setup({ words: { clock: CLOCK, desk: DESK }, saved });
      const z = (n: WidgetName) => Number(t.chip(n).style.zIndex);
      const cards = () => Number(t.copy.querySelector<HTMLElement>(".layout-cards")!.style.zIndex);
      // By name alone, by size, as ever, whether anything was heard for one.
      expect(z("clock")).toBeGreaterThan(z("agenda"));
      t.setSaved({ desk: { x: 10, y: 10, scale: 2 }, weather: { x: 12, y: 12, scale: 1 } });
      expect(z("weather")).toBeGreaterThan(z("desk"));
      t.setSaved(saved);
      wide(t, 640);
      expect(drawn(t)).toEqual(["clock", "desk"]);
      for (const n of ["weather", "agenda", "inbox"] as const) expect(z(n), n).toBeLessThan(cards());
      for (const n of ["clock", "desk"] as const) expect(z(n), n).toBeGreaterThanOrEqual(cards());
      // The bigger of those under the smaller; and the clock, inside one,
      // still where the scene paints it, under his desk.
      expect(z("weather")).toBeGreaterThan(z("agenda"));
      expect(z("clock")).toBeLessThan(z("desk"));
      // One of them, dragged, is over all.
      t.chip("agenda").dispatchEvent(pointer("pointerdown", onCopy(40, 40)));
      expect(z("agenda")).toBeGreaterThan(z("desk"));
      t.chip("agenda").dispatchEvent(pointer("pointerup", onCopy(40, 40)));
    });

    it("keeps the drawn clock's time while Layout is open", () => {
      vi.useFakeTimers();
      try {
        const t = setup({ words: { clock: { ...CLOCK, at: performance.now() } } });
        wide(t, 640);
        const time = () => t.copy.querySelector(".clock-time")!.textContent;
        expect(time()).toContain("10:00");
        vi.advanceTimersByTime(3 * 60_000);
        expect(time()).toContain("10:03");
      } finally {
        vi.useRealTimers();
      }
    });

    it("has Tyria shut on the copy, open or not: it is placed as it is shut", () => {
      const tyria = { done: 1, of: 4, claimed: false, why: null, resets_at: "2026-12-30T00:00:00Z", read_at: "2026-12-29T02:05:00Z",
        daily: [{ title: "Log In", track: "PvE", now: 1, of: 1, claimed: false }], week: null };
      const now = performance.now();
      const t = setup({ cards: { tyria: true }, saved: { tyria: { x: 84, y: 80, scale: 1 } },
        words: { clock: { payload: { now: "2026-12-28T20:10:00-06:00", zone: "America/Chicago" }, at: now, ttlS: 0 }, tyria: { payload: tyria, at: now, ttlS: 1800 } } });
      wide(t, 640);
      const seen = () => {
        const card = t.copy.querySelector<HTMLElement>('.layout-cards .widget[data-widget="tyria"]')!;
        return [card.classList.contains("open"), card.style.left, card.style.top, at(t.chip("tyria")).left, at(t.chip("tyria")).top];
      };
      const shut = seen();
      expect(shut[0]).toBe(false);
      t.setCards({ tyria: true, open: ["tyria", "clock"] });
      expect(seen()).toEqual(shut);
      expect(t.copy.querySelector(".layout-cards .open")).toBeNull();
    });

    it("moves a card with its chip, before it is saved, and puts it back with it", () => {
      const t = setup({ words: { clock: CLOCK }, saved: { clock: { x: 10, y: 20, scale: 1 } } });
      wide(t, 640);
      const left = () => t.copy.querySelector<HTMLElement>('.widget[data-widget="clock"]')!.style.left;
      expect(left()).toBe("192px");
      fireEvent.keyDown(t.chip("clock"), { key: "ArrowRight" });
      expect(left()).toBe("211.2px");
      fireEvent.click(t.getByRole("button", { name: "Put back the clock" }));
      expect(left()).toBe("57.6px");
    });

    it("outlines him where he stands, and says so while he is there", () => {
      const t = setup();
      const said = () => t.queryByText("Fritz's window is outlined where he stands, with his circle's ring round him.");
      const ring = () => t.copy.querySelector(".layout-ring");
      expect(ring()).not.toBeNull();
      // The study off, he stands there with no circle.
      t.setSceneOn(false);
      expect([ring(), said()]).toEqual([null, null]);
      expect(t.getByText("Fritz's window is outlined where he stands.")).toBeTruthy();
      t.setSceneOn(true);
      expect(parseFloat(t.copy.querySelector<HTMLElement>(".layout-him")!.style.left)).toBeCloseTo((2600 * 100) / 3840);
      expect(said()).not.toBeNull();
      t.setView({ ...(fixture.layoutViewSample as LayoutView), him: null });
      expect([t.copy.querySelector(".layout-him, .layout-ring"), said()]).toEqual([null, null]);
      t.unmount();
      // His study has no circle.
      const room = setup({ scene: "study" });
      expect([room.copy.querySelector(".layout-him") !== null, room.copy.querySelector(".layout-ring")]).toEqual([true, null]);
      expect(room.getByText("Fritz's window is outlined where he stands.")).toBeTruthy();
      room.unmount();
      // The orrery is as large round him.
      const sky = setup({ scene: "orrery" });
      expect(sky.copy.querySelector(".layout-ring")).not.toBeNull();
      expect(sky.getByText("Fritz's window is outlined where he stands, with the orrery's day round him.")).toBeTruthy();
    });

    it("peeks once a press, by the mouse, the keys or a voice command, with the last change saved", () => {
      const t = setup();
      const press = (type: string, init: MouseEventInit, pointerType = "mouse") =>
        peeks(t).dispatchEvent(Object.assign(new MouseEvent(type, { bubbles: true, cancelable: true, ...init }), { pointerType }));
      fireEvent.keyDown(t.chip("clock"), { key: "ArrowRight" });
      expect(t.asked).toHaveLength(0);
      press("pointerdown", { button: 0 });
      expect(t.asked, "saved first").toHaveLength(1);
      press("click", { detail: 1 });
      expect(t.peek).toHaveBeenCalledTimes(1);
      press("pointerdown", { button: 2 });
      expect(t.peek).toHaveBeenCalledTimes(1);
      // A key held repeats; and is no click besides.
      for (const [key, n] of [[" ", 2], ["Enter", 3]] as const) {
        expect(fireEvent.keyDown(peeks(t), { key })).toBe(false);
        expect(fireEvent.keyDown(peeks(t), { key, repeat: true })).toBe(false);
        expect(t.peek).toHaveBeenCalledTimes(n);
      }
      expect(fireEvent.keyDown(peeks(t), { key: "Tab" })).toBe(true);
      press("click", { detail: 0 }, "");
      expect(t.peek).toHaveBeenCalledTimes(4);
      // A finger's or a pen's is one as it lifts, a tap or held long.
      for (const [way, n] of [["touch", 5], ["pen", 6]] as const) {
        press("pointerdown", { button: 0 }, way);
        expect(t.peek).toHaveBeenCalledTimes(n - 1);
        press("pointerup", { button: 0 }, way);
        press("click", { detail: 1 }, way);
        expect(t.peek).toHaveBeenCalledTimes(n);
      }
      press("pointerup", { button: 0 });
      expect(t.peek).toHaveBeenCalledTimes(6);
    });

    it("has nothing to peek at while the study scene is off, or before the settings are here", () => {
      const t = setup({ sceneOn: false });
      const all = () => {
        peeks(t).dispatchEvent(Object.assign(new MouseEvent("pointerdown", { bubbles: true }), { pointerType: "mouse" }));
        fireEvent.keyDown(peeks(t), { key: "Enter" });
        peeks(t).click();
      };
      expect(waits(peeks(t))).toBe(true);
      expect(t.getByText("There are none to see while the study scene is off.")).toBeTruthy();
      all();
      t.setSceneOn(true);
      expect(waits(peeks(t))).toBe(false);
      t.setSaved(null);
      expect(waits(peeks(t))).toBe(true);
      all();
      expect(t.peek).not.toHaveBeenCalled();
    });
  });

  describe("lining up, overlaps and undoing (plan 22, R27)", () => {
    const line = (t: ReturnType<typeof setup>, way: "across" | "down") => t.copy.querySelector<HTMLElement>(`.layout-line.${way}`);
    const over = (t: ReturnType<typeof setup>) => t.container.querySelector(".layout-over")!.textContent;
    const button = (t: ReturnType<typeof setup>, name: string) => t.getByRole("button", { name });
    const undo = "Undo the last change";
    const were = "Back to how they were";
    /** The settings as each save so far leaves them, answered. */
    const saveAll = async (t: ReturnType<typeof setup>, saved: Partial<Record<WidgetName, Place>> = {}) => {
      const now = { ...saved };
      for (let i = 0; i < t.asked.length; i++) {
        const { name, place, answer } = t.asked[i]!;
        if (place) now[name] = place;
        else delete now[name];
        t.setSaved({ ...now });
        answer(true);
        await settle();
      }
      return now;
    };
    const drag = (t: ReturnType<typeof setup>, name: WidgetName, from: [number, number], to: [number, number][], free = true) => {
      const chip = t.chip(name);
      chip.dispatchEvent(pointer("pointerdown", onCopy(...from), 0, 7, free));
      for (const p of to) chip.dispatchEvent(pointer("pointermove", onCopy(...p), 0, 7, free));
      return () => chip.dispatchEvent(pointer("pointerup", onCopy(...to.at(-1)!), 0, 7, free));
    };

    it("puts a dragged card on the line its edge is near, and shows the line until it is let go", () => {
      const t = setup({ saved: { desk: { x: 50, y: 60, scale: 1 } } });
      // The clock's corner to within six of the copy's 400 pixels of his desk's.
      const done = drag(t, "clock", [3, 3], [[49.2, 33]], false);
      expect(at(t.chip("clock"))).toMatchObject({ left: "50%", top: "33%" });
      expect(line(t, "across")!.style.left).toBe("50%");
      expect(line(t, "across")!.getAttribute("aria-hidden")).toBe("true");
      expect(line(t, "down")).toBeNull();
      // Alt lets go of the line, as it is held.
      t.chip("clock").dispatchEvent(pointer("pointermove", onCopy(49.2, 33)));
      expect(at(t.chip("clock")).left).toBe("49.2%");
      expect(line(t, "across")).toBeNull();
      t.chip("clock").dispatchEvent(pointer("pointermove", onCopy(49.2, 33), 0, 7, false));
      expect(line(t, "across")).not.toBeNull();
      done();
      expect(line(t, "across")).toBeNull();
      expect(t.asked.map((a) => a.place)).toEqual([{ x: 50, y: 33, scale: 1 }]);
    });

    it("keeps Alt, let go of after a drag, from opening the window's menu, and leaves it alone else", () => {
      const t = setup();
      const alt = () => fireEvent.keyUp(t.chip("clock"), { key: "Alt" });
      expect(alt(), "not taken").toBe(true);
      drag(t, "clock", [3, 3], [[40, 40]])();
      expect(fireEvent.keyUp(t.chip("clock"), { key: "Shift" })).toBe(true);
      expect(alt()).toBe(false);
      expect(alt()).toBe(true);
      // And after a step by the keys, on a chip or a slider.
      for (const el of [t.chip("clock"), t.getByRole("slider", { name: "How far across the clock sits" })]) {
        fireEvent.keyDown(el, { key: "ArrowRight", altKey: true });
        expect(alt()).toBe(false);
      }
      fireEvent.keyDown(t.chip("clock"), { key: "ArrowRight" });
      expect(alt()).toBe(true);
    });

    it("moves a card by tenths with Alt and the arrow keys, on its chip and its sliders", () => {
      const t = setup();
      fireEvent.keyDown(t.chip("clock"), { key: "ArrowRight", altKey: true });
      expect(at(t.chip("clock")).left).toBe("3.1%");
      fireEvent.keyDown(t.getByRole("slider", { name: "How far down the clock sits" }), { key: "ArrowDown", altKey: true });
      expect(at(t.chip("clock")).top).toBe("2.9%");
    });

    it("marks the cards over one another and names them, but for one the scene doesn't draw", () => {
      const t = setup();
      expect(over(t)).toBe("");
      expect(t.container.querySelector(".layout-chip.over")).toBeNull();
      t.setSaved({ clock: { x: 31, y: 4, scale: 1 } });
      expect(over(t)).toBe("The clock and your agenda lie over one another.");
      expect([...t.container.querySelectorAll<HTMLElement>(".layout-chip.over")].map((c) => c.dataset.widget)).toEqual(["clock", "agenda"]);
      expect(t.chip("agenda").getAttribute("aria-label")).toBe("Agenda: 30% across, 3% down, over another card");
      t.setSaved({ clock: { x: 31, y: 4, scale: 1 }, desk: { x: 31, y: 4, scale: 1 } });
      expect(over(t)).toBe("The clock, his desk and your agenda lie over one another.");
      // The brain feeds this desk no agenda: there is no card there.
      const states = (fed: string[] | null): CardStates => ({ fed, heard: {} });
      t.setSaved({ clock: { x: 31, y: 4, scale: 1 } });
      t.setStates(states(["clock", "weather", "desk"]));
      expect(over(t)).toBe("");
      t.setStates(states(null));
      expect(over(t), "not said yet").not.toBe("");
      // Without his brain, the cards are those it last said.
      t.setOnline(false);
      t.setStates(states([]));
      expect(over(t), "nothing known of them").not.toBe("");
      const at = performance.now();
      t.setStates({ fed: [], heard: { clock: { ttlS: 0, at }, desk: { ttlS: 0, at } } });
      expect(over(t)).toBe("");
      t.setStates({ fed: [], heard: { clock: { ttlS: 0, at }, agenda: { ttlS: 0, at } } });
      expect(over(t)).toBe("The clock and your agenda lie over one another.");
    });

    it("undoes a whole drag at once, with Ctrl+Z or its button", async () => {
      const t = setup({ saved: { desk: { x: 60, y: 40.25, scale: 1 } } });
      expect(waits(button(t, undo))).toBe(true);
      expect(waits(button(t, were))).toBe(true);
      expect(t.getByText("None to take back.")).toBeTruthy();
      const done = drag(t, "desk", [61, 41], [[50, 30], [45, 25], [20, 20]]);
      // Not while it is dragged.
      fireEvent.keyDown(t.chip("desk"), { key: "z", ctrlKey: true });
      expect(at(t.chip("desk")).left).not.toBe("60%");
      done();
      let saved = await saveAll(t, { desk: { x: 60, y: 40.25, scale: 1 } });
      expect(waits(button(t, undo))).toBe(false);
      // Other chords are nobody's, and Z alone.
      for (const more of [{}, { ctrlKey: true, shiftKey: true }, { ctrlKey: true, altKey: true }]) {
        expect(fireEvent.keyDown(t.chip("desk"), { key: "z", ...more })).toBe(true);
      }
      t.asked.length = 0;
      // Wherever in the section the focus is, the key taken.
      expect(fireEvent.keyDown(t.getByRole("slider", { name: "Size of his desk" }), { key: "Z", ctrlKey: true })).toBe(false);
      // As it was saved, not as the copy rounds it.
      expect(t.asked.map((a) => [a.name, a.place])).toEqual([["desk", { x: 60, y: 40.25, scale: 1 }]]);
      expect(t.getByRole("status").textContent).toBe("Undone: his desk, now 60% across, 40.3% down.");
      saved = await saveAll(t, saved);
      expect(saved.desk).toEqual({ x: 60, y: 40.25, scale: 1 });
      expect(waits(button(t, undo))).toBe(true);
      // Nothing left: nothing asked.
      t.asked.length = 0;
      fireEvent.keyDown(t.chip("desk"), { key: "z", ctrlKey: true });
      expect(t.asked).toHaveLength(0);
    });

    it("undoes a run of one card's keys at once, and another's, or a later one, apart", async () => {
      const t = setup();
      const key = (name: WidgetName, k: string) => fireEvent.keyDown(t.chip(name), { key: k });
      key("clock", "ArrowRight");
      vi.advanceTimersByTime(RUN_MS - 1);
      key("clock", "ArrowRight");
      vi.advanceTimersByTime(RUN_MS - 1);
      key("clock", "ArrowDown");
      key("weather", "ArrowRight");
      vi.advanceTimersByTime(RUN_MS);
      key("weather", "ArrowRight");
      const x = (name: WidgetName) => at(t.chip(name)).left;
      expect([x("clock"), at(t.chip("clock")).top, x("weather")]).toEqual(["5%", "4%", "5%"]);
      fireEvent.click(button(t, undo));
      expect([x("clock"), x("weather")]).toEqual(["5%", "4%"]);
      fireEvent.click(button(t, undo));
      expect([x("clock"), x("weather")]).toEqual(["5%", "3%"]);
      expect(t.chip("weather").getAttribute("aria-pressed"), "the card it moved is chosen").toBe("true");
      fireEvent.click(button(t, undo));
      expect(t.chip("clock").getAttribute("aria-pressed")).toBe("true");
      expect([x("clock"), at(t.chip("clock")).top]).toEqual(["3%", "3%"]);
      expect(waits(button(t, undo))).toBe(true);
      // One that had no place of its own has none again.
      await saveAll(t);
      expect(t.asked.at(-1)).toMatchObject({ name: "clock", place: null });
    });

    it("undoes a slider's whole drag at once, however long it is held, and its keys' run apart", () => {
      const t = setup();
      const slider = t.getByRole("slider", { name: "How far across the clock sits" }) as HTMLInputElement;
      const to = (v: string) => fireEvent.input(slider, { target: { value: v } });
      fireEvent.pointerDown(slider);
      to("10");
      vi.advanceTimersByTime(RUN_MS * 5);
      to("20");
      fireEvent.keyDown(slider, { key: "z", ctrlKey: true });
      expect(at(t.chip("clock")).left, "not while it is held").toBe("20%");
      fireEvent.pointerUp(slider);
      fireEvent.keyDown(slider, { key: "ArrowRight" });
      expect(at(t.chip("clock")).left).toBe("21%");
      fireEvent.click(button(t, undo));
      expect(at(t.chip("clock")).left).toBe("20%");
      // Let go of elsewhere, or taken from the pointer: let go of too, and
      // saved. Another button takes no hold.
      const gone: (() => void)[] = [
        () => fireEvent.pointerUp(document.body), () => fireEvent.pointerCancel(slider), () => window.dispatchEvent(new Event("blur")),
      ];
      for (const lost of gone) {
        fireEvent.pointerDown(slider);
        to("30");
        lost();
        fireEvent.click(button(t, undo));
        expect(at(t.chip("clock")).left).toBe("20%");
      }
      slider.dispatchEvent(new MouseEvent("pointerdown", { button: 2, bubbles: true }));
      fireEvent.click(button(t, undo));
      expect(at(t.chip("clock")).left).toBe("3%");
    });

    it("puts every card back at once, and how they were, each undone as one", async () => {
      const start = { clock: { x: 40, y: 70, scale: 1 }, desk: { x: 60, y: 10, scale: 1.5 } };
      const t = setup({ saved: start });
      const lefts = () => (["clock", "weather", "desk"] as const).map((n) => at(t.chip(n)).left);
      fireEvent.keyDown(t.chip("weather"), { key: "ArrowRight", shiftKey: true });
      let saved = (vi.advanceTimersByTime(RUN_MS), await saveAll(t, start));
      expect(lefts()).toEqual(["40%", "8%", "60%"]);
      t.asked.length = 0;
      fireEvent.click(button(t, "Put all back"));
      expect(lefts()).toEqual(["3%", "3%", "3%"]);
      expect(t.getByRole("status").textContent).toBe("Every card is back where it sat at first.");
      saved = await saveAll(t, saved);
      expect(saved).toEqual({});
      expect(waits(button(t, "Put all back"))).toBe(true);
      expect(t.getByText("They are where they sat at first, at their first size.")).toBeTruthy();
      fireEvent.click(button(t, undo));
      expect(lefts()).toEqual(["40%", "8%", "60%"]);
      expect(t.getByRole("status").textContent).toBe("Undone: the clock, the weather and his desk.");
      // How they were: before the first change here, however many since.
      fireEvent.click(button(t, were));
      expect(lefts()).toEqual(["40%", "3%", "60%"]);
      expect(t.getByRole("status").textContent).toBe("Every card is back where it was.");
      expect(waits(button(t, were))).toBe(true);
      fireEvent.click(button(t, undo));
      expect(lefts()).toEqual(["40%", "8%", "60%"]);
      expect(waits(button(t, were))).toBe(false);
    });

    it("undoes Put back, and passes over a change the shell refused", async () => {
      const t = setup({ saved: { clock: { x: 40, y: 70, scale: 2 } } });
      fireEvent.click(button(t, "Put back the clock"));
      t.setSaved({});
      t.asked[0]!.answer(true);
      await settle();
      fireEvent.keyDown(t.chip("weather"), { key: "ArrowRight" });
      vi.advanceTimersByTime(SAVE_AFTER_MS);
      t.asked[1]!.answer(false);
      await settle();
      expect(at(t.chip("weather")).left).toBe("3%");
      fireEvent.click(button(t, undo));
      expect(t.asked.slice(2).map((a) => [a.name, a.place])).toEqual([["clock", { x: 40, y: 70, scale: 2 }]]);
      expect(at(t.chip("weather")).left).toBe("3%");
    });

    it("has an undoing the shell refused to try again, and says the same twice as twice", async () => {
      const t = setup({ saved: { clock: { x: 10, y: 10, scale: 1 } } });
      const right = () => fireEvent.keyDown(t.chip("clock"), { key: "ArrowRight" });
      const left = () => at(t.chip("clock")).left;
      right();
      vi.advanceTimersByTime(RUN_MS);
      const first = await saveAll(t);
      right();
      vi.advanceTimersByTime(RUN_MS);
      await saveAll(t, first);
      expect(left()).toBe("12%");
      for (const how of [false, true]) {
        t.asked.length = 0;
        fireEvent.click(button(t, undo));
        expect(left()).toBe("11%");
        expect(t.asked).toHaveLength(1);
        if (how) t.setSaved({ clock: t.asked[0]!.place! });
        t.asked[0]!.answer(how);
        await settle();
        expect(left()).toBe(how ? "11%" : "12%");
      }
      // Moved to the same place again, and undone again: said again.
      const said = () => t.getByRole("status").textContent!;
      const once = said();
      expect(once.trim()).toBe("Undone: the clock, now 11% across, 10% down.");
      right();
      vi.advanceTimersByTime(RUN_MS);
      fireEvent.click(button(t, undo));
      expect(said().trim()).toBe(once.trim());
      expect(said()).not.toBe(once);
      fireEvent.click(button(t, undo));
      expect(left()).toBe("10%");
      expect(waits(button(t, undo))).toBe(true);
    });

    it("forgets a refused undoing once another has gone further back", async () => {
      const t = setup({ saved: { clock: { x: 10, y: 10, scale: 1 } } });
      for (let i = 0; i < 2; i++) {
        fireEvent.keyDown(t.chip("clock"), { key: "ArrowRight" });
        vi.advanceTimersByTime(RUN_MS);
      }
      await saveAll(t);
      t.asked.length = 0;
      fireEvent.click(button(t, undo));
      fireEvent.click(button(t, undo));
      t.asked[0]!.answer(false);
      await settle();
      expect(at(t.chip("clock")).left).toBe("10%");
      expect(waits(button(t, undo)), "nothing to go forward to").toBe(true);
    });

    it("goes back no more than so many changes", () => {
      const t = setup();
      for (let i = 0; i < UNDO_MAX + 3; i++) {
        fireEvent.keyDown(t.chip("clock"), { key: i % 2 ? "ArrowLeft" : "ArrowRight" });
        vi.advanceTimersByTime(RUN_MS);
      }
      let n = 0;
      while (!waits(button(t, undo)) && n < UNDO_MAX * 2) {
        fireEvent.click(button(t, undo));
        n += 1;
      }
      expect(n).toBe(UNDO_MAX);
      // As after the third of them all, a step to the right.
      expect(at(t.chip("clock")).left).toBe("4%");
      expect(t.getByText("Undo goes back no further. Back to how they were does.")).toBeTruthy();
      fireEvent.click(button(t, were));
      expect(at(t.chip("clock")).left).toBe("3%");
      // Three seconds on GitHub's machines as a rule, and more on a slow day.
    }, 30_000);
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
