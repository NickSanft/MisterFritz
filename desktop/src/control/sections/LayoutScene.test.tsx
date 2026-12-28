import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { createSignal } from "solid-js";
import { render } from "@solidjs/testing-library";
import { ADRIFT_AFTER_MS } from "../../avatar/adrift";
import { radiusFor } from "../../wallpaper/circle";
import { CARDS_AT_FIRST, type Cards } from "../../shared/settings";
import type { Place, WidgetName } from "../../wallpaper/widgets/layout";
import type { CardWords, LayoutView } from "../api";
import { CardsOnCopy, HimOnCopy, LEAST_TITLE_PX, TITLE_PX, himOn, readable, smallBy } from "./LayoutScene";

const VIEW: LayoutView = {
  work: { width: 3840, height: 2064 }, page: { height: 1440, dpr: 1.5, text: 1 }, icons: 114, sizes: {},
  him: { left: 3000, top: 1000, width: 720, height: 960, x: 3360, y: 1552 },
};
const CLOCK = { now: "2026-12-07T10:00:00-06:00", zone: "America/Chicago" };
const INBOX = { unread: 4, more: false, subjects: ["Tea at four", "Invoice 1042"] };

beforeEach(() => void vi.useFakeTimers());
afterEach(() => void vi.useRealTimers());

describe("what the copy draws of the study (plan 22, R27)", () => {
  it("draws the cards as many times smaller as the copy is, those whose title can be read", () => {
    // 2,560 CSS pixels on 640; a title of 16, half as large again there.
    expect(smallBy(VIEW, 640)).toBe(0.25);
    expect(readable(VIEW, 0.25, 1)).toBe(true);
    // Just as small as it can be, and a little smaller.
    const least = LEAST_TITLE_PX / (TITLE_PX * 1.5);
    expect([readable(VIEW, least + 0.0001, 1), readable(VIEW, least - 0.0001, 1)]).toEqual([true, false]);
    // Larger text, or a card made larger, is read sooner; one made smaller, later.
    expect(readable({ ...VIEW, page: { ...VIEW.page!, text: 1.3 } }, least / 1.29, 1)).toBe(true);
    expect([readable(VIEW, least / 1.9, 2), readable(VIEW, least * 1.9, 0.5)]).toEqual([true, false]);
    expect([readable(null, 0.25, 1), readable(VIEW, null, 1), readable({ ...VIEW, work: null, page: null }, 0.25, 1)]).toEqual([false, false, false]);
    for (const [view, width] of [[null, 640], [VIEW, 0], [VIEW, Number.NaN], [{ ...VIEW, work: null, page: null }, 640]] as const) {
      expect(smallBy(view, width)).toBeNull();
    }
    const tokens = readFileSync(join(process.cwd(), "src/divora/tokens.css"), "utf8");
    expect(tokens).toContain(`--t-h3: ${TITLE_PX}px;`);
    expect(readFileSync(join(process.cwd(), "src/wallpaper/widgets/widgets.css"), "utf8")).toMatch(/\.widget-title \{[^}]*font-size: var\(--t-h3\);/);
  });

  it("puts him where he stands, with his ring as wide as the study draws it", () => {
    const at = himOn(VIEW)!;
    expect(at).toMatchObject({ left: 78.125, width: 18.75, x: 87.5 });
    expect(at.top).toBeCloseTo((1000 / 2064) * 100);
    expect(at.height).toBeCloseTo((960 / 2064) * 100);
    expect(at.y).toBeCloseTo((1552 / 2064) * 100);
    expect(at.ring).toBeCloseTo((2 * radiusFor(640) * 1.5 * 100) / 3840);
    for (const none of [null, { ...VIEW, him: null }, { ...VIEW, work: null, page: null }]) expect(himOn(none)).toBeNull();
    const [view, setView] = createSignal<LayoutView | null>(VIEW);
    const [ringed, setRinged] = createSignal(true);
    const r = render(() => <HimOnCopy view={view()} ring={ringed()} />);
    const him = r.container.querySelector<HTMLElement>(".layout-him")!;
    const ring = r.container.querySelector<HTMLElement>(".layout-ring")!;
    expect([him.style.left, him.style.width, him.textContent]).toEqual(["78.125%", "18.75%", "Fritz"]);
    expect([ring.style.left, ring.style.width]).toEqual(["87.5%", `${at.ring}%`]);
    expect([him, ring].every((e) => e.getAttribute("aria-hidden") === "true")).toBe(true);
    setRinged(false);
    expect([r.container.querySelector(".layout-ring"), r.container.querySelector(".layout-him")]).toEqual([null, him]);
    setView({ ...VIEW, him: null });
    expect(r.container.childElementCount).toBe(0);
  });

  function cards(init: { view?: LayoutView; words?: CardWords; places?: Partial<Record<WidgetName, Place>>; settled?: Partial<Record<WidgetName, Place>>; cards?: Partial<Cards>; online?: boolean | null } = {}) {
    const [online, setOnline] = createSignal<boolean | null>(init.online === undefined ? true : init.online);
    const [tick, setTick] = createSignal(performance.now());
    const [words, setWords] = createSignal<CardWords>(init.words ?? {});
    const r = render(() => (
      <CardsOnCopy
        view={init.view ?? VIEW} by={0.25} layer={3} places={init.places ?? {}} settled={init.settled ?? {}} cards={{ ...CARDS_AT_FIRST, ...init.cards }} words={words()} online={online()} askKey="Ctrl+Alt+F"
        format={{ locale: "en-US", hour12: true, hourDigits: 1 }} tick={tick()}
      />
    ));
    const card = (name: WidgetName) => r.container.querySelector<HTMLElement>(`.widget[data-widget="${name}"]`);
    return { ...r, card, setOnline, setTick, setWords, box: r.container.querySelector<HTMLElement>(".layout-cards")! };
  }

  it("is the study's own page, drawn small, for the eye alone", () => {
    const t = cards({ words: { clock: { payload: CLOCK, at: 0, ttlS: 0 } }, places: { clock: { x: 50, y: 25, scale: 2 } } });
    expect([t.box.style.width, t.box.style.height, t.box.style.transform]).toEqual(["2560px", "1376px", "scale(0.25)"]);
    expect(t.box.style.zIndex).toBe("3");
    expect(t.box.getAttribute("aria-hidden")).toBe("true");
    expect(t.box.hasAttribute("inert")).toBe(true);
    // Its card where the study puts it, at the monitor's scale; no other.
    const s = t.card("clock")!.style;
    expect([s.left, s.top, s.transform]).toEqual(["1280px", "344px", "scale(3)"]);
    expect(t.card("clock")!.textContent).toContain("10:00 AM");
    expect(t.container.querySelectorAll(".widget")).toHaveLength(1);
    const css = readFileSync(join(process.cwd(), "src/control/control.css"), "utf8").replace(/\r\n/g, "\n");
    expect(css).toMatch(/\n\.layout-cards \{[^}]*transform-origin: 0 0;\n {2}pointer-events: none;/);
    expect(css).toMatch(/\n\.layout-chip\.real \{\n {2}background: none;/);
    expect(css).toMatch(/\n\.layout-him,\n\.layout-ring \{[^}]*pointer-events: none;/);
    // He is over the five cards and the one dragged, under the line it is on.
    expect(css).toMatch(/\n\.layout-him \{\n {2}z-index: 8;/);
    expect(css).toMatch(/\n\.layout-line \{\n {2}position: absolute;\n {2}z-index: 9;/);
  });

  it("puts a card with no place of its own past the icons, and sizes it by the size of text", () => {
    const words = { clock: { payload: CLOCK, at: 0, ttlS: 0 } };
    const at = (view: LayoutView) => {
      const t = cards({ words, view });
      const { left, transform } = t.card("clock")!.style;
      t.unmount();
      return [parseFloat(left), transform] as const;
    };
    const [bare, plain] = at({ ...VIEW, icons: 0 });
    const [past, same] = at(VIEW);
    // 114 pixels of the monitor's are 76 of the page's.
    expect(bare).toBeCloseTo(76.8);
    expect(past).toBeCloseTo(89.6);
    expect([plain, same]).toEqual(["scale(1.5)", "scale(1.5)"]);
    expect(parseFloat(at({ ...VIEW, page: { ...VIEW.page!, text: 1.3 } })[1].slice(6))).toBeCloseTo(1.95);
  });

  it("has the cards the owner has, saying as much as they do", () => {
    const words = { clock: { payload: CLOCK, at: 0, ttlS: 0 }, inbox: { payload: INBOX, at: 0, ttlS: 0 } };
    const t = cards({ words, cards: { clock: false, inboxSubjects: false } });
    expect(t.card("clock")).toBeNull();
    // The figure in the seal, and the words.
    expect(t.card("inbox")!.textContent).toBe(`${INBOX.unread}Inbox${INBOX.unread} unread`);
  });

  it("draws a card large or small by where the cards were left, not by where one is on its way to (plan 28, F8)", () => {
    const words = { clock: { payload: CLOCK, at: 0, ttlS: 0 }, inbox: { payload: INBOX, at: 0, ttlS: 0 } };
    const on = { clock: { x: 3, y: 3, scale: 1 } };
    const large = (init: Parameters<typeof cards>[0]) => [...cards({ words, ...init }).container.querySelectorAll<HTMLElement>(".widget.large")].map((e) => e.dataset.widget);
    expect(large({ settled: on, places: { ...on, inbox: on.clock } })).toEqual(["clock", "inbox"]);
    expect(large({ settled: { ...on, inbox: on.clock }, places: on })).toEqual([]);
    expect(large({ settled: on, places: on, cards: { drawings: false } })).toEqual([]);
  });

  it("keeps the time, from the clock's newest word", () => {
    const t = cards({ words: { clock: { payload: CLOCK, at: performance.now(), ttlS: 0 } } });
    vi.advanceTimersByTime(3 * 60_000);
    t.setTick(performance.now());
    expect(t.card("clock")!.textContent).toContain("10:03 AM");
    // A word since the last tick is the time then, not from before it.
    vi.advanceTimersByTime(20_000);
    t.setWords({ clock: { payload: { ...CLOCK, now: "2026-12-07T10:04:00-06:00" }, at: performance.now(), ttlS: 0 } });
    expect(t.card("clock")!.textContent).toContain("10:04 AM");
  });

  it("says when one was last heard once it isn't fresh, and that he is without his brain after a while", () => {
    const now = performance.now();
    const t = cards({ words: { clock: { payload: CLOCK, at: now, ttlS: 0 }, inbox: { payload: INBOX, at: now, ttlS: 60 } } });
    const asOf = () => t.card("inbox")!.querySelector(".widget-as-of")?.textContent ?? null;
    const away = () => t.container.querySelector(".widget-away")?.textContent ?? null;
    expect([asOf(), away()]).toEqual([null, null]);
    vi.advanceTimersByTime(59_000);
    t.setTick(performance.now());
    expect(asOf()).toBeNull();
    vi.advanceTimersByTime(2_000);
    t.setTick(performance.now());
    expect(asOf()).toBe("as of 10:00 AM");
    // The link drops and mends in a moment: nothing said of it.
    t.setWords({ clock: { payload: CLOCK, at: performance.now(), ttlS: 0 }, inbox: { payload: INBOX, at: performance.now(), ttlS: 0 } });
    t.setOnline(false);
    vi.advanceTimersByTime(ADRIFT_AFTER_MS - 1);
    expect([asOf(), away()]).toEqual([null, null]);
    t.setOnline(true);
    expect(vi.getTimerCount(), "no wait left over").toBe(0);
    vi.advanceTimersByTime(ADRIFT_AFTER_MS);
    expect(away()).toBeNull();
    t.setOnline(false);
    vi.advanceTimersByTime(ADRIFT_AFTER_MS + 50);
    expect(away()).not.toBeNull();
    expect(asOf()).toBe("as of 10:00 AM");
    t.setOnline(true);
    expect(away()).toBeNull();
    t.setOnline(false);
    expect(vi.getTimerCount()).toBe(1);
    t.unmount();
    expect(vi.getTimerCount()).toBe(0);
  });
});
