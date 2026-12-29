import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CARDS_AT_FIRST } from "../../shared/settings";
import { DRYING_MS, WET_MS } from "./ink";
import { LARGE_PX, USUAL_PX, sizeOf } from "./measure";
import { boxOf, mountWidgets } from "./mount";

const CLOCK = { now: "2026-11-29T21:41:07-06:00", zone: "America/Chicago" };

describe("the marks beside what is new (plan 28, F13)", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  const inbox = (subjects: string[]) => ({ unread: subjects.length, more: false, subjects });
  const page = () => {
    const el = document.createElement("div");
    const w = mountWidgets(el);
    w.setScreen({ primary: true, work: { x: 0, y: 0, width: 1920, height: 1080 }, icons: 0 });
    w.setView(1, 1080);
    w.hear("clock", CLOCK, 0);
    /** Each marked subject, and whether its mark is drying. */
    const marks = () => [...el.querySelectorAll(".ink")].map((i) => [i.nextElementSibling!.textContent, i.classList.contains("drying")]);
    return { w, marks };
  };

  it("are whole for a while, then an outline, then gone; none by a first word", () => {
    const { w, marks } = page();
    w.hear("inbox", inbox(["Tea"]), 1_000);
    expect(marks()).toEqual([]);
    w.hear("inbox", inbox(["Post", "Tea"]), 2_000);
    expect(marks()).toEqual([["Post", false]]);
    vi.advanceTimersByTime(WET_MS - 1);
    expect(marks()).toEqual([["Post", false]]);
    vi.advanceTimersByTime(1);
    expect(marks()).toEqual([["Post", true]]);
    vi.advanceTimersByTime(DRYING_MS - 1);
    expect(marks()).toEqual([["Post", true]]);
    vi.advanceTimersByTime(1);
    expect(marks()).toEqual([]);
    expect(vi.getTimerCount(), "nothing left running").toBe(0);
    expect(WET_MS + DRYING_MS).toBe(6_000);
  });

  it("dry each by its own word, one marked again from then", () => {
    const { w, marks } = page();
    w.hear("inbox", inbox(["Tea"]), 1_000);
    w.hear("inbox", inbox(["Post", "Tea"]), 2_000);
    vi.advanceTimersByTime(WET_MS);
    w.hear("inbox", inbox(["Bins", "Post", "Tea"]), 5_000);
    expect(marks()).toEqual([["Bins", false], ["Post", true]]);
    // Read and sent again before its first mark was gone.
    vi.advanceTimersByTime(1_000);
    w.hear("inbox", inbox(["Tea"]), 6_000);
    w.hear("inbox", inbox(["Post", "Tea"]), 6_100);
    expect(marks()).toEqual([["Post", false]]);
    vi.advanceTimersByTime(DRYING_MS - 1_000);
    expect(marks(), "its first word's end isn't its second's").toEqual([["Post", false]]);
    vi.advanceTimersByTime(1_000);
    expect(marks()).toEqual([["Post", true]]);
    vi.advanceTimersByTime(DRYING_MS);
    expect(marks()).toEqual([]);
  });

  it("aren't put by a late word, nor by the first after one was let go of", () => {
    const { w, marks } = page();
    w.hear("inbox", inbox(["Tea"]), 2_000);
    w.hear("inbox", inbox(["Post", "Tea"]), 1_000);
    expect(marks()).toEqual([]);
    w.forget("inbox", 3_000);
    w.hear("inbox", inbox(["Post", "Tea"]), 4_000);
    expect(marks()).toEqual([]);
  });
});

describe("the widgets' state on the page", () => {
  it("keeps the newer word of each, so a late answer never undoes an event", () => {
    const el = document.createElement("div");
    const w = mountWidgets(el);
    expect(w.clockAt()).toBeNull();
    w.hear("clock", CLOCK, 5_000);
    expect(w.clockAt()).toBe(5_000);
    // widgets_now answers late with what the shell kept a while ago.
    w.hear("clock", { ...CLOCK, now: "2026-11-29T21:40:07-06:00" }, 4_000);
    expect(w.clockAt()).toBe(5_000);
    expect(w.clockPayload()).toEqual(CLOCK);
    w.hear("clock", { ...CLOCK, now: "2026-11-29T21:42:07-06:00" }, 6_000);
    expect(w.clockAt()).toBe(6_000);
  });

  it("lets go of one the brain no longer feeds: its card goes, and no word of it from before comes back", () => {
    const el = document.createElement("div");
    const w = mountWidgets(el);
    w.setScreen({ primary: true, work: { x: 0, y: 0, width: 1920, height: 1080 }, icons: 0 });
    w.setView(1, 1080);
    const INBOX = { unread: 2, more: false, subjects: ["Tea", "Post"] };
    w.hear("inbox", INBOX, 1_000);
    w.hear("clock", CLOCK, 1_000);
    const drawn = () => [...el.querySelectorAll<HTMLElement>(".widget")].map((c) => c.dataset.widget).sort();
    expect(drawn()).toEqual(["clock", "inbox"]);
    w.forget("inbox", 2_000);
    expect(drawn()).toEqual(["clock"]);
    // widgets_now's late answer, with what the shell kept before.
    w.hear("inbox", INBOX, 1_500);
    expect(drawn()).toEqual(["clock"]);
    // Fed again since.
    w.hear("inbox", INBOX, 2_500);
    expect(drawn()).toEqual(["clock", "inbox"]);
    // The clock let go of too, and one never heard.
    w.forget("clock", 3_000);
    w.forget("agenda", 3_000);
    expect(w.clockAt()).toBeNull();
    expect(drawn()).toEqual(["inbox"]);
  });

  it("draws only the cards the owner has, and keeps the word of one hidden", () => {
    const el = document.createElement("div");
    const w = mountWidgets(el);
    w.setScreen({ primary: true, work: { x: 0, y: 0, width: 1920, height: 1080 }, icons: 0 });
    w.setView(1, 1080);
    w.hear("clock", CLOCK, 0);
    w.hear("inbox", { unread: 2, more: false, subjects: ["Tea", "Post"] }, 0);
    const drawn = () => [...el.querySelectorAll<HTMLElement>(".widget")].map((c) => c.dataset.widget);
    w.setCards({ ...CARDS_AT_FIRST, clock: false });
    expect(drawn()).toEqual(["inbox"]);
    expect(w.clockAt()).toBe(0);
    w.setCards({ ...CARDS_AT_FIRST, clock: false, inboxSubjects: false });
    expect(el.textContent).not.toContain("Tea");
    w.setCards(CARDS_AT_FIRST);
    expect(drawn()).toEqual(["clock", "inbox"]);
    expect(el.textContent).toContain("Tea");
  });

  it("draws the cards it is told of, on the primary monitor", () => {
    const el = document.createElement("div");
    const w = mountWidgets(el);
    w.hear("clock", CLOCK, 0);
    w.setLit({ clock: true });
    expect(el.querySelectorAll(".widget")).toHaveLength(0);
    w.setScreen({ primary: true, work: { x: 0, y: 0, width: 1920, height: 1080 }, icons: 0 });
    w.setView(1, 1080);
    expect(el.querySelectorAll(".widget")).toHaveLength(1);
    w.setFormat({ locale: "en-US", hour12: false });
    expect(el.querySelector(".clock-time")!.textContent).toBe("21:41");
    // Without his brain a while: said on the card there is.
    expect(el.querySelector(".widget-away")).toBeNull();
    w.setAway(true);
    expect(el.querySelector(".widget-away")!.textContent).toBe("Without his brain since 21:41");
    w.setAway(false);
    expect(el.querySelector(".widget-away")).toBeNull();
    // The key that asks him, on his empty desk.
    w.hear("desk", { last: null, note: null }, 0);
    expect(el.querySelector(".desk-empty")!.textContent).toBe("Nothing asked of him here yet.");
    w.setAskKey("Ctrl+Alt+G");
    expect(el.querySelector(".desk-empty")!.textContent).toBe("Nothing asked of him here yet. Press Ctrl+Alt+G.");
    w.forget("desk", 1);
    w.setSaved({ clock: { x: 50, y: 50, scale: 1 } });
    expect(el.querySelector<HTMLElement>(".widget")!.style.left).toBe("960px");
    w.setScreen({ primary: false, work: { x: 0, y: 0, width: 1920, height: 1080 }, icons: 0 });
    expect(el.querySelectorAll(".widget")).toHaveLength(0);
  });
});

/** A ResizeObserver the test drives, and cards of set sizes (jsdom lays
 * nothing out). */
function watched() {
  const observed = new Set<Element>();
  let fire = () => {};
  class FakeObserver {
    constructor(cb: () => void) {
      fire = cb;
    }
    observe(e: Element) {
      observed.add(e);
    }
    unobserve(e: Element) {
      observed.delete(e);
    }
    disconnect() {}
  }
  const was = (globalThis as { ResizeObserver?: unknown }).ResizeObserver;
  (globalThis as { ResizeObserver?: unknown }).ResizeObserver = FakeObserver;
  const sizes: Record<string, [number, number]> = { clock: [150, 80], weather: [210, 120], desk: [300, 140] };
  let reads = 0;
  const size = (el: HTMLElement, i: 0 | 1) => {
    reads += 1;
    return sizes[el.dataset.widget ?? ""]?.[i] ?? 0;
  };
  const ow = Object.getOwnPropertyDescriptor(HTMLElement.prototype, "offsetWidth");
  const oh = Object.getOwnPropertyDescriptor(HTMLElement.prototype, "offsetHeight");
  Object.defineProperty(HTMLElement.prototype, "offsetWidth", { configurable: true, get() { return size(this, 0); } });
  Object.defineProperty(HTMLElement.prototype, "offsetHeight", { configurable: true, get() { return size(this, 1); } });
  return {
    observed,
    sizes,
    fire: () => fire(),
    reads: () => reads,
    restore() {
      (globalThis as { ResizeObserver?: unknown }).ResizeObserver = was;
      if (ow) Object.defineProperty(HTMLElement.prototype, "offsetWidth", ow);
      if (oh) Object.defineProperty(HTMLElement.prototype, "offsetHeight", oh);
    },
  };
}

const WORK = { x: 0, y: 0, width: 1920, height: 1032 };

/** Let a report be answered. */
const answered = async () => {
  for (let i = 0; i < 6; i++) await Promise.resolve();
};

describe("the cards' sizes, for Settings › Layout", () => {
  it("are each card's drawn box less its scale, to the fraction of a pixel", () => {
    const card = document.createElement("div");
    Object.defineProperty(card, "offsetWidth", { value: 220 });
    Object.defineProperty(card, "offsetHeight", { value: 80 });
    card.getBoundingClientRect = () => ({ width: 441.2, height: 160.55 }) as DOMRect;
    expect(boxOf(card, 2)).toEqual({ width: 220.6, height: 80.275 });
    // Nothing drawn (or no scale): its offset box.
    expect(boxOf(card, 0)).toEqual({ width: 220, height: 80 });
    expect(boxOf(card, Number.NaN)).toEqual({ width: 220, height: 80 });
    card.getBoundingClientRect = () => ({ width: 0, height: 0 }) as DOMRect;
    expect(boxOf(card, 2)).toEqual({ width: 220, height: 80 });
  });

  it("are measured at the scale each card is drawn at", async () => {
    const t = watched();
    const was = HTMLElement.prototype.getBoundingClientRect;
    // Each card drawn at its scale: the clock at 2 and the monitor's 1.125,
    // a third of a pixel past its whole width.
    HTMLElement.prototype.getBoundingClientRect = function () {
      const k = this.dataset.widget === "clock" ? 2 * 1.125 : 1;
      return { width: (150 + 1 / 3) * k, height: 80 * k } as DOMRect;
    };
    try {
      const told: unknown[] = [];
      const el = document.createElement("div");
      const w = mountWidgets(el, async (s) => told.push(s));
      w.setSaved({ clock: { x: 3, y: 3, scale: 2 } });
      w.hear("clock", CLOCK, 0);
      w.setView(1, 1080);
      w.setScreen({ primary: true, work: WORK, icons: 0 });
      expect(told).toEqual([{ clock: { w: 8.81, h: 8.72 } }]);
    } finally {
      HTMLElement.prototype.getBoundingClientRect = was;
      t.restore();
    }
  });

  it("are, of an open card, those it has shut, by which it is placed", async () => {
    const t = watched();
    try {
      const told: unknown[] = [];
      const w = mountWidgets(document.createElement("div"), async (s) => told.push(s));
      w.setCards({ ...CARDS_AT_FIRST, tyria: true, open: ["tyria"] });
      t.sizes.tyria = [400, 520];
      w.hear("tyria", { done: 1, of: 4, claimed: false, why: null, resets_at: "2026-12-30T00:00:00Z", read_at: "2026-12-29T02:05:00Z",
        daily: [{ title: "Log In", track: "PvE", now: 1, of: 1, claimed: false }], week: null }, 1800);
      w.hear("clock", CLOCK, 0);
      w.setView(1, 1080);
      w.setScreen({ primary: true, work: WORK, icons: 0 });
      await answered();
      const shut = [USUAL_PX, LARGE_PX].map((px) => sizeOf(px.tyria, WORK, 1, 1080, 1));
      expect(shut).toContainEqual((told.at(-1) as { tyria: unknown }).tyria);
    } finally {
      t.restore();
    }
  });

  it("are told again as a card comes to have more to say, at the size it was: a click opens it from then on", async () => {
    const t = watched();
    const was = HTMLElement.prototype.getBoundingClientRect;
    HTMLElement.prototype.getBoundingClientRect = () => ({ left: 10, top: 10, right: 310, bottom: 110, width: 300, height: 100 }) as DOMRect;
    t.sizes.inbox = t.sizes.agenda = [300, 100];
    try {
      const opens: unknown[] = [];
      const w = mountWidgets(document.createElement("div"), async (_, r) => opens.push([r.inbox?.opens, r.agenda?.opens]));
      const inbox = { unread: 1, more: false, subjects: ["Tea at four"] };
      const agenda = { day: "2026-12-07", events: [], more: false };
      w.hear("clock", { now: "2026-12-07T23:59:30-06:00", zone: "America/Chicago" }, 0);
      w.hear("inbox", { ...inbox, mail: null }, 0);
      w.hear("agenda", agenda, 0);
      w.setView(1, 1080);
      w.setScreen({ primary: true, work: WORK, icons: 0 });
      await answered();
      w.hear("inbox", { ...inbox, mail: [{ sender: "Sam", subject: "Tea at four", at: null }] }, 0);
      await answered();
      w.hear("agenda", { ...agenda, coming: [] }, 0);
      await answered();
      // Its look, as the shell last asked, is no more than it was.
      w.hear("agenda", { ...agenda, coming: [] }, 0);
      await answered();
      expect(opens).toEqual([[false, false], [true, false], [true, true]]);
    } finally {
      HTMLElement.prototype.getBoundingClientRect = was;
      t.restore();
    }
  });

  it("are measured at the scale a card is drawn at now, not the one it was drawn at first", async () => {
    const t = watched();
    const was = HTMLElement.prototype.getBoundingClientRect;
    // Each card drawn at its transform's scale now (150 by 80 before it).
    HTMLElement.prototype.getBoundingClientRect = function () {
      const k = Number(/scale\(([^)]+)\)/.exec(this.style.transform)?.[1] ?? 1);
      return { width: 150 * k, height: 80 * k } as DOMRect;
    };
    try {
      const told: unknown[] = [];
      const el = document.createElement("div");
      const w = mountWidgets(el, async (s) => told.push(s));
      w.hear("clock", CLOCK, 0);
      w.setView(1, 1080);
      w.setScreen({ primary: true, work: WORK, icons: 0 });
      expect(told).toEqual([{ clock: { w: 8.79, h: 8.72 } }]);
      await answered();
      // Sized up after it was drawn: the same card, no new size.
      w.setSaved({ clock: { x: 3, y: 3, scale: 2 } });
      t.fire();
      await answered();
      expect(told).toHaveLength(1);
      // At a larger Text size: drawn larger, and measured as drawn.
      w.setText(1.3);
      t.fire();
      expect(told.at(-1)).toEqual({ clock: { w: 11.43, h: 11.34 } });
      await answered();
      expect(told, "never at the size before, on the way").toHaveLength(2);
    } finally {
      HTMLElement.prototype.getBoundingClientRect = was;
      t.restore();
    }
  });

  it("are told from the primary monitor, as they are drawn and as they change", async () => {
    const t = watched();
    try {
      const told: unknown[] = [];
      const el = document.createElement("div");
      const w = mountWidgets(el, async (s) => told.push(s));
      w.hear("clock", CLOCK, 0);
      w.setView(1, 1080);
      w.setScreen({ primary: true, work: WORK, icons: 0 });
      // Drawn: watched, and its size said (1080 tall: the monitor's scale is 1.125).
      expect(t.observed.size).toBe(1);
      expect(told).toEqual([{ clock: { w: 8.79, h: 8.72 } }]);
      await answered();
      // The observer's word with nothing new: nothing said.
      t.fire();
      expect(told).toHaveLength(1);
      // Its words grew it.
      t.sizes.clock = [180, 80];
      t.fire();
      expect(told.at(-1)).toEqual({ clock: { w: 10.55, h: 8.72 } });
      await answered();
      // At 200%: the same card, twice the share of the same pixels.
      w.setView(2, 1080);
      expect(told.at(-1)).toEqual({ clock: { w: 21.09, h: 17.44 } });
      await answered();
      // At Text size 130%, and back; told the same again, nothing.
      w.setText(1.3);
      expect(told.at(-1)).toEqual({ clock: { w: 27.42, h: 22.67 } });
      await answered();
      const drawn = told.length;
      w.setText(1.3);
      expect(told).toHaveLength(drawn);
      w.setText(1);
      expect(told.at(-1)).toEqual({ clock: { w: 21.09, h: 17.44 } });
      await answered();
      // A place or scale isn't a size.
      const n = told.length;
      w.setSaved({ clock: { x: 50, y: 50, scale: 2 } });
      t.fire();
      expect(told).toHaveLength(n);
      // Another card drawn: both said.
      w.hear("desk", { last: null, note: null }, 0);
      t.fire();
      expect(told.at(-1)).toEqual({ clock: { w: 21.09, h: 17.44 }, desk: { w: 35.16, h: 30.52 } });
      expect(t.observed.size).toBe(2);
      await answered();
      // A card that goes (its widget's newest word is no payload of its
      // own): said at once, without it.
      w.hear("desk", { last: "not an exchange" }, 1);
      expect(t.observed.size).toBe(1);
      expect(told.at(-1)).toEqual({ clock: { w: 21.09, h: 17.44 } });
      await answered();
      w.hear("desk", { last: null, note: null }, 2);
      t.fire();
      await answered();
      // No longer the primary: nothing is drawn, watched or said.
      const before = told.length;
      w.setScreen({ primary: false, work: WORK, icons: 0 });
      expect(t.observed.size).toBe(0);
      expect(told).toHaveLength(before);
      // The primary again: said again, though it is what was said before.
      w.setScreen({ primary: true, work: WORK, icons: 0 });
      expect(told.at(-1)).toEqual({ clock: { w: 21.09, h: 17.44 }, desk: { w: 35.16, h: 30.52 } });
      expect(told).toHaveLength(before + 1);
    } finally {
      t.restore();
    }
  });

  it("are told with each card's place in the monitor's own pixels, and again as it is moved", async () => {
    const t = watched();
    const was = HTMLElement.prototype.getBoundingClientRect;
    // Each card drawn where `at` says, 150.3 by 80 CSS pixels.
    const at: Record<string, [number, number]> = { clock: [100.2, 50.6] };
    HTMLElement.prototype.getBoundingClientRect = function () {
      const [x, y] = at[this.dataset.widget ?? ""] ?? [0, 0];
      return { left: x, top: y, right: x + 150.3, bottom: y + 80, width: 150.3, height: 80 } as DOMRect;
    };
    try {
      const told: [unknown, unknown][] = [];
      const el = document.createElement("div");
      const w = mountWidgets(el, async (s, r) => told.push([s, r]));
      w.hear("clock", CLOCK, 0);
      w.setView(1.5, 1080);
      w.setScreen({ primary: true, work: WORK, icons: 0 });
      expect(told).toHaveLength(1);
      expect(told[0]![1]).toEqual({ clock: { left: 150, top: 75, right: 376, bottom: 196, opens: true } });
      await answered();
      // Moved in the layout: no new size, but its new place told.
      at.clock = [400, 300];
      w.setSaved({ clock: { x: 20, y: 30, scale: 1 } });
      expect(told).toHaveLength(2);
      expect(told[1]).toEqual([told[0]![0], { clock: { left: 600, top: 450, right: 826, bottom: 570, opens: true } }]);
      await answered();
      // Told where it already is: nothing new.
      w.setSaved({ clock: { x: 20, y: 30, scale: 1 } });
      t.fire();
      expect(told).toHaveLength(2);
      // Drawn with no area (going): its size, as its box has it, and no place.
      at.clock = [400, 300];
      HTMLElement.prototype.getBoundingClientRect = () => ({ left: 600, top: 450, right: 600, bottom: 450, width: 0, height: 0 }) as DOMRect;
      t.fire();
      expect(told).toHaveLength(3);
      expect(told[2]![1]).toEqual({});
      expect(Object.keys(told[2]![0] as object)).toEqual(["clock"]);
    } finally {
      HTMLElement.prototype.getBoundingClientRect = was;
      t.restore();
    }
  });

  it("are told one at a time, the newest once the one out is answered", async () => {
    const t = watched();
    try {
      const told: unknown[] = [];
      const answers: (() => void)[] = [];
      const el = document.createElement("div");
      const w = mountWidgets(el, (s) => {
        told.push(s);
        return new Promise<void>((r) => answers.push(r));
      });
      w.hear("clock", CLOCK, 0);
      w.setView(1, 1080);
      w.setScreen({ primary: true, work: WORK, icons: 0 });
      expect(told).toHaveLength(1);
      // Two changes while it is out: neither sent yet.
      t.sizes.clock = [170, 80];
      t.fire();
      t.sizes.clock = [180, 80];
      t.fire();
      expect(told).toHaveLength(1);
      answers[0]!();
      await answered();
      expect(told, "only the newest, after").toEqual([{ clock: { w: 8.79, h: 8.72 } }, { clock: { w: 10.55, h: 8.72 } }]);
      // A change back to what is out is nothing new once it is answered.
      t.sizes.clock = [170, 80];
      t.fire();
      t.sizes.clock = [180, 80];
      t.fire();
      answers[1]!();
      await answered();
      expect(told).toHaveLength(2);
    } finally {
      t.restore();
    }
  });

  it("are told again when the screen they are measured on changes, with no card drawn", async () => {
    const t = watched();
    try {
      const told: unknown[] = [];
      const screens: unknown[] = [];
      const el = document.createElement("div");
      const w = mountWidgets(el, async (s, _rects, on) => {
        told.push(s);
        screens.push(on);
      });
      w.setView(1, 1080);
      w.setScreen({ primary: true, work: WORK, icons: 0 });
      expect(told).toEqual([{}]);
      // With the screen it was measured on, for the shell to keep it by.
      expect(screens).toEqual([{ width: 1920, height: 1032, pageHeight: 1080, dpr: 1, text: 1 }]);
      await answered();
      // The taskbar moves: the same nothing, on another work area.
      w.setScreen({ primary: true, work: { ...WORK, height: 1000 }, icons: 0 });
      expect(told).toEqual([{}, {}]);
      expect(screens[1]).toEqual({ width: 1920, height: 1000, pageHeight: 1080, dpr: 1, text: 1 });
      await answered();
      w.setScreen({ primary: true, work: { ...WORK, height: 1000 }, icons: 0 });
      expect(told, "the same screen again: nothing new").toHaveLength(2);
      // Another column of icons there: Settings hears of it as a report
      // comes, whether or not a card moved.
      await answered();
      w.setScreen({ primary: true, work: { ...WORK, height: 1000 }, icons: 76 });
      expect(told).toHaveLength(3);
      expect(Object.keys(screens[2] as object), "which the shell knows for itself").not.toContain("icons");
      await answered();
      // Another Text size, kept as the monitor's scale changes.
      w.setText(1.3);
      expect(screens[3]).toEqual({ width: 1920, height: 1000, pageHeight: 1080, dpr: 1, text: 1.3 });
      await answered();
      w.setView(1.5, 720);
      expect(screens.at(-1)).toEqual({ width: 1920, height: 1000, pageHeight: 720, dpr: 1.5, text: 1.3 });
    } finally {
      t.restore();
    }
  });

  it("are told again after a report the shell didn't take", async () => {
    const t = watched();
    try {
      let n = 0;
      const el = document.createElement("div");
      const w = mountWidgets(el, () => (n += 1) === 1 ? Promise.reject(new Error("not yet")) : Promise.resolve());
      w.hear("clock", CLOCK, 0);
      w.setView(1, 1080);
      w.setScreen({ primary: true, work: WORK, icons: 0 });
      expect(n).toBe(1);
      await answered();
      t.fire();
      expect(n, "the same sizes, sent again").toBe(2);
      await answered();
      t.fire();
      expect(n, "taken: not again").toBe(2);
    } finally {
      t.restore();
    }
  });

  it("are never measured without a report to send", () => {
    const t = watched();
    try {
      const el = document.createElement("div");
      const w = mountWidgets(el);
      w.hear("clock", CLOCK, 0);
      w.setScreen({ primary: true, work: WORK, icons: 0 });
      w.setView(2, 1080);
      expect(el.querySelectorAll(".widget")).toHaveLength(1);
      expect(t.observed.size, "not watched").toBe(0);
      t.fire();
      w.hear("clock", undefined, 1);
      expect(t.reads(), "nothing measured").toBe(0);
    } finally {
      t.restore();
    }
  });
});

describe("the cards' boxes, for the circle's nodes", () => {
  it("are each card drawn, as laid out on the page, and none that isn't", () => {
    const el = document.createElement("div");
    const w = mountWidgets(el);
    expect(w.boxes()).toEqual([]);
    w.hear("clock", CLOCK, 0);
    w.hear("weather", { now: {}, today: {} }, 0);
    w.setScreen({ primary: true, work: WORK, icons: 0 });
    w.setView(1, 1080);
    const cards = [...el.querySelectorAll<HTMLElement>(".widget")];
    expect(cards.length).toBeGreaterThan(0);
    const clock = el.querySelector<HTMLElement>('[data-widget="clock"]')!;
    clock.getBoundingClientRect = () => ({ left: 10, top: 20, right: 160, bottom: 100, width: 150, height: 80 }) as DOMRect;
    // The rest aren't laid out (jsdom's zero box).
    expect(w.boxes()).toEqual([{ left: 10, top: 20, right: 160, bottom: 100 }]);
    clock.getBoundingClientRect = () => ({ left: 10, top: 20, right: 10, bottom: 100, width: 0, height: 80 }) as DOMRect;
    expect(w.boxes()).toEqual([]);
    clock.getBoundingClientRect = () => ({ left: 10, top: 20, right: 160, bottom: 20, width: 150, height: 0 }) as DOMRect;
    expect(w.boxes()).toEqual([]);
    // Off the primary monitor, none drawn.
    clock.getBoundingClientRect = () => ({ left: 10, top: 20, right: 160, bottom: 100, width: 150, height: 80 }) as DOMRect;
    w.setScreen({ primary: false, work: WORK, icons: 0 });
    expect(w.boxes()).toEqual([]);
  });

  it("are said to have moved as a card comes, goes, grows, or is put elsewhere", () => {
    const t = watched();
    try {
      let moves = 0;
      const el = document.createElement("div");
      const w = mountWidgets(el, undefined, () => void (moves += 1));
      w.hear("clock", CLOCK, 0);
      w.setView(1, 1080);
      expect(moves, "the view").toBe(1);
      w.setScreen({ primary: true, work: WORK, icons: 0 });
      expect(moves, "the screen").toBe(2);
      expect(t.observed.size, "watched for its size").toBe(1);
      t.fire();
      expect(moves, "it grew").toBe(3);
      w.setSaved({ clock: { x: 40, y: 40, scale: 1 } });
      expect(moves, "put elsewhere").toBe(4);
      // Which cards show, and how much they say: the rest go round them.
      w.setCards({ ...CARDS_AT_FIRST, spread: false });
      expect(moves, "the first places").toBe(5);
      w.forget("clock", 1);
      expect(el.querySelectorAll(".widget")).toHaveLength(0);
      expect(moves, "gone").toBeGreaterThanOrEqual(6);
      // With no report, nothing is measured for one.
      expect(t.reads(), "nothing measured").toBe(0);
    } finally {
      t.restore();
    }
  });
});
