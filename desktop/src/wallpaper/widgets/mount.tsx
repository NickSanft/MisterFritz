/**
 * The widgets' state on the page, and their cards mounted over the scene.
 * main.ts feeds the state from the shell's events; the cards follow it.
 * On the primary monitor, the cards' sizes go to `report` (for Settings ›
 * Layout) as they are drawn and whenever they change size: the measuring
 * and reporting are the plumbing of LorraineAtelier's `reportWidgetSizes`
 * (the owner's own app, at d62b7ec; in docs/LIFTED.md). Their places go
 * with them, for Fritz's hop, and so whenever one is moved too.
 */
import { createEffect, createSignal, on } from "solid-js";
import { render } from "solid-js/web";
import { CARDS_AT_FIRST, type Cards } from "../../shared/settings";
import type { Box } from "../due";
import type { Screen } from "../screen";
import { DRYING_MS, WET_MS, newsIn, type Ink } from "./ink";
import { cardScale, placeOf, type Place, type WidgetName } from "./layout";
import { LARGE_PX, USUAL_PX, measuredOn, rectOf, sameRects, sameScreen, sameSizes, sizeOf, type Measured, type Rects, type Sizes } from "./measure";
import type { ClockFormat } from "./text";
import { Widgets, type Heard } from "./Widgets";

export interface WidgetState {
  setScreen(s: Screen | null): void;
  setSaved(s: Partial<Record<WidgetName, Place>>): void;
  /** Which cards are drawn, and how much some of them say. */
  setCards(c: Cards): void;
  hear(name: WidgetName, payload: unknown, at: number): void;
  /** Widget `name` let go of at `at`: its card goes, and a word of it
   * from before then is not heard. */
  forget(name: WidgetName, at: number): void;
  setLit(l: Partial<Record<WidgetName, boolean>>): void;
  /** Whether he has been without his brain for a while. */
  setAway(on: boolean): void;
  /** The key that opens Ask Fritz, as the shell holds it; null for none. */
  setAskKey(key: string | null): void;
  setTick(t: number): void;
  setView(dpr: number, height: number): void;
  /** How much larger the cards are (Settings › Appearance › Text size). */
  setText(scale: number): void;
  setFormat(f: ClockFormat): void;
  /** When the clock was last heard, by the page's clock; null before. */
  clockAt(): number | null;
  clockPayload(): unknown;
  /** The cards drawn now, as boxes on the page (CSS pixels, as drawn, at
   * their scale); none that isn't laid out. For the circle's nodes. */
  boxes(): Box[];
}

/** A card's box before its scale, in CSS pixels: as drawn, less the
 * `scale` it is drawn at (to the fraction of a pixel, wherever it is put;
 * offsetWidth is a whole pixel, snapped to its place), or its offset box
 * where nothing is drawn (a test's page). */
export function boxOf(card: HTMLElement, scale: number): { width: number; height: number } {
  const r = card.getBoundingClientRect();
  if (r.width > 0 && r.height > 0 && Number.isFinite(scale) && scale > 0) {
    return { width: r.width / scale, height: r.height / scale };
  }
  return { width: card.offsetWidth, height: card.offsetHeight };
}

/** Mount the cards in `el`; their state's setters. `report` hears the
 * cards' sizes and places on the primary monitor, and the screen they were
 * measured on, each time any says something new: one report at a time, so
 * the shell keeps them in the order made; one that fails is sent again at
 * the next change. `moved` is told whenever a card may have come, gone, or
 * changed its size or place (the circle keeps its nodes clear of them). */
export function mountWidgets(
  el: HTMLElement,
  report?: (sizes: Sizes, rects: Rects, on: Measured) => Promise<unknown>,
  moved?: () => void,
): WidgetState {
  const [screen, setScreen] = createSignal<Screen | null>(null);
  const [saved, setSaved] = createSignal<Partial<Record<WidgetName, Place>>>({});
  const [shown, setShown] = createSignal<Cards>(CARDS_AT_FIRST);
  const [heard, setHeard] = createSignal<Partial<Record<WidgetName, Heard>>>({});
  const gone = new Map<WidgetName, number>();
  const [lit, setLit] = createSignal<Partial<Record<WidgetName, boolean>>>({});
  const [away, setAway] = createSignal(false);
  const [askKey, setAskKey] = createSignal<string | null>(null);
  const [tick, setTick] = createSignal(0);
  const [view, setView] = createSignal({ dpr: 1, height: 0, text: 1 });
  const [format, setFormat] = createSignal<ClockFormat>({});

  // What is new on the cards, each marked until its ink is dry (ink.ts).
  const [ink, setInk] = createSignal<Ink>(new Map());
  /** Which word each mark is of, so one marked again dries from then. */
  const inked = new Map<string, symbol>();
  const mark = (facts: string[]): void => {
    if (facts.length === 0) return;
    const word = Symbol();
    for (const f of facts) inked.set(f, word);
    const turn = (to: "wet" | "drying" | null): void => {
      const these = facts.filter((f) => inked.get(f) === word);
      if (these.length === 0) return;
      setInk((was) => {
        const now = new Map(was);
        for (const f of these) {
          if (to === null) now.delete(f);
          else now.set(f, to);
        }
        return now;
      });
      if (to === null) for (const f of these) inked.delete(f);
    };
    turn("wet");
    setTimeout(() => turn("drying"), WET_MS);
    setTimeout(() => turn(null), WET_MS + DRYING_MS);
  };

  // The cards drawn now, watched for their size: their words, the fonts
  // arriving, the monitor's scale. Their place and scale aren't sizes.
  const cards = new Map<WidgetName, HTMLElement>();
  /** A report: the sizes, the places, and the screen they were measured
   * on, which the shell keeps with them (and shows them only while it is
   * the primary's); and, though the shell knows it and isn't told, how much
   * of that the icons take: Settings hears of a change as a report comes. */
  interface Report {
    sizes: Sizes;
    rects: Rects;
    on: Measured;
    icons: number;
  }
  const same = (a: Report, b: Report): boolean => a.icons === b.icons && sameScreen(a.on, b.on) && sameSizes(a.sizes, b.sizes) && sameRects(a.rects, b.rects);
  /** The last report sent; null when the next must be sent whatever it says. */
  let last: Report | null = null;
  /** The newest report made while one is out, sent once it is answered. */
  let next: Report | null = null;
  let out = false;
  const send = (r: Report): void => {
    out = true;
    last = r;
    report!(r.sizes, r.rects, r.on)
      .catch(() => {
        if (last === r) last = null;
      })
      .finally(() => {
        out = false;
        const n = next;
        next = null;
        if (n && !(last && same(last, n))) send(n);
      });
  };
  const measure = (): void => {
    const s = screen();
    if (!report || !s?.primary) {
      last = null;
      next = null;
      return;
    }
    const v = view();
    const sizes: Sizes = {};
    const rects: Rects = {};
    for (const [name, card] of cards) {
      // An open card's is what it has shut, near enough: it is placed by
      // that, and so Settings has it.
      const box = card.classList.contains("open")
        ? (card.classList.contains("large") ? LARGE_PX : USUAL_PX)[name]
        : boxOf(card, placeOf(name, saved()).scale * cardScale(v.height, v.text));
      const size = sizeOf(box, s.work, v.dpr, v.height, v.text);
      // A place only with a size: the shell takes no place for a card it
      // has no size of.
      const rect = size && rectOf(card.getBoundingClientRect(), v.dpr, card.classList.contains("opens"));
      if (size) sizes[name] = size;
      if (rect) rects[name] = rect;
    }
    const r: Report = { sizes, rects, on: measuredOn(s.work, v.dpr, v.height, v.text), icons: s.icons };
    if (out) next = r;
    else if (!last || !same(last, r)) send(r);
  };
  const resized = (report || moved) && typeof ResizeObserver === "function"
    ? new ResizeObserver(() => {
      measure();
      moved?.();
    })
    : null;
  const cardAt = (name: WidgetName, card: HTMLElement | null): void => {
    const was = cards.get(name);
    if (was === card) return;
    if (was) resized?.unobserve(was);
    if (card) {
      cards.set(name, card);
      // Its first size comes from the observer once it is laid out.
      resized?.observe(card);
    } else {
      cards.delete(name);
      measure();
      moved?.();
    }
  };

  render(() => {
    // Another monitor, a new scale or work area: the same cards are
    // another share of the screen. Moved, they are somewhere else. And with
    // news, or the day over, one may have more to say, or no more, at the
    // size it was.
    createEffect(on([screen, view, saved, shown, heard, tick], measure, { defer: true }));
    // Moved, or another share of the screen: the nodes clear them anew.
    if (moved) createEffect(on([screen, view, saved, shown], () => moved(), { defer: true }));
    return (
      <Widgets
        screen={screen()}
        saved={saved()}
        cards={shown()}
        heard={heard()}
        lit={lit()}
        away={away()}
        askKey={askKey()}
        tick={tick()}
        dpr={view().dpr}
        height={view().height}
        text={view().text}
        format={format()}
        ink={ink()}
        cardAt={cardAt}
      />
    );
  }, el);
  return {
    setScreen,
    setSaved,
    setCards: setShown,
    // The newer kept: a late answer never undoes an event, nor brings
    // back one let go of since.
    hear: (name, payload, at) => {
      const left = gone.get(name);
      if (left !== undefined && at < left) return;
      const was = heard()[name];
      if (was && was.at > at) return;
      setHeard((h) => ({ ...h, [name]: { payload, at } }));
      if (was) mark(newsIn(name, was.payload, payload));
    },
    forget: (name, at) => {
      gone.set(name, at);
      setHeard((h) => {
        if (!(name in h)) return h;
        const rest = { ...h };
        delete rest[name];
        return rest;
      });
    },
    setLit,
    setAway,
    setAskKey,
    setTick,
    setView: (dpr, height) => setView((v) => ({ ...v, dpr, height })),
    setText: (text) => setView((v) => (v.text === text ? v : { ...v, text })),
    setFormat,
    clockAt: () => heard().clock?.at ?? null,
    clockPayload: () => heard().clock?.payload,
    boxes: () => {
      const out: Box[] = [];
      for (const card of cards.values()) {
        const r = card.getBoundingClientRect();
        if (r.width > 0 && r.height > 0) out.push({ left: r.left, top: r.top, right: r.right, bottom: r.bottom });
      }
      return out;
    },
  };
}
