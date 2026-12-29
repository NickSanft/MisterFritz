/**
 * Settings › Layout (plan 14, PR 13): where the study scene's widget cards
 * sit on the primary monitor, and how big each is drawn, on a small copy of
 * its work area (the monitor less the taskbar). Press a card's chip to
 * choose it (or Space or Enter on it), and drag it, or move it with the
 * arrow keys (Shift for bigger steps, Alt for finer); the sliders put the
 * chosen card across and down, and size it; Put back returns it to where it
 * sat at first, at its first size, and Put all back every one. A dragged
 * card is put on the line its edge comes near, the screen's or another
 * card's, unless Alt is held; cards that lie over one another are marked,
 * and named under the copy. Undo (or Ctrl+Z in the section) takes back the
 * last change, a whole drag or a run of keys at a time, and Back to how
 * they were all of them (plan 22, R27). The copy draws the cards as the
 * study does, words and all, where there is room to read one's title, and
 * Fritz where he stands (LayoutScene.tsx); Peek puts Settings out of sight
 * while it is held. A change shows here at once and is saved a
 * moment after the last, or at once when a drag or a slider is let go of
 * or a card put back (`place_widget`, `unplace_widget`), one save at a
 * time, in the order made; the scene moves the card when it hears the
 * settings. A card moved or sized here is kept on the screen at the larger
 * of its size now and its usual one (his desk's, the agenda's and the
 * inbox's usual are their tallest, the clock's and the weather's their
 * widest usual words), so it stays there
 * as its words change (only words longer than those still widen the clock
 * or the weather), and is never sized past the screen. Under the copy, a
 * row for each card has its switch (plan 28, F9), and says how it stands: up
 * to date, or what it wants (cardStates.ts; plan 22, R25); and the three that
 * hold the owner's own words have one more, for saying less of them. A card
 * the scene doesn't draw has its chip still, a broken edge with why in it.
 *
 * The plumbing of LorraineAtelier's control.ts layout editor (the owner's
 * own app, at d62b7ec; in docs/LIFTED.md): a chip for each widget on a copy
 * of the monitor's work area, sized as the wallpaper measured it; a drag
 * with the pointer captured and the grab's offset kept; the dragged chip
 * left where the pointer has it whatever the wallpaper reports meanwhile;
 * a size slider and a reset for the chosen widget; a change saved 60 ms
 * after the last. Changed: Solid, and Fritz's look; every unsaved change
 * is shown until its save is answered (so settings that arrive meanwhile
 * don't move a chip either), and saves go one at a time (hers could pass
 * each other, and one widget's could cancel another's); a drag or a slider
 * let go of is saved at once; one pointer drags at a time; chips are
 * buttons, chosen when pressed and moved with the arrow keys too, and
 * sliders put the chosen card across and down (no drag needed, and a screen
 * reader's own keys work them, a percent a press as the chips' do); a chip showing less of itself on the copy
 * lies over one showing more; a card moved or sized here is kept on the
 * screen at the larger of its size and its usual one (his desk's, the
 * agenda's and the inbox's at their tallest); the lines, the marks and the
 * undoing; none of her widgets or her dock's orientation.
 */
import { createMemo, createRenderEffect, createSignal, For, onCleanup, onMount, Show, type JSX } from "solid-js";
import { isWidgetPayload, type ClockPayload } from "../../shared/protocol";
import { clockText, type ClockFormat } from "../../wallpaper/widgets/text";
import { MIN_SCALE, WIDGETS, placeOf, type Place, type WidgetName } from "../../wallpaper/widgets/layout";
import { Segmented, type SegmentedOption } from "../../divora/components/Segmented";
import { Toggle } from "../../divora/components/Toggle";
import { CARDS_AT_FIRST, turnedCards, type Cards, type Scene } from "../../shared/settings";
import type { CardStates, CardWords, LayoutView } from "../api";
import { CARD_NAMES, absentFor, cardLine, cardsLine, type HisBrain, type Known } from "../cardStates";
import { Act, Row, Section } from "../layout";
import type { Change } from "../view";
import {
  SNAP_PX, USUAL_ASPECT, chipBox, dragged, drawnAt, firstOn, fitScale, gapOn, iconsOn, kept, nudged, overlaps, percentAt, reach, roomOf,
  sameOwn, samePlace, scaled, sizeAt, snapped, stepOf, type Lines, type Step,
} from "../layoutEdit";

import { CardsOnCopy, HimOnCopy, himOn, readable, smallBy } from "./LayoutScene";

/** How long after the last change it is saved (Lorraine's wait). */
export const SAVE_AFTER_MS = 60;

/** How far, in CSS pixels, a press moves before it is a drag: a press to
 * choose a card, with a pixel's drift, leaves it where it is. */
export const DRAG_AFTER_PX = 4;

/** The sliders' steps: a place is kept to a tenth of a percent and a
 * scale to a hundredth, so every value they can be given, and their ends,
 * are on their grid (a range input holds its value to its step). */
export const PLACE_STEP = 0.1;
export const SCALE_STEP = 0.01;

/** How long after a key's step the next is still the same change, for
 * Undo to take back together. */
export const RUN_MS = 1000;

/** How many changes Undo goes back. */
export const UNDO_MAX = 100;

/** The copy's height at most, in CSS pixels and in percent of the window's
 * height, so the window as it first opens has it whole, with a word of what
 * is below it. */
const COPY_MAX_PX = 400;
const COPY_MAX_VH = 58;

/** What each scene has round him, in the words under the copy. */
const ROUND_HIM: Record<Scene, string> = { study: "", quiet: ", with his circle's ring round him", orrery: ", with the orrery's day round him" };

/** Each card in a sentence. */
export const THE: Readonly<Record<WidgetName, string>> = {
  clock: "the clock",
  weather: "the weather",
  desk: "his desk",
  agenda: "your agenda",
  inbox: "your inbox",
  bells: "his bells",
  omen: "the omen",
  tyria: "Tyria",
};

/** The cards that hold the owner's own words, and the two ways each says
 * them: whole, or less. */
const SAYS: Partial<Record<WidgetName, { key: "deskWords" | "agendaTitles" | "inboxSubjects" | "bellWords"; title: string; desc: string; all: string; less: string }>> = {
  desk: {
    key: "deskWords",
    title: "What his desk says",
    desc: "What you last asked him and his answer stay on it until the next, for whoever sees your desktop.",
    all: "All of it",
    less: "His note only",
  },
  agenda: {
    key: "agendaTitles",
    title: "What your agenda says",
    desc: "By their times alone, nobody reads what your events are.",
    all: "Titles",
    less: "Times only",
  },
  inbox: {
    key: "inboxSubjects",
    title: "What your inbox says",
    desc: "By its count alone, nobody reads what your mail is about.",
    all: "Subjects",
    less: "Count only",
  },
  bells: {
    key: "bellWords",
    title: "What his bells say",
    desc: "By their times alone, nobody reads what your reminders are.",
    all: "Words",
    less: "Times only",
  },
};

/** The cards that open (Widgets.tsx), and the setting without which one has
 * no more to say than it does shut. */
const OPENS: readonly { name: WidgetName; needs?: keyof typeof WHY_SHUT }[] = [
  { name: "clock" },
  { name: "weather" },
  { name: "desk", needs: "deskWords" },
  { name: "agenda" },
  { name: "inbox", needs: "inboxSubjects" },
  { name: "tyria" },
];
const WHY_SHUT = {
  deskWords: "It says his note only, as you chose above.",
  inboxSubjects: "It says the count only, as you chose above.",
} as const;
type Much = "all" | "less";
const muchOf = (says: { all: string; less: string }): SegmentedOption<Much>[] => [
  { value: "all", label: says.all },
  { value: "less", label: says.less },
];

const HINT_ID = "layout-hint";

const LIST = new Intl.ListFormat("en", { type: "conjunction" });

/** Cards in a sentence: "the clock, the weather and his desk". */
const listed = (names: readonly WidgetName[]): string => LIST.format(names.map((n) => THE[n])).replace(", and ", " and ");
const sentence = (s: string): string => s.charAt(0).toUpperCase() + s.slice(1);

/** How often the cards' states are said anew with nothing heard: a card
 * goes stale, and its minutes pass, with no event. */
export const STATES_EVERY_MS = 30_000;

export interface LayoutProps {
  /** The saved places; null until the settings have loaded, and every
   * control waits. */
  saved: Partial<Record<WidgetName, Place>> | null;
  /** Which cards are drawn, and how much some say; null as `saved` is. */
  cards: Cards | null;
  /** Change one of those (its row says a refusal). */
  set: (path: Change, value: unknown) => void;
  /** The primary monitor's work area and page, and the cards' sizes; null
   * until the shell has said. */
  view: LayoutView | null;
  /** The study scene's switch (Appearance); null until the settings have
   * loaded. */
  sceneOn: boolean | null;
  /** Which scene it is. */
  scene: Scene;
  /** How the cards stand; null until the shell has said. */
  states: CardStates | null;
  /** What the cards say, those heard. */
  words: CardWords;
  /** The key that opens Ask Fritz, as his desk's empty card names it. */
  askKey: string | null;
  /** How the owner writes the time. */
  format: ClockFormat;
  /** Whether he has his brain; null until the shell has said. */
  online: boolean | null;
  /** What is known of a brain Fritz runs, for what the cards want. */
  his: HisBrain;
  /** Save a card's place, or its size (`sized`): whether it was (its row
   * says a refusal). */
  place: (name: WidgetName, p: Place, sized: boolean) => Promise<boolean>;
  /** Put a card back: whether it was. */
  reset: (name: WidgetName) => Promise<boolean>;
  /** Put Settings out of sight while the button is held. */
  peek: () => void;
}

/** A change not saved yet: a place, or null for Put back; `n` tells a
 * newer change from the one being saved. */
interface Edit {
  place: Place | null;
  /** It was sized, not moved. */
  sized: boolean;
  /** Undo made it. */
  undone: boolean;
  n: number;
}

const NO_LINES: Lines = { x: null, y: null };

const firstOf = (s: Set<WidgetName>): WidgetName | undefined => s.values().next().value;

/** The box the chips are placed in, in client pixels: the copy inside its
 * border (a chip's left is a share of the copy's inner width), or its
 * drawn box where nothing is laid out (a test's page). */
function innerOf(el: HTMLElement): { left: number; top: number; width: number; height: number } {
  const r = el.getBoundingClientRect();
  if (el.clientWidth > 0 && el.clientHeight > 0) {
    return { left: r.left + el.clientLeft, top: r.top + el.clientTop, width: el.clientWidth, height: el.clientHeight };
  }
  return r;
}

/** A place's percent as its slider says it: to a tenth, a whole one bare. */
export const tenths = (v: number): string => String(Math.round(v * 10) / 10);

/** A slider for the chosen card: its value as it moves, and let go of
 * when the pointer is (the keys' steps wait their moment); `name`, if any,
 * is shown before it, and is in its label. */
function Slider(p: {
  name?: string;
  label: string;
  min: number;
  max: number;
  step: number;
  value: number;
  shown: string;
  disabled: boolean;
  onValue: (v: number) => void;
  /** Taken hold of with the pointer, and let go of. */
  onTake: () => void;
  onLetGo: () => void;
  /** The arrow keys step it as they do a chip (stepOf), not by its own. */
  steps?: boolean;
}): JSX.Element {
  let input: HTMLInputElement | undefined;
  const onKey = (e: KeyboardEvent): void => {
    const dir = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key];
    if (!p.steps || dir === undefined) return;
    e.preventDefault();
    // The place it gives is kept on the screen (kept), as every place is.
    p.onValue(p.value + dir * stepOf(e));
  };
  // Its bounds, then its value, in one go: a range input holds a value to
  // the bounds it has as the value is set, and Solid would set each in an
  // effect of its own, in no set order (another card's bounds could clamp
  // this card's value).
  createRenderEffect(() => {
    const [min, max, step, value] = [p.min, p.max, p.step, p.value];
    const el = input;
    if (!el) return;
    el.min = String(min);
    el.max = String(max);
    el.step = String(step);
    el.value = String(value);
  });
  return (
    <div class="layout-slider">
      <Show when={p.name}>
        <span class="layout-slider-name" aria-hidden="true">
          {p.name}
        </span>
      </Show>
      <input
        ref={(el) => {
          input = el;
          el.min = String(p.min);
          el.max = String(p.max);
          el.step = String(p.step);
          el.value = String(p.value);
        }}
        type="range"
        disabled={p.disabled}
        aria-label={p.label}
        aria-valuetext={p.shown}
        onInput={(e) => p.onValue(Number(e.currentTarget.value))}
        onKeyDown={onKey}
        // Another button takes hold of nothing (and tells of no letting go).
        onPointerDown={(e) => e.button || p.onTake()}
        onPointerUp={() => p.onLetGo()}
      />
      {/* The slider says its value itself (aria-valuetext); this is for the eye. */}
      <span class="mono" aria-hidden="true">
        {p.shown}
      </span>
    </div>
  );
}

export function Layout(props: LayoutProps): JSX.Element {
  const [chosen, setChosen] = createSignal<WidgetName>("clock");
  const [edits, setEdits] = createSignal<Partial<Record<WidgetName, Edit>>>({});
  const [dragging, setDragging] = createSignal<WidgetName | null>(null);
  let copy: HTMLDivElement | undefined;
  const chipEls: Partial<Record<WidgetName, HTMLButtonElement>> = {};
  const off = () => props.saved === null;

  /** Where a card is now: its change not yet saved, else its saved place
   * (kept on the screen, as the scene keeps it, larger text and all, and
   * read to the editor's tenth of a percent and hundredth of the scale,
   * which a place saved by hand may not be), else its first. */
  const placeNow = (name: WidgetName): Place => {
    const e = edits()[name];
    const first = firstOn(props.view, props.cards?.spread !== false);
    return drawnAt(name, e ? (e.place ?? first[name]) : kept(placeOf(name, props.saved ?? {}, first)), props.view);
  };
  /** The place of its own a card has now, as it is saved (its change not yet
   * saved, else its saved one), whatever it is drawn at; null for none. */
  const own = (name: WidgetName): Place | null => {
    const e = edits()[name];
    if (e) return e.place;
    return props.saved?.[name] ? placeOf(name, props.saved) : null;
  };
  /** Whether a card has a place of its own, for Put back to forget. */
  const placed = (name: WidgetName): boolean => own(name) !== null;
  /** A card's size at scale 1 on the copy, as it is drawn there. */
  const sized = (name: WidgetName) => sizeAt(name, props.view);
  /** The room it is kept on the screen by: at the least its usual size. */
  const room = (name: WidgetName) => roomOf(name, props.view);
  const aspect = (): number => {
    const w = props.view?.work;
    return w ? w.width / w.height : USUAL_ASPECT;
  };

  // The saving. A card with a change waits until a moment has passed since
  // the last change (`waiting`), then is ready, and the ready are saved one
  // at a time; a change made while a save is out waits its moment too.
  let n = 0;
  const waiting = new Set<WidgetName>();
  const ready = new Set<WidgetName>();
  let timer: ReturnType<typeof setTimeout> | undefined;
  let saving = false;
  const save = async (): Promise<void> => {
    if (saving) return;
    saving = true;
    try {
      for (let name = firstOf(ready); name !== undefined; name = firstOf(ready)) {
        ready.delete(name);
        const e = edits()[name];
        if (!e) continue;
        const went = await (e.place ? props.place(name, e.place, e.sized) : props.reset(name)).catch(() => false);
        // An undoing refused is there to try again.
        if (!went && e.undone && edits()[name]?.n === e.n) setPast((all) => [...all, { [name]: e.place }]);
        // Saved, the settings now say where it is; refused, they say where
        // it still is. Either way the change is done with, unless there is
        // a newer one, which waits or is ready.
        setEdits((all) => {
          if (all[name]?.n !== e.n) return all;
          const rest = { ...all };
          delete rest[name];
          return rest;
        });
      }
    } finally {
      saving = false;
    }
  };
  /** Every waiting change is ready, and saved. */
  const saveNow = (): void => {
    clearTimeout(timer);
    timer = undefined;
    for (const name of waiting) ready.add(name);
    waiting.clear();
    void save();
  };

  // Where the size slider works from: the chosen card's corner before the
  // slider drew it in to keep it on the screen, kept from one step of the
  // slider to the next (a card sized up and back down has its corner
  // back). Any other change, or another card chosen, forgets it, as does
  // the card no longer being where the slider put it (a save refused, or
  // its settings changed elsewhere): the slider then works from where the
  // card is.
  let sizing: { from: Place; to: Place } | null = null;
  const choose = (name: WidgetName): void => {
    if (name !== chosen()) sizing = null;
    setChosen(name);
  };

  // What Undo takes back: where the cards were before each change, a whole
  // drag or a run of one slider's or one card's keys being one, and where
  // they were before the first of all.
  const [past, setPast] = createSignal<readonly Step[]>([]);
  const [first, setFirst] = createSignal<Step | null>(null);
  /** While the pointer has hold of a slider: its letting go, wherever that
   * is, and Windows taking the pointer away. */
  let held: AbortController | null = null;
  /** The change under way, and until when a key's step is still its. */
  let run: { as: string; until: number } | null = null;
  const busy = (): boolean => dragging() !== null || held !== null;
  const placesOf = (names: readonly WidgetName[]): Step => Object.fromEntries(names.map((n) => [n, own(n)]));
  const differs = (step: Step): WidgetName[] => WIDGETS.filter((n) => step[n] !== undefined && !sameOwn(step[n]!, own(n)));
  /** The cards `names` are about to change, as part of the change `as` if
   * that is still under way. */
  const remember = (names: readonly WidgetName[], as?: string): void => {
    const now = performance.now();
    const same = as !== undefined && run?.as === as && (busy() || now < run.until);
    run = as === undefined ? null : { as, until: now + RUN_MS };
    if (same) return;
    if (!first()) setFirst(placesOf(WIDGETS));
    setPast((all) => [...all, placesOf(names)].slice(-UNDO_MAX));
  };
  /** What was last done to them all, or undone, for a screen reader: the
   * chips move, and only the one with the focus says where to. The same
   * again is said again, by a space more. */
  const [told, setTold] = createSignal("");
  const tell = (said: string): void => void setTold((was) => (was === said ? `${said}\u00a0` : said));

  /** Card `name` changed: shown at once, saved a moment after the last
   * change (or now). */
  const change = (name: WidgetName, place: Place | null, { now = false, sized = false, undone = false } = {}): void => {
    sizing = null;
    n += 1;
    const edit: Edit = { place, sized, undone, n };
    setEdits((all) => ({ ...all, [name]: edit }));
    // Ready behind another card's save, it waits its moment again.
    ready.delete(name);
    waiting.add(name);
    clearTimeout(timer);
    if (now) saveNow();
    else timer = setTimeout(saveNow, SAVE_AFTER_MS);
  };
  /** Card `name` to `to`, if that moves it, as part of the change `as`:
   * whether it did. */
  const moveTo = (name: WidgetName, to: Place, as: string, sized = false): boolean => {
    if (samePlace(to, placeNow(name))) return false;
    remember([name], `${as} ${name}`);
    change(name, to, { sized });
    return true;
  };
  /** The cards of `step` that aren't, to where it has them, at once: which
   * they were. */
  const restore = (step: Step, undone = false): WidgetName[] => {
    const names = differs(step);
    for (const name of names) change(name, step[name]!, { undone });
    saveNow();
    if (names.length === 1) choose(names[0]!);
    return names;
  };
  /** The newest change that is still one (a refused save took its own
   * back). */
  const undoable = createMemo((): number => {
    let i = past().length - 1;
    while (i >= 0 && differs(past()[i]!).length === 0) i -= 1;
    return i;
  });
  const undo = (): void => {
    const i = undoable();
    if (busy() || i < 0) return;
    const step = past()[i]!;
    run = null;
    setPast((all) => all.slice(0, i));
    const names = restore(step, true);
    const at = placeNow(names[0]!);
    tell(`Undone: ${listed(names)}${names.length === 1 ? `, now ${tenths(at.x)}% across, ${tenths(at.y)}% down` : ""}.`);
  };
  /** Whether the cards are other than before the first change. */
  const changed = (): boolean => first() !== null && differs(first()!).length > 0;
  /** Every card to where `step` has it, which Undo takes back as one. */
  const all = (step: Step, said: string): void => {
    remember(differs(step));
    restore(step);
    tell(said);
  };
  // Closed with a change waiting: it is saved, not lost.
  onCleanup(() => {
    if (timer !== undefined) saveNow();
  });

  // The lines the dragged card is on, shown while it is.
  const [lines, setLines] = createSignal<Lines>(NO_LINES);
  const boxOf = (name: WidgetName) => chipBox(placeNow(name), sized(name));
  /** Card `name`, dragged to `to` on a copy `inner` pixels big, on the lines
   * it is near. */
  const lined = (name: WidgetName, to: Place, inner: { width: number; height: number }) =>
    snapped(to, sized(name), room(name), WIDGETS.filter((n) => n !== name).map(boxOf), {
      icons: iconsOn(props.view),
      gap: gapOn(props.view),
      near: { x: (SNAP_PX / Math.max(1, inner.width)) * 100, y: (SNAP_PX / Math.max(1, inner.height)) * 100 },
    });
  /** Alt was held through a drag, or an arrow key's step: let go of, it
   * would open the window's own menu, and that take the next key. */
  let altUsed = false;

  // A chip is disabled until the settings have loaded, and Solid hands a
  // disabled button no events, so none of these sees one before then.
  const startDrag = (e: PointerEvent, name: WidgetName): void => {
    if (dragging() !== null || e.button !== 0 || !copy) return;
    // The press is the drag's: no text selected, and the focus put on the
    // chip by hand (without scrolling anything), which the press would
    // otherwise have done; chosen here, as a press on a chip chooses it.
    e.preventDefault();
    const chip = e.currentTarget as HTMLElement;
    const id = e.pointerId;
    chip.focus({ preventScroll: true });
    choose(name);
    const from = placeNow(name);
    const at = percentAt(innerOf(copy), e.clientX, e.clientY);
    let grab = { x: at.x - from.x, y: at.y - from.y };
    // A card put past where it can be kept on this screen (on another
    // monitor, or by hand) is drawn in on the drag's first move, and taken
    // hold of again there, once, so it follows the pointer at once; any
    // other keeps where it was taken hold of for the whole drag.
    let regrab = !samePlace(kept(from, room(name)), from);
    const start = { x: e.clientX, y: e.clientY };
    let drag = false;
    let moved = false;
    run = null;
    const onMove = (ev: PointerEvent): void => {
      if (ev.pointerId !== id || !copy) return;
      drag ||= Math.hypot(ev.clientX - start.x, ev.clientY - start.y) >= DRAG_AFTER_PX;
      if (!drag) return;
      const pointer = percentAt(innerOf(copy), ev.clientX, ev.clientY);
      const to = dragged(placeNow(name), grab, pointer, room(name));
      if (regrab) {
        grab = { x: pointer.x - to.x, y: pointer.y - to.y };
        regrab = false;
      }
      // Where the pointer has it, and no line, with Alt held.
      altUsed ||= ev.altKey;
      const on = ev.altKey ? { place: to, lines: NO_LINES } : lined(name, to, innerOf(copy));
      setLines(on.lines);
      moved = moveTo(name, on.place, "drag") || moved;
    };
    const done = (ev: PointerEvent): void => {
      if (ev.pointerId !== id) return;
      chip.removeEventListener("pointermove", onMove);
      chip.removeEventListener("pointerup", done);
      chip.removeEventListener("pointercancel", done);
      chip.removeEventListener("lostpointercapture", done);
      if (chip.hasPointerCapture?.(id)) chip.releasePointerCapture(id);
      setDragging(null);
      setLines(NO_LINES);
      run = null;
      // Let go of: saved now, not after the wait.
      if (moved) saveNow();
    };
    chip.setPointerCapture?.(id);
    chip.addEventListener("pointermove", onMove);
    chip.addEventListener("pointerup", done);
    chip.addEventListener("pointercancel", done);
    chip.addEventListener("lostpointercapture", done);
    setDragging(name);
  };

  const onKey = (e: KeyboardEvent, name: WidgetName): void => {
    const to = nudged(placeNow(name), e.key, stepOf(e), room(name));
    if (!to) return;
    e.preventDefault();
    choose(name);
    moveTo(name, to, "keys");
  };
  /** The section's own: Ctrl+Z. */
  const onAnyKey = (e: KeyboardEvent): void => {
    altUsed ||= e.altKey && e.key.startsWith("Arrow");
    if (e.key.toLowerCase() !== "z" || !e.ctrlKey || e.altKey || e.shiftKey || e.metaKey) return;
    e.preventDefault();
    undo();
  };
  const onKeyUp = (e: KeyboardEvent): void => {
    if (e.key !== "Alt" || !altUsed) return;
    e.preventDefault();
    altUsed = false;
  };

  /** Put the chosen card back, and leave the focus on its chip, scrolled
   * into sight if need be: there the arrow keys move it again, and Put back
   * has no more to do. */
  const putBack = (): void => {
    const name = chosen();
    remember([name]);
    change(name, null, { now: true });
    chipEls[name]?.focus();
  };

  /** Whether the owner has a card. */
  const shown = (name: WidgetName): boolean => (props.cards ?? CARDS_AT_FIRST)[name];
  /** What is known of how they stand; nothing of a scene that is off. */
  const known = (): Known => ({ states: props.sceneOn === true ? props.states : null, online: props.online, his: props.his });
  /** Why the scene has no card where a chip is; null when it has. */
  const absent = (name: WidgetName): string | null => absentFor(name, props.cards, known());
  /** Whether the scene draws a card, as far as is known: of those the owner
   * has, with the brain there, those it feeds this desk; without it, those
   * it last said. */
  const drawn = (name: WidgetName): boolean => {
    if (!shown(name)) return false;
    const { fed, heard } = props.states ?? { fed: null, heard: {} };
    if (props.online === true) return !fed || fed.includes(name);
    return Object.keys(heard).length === 0 || heard[name] !== undefined;
  };
  /** The cards lying over another, of those. */
  const over = createMemo((): WidgetName[] => {
    const there = WIDGETS.filter(drawn).map((n) => [n, boxOf(n)] as const);
    return there.filter(([n, b]) => there.some(([m, c]) => m !== n && overlaps(b, c))).map(([n]) => n);
  });

  /** What shows on the copy of a chip. */
  const shownOf = (name: WidgetName) => {
    const b = boxOf(name);
    const [right, bottom] = [Math.min(100, b.left + b.width), Math.min(100, b.top + b.height)];
    return { left: b.left, top: b.top, right, bottom, area: (right - b.left) * (bottom - b.top) };
  };
  /** Each chip's place in the stack, from 1. While the copy draws cards,
   * the chips where the scene draws nothing are under them all. Over those,
   * the cards drawn, as the scene paints them (WIDGETS' order), so a press
   * takes the one that is seen. Over them, one showing less of itself over
   * one showing more, so a chip inside another, or mostly past an edge, can
   * still be pressed; the one being dragged over all. */
  const layer = (name: WidgetName): number => {
    if (dragging() === name) return WIDGETS.length + 1;
    const at = WIDGETS.map((n, i) => {
      const a = shownOf(n);
      if (undrawn(n)) return -20_000 - a.area;
      // A place is kept to a tenth of a percent, so one put on another's
      // far edge may be past it by half that.
      const inside = WIDGETS.filter((m) => m !== n && !undrawn(m)).map(shownOf)
        .some((b) => a.left >= b.left - 0.1 && a.top >= b.top - 0.1 && a.right <= b.right + 0.1 && a.bottom <= b.bottom + 0.1);
      // The scene's order, under any size: none is over 100 by 100.
      return real(n) && !inside ? i - WIDGETS.length - 10_000 : -a.area;
    });
    const mine = at[WIDGETS.indexOf(name)]!;
    return 1 + at.filter((other) => other < mine).length;
  };

  // How each card stands, as their states come, the link changes, and the
  // time passes.
  const [clock, setClock] = createSignal(performance.now());
  const timeStates = setInterval(() => setClock(performance.now()), STATES_EVERY_MS);
  onCleanup(() => clearInterval(timeStates));
  const standing = (name: WidgetName): string => {
    clock();
    return cardLine(name, props.cards, known(), performance.now(), props.scene);
  };

  // The cards themselves, small, on a copy with the room to read them.
  const [across, setAcross] = createSignal(0);
  onMount(() => {
    if (!copy || typeof ResizeObserver !== "function") return;
    const el = copy;
    const sized = new ResizeObserver(() => setAcross(el.clientWidth));
    sized.observe(el);
    onCleanup(() => sized.disconnect());
  });
  const by = createMemo(() => smallBy(props.view, across()));
  const places = createMemo(() => {
    const out: Partial<Record<WidgetName, Place>> = {};
    for (const name of WIDGETS) out[name] = own(name) ?? undefined;
    return out;
  });
  /** Whether there is something for the scene to draw on a card. A clock
   * whose zone this browser doesn't know has no card there either. */
  const says = (name: WidgetName): boolean => {
    const p = props.words[name]?.payload;
    return isWidgetPayload(name, p) && (name !== "clock" || clockText(p as ClockPayload, 0, props.format) !== null);
  };
  /** Whether the copy draws a card itself, its words and all, under a chip
   * that needs no name then: one the scene draws, large enough here for its
   * title to be read. */
  const real = (name: WidgetName): boolean =>
    props.sceneOn === true && shown(name) && readable(props.view, by(), placeNow(name).scale) && says(name);
  /** Whether a chip stands, on a copy that draws cards, for one the scene
   * doesn't draw. */
  const undrawn = (name: WidgetName): boolean => WIDGETS.some(real) && !(shown(name) && says(name));

  /** Whether there is a study to look at. */
  const seen = () => !off() && props.sceneOn !== false;
  const peek = (): void => {
    if (!seen()) return;
    // As it is here: the scene moves a card once it is saved.
    saveNow();
    props.peek();
  };

  const now = () => placeNow(chosen());
  const slide = (as: "across" | "down", to: Place) => void moveTo(chosen(), to, as);
  const letGo = (): void => {
    held?.abort();
    held = null;
    run = null;
    saveNow();
  };
  const take = (): void => {
    held?.abort();
    held = new AbortController();
    run = null;
    for (const gone of ["pointerup", "pointercancel", "blur"]) window.addEventListener(gone, letGo, { signal: held.signal });
  };
  onCleanup(() => held?.abort());

  /** The size slider's next step, from where it works (`sizing`). */
  const size = (scale: number): void => {
    const name = chosen();
    const at = placeNow(name);
    const from = sizing && samePlace(sizing.to, at) ? sizing.from : at;
    const to = scaled({ ...from, scale: at.scale }, scale, room(name));
    // Its own change, which forgets where it worked from; remembered again.
    moveTo(name, to, "size", true);
    sizing = { from, to };
  };

  return (
    <Section
      id="layout"
      line="Where his widgets sit"
      desc="The clock, the weather, his desk, and your agenda and inbox (on your own desk, with Google on), and three more once you turn them on, on the study scene of your main screen."
      onKeyDown={onAnyKey}
      onKeyUp={onKeyUp}
    >
      <div class="layout-editor">
        <div
          class="layout-copy"
          classList={{ off: off() }}
          role="group"
          aria-label="Your main screen, less the taskbar"
          ref={copy}
          style={{
            "aspect-ratio": String(aspect()),
            width: `min(100%, ${Math.round(COPY_MAX_PX * aspect())}px, ${Math.round(COPY_MAX_VH * aspect())}vh)`,
          }}
        >
          <Show when={iconsOn(props.view)}>
            {(wide) => <div class="layout-icons" aria-hidden="true" style={{ width: `${wide()}%` }} />}
          </Show>
          <HimOnCopy view={props.view} ring={props.sceneOn === true && props.scene !== "study"} />
          <Show when={WIDGETS.some(real) && by()}>
            {(small) => (
              <CardsOnCopy
                view={props.view!}
                by={small()}
                layer={1 + WIDGETS.filter(undrawn).length}
                places={places()}
                settled={props.saved ?? {}}
                cards={{ ...(props.cards ?? CARDS_AT_FIRST), open: [] }}
                words={props.words}
                online={props.online}
                askKey={props.askKey}
                format={props.format}
                tick={clock()}
              />
            )}
          </Show>
          <For each={WIDGETS}>
            {(name) => {
              const box = () => boxOf(name);
              return (
                <button
                  type="button"
                  class="layout-chip"
                  classList={{ chosen: chosen() === name, dragging: dragging() === name, over: over().includes(name), real: real(name), absent: absent(name) !== null }}
                  ref={(el) => (chipEls[name] = el)}
                  aria-pressed={chosen() === name}
                  aria-label={`${CARD_NAMES[name]}: ${tenths(placeNow(name).x)}% across, ${tenths(placeNow(name).y)}% down${over().includes(name) ? ", over another card" : ""}${absent(name) ? `, not on your desktop: ${absent(name)}` : ""}`}
                  aria-describedby={HINT_ID}
                  disabled={off()}
                  data-widget={name}
                  style={{
                    "--x": `${box().left}%`,
                    "--y": `${box().top}%`,
                    width: `${box().width}%`,
                    height: `${box().height}%`,
                    "z-index": layer(name),
                  }}
                  onPointerDown={(e) => startDrag(e, name)}
                  onKeyDown={(e) => onKey(e, name)}
                  onClick={() => choose(name)}
                >
                  {real(name) ? "" : CARD_NAMES[name]}
                  <Show when={absent(name)}>{(why) => <span class="layout-why">{why()}</span>}</Show>
                </button>
              );
            }}
          </For>
          <Show when={lines().x !== null}>
            <div class="layout-line across" aria-hidden="true" style={{ left: `${lines().x}%` }} />
          </Show>
          <Show when={lines().y !== null}>
            <div class="layout-line down" aria-hidden="true" style={{ top: `${lines().y}%` }} />
          </Show>
        </div>
        {/* Always there, so the rows below keep their place as it comes and goes. */}
        <p class="layout-hint layout-over">{over().length > 0 ? `${sentence(listed(over()))} lie over one another.` : ""}</p>
        <p class="layout-hint" id={HINT_ID}>
          Press a card to choose it, then drag it, or move it with the arrow keys (Shift for bigger steps, Alt for finer) or the sliders below. A dragged
          card lines up with the edges and the other cards, unless you hold Alt.
        </p>
        <p class="layout-told" role="status">
          {told()}
        </p>
        <Show when={iconsOn(props.view)}>
          <p class="layout-hint">Your desktop's icons are usually in the faint band at the left, and draw over the cards.</p>
        </Show>
        <Show when={himOn(props.view)}>
          <p class="layout-hint">Fritz's window is outlined where he stands{props.sceneOn === true ? ROUND_HIM[props.scene] : ""}.</p>
        </Show>
      </div>
      <Show when={props.sceneOn === false}>
        <Row title="The study scene is off" desc="Turn it on in Settings › Appearance to see the cards. Where you put them is kept." />
      </Show>
      <Row
        title="See them on your desktop"
        desc={
          props.sceneOn === false
            ? "There are none to see while the study scene is off."
            : "Settings goes out of sight while you hold this, for two seconds at least. Other windows stay where they are."
        }
        act="layout.peek"
      >
        <Act
          class="btn btn-secondary"
          can={seen()}
          onPointerDown={(e) => e.button === 0 && e.pointerType === "mouse" && peek()}
          onKeyDown={(e) => {
            if (e.key !== " " && e.key !== "Enter") return;
            // Its press, as a held one repeats, is one peek; and no click.
            e.preventDefault();
            if (!e.repeat) peek();
          }}
          // A finger's or a pen's as it lifts: Windows doesn't say it is held,
          // and it may turn out a scroll, which ends without this. Held long,
          // it is no click either.
          onPointerUp={(e) => e.pointerType !== "mouse" && peek()}
          // One nothing pressed: a voice command's, or a screen reader's.
          onClick={(e) => !(e as MouseEvent & { pointerType?: string }).pointerType && peek()}
        >
          Peek
        </Act>
      </Row>
      <Show when={cardsLine(known())}>{(line) => <Row title="What they show" desc={line()} />}</Show>
      <For each={WIDGETS}>
        {(name) => (
          <>
            <Row title={CARD_NAMES[name]} desc={standing(name)} act={`cards.${name}`}>
              <Toggle ariaLabel={`Show ${THE[name]}`} on={shown(name)} disabled={!props.cards} onChange={(on) => props.set(`cards.${name}`, on)} />
            </Row>
            <Show when={shown(name) && SAYS[name]}>
              {(says) => (
                <Row title={says().title} desc={says().desc} act={`cards.${says().key}`}>
                  <Segmented
                    ariaLabel={says().title}
                    options={muchOf(says())}
                    value={(props.cards ?? CARDS_AT_FIRST)[says().key] ? "all" : "less"}
                    disabled={!props.cards}
                    onChange={(v) => props.set(`cards.${says().key}`, v === "all")}
                  />
                </Row>
              )}
            </Show>
          </>
        )}
      </For>
      <Show when={OPENS.some((c) => shown(c.name))}>
        <Row
          title="Cards that are open"
          desc="Open, a card has all it can say and lies over those beside it. With Clicks on him on, a click on it, on your bare desktop, does the same. The copy above has each shut."
          act="cards.open"
        >
          <div class="seg" role="group" aria-label="Cards that are open">
            <For each={OPENS.filter((c) => shown(c.name))}>
              {({ name, needs }) => {
                const open = () => props.cards?.open ?? [];
                const why = () => (needs && !(props.cards ?? CARDS_AT_FIRST)[needs] ? WHY_SHUT[needs] : undefined);
                const on = () => open().includes(name) && !why();
                return (
                  <button
                    type="button"
                    class="seg-btn"
                    classList={{ "is-on": on() }}
                    aria-pressed={on()}
                    disabled={!props.cards || !!why()}
                    title={why()}
                    onClick={() => props.set("cards.open", turnedCards(open(), name))}
                  >
                    {CARD_NAMES[name]}
                  </button>
                );
              }}
            </For>
          </div>
        </Row>
      </Show>
      <Row
        title="Drawings on the cards"
        desc="With them, a card is larger and its figures bigger. One with no room for that, near another card or on a short screen, stays small."
        act="cards.drawings"
      >
        <Toggle ariaLabel="Drawings on the cards" on={props.cards?.drawings ?? true} disabled={!props.cards} onChange={(on) => props.set("cards.drawings", on)} />
      </Row>
      <Row title={`Where ${THE[chosen()]} sits`} desc="Its top-left corner, across and down your screen less the taskbar." act="layout.place">
        <div class="layout-sliders">
          <Slider
            name="Across"
            label={`How far across ${THE[chosen()]} sits`}
            min={0}
            max={Math.max(reach(now(), room(chosen())).x, now().x)}
            step={PLACE_STEP}
            value={now().x}
            shown={`${tenths(now().x)}% across`}
            steps
            disabled={off()}
            onValue={(x) => slide("across", kept({ ...now(), x }, room(chosen())))}
            onTake={take}
            onLetGo={letGo}
          />
          <Slider
            name="Down"
            label={`How far down ${THE[chosen()]} sits`}
            min={0}
            max={Math.max(reach(now(), room(chosen())).y, now().y)}
            step={PLACE_STEP}
            value={now().y}
            shown={`${tenths(now().y)}% down`}
            steps
            disabled={off()}
            onValue={(y) => slide("down", kept({ ...now(), y }, room(chosen())))}
            onTake={take}
            onLetGo={letGo}
          />
        </div>
      </Row>
      <Row title={`Size of ${THE[chosen()]}`} desc="On top of your screen's own scale." act="layout.size">
        <Slider
          label={`Size of ${THE[chosen()]}`}
          min={MIN_SCALE}
          max={Math.max(fitScale(room(chosen())), now().scale)}
          step={SCALE_STEP}
          value={now().scale}
          shown={`${Math.round(now().scale * 100)}%`}
          disabled={off()}
          onValue={size}
          onTake={take}
          onLetGo={letGo}
        />
      </Row>
      <Row
        title="Your changes here"
        desc={
          undoable() >= 0
            ? "Undo takes back the last one, as Ctrl+Z does here. Back to how they were takes back them all."
            : changed() ? "Undo goes back no further. Back to how they were does." : "None to take back."
        }
      >
        <div class="row-line">
          <Act class="btn btn-secondary" aria-label="Undo the last change" can={undoable() >= 0} onClick={undo}>
            Undo
          </Act>
          <Act
            class="btn btn-secondary"
            aria-label="Back to how they were"
            can={changed()}
            onClick={() => all(first()!, "Every card is back where it was.")}
          >
            Back to how they were
          </Act>
        </div>
      </Row>
      <Row
        title={`Put ${THE[chosen()]} back`}
        desc={off() || placed(chosen()) ? "Where it sat at first, at its first size." : "It is where it sat at first, at its first size."}
        act="layout.reset"
      >
        <Act
          class="btn btn-secondary"
          // Its own words first, whole, as a voice command says them.
          aria-label={`Put back ${THE[chosen()]}`}
          can={placed(chosen())}
          onClick={putBack}
        >
          Put back
        </Act>
      </Row>
      <Row
        title="Put every card back"
        desc={off() || WIDGETS.some(placed) ? "Where they sat at first, at their first size." : "They are where they sat at first, at their first size."}
      >
        <Act
          class="btn btn-secondary"
          aria-label="Put all back"
          can={WIDGETS.some(placed)}
          onClick={() => all(Object.fromEntries(WIDGETS.map((n) => [n, null])), "Every card is back where it sat at first.")}
        >
          Put all back
        </Act>
      </Row>
    </Section>
  );
}
