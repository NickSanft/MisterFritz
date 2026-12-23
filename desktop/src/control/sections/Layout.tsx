/**
 * Settings › Layout (plan 14, PR 13): where the study scene's widget cards
 * sit on the primary monitor, and how big each is drawn, on a small copy of
 * its work area (the monitor less the taskbar). Press a card's chip to
 * choose it (or Space or Enter on it), and drag it, or move it with the
 * arrow keys (Shift for bigger steps); the sliders put the chosen card
 * across and down, and size it; Put back returns it to where it sat at
 * first, at its first size. A change shows here at once and is saved a
 * moment after the last, or at once when a drag or a slider is let go of
 * or a card put back (`place_widget`, `unplace_widget`), one save at a
 * time, in the order made; the scene moves the card when it hears the
 * settings. A card moved or sized here is kept on the screen at the larger
 * of its size now and its usual one (his desk's, the agenda's and the
 * inbox's usual are their tallest, the clock's and the weather's their
 * widest usual words), so it stays there
 * as its words change (only words longer than those still widen the clock
 * or the weather), and is never sized past the screen. Under the copy, a
 * row says how the cards stand: which are up to date, and what the others
 * want (cardStates.ts; plan 22, R25).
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
 * agenda's and the inbox's at their tallest); none of her widgets or her
 * dock's orientation.
 */
import { createRenderEffect, createSignal, For, onCleanup, Show, type JSX } from "solid-js";
import { MIN_SCALE, WIDGETS, placeOf, type Place, type WidgetName } from "../../wallpaper/widgets/layout";
import type { CardStates, LayoutView } from "../api";
import { CARD_NAMES, cardsLine, type HisBrain } from "../cardStates";
import { Act, Row, Section } from "../layout";
import {
  SHIFT_STEP, STEP, USUAL_ASPECT, chipBox, dragged, drawnAt, firstOn, fitScale, iconsOn, kept, nudged, percentAt, reach, roomOf, samePlace, scaled,
  sizeAt,
} from "../layoutEdit";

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

/** The copy's height at most, in CSS pixels, so a tall monitor's copy
 * leaves room for the rows below it. */
const COPY_MAX_PX = 300;

/** Each card in a sentence. */
export const THE: Readonly<Record<WidgetName, string>> = {
  clock: "the clock",
  weather: "the weather",
  desk: "his desk",
  agenda: "your agenda",
  inbox: "your inbox",
};

const HINT_ID = "layout-hint";

/** How often the cards' states are said anew with nothing heard: a card
 * goes stale, and its minutes pass, with no event. */
export const STATES_EVERY_MS = 30_000;

export interface LayoutProps {
  /** The saved places; null until the settings have loaded, and every
   * control waits. */
  saved: Partial<Record<WidgetName, Place>> | null;
  /** The primary monitor's work area and page, and the cards' sizes; null
   * until the shell has said. */
  view: LayoutView | null;
  /** The study scene's switch (Appearance); null until the settings have
   * loaded. */
  sceneOn: boolean | null;
  /** How the cards stand; null until the shell has said. */
  states: CardStates | null;
  /** Whether he has his brain; null until the shell has said. */
  online: boolean | null;
  /** What is known of a brain Fritz runs, for what the cards want. */
  his: HisBrain;
  /** Save a card's place, or its size (`sized`): whether it was (its row
   * says a refusal). */
  place: (name: WidgetName, p: Place, sized: boolean) => Promise<boolean>;
  /** Put a card back: whether it was. */
  reset: (name: WidgetName) => Promise<boolean>;
}

/** A change not saved yet: a place, or null for Put back; `n` tells a
 * newer change from the one being saved. */
interface Edit {
  place: Place | null;
  /** It was sized, not moved. */
  sized: boolean;
  n: number;
}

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
  onLetGo: () => void;
  /** The arrow keys' step, if not the slider's own (Shift for five). */
  keyStep?: number;
}): JSX.Element {
  let input: HTMLInputElement | undefined;
  const onKey = (e: KeyboardEvent): void => {
    const dir = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key];
    if (p.keyStep === undefined || dir === undefined) return;
    e.preventDefault();
    const step = p.keyStep * (e.shiftKey ? SHIFT_STEP : 1);
    // The place it gives is kept on the screen (kept), as every place is.
    p.onValue(p.value + dir * step);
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
    const first = firstOn(props.view);
    if (e?.place) return e.place;
    return drawnAt(name, e ? first[name] : kept(placeOf(name, props.saved ?? {}, first)), props.view);
  };
  /** Whether a card has a place of its own, for Put back to forget. */
  const placed = (name: WidgetName): boolean => {
    const e = edits()[name];
    return e ? e.place !== null : props.saved?.[name] !== undefined;
  };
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
        await (e.place ? props.place(name, e.place, e.sized) : props.reset(name)).catch(() => false);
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

  /** Card `name` changed: shown at once, saved a moment after the last
   * change (or now). */
  const change = (name: WidgetName, place: Place | null, { now = false, sized = false } = {}): void => {
    sizing = null;
    n += 1;
    const edit: Edit = { place, sized, n };
    setEdits((all) => ({ ...all, [name]: edit }));
    // Ready behind another card's save, it waits its moment again.
    ready.delete(name);
    waiting.add(name);
    clearTimeout(timer);
    if (now) saveNow();
    else timer = setTimeout(saveNow, SAVE_AFTER_MS);
  };
  /** Card `name` to `to`, if that moves it: whether it did. */
  const moveTo = (name: WidgetName, to: Place, sized = false): boolean => {
    if (samePlace(to, placeNow(name))) return false;
    change(name, to, { sized });
    return true;
  };
  // Closed with a change waiting: it is saved, not lost.
  onCleanup(() => {
    if (timer !== undefined) saveNow();
  });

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
      moved = moveTo(name, to) || moved;
    };
    const done = (ev: PointerEvent): void => {
      if (ev.pointerId !== id) return;
      chip.removeEventListener("pointermove", onMove);
      chip.removeEventListener("pointerup", done);
      chip.removeEventListener("pointercancel", done);
      chip.removeEventListener("lostpointercapture", done);
      if (chip.hasPointerCapture?.(id)) chip.releasePointerCapture(id);
      setDragging(null);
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
    const to = nudged(placeNow(name), e.key, e.shiftKey, room(name));
    if (!to) return;
    e.preventDefault();
    choose(name);
    moveTo(name, to);
  };

  /** Put the chosen card back, and leave the focus on its chip, scrolled
   * into sight if need be: there the arrow keys move it again, and Put back
   * has no more to do. */
  const putBack = (): void => {
    const name = chosen();
    change(name, null, { now: true });
    chipEls[name]?.focus();
  };

  /** Each chip's place in the stack: one showing less of itself on the
   * copy over one showing more, so a chip inside another, or mostly past
   * an edge, can still be pressed; the one being dragged over all. */
  const layer = (name: WidgetName): number => {
    if (dragging() === name) return WIDGETS.length + 1;
    const shown = (n: WidgetName) => {
      const b = chipBox(placeNow(n), sized(n));
      return Math.min(b.width, 100 - b.left) * Math.min(b.height, 100 - b.top);
    };
    return 1 + WIDGETS.filter((n) => n !== name && shown(n) > shown(name)).length;
  };

  // How the cards stand, as their states come, the link changes, and the
  // time passes.
  const [clock, setClock] = createSignal(performance.now());
  const timeStates = setInterval(() => setClock(performance.now()), STATES_EVERY_MS);
  onCleanup(() => clearInterval(timeStates));
  const standing = () => {
    clock();
    return props.sceneOn === true ? cardsLine(props.states, props.online, performance.now(), props.his) : null;
  };

  const now = () => placeNow(chosen());
  const slide = (to: Place) => void moveTo(chosen(), to);

  /** The size slider's next step, from where it works (`sizing`). */
  const size = (scale: number): void => {
    const name = chosen();
    const at = placeNow(name);
    const from = sizing && samePlace(sizing.to, at) ? sizing.from : at;
    const to = scaled({ ...from, scale: at.scale }, scale, room(name));
    // Its own change, which forgets where it worked from; remembered again.
    moveTo(name, to, true);
    sizing = { from, to };
  };

  return (
    <Section
      id="layout"
      line="Where his widgets sit"
      desc="The clock, the weather, his desk, and your agenda and inbox (on your own desk, with Google on), on the study scene of your main screen."
    >
      <div class="layout-editor">
        <div
          class="layout-copy"
          classList={{ off: off() }}
          role="group"
          aria-label="Your main screen, less the taskbar"
          ref={copy}
          style={{ "aspect-ratio": String(aspect()), width: `min(100%, ${Math.round(COPY_MAX_PX * aspect())}px)` }}
        >
          <Show when={iconsOn(props.view)}>
            {(wide) => <div class="layout-icons" aria-hidden="true" style={{ width: `${wide()}%` }} />}
          </Show>
          <For each={WIDGETS}>
            {(name) => {
              const box = () => chipBox(placeNow(name), sized(name));
              return (
                <button
                  type="button"
                  class="layout-chip"
                  classList={{ chosen: chosen() === name, dragging: dragging() === name }}
                  ref={(el) => (chipEls[name] = el)}
                  aria-pressed={chosen() === name}
                  aria-label={`${CARD_NAMES[name]}: ${tenths(placeNow(name).x)}% across, ${tenths(placeNow(name).y)}% down`}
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
                  {CARD_NAMES[name]}
                </button>
              );
            }}
          </For>
        </div>
        <p class="layout-hint" id={HINT_ID}>
          Press a card to choose it, then drag it, or move it with the arrow keys (Shift for bigger steps) or the sliders below.
        </p>
        <Show when={iconsOn(props.view)}>
          <p class="layout-hint">Your desktop's icons are usually in the faint band at the left, and draw over the cards.</p>
        </Show>
      </div>
      <Show when={props.sceneOn === false}>
        <Row title="The study scene is off" desc="Turn it on in Settings › Appearance to see the cards. Where you put them is kept." />
      </Show>
      <Show when={standing()}>{(line) => <Row title="What they show" desc={line()} />}</Show>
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
            keyStep={STEP}
            disabled={off()}
            onValue={(x) => slide(kept({ ...now(), x }, room(chosen())))}
            onLetGo={saveNow}
          />
          <Slider
            name="Down"
            label={`How far down ${THE[chosen()]} sits`}
            min={0}
            max={Math.max(reach(now(), room(chosen())).y, now().y)}
            step={PLACE_STEP}
            value={now().y}
            shown={`${tenths(now().y)}% down`}
            keyStep={STEP}
            disabled={off()}
            onValue={(y) => slide(kept({ ...now(), y }, room(chosen())))}
            onLetGo={saveNow}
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
          onLetGo={saveNow}
        />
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
    </Section>
  );
}
