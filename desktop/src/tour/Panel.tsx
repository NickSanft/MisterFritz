/**
 * The tour's panel (plans/20-demo-tour.md, T3): the step's title and
 * caption (a live region, so a reader hears each step), Try again where a
 * step couldn't be shown and that may mend it, a dot a step to go to it by,
 * Back, Pause, Next and Stop, each with its key on it, and the sound toggle.
 * Its keys are heard on the whole window (view.ts says what each does).
 * What moves in it is his figure, which it grows to hold for Up close
 * (UpClose.tsx), and the line along its top edge, which says how far the
 * step has got (StepLine.tsx): held while it is paused, and not drawn with
 * no motion.
 */
import { Index, Show, createEffect, onCleanup, onMount, type Accessor } from "solid-js";
import { FMark } from "../shared/FMark";
import { PlateMarks } from "../shared/Plate";
import { TOUR, mends } from "../shared/tour";
import type { PanelStatus } from "./api";
import { StepLine } from "./StepLine";
import { UpClose, type UpCloseProps } from "./UpClose";
import { KEYS, captionOf, dots, keyPress, nextLabel, pauseLabel, stepLabel, type Dot, type Press } from "./view";

/** The panel's name, above the step. */
export const PANEL_TITLE = "A tour of Fritz";
/** Where the step's count goes while he comes on screen. */
export const STARTING = "Starting…";
/** The sound toggle's words. */
export const SOUND_LABEL = "He speaks his lines";
/** Beside the step's count while it is held. */
export const PAUSED = "Paused";
/** The step from its start, for what the person has since mended. */
export const TRY_AGAIN = "Try again";

export interface PanelProps {
  status: Accessor<PanelStatus | null>;
  press: (what: Press, step?: number) => Promise<void>;
  /** Whether the shell kept it. */
  sound: (on: boolean) => Promise<boolean>;
  /** The theme, for his figure, and how much things move by it. */
  look?: UpCloseProps["look"];
  /** Tests open a figure of their own. */
  openFigure?: UpCloseProps["open"];
}

const DOT_WORDS: Record<Dot, string> = { done: "done", now: "on now", ahead: "to come" };

/** A button that does what one of the keys does, the key drawn on it. A
 * click by the pointer puts the keyboard back on the panel (`toPanel`): left
 * on Next, Space would be Next again, not Pause. One by the keyboard
 * (`detail` 0) leaves it where the person has it. */
function KeyButton(props: { does: keyof typeof KEYS; as: "primary" | "secondary" | "ghost"; label: string; off: boolean; toPanel: () => void; press: () => void }) {
  const click = (e: MouseEvent) => {
    if (e.detail > 0) props.toPanel();
    props.press();
  };
  return (
    <button type="button" class={`btn btn-sm btn-${props.as} tour-${props.does}`} disabled={props.off} aria-keyshortcuts={KEYS[props.does].told} onClick={click}>
      {props.label}
      <span class="tour-key" aria-hidden="true">
        {KEYS[props.does].drawn}
      </span>
    </button>
  );
}

export function Panel(props: PanelProps) {
  const at = () => props.status()?.step ?? null;
  const steps = () => props.status()?.steps ?? TOUR.steps.length;
  const on = () => props.status()?.phase === "step";
  const live = () => {
    const p = props.status()?.phase;
    return p === "starting" || p === "step";
  };
  const paused = () => props.status()?.paused === true;
  const step = () => {
    const n = at();
    return n === null ? null : (TOUR.steps[n] ?? null);
  };
  const title = () => step()?.title ?? PANEL_TITLE;
  const upClose = () => on() && step()?.upClose === true;
  const caption = () => {
    const s = step();
    const st = props.status();
    return s === null ? null : captionOf(s, { card: st?.card ?? null, fallback: st?.fallback ?? null, placesOn: st?.placesOn ?? null });
  };
  /** The keyboard on the panel itself, where every key is the panel's. */
  const toPanel = () => main?.focus();
  const nameOf = (i: number) => TOUR.steps[i]?.title ?? `Step ${i + 1}`;
  /** To step `n`, from its start; the keyboard back on the panel itself, as
   * Space on what was clicked would be that again, not Pause. */
  const go = (n: number | null) => {
    toPanel();
    if (n !== null) void props.press("go", n);
  };
  const count = () => {
    const n = at();
    if (n !== null) return stepLabel(n, steps());
    return props.status()?.phase === "starting" ? STARTING : "";
  };

  /** The sound toggle was last touched by the pointer, on it or its words. */
  let pointed = false;

  const keydown = (e: KeyboardEvent) => {
    pointed = false;
    const target = e.target;
    const onControl = target instanceof HTMLButtonElement || target instanceof HTMLInputElement;
    const what = keyPress(
      { key: e.key, ctrlKey: e.ctrlKey, altKey: e.altKey, metaKey: e.metaKey, repeat: e.repeat, onControl },
      paused(),
    );
    if (what === null) return;
    // Only what the tour can do now: Stop while he comes on, all of it on
    // a step.
    if (!(on() || (what === "stop" && live()))) return;
    e.preventDefault();
    void props.press(what);
  };
  onMount(() => window.addEventListener("keydown", keydown));

  // A tour begun: the keyboard starts on the panel itself, never on a
  // button or the toggle the last tour left focused (Space there would be
  // theirs, not Pause).
  let main: HTMLElement | undefined;
  let wasLive = false;
  createEffect(() => {
    const now = live();
    if (now && !wasLive) toPanel();
    wasLive = now;
  });
  onCleanup(() => window.removeEventListener("keydown", keydown));

  const toggle = async (e: Event & { currentTarget: HTMLInputElement }) => {
    const box = e.currentTarget;
    const want = box.checked;
    // As the buttons are; here once it has the keyboard, as a click on its
    // words gives it that on the way.
    if (pointed) toPanel();
    pointed = false;
    // The status brings what the shell kept; refused, the box goes back.
    if (!(await props.sound(want))) box.checked = props.status()?.spoken ?? !want;
  };

  return (
    <main class="tour plate" classList={{ "is-up-close": upClose() }} aria-label={PANEL_TITLE} tabindex="-1" ref={main}>
      <PlateMarks />
      <header class="tour-head">
        <span class="tour-brand">
          <FMark size={16} as="tile" />
          {PANEL_TITLE}
        </span>
        <span class="tour-where">
          <span role="status">
            <Show when={paused()}>
              <span class="tour-paused">{PAUSED}</span>
            </Show>
          </span>
          <span class="tour-count">{count()}</span>
        </span>
      </header>
      <StepLine
        turn={on() ? (props.status()?.turn ?? 0) : 0}
        lastsMs={props.status()?.lastsMs ?? 0}
        held={!on() || paused()}
        still={(props.look?.()?.motion ?? 0) <= 0}
      />
      <div class="tour-body">
        <div class="tour-now" aria-live="polite" aria-atomic="true">
          <h1 class="tour-title">{title()}</h1>
          <Show when={caption()}>{(c) => <p class="tour-caption">{c()}</p>}</Show>
        </div>
        <Show when={mends(props.status()?.fallback ?? null)}>
          <button type="button" class="btn btn-sm btn-secondary tour-again" onClick={() => go(at())}>
            {TRY_AGAIN}
          </button>
        </Show>
      </div>
      <Show when={upClose()}>
        <UpClose look={props.look ?? (() => null)} open={props.openFigure} />
      </Show>
      <ol class="tour-dots" aria-label="Steps">
        {/* Each its own as the step changes (Index), so a click on one is
            never lost to it. By the pointer or a reader: the keys go step by
            step, and thirteen stops would lie before Back. */}
        <Index each={dots(at(), steps())}>
          {(d, i) => (
            <li>
              <button
                type="button"
                class={`tour-dot ${d()}`}
                tabindex="-1"
                disabled={!on()}
                title={nameOf(i)}
                aria-current={d() === "now" ? "step" : undefined}
                aria-label={`${nameOf(i)}, ${DOT_WORDS[d()]}`}
                onClick={() => go(i)}
              />
            </li>
          )}
        </Index>
      </ol>
      <div class="tour-buttons">
        <KeyButton does="back" as="secondary" label="Back" off={!on()} toPanel={toPanel} press={() => void props.press("back")} />
        <KeyButton does="pause" as="secondary" label={pauseLabel(paused())} off={!on()} toPanel={toPanel} press={() => void props.press(paused() ? "resume" : "pause")} />
        <KeyButton does="next" as="primary" label={nextLabel(at() ?? 0, steps())} off={!on()} toPanel={toPanel} press={() => void props.press("next")} />
        <KeyButton does="stop" as="ghost" label="Stop" off={!live()} toPanel={toPanel} press={() => void props.press("stop")} />
      </div>
      <label class="tour-sound" onPointerDown={() => (pointed = true)}>
        <input type="checkbox" checked={props.status()?.spoken ?? true} disabled={props.status() === null} onChange={toggle} />
        {SOUND_LABEL}
      </label>
    </main>
  );
}
