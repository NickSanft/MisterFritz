/**
 * The tour's panel (plans/20-demo-tour.md, T3): the step's title and
 * caption (a live region, so a reader hears each step), a dot a step,
 * Back, Pause, Next and Stop, and the sound toggle. Its keys are heard on
 * the whole window (view.ts says what each does). Nothing in it moves but
 * his figure, which it grows to hold for Up close (UpClose.tsx).
 */
import { For, Show, createEffect, onCleanup, onMount, type Accessor } from "solid-js";
import { TOUR } from "../shared/tour";
import type { PanelStatus } from "./api";
import { UpClose, type UpCloseProps } from "./UpClose";
import { captionOf, dots, keyPress, nextLabel, pauseLabel, stepLabel, type Dot, type Press } from "./view";

/** The panel's name, above the step. */
export const PANEL_TITLE = "A tour of Fritz";
/** Where the step's count goes while he comes on screen. */
export const STARTING = "Starting…";
/** The sound toggle's words. */
export const SOUND_LABEL = "He speaks his lines";

export interface PanelProps {
  status: Accessor<PanelStatus | null>;
  press: (what: Press) => Promise<void>;
  /** Whether the shell kept it. */
  sound: (on: boolean) => Promise<boolean>;
  /** The theme, for his figure. */
  look?: UpCloseProps["look"];
  /** Tests open a figure of their own. */
  openFigure?: UpCloseProps["open"];
}

const DOT_WORDS: Record<Dot, string> = { done: "done", now: "on now", ahead: "to come" };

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
    return s === null ? null : captionOf(s, { card: st?.card ?? null, fallback: st?.fallback ?? false, placesOn: st?.placesOn ?? null });
  };
  const count = () => {
    const n = at();
    if (n !== null) return stepLabel(n, steps());
    return props.status()?.phase === "starting" ? STARTING : "";
  };

  const keydown = (e: KeyboardEvent) => {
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
    if (now && !wasLive) main?.focus();
    wasLive = now;
  });
  onCleanup(() => window.removeEventListener("keydown", keydown));

  const toggle = async (e: Event & { currentTarget: HTMLInputElement }) => {
    const box = e.currentTarget;
    const want = box.checked;
    // The status brings what the shell kept; refused, the box goes back.
    if (!(await props.sound(want))) box.checked = props.status()?.spoken ?? !want;
  };

  return (
    <main class="tour" classList={{ "is-up-close": upClose() }} aria-label={PANEL_TITLE} tabindex="-1" ref={main}>
      <header class="tour-head">
        <span class="tour-brand">{PANEL_TITLE}</span>
        <span class="tour-count">{count()}</span>
      </header>
      <div class="tour-now" aria-live="polite" aria-atomic="true">
        <h1 class="tour-title">{title()}</h1>
        <Show when={caption()}>{(c) => <p class="tour-caption">{c()}</p>}</Show>
      </div>
      <Show when={upClose()}>
        <UpClose look={props.look ?? (() => null)} open={props.openFigure} />
      </Show>
      <ol class="tour-dots" aria-label="Steps">
        <For each={dots(at(), steps())}>
          {(d, i) => (
            <li
              class={`tour-dot ${d}`}
              aria-current={d === "now" ? "step" : undefined}
              aria-label={`${TOUR.steps[i()]?.title ?? `Step ${i() + 1}`}, ${DOT_WORDS[d]}`}
            />
          )}
        </For>
      </ol>
      <div class="tour-buttons">
        <button type="button" disabled={!on()} onClick={() => void props.press("back")}>
          Back
        </button>
        <button type="button" disabled={!on()} onClick={() => void props.press(paused() ? "resume" : "pause")}>
          {pauseLabel(paused())}
        </button>
        <button type="button" class="tour-next" disabled={!on()} onClick={() => void props.press("next")}>
          {nextLabel(at() ?? 0, steps())}
        </button>
        <button type="button" disabled={!live()} onClick={() => void props.press("stop")}>
          Stop
        </button>
      </div>
      <label class="tour-sound">
        <input type="checkbox" checked={props.status()?.spoken ?? true} disabled={props.status() === null} onChange={toggle} />
        {SOUND_LABEL}
      </label>
    </main>
  );
}
