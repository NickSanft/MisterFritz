/**
 * Up close (plans/20-demo-tour.md, T4): his figure in the tour's panel,
 * Settings › Model's own (src/figure/figure.ts), loaded, three.js and all,
 * only for this step, and let go of with it. He goes through his
 * animations one after another (DOES, then HIS_OWN), turning once round
 * over the step, and is turned by a drag, which rests the turning a while.
 * With no motion (the theme's *functional*) he stands still, to be turned
 * by hand alone, and goes on again if the theme moves again.
 * The arrow keys stay the tour's, so his stage takes no keyboard, and a
 * reader hears the step's caption, not the picture.
 */
import { createEffect, createMemo, createSignal, onCleanup, onMount, Show, type Accessor } from "solid-js";
import type { Figure } from "../figure/figure";
import { ANIMATIONS, POSES } from "../figure/poses";
import type { WornTheme } from "../shared/settings";
import { TOUR } from "../shared/tour";

/** Degrees he turns a second: once round over the step. */
export const SPIN = 360 / (TOUR.steps.find((s) => s.upClose)?.seconds ?? 15);
/** Said where he can't be drawn. */
export const NO_FIGURE = "His figure can't be drawn here.";

export type Reeled = Pick<Figure, "turntable" | "load" | "wear" | "reel" | "strike" | "handled" | "resize" | "see" | "attend" | "close">;

/** The theme, and how much things move by it (its motion's factor). */
export interface Look {
  theme: WornTheme;
  motion: number;
}

export interface UpCloseProps {
  /** null until the theme has come. */
  look: Accessor<Look | null>;
  /** Tests open one of their own. */
  open?: (canvas: HTMLCanvasElement) => Promise<Reeled>;
}

const lazily = async (canvas: HTMLCanvasElement): Promise<Reeled> => (await import("../figure/figure")).openFigure(canvas);

export function UpClose(props: UpCloseProps) {
  let stage!: HTMLDivElement;
  let canvas!: HTMLCanvasElement;
  const [figure, setFigure] = createSignal<Reeled | null>(null);
  const [problem, setProblem] = createSignal(false);
  /** He is on, ready to go through his animations. */
  const [ready, setReady] = createSignal(false);
  let gone = false;

  const size = (f: Reeled): void => f.resize(stage.clientWidth, stage.clientHeight);

  const begin = async (): Promise<void> => {
    try {
      const f = await (props.open ?? lazily)(canvas);
      if (gone) return f.close();
      setFigure(f);
      size(f);
      // The tour's own show: he goes on whoever has the keyboard.
      f.attend(true);
      f.see(true);
      await f.load();
      setReady(true);
    } catch (e) {
      console.warn("the tour's Up close: his figure can't be shown:", e);
      if (gone) return;
      // Nothing to show: its picture let go of now, not with the step.
      const f = figure();
      setFigure(null);
      f?.close();
      setProblem(true);
    }
  };

  createEffect(() => {
    const [f, look] = [figure(), props.look()];
    if (f && look) f.wear(look.theme, look.motion);
  });
  // Still with no motion; else his animations, turning. Not until the theme
  // has said which, and only as that changes.
  const still = createMemo(() => {
    const look = props.look();
    return look === null ? null : look.motion <= 0;
  });
  createEffect(() => {
    const [f, on, s] = [figure(), ready(), still()];
    if (!f || !on || s === null) return;
    if (s) {
      f.reel(null);
      f.strike(POSES[0]);
    } else f.reel(ANIMATIONS, SPIN);
  });

  let held: { id: number; x: number; y: number } | null = null;
  const down = (e: PointerEvent): void => {
    if (e.button !== 0) return;
    stage.setPointerCapture?.(e.pointerId);
    held = { id: e.pointerId, x: e.clientX, y: e.clientY };
  };
  const move = (e: PointerEvent): void => {
    if (!held || held.id !== e.pointerId) return;
    // Let go of somewhere else, as by Alt+Tab mid-drag.
    if ((e.buttons & 1) === 0) return letGo(e);
    const [dx, dy] = [e.clientX - held.x, e.clientY - held.y];
    held = { id: e.pointerId, x: e.clientX, y: e.clientY };
    const f = figure();
    if (!f) return;
    f.turntable.drag(dx, dy, stage.clientHeight);
    f.handled();
  };
  const letGo = (e: PointerEvent): void => {
    if (held?.id === e.pointerId) held = null;
  };

  onMount(() => {
    void begin();
    if (typeof ResizeObserver !== "function") return;
    const resized = new ResizeObserver(() => {
      const f = figure();
      if (f) size(f);
    });
    // In the monitor's own pixels, so a move to one of another scale counts.
    resized.observe(stage, { box: "device-pixel-content-box" });
    onCleanup(() => resized.disconnect());
  });
  onCleanup(() => {
    gone = true;
    figure()?.close();
  });

  return (
    <div class="tour-figure">
      <Show when={!problem()} fallback={<p class="tour-figure-note">{NO_FIGURE}</p>}>
        <div
          ref={stage}
          class="tour-figure-stage"
          aria-hidden="true"
          onPointerDown={down}
          onPointerMove={move}
          onPointerUp={letGo}
          onPointerCancel={letGo}
          onLostPointerCapture={letGo}
        >
          <canvas ref={canvas} class="tour-figure-canvas" />
        </div>
      </Show>
    </div>
  );
}
