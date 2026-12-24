/**
 * Settings › Model's turntable: him, to turn round and look at closely. Drag
 * him, or use the arrow keys; the buttons turn him to a side, and he does
 * each of his animations over and over. Under Advanced, poses that bend what
 * is hard to make. The first run's Choose his look has him smaller, only to
 * turn round (`brief`).
 * src/figure/figure.ts draws him, loaded only once he is in view, and let go
 * a minute after Settings is closed, which only hides it: its page would hold
 * him until Fritz quits (plan 26, E5).
 */
import { createEffect, createMemo, createSignal, For, on, onCleanup, onMount, Show, type JSX } from "solid-js";
import { effectiveMotion } from "../../divora/theme";
import { Segmented } from "../../divora/components/Segmented";
import { Sigil } from "../../divora/sigils/Sigil";
import type { WornTheme } from "../../shared/settings";
import type { Figure } from "../../figure/figure";
import { ANIMATIONS, DOES, HIS_OWN, POSES } from "../../figure/poses";
import { seenFrom, type Turntable } from "../../figure/turntable";
import { Act, Advanced, Row } from "../layout";

/** Degrees an arrow key turns him, and the share of him Up and Down move by. */
const KEY_TURN = 15;
const KEY_LOOK = 0.15;
/** How long after Settings is closed he is let go. */
export const LET_GO_MS = 60_000;

const SIDES: readonly { label: string; deg: number }[] = [
  { label: "Front", deg: 0 },
  { label: "Side", deg: 90 },
  { label: "Back", deg: 180 },
];

/** Standing, the way back from any of the others, is always in view: at
 * rest, with his moods. */
const [STANDING, ...HARD] = POSES;

export type Opened = Pick<Figure, "turntable" | "load" | "wear" | "strike" | "resize" | "see" | "attend" | "stir" | "close">;

export interface HisFigureProps {
  /** null until the settings have loaded. */
  theme: WornTheme | null;
  lessMotion: boolean;
  /** How many models he has loaded on the desktop since this window opened:
   * each is put on here too. */
  loads: number;
  /** The file there isn't the one he loaded: what is put on here is what
   * loading it again would put him in. */
  changed: boolean;
  /** Settings is closed, which only hides it. */
  away: boolean;
  /** Smaller, with only the ways to turn him: the first run's. */
  brief?: boolean;
  /** Tests open one of their own. `turned`: where the last one was left. */
  open?: (canvas: HTMLCanvasElement, turned?: Turntable) => Promise<Opened>;
}

const lazily = async (canvas: HTMLCanvasElement, turned?: Turntable): Promise<Opened> =>
  (await import("../../figure/figure")).openFigure(canvas, turned);

export function HisFigure(props: HisFigureProps): JSX.Element {
  let stage!: HTMLDivElement;
  const [figure, setFigure] = createSignal<Opened | null>(null);
  const [shown, setShown] = createSignal(false);
  const [problem, setProblem] = createSignal<string | null>(null);
  /** The pose he is in, or the animation he is at. */
  const [pose, setPose] = createSignal(STANDING.id);
  /** Why this model can't do his animations. */
  const [stiff, setStiff] = createSignal<string | null>(null);
  /** What the turntable was last told, for the buttons and the words. */
  const [at, setAt] = createSignal({ facing: 0, whole: true, closest: false });
  /** What is shown isn't what he wears yet. */
  const [ahead, setAhead] = createSignal(false);
  let opening = false;
  let gone = false;
  let seen = false;

  let turned: Turntable | undefined;
  let leaving: ReturnType<typeof setTimeout> | undefined;

  const load = (f: Opened): Promise<void> =>
    f.load().then(
      (why) => {
        // Let go of meanwhile.
        if (figure() !== f) return;
        setShown(true);
        setStiff(why);
        if (why !== null && ANIMATIONS.some((d) => d.id === pose() && d.act)) setPose(STANDING.id);
        setProblem(null);
        setAhead(props.changed);
      },
      (e: unknown) => {
        if (figure() === f) setProblem(e instanceof Error ? e.message : String(e));
      },
    );

  const size = (f: Opened): void => f.resize(stage.clientWidth, stage.clientHeight);

  const begin = async (): Promise<void> => {
    if (opening || figure() || props.away) return;
    opening = true;
    // A canvas of his own each time: closing him ends its graphics context
    // for good.
    const canvas = document.createElement("canvas");
    canvas.className = "figure-canvas";
    stage.append(canvas);
    try {
      const f = await (props.open ?? lazily)(canvas, turned);
      if (gone) return f.close();
      setFigure(f);
      size(f);
      f.attend(document.hasFocus());
      f.see(seen);
      await load(f);
    } catch (e) {
      if (!figure()) canvas.remove();
      setProblem(e instanceof Error ? e.message : String(e));
    } finally {
      opening = false;
    }
  };

  /** Let go of him, for the next to be as he was left. */
  const letGoOfHim = (): void => {
    // Not half way through: another minute, and he is there to let go of.
    leaving = opening ? setTimeout(letGoOfHim, LET_GO_MS) : undefined;
    const f = figure();
    if (opening || !f) return;
    turned = f.turntable;
    setFigure(null);
    setShown(false);
    f.close();
    stage.replaceChildren();
  };
  createEffect(on(() => props.away, (away) => {
    clearTimeout(leaving);
    if (away) leaving = setTimeout(letGoOfHim, LET_GO_MS);
    else if (seen) void begin();
  }, { defer: true }));

  // Every change to any setting brings a theme of its own, mostly the same:
  // that is no reason for him to stir.
  const theme = createMemo(() => props.theme, undefined, { equals: (a, b) => JSON.stringify(a) === JSON.stringify(b) });
  createEffect(() => {
    const [f, t] = [figure(), theme()];
    if (f && t) f.wear(t, effectiveMotion(t, props.lessMotion).factor);
  });
  createEffect(() => {
    const chosen = [...POSES, ...ANIMATIONS].find((p) => p.id === pose());
    if (chosen) figure()?.strike(chosen);
  });
  // He has put something else on, on the desktop.
  createEffect(on(() => props.loads, () => {
    const f = figure();
    if (f) void load(f);
    else if (problem()) void begin();
  }, { defer: true }));

  /** Do something to the turntable, and say where that puts him. */
  const move = (how: (t: Opened["turntable"]) => void): void => {
    const f = figure();
    if (!f) return;
    how(f.turntable);
    const { facing, whole, closest } = f.turntable;
    setAt({ facing, whole, closest });
    f.stir();
  };

  let held: { id: number; x: number; y: number } | null = null;
  const onPointerDown = (e: PointerEvent): void => {
    if (e.button !== 0) return;
    stage.setPointerCapture?.(e.pointerId);
    held = { id: e.pointerId, x: e.clientX, y: e.clientY };
  };
  const onPointerMove = (e: PointerEvent): void => {
    if (!held || held.id !== e.pointerId) return;
    // Let go of somewhere else, as by Alt+Tab mid-drag.
    if ((e.buttons & 1) === 0) return letGo(e);
    const [dx, dy] = [e.clientX - held.x, e.clientY - held.y];
    held = { id: e.pointerId, x: e.clientX, y: e.clientY };
    move((t) => t.drag(dx, dy, stage.clientHeight));
  };
  const letGo = (e: PointerEvent): void => {
    if (held?.id === e.pointerId) held = null;
  };
  const KEYS: Record<string, (t: Opened["turntable"]) => void> = {
    ArrowLeft: (t) => t.turn(-KEY_TURN),
    ArrowRight: (t) => t.turn(KEY_TURN),
    ArrowUp: (t) => t.look(KEY_LOOK),
    ArrowDown: (t) => t.look(-KEY_LOOK),
    Home: (t) => t.face(0),
  };
  const onKeyDown = (e: KeyboardEvent): void => {
    const how = KEYS[e.key];
    if (!how || e.ctrlKey || e.altKey || e.metaKey) return;
    // All of him in view, Up and Down are the page's, to scroll with.
    if (at().whole && (e.key === "ArrowUp" || e.key === "ArrowDown")) return;
    e.preventDefault();
    move(how);
  };

  onMount(() => {
    if (typeof IntersectionObserver !== "function" || typeof ResizeObserver !== "function") return;
    const sight = new IntersectionObserver((entries) => {
      seen = entries[entries.length - 1].isIntersecting;
      figure()?.see(seen);
      if (seen) void begin();
    });
    sight.observe(stage);
    const resized = new ResizeObserver(() => {
      const f = figure();
      if (f) size(f);
    });
    // In the monitor's own pixels, so a move to one of another scale counts.
    resized.observe(stage, { box: "device-pixel-content-box" });
    const back = (): void => figure()?.attend(true);
    const away = (): void => figure()?.attend(false);
    window.addEventListener("focus", back);
    window.addEventListener("blur", away);
    onCleanup(() => {
      sight.disconnect();
      resized.disconnect();
      window.removeEventListener("focus", back);
      window.removeEventListener("blur", away);
    });
  });
  onCleanup(() => {
    gone = true;
    clearTimeout(leaving);
    figure()?.close();
  });

  return (
    <>
      <div class="figure">
        {/* What is said over him is beside the slider, not in it: what is in a
            slider is never read out. */}
        <div class="figure-view">
          <div
            ref={stage}
            class="figure-stage"
            classList={{ "is-closer": !at().whole, "is-brief": props.brief === true }}
            role="slider"
            tabindex="0"
            aria-label="Turn him round"
            aria-valuemin={-180}
            aria-valuemax={180}
            aria-valuenow={at().facing}
            aria-valuetext={seenFrom(at().facing)}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={letGo}
            onPointerCancel={letGo}
            onPointerEnter={() => figure()?.attend(true)}
            onPointerLeave={() => figure()?.attend(document.hasFocus())}
            onKeyDown={onKeyDown}
          />
          <Show when={!shown() && !problem()}>
            <div class="figure-word">He's getting dressed…</div>
          </Show>
          <Show when={problem()}>
            {(why) => (
              <div class="figure-word" role="alert">
                <Sigil name="warning" size={13} class="row-alert-sigil" /> He can't be shown here: {why()}
              </div>
            )}
          </Show>
        </div>
        <div class="figure-bar">
          <div class="row-line">
            <For each={SIDES}>
              {(s) => (
                <Act class="btn btn-secondary btn-sm" can={shown()} onClick={() => move((t) => t.face(s.deg))}>
                  {/* The first run has a Back of its own. */}
                  {props.brief ? `His ${s.label.toLowerCase()}` : s.label}
                </Act>
              )}
            </For>
          </div>
          <Show when={!props.brief}>
            <For each={[["What he does", DOES], ["His moods and habits", [STANDING, ...HIS_OWN]]] as const}>
              {([name, acts]) => (
                <Segmented
                  ariaLabel={name}
                  options={acts.map((d) => ({ value: d.id, label: d.label, disabled: stiff() !== null && !!d.act }))}
                  value={pose()}
                  disabled={!shown()}
                  onChange={setPose}
                />
              )}
            </For>
            <div class="row-line">
              <Act
                class="btn btn-secondary btn-sm"
                aria-label="Further away"
                can={shown() && !at().whole}
                onClick={() => move((t) => t.closer(-1))}
              >
                –
              </Act>
              <Act
                class="btn btn-secondary btn-sm"
                aria-label="Closer"
                can={shown() && !at().closest}
                onClick={() => move((t) => t.closer(1))}
              >
                +
              </Act>
            </div>
          </Show>
        </div>
        <p class="figure-hint">
          Drag him to turn him{at().whole ? "." : ", and up or down to see the rest of him."}
          <Show when={ahead()}> This is the model that's there now: load it again and he wears it.</Show>
          <Show when={stiff()}>{(why) => <> He can't do his animations in this model: {why()}</>}</Show>
        </p>
      </div>
      <Show when={!props.brief}>
        <Advanced id="model">
          <Row
            title="Hard poses"
            desc="Each bends what is hard to make, so a crease or a tear in a model shows. He never takes one on the desktop. Standing, above, ends it."
          >
            <Segmented
              ariaLabel="Hard poses"
              options={HARD.map((p) => ({ value: p.id, label: p.label }))}
              value={pose()}
              disabled={!shown()}
              onChange={setPose}
            />
          </Row>
        </Advanced>
      </Show>
    </>
  );
}
