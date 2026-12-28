/** His name bar, in the window's own: his face, his name, how he stands and
 * the one thing worth doing about it (plan 28, F18; bearing.ts). In the first
 * run, which has its own word on what is still missing, it says nothing of
 * trouble: his ring is dotted until he is on duty. */
import { Show, createSignal, type JSX } from "solid-js";
import { FMark } from "../shared/FMark";
import { FITTING, type Bearing, type Fitting } from "./bearing";

export function NameBar(props: { bearing: Bearing; firstRun: boolean; act(fits: Fitting): void }): JSX.Element {
  const shown = (): Bearing =>
    props.firstRun
      ? { ...props.bearing, face: { ...props.bearing.face, ring: props.bearing.loud ? "dotted" : props.bearing.face.ring }, line: props.bearing.loud ? "" : props.bearing.line, loud: false, fits: null }
      : props.bearing;
  // Pressed, it may have nothing to do for a moment ("Connecting…"): it stays,
  // unlit, while the focus is on it, or the focus would go to nothing.
  const [held, setHeld] = createSignal<Fitting | null>(null);
  const fits = () => shown().fits ?? (props.firstRun ? null : held());
  return (
    <div class="namebar" classList={{ "is-loud": shown().loud }} data-tauri-drag-region>
      <FMark size={28} as="disc" stands={shown().face} />
      <div class="namebar-words" data-tauri-drag-region>
        <span class="brand" data-tauri-drag-region>Mister Fritz</span>
        <Show when={shown().line}>
          {(line) => <span class="namebar-line" title={line()} data-tauri-drag-region>{line()}</span>}
        </Show>
      </div>
      <Show when={fits() !== null}>
        <button
          type="button"
          class="btn btn-secondary btn-sm namebar-act"
          aria-disabled={shown().fits === null || undefined}
          onFocus={() => setHeld(shown().fits)}
          onBlur={() => setHeld(null)}
          onClick={() => {
            const now = shown().fits;
            if (now === null) return;
            setHeld(now);
            props.act(now);
          }}
        >
          {FITTING[fits()!]}
        </button>
      </Show>
    </div>
  );
}
