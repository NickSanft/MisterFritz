/**
 * A secret's field (plan 22, R35): his brain's access code, his bot's token,
 * a Guild Wars 2 key, the Google client's secret. What is typed or pasted
 * shows as dots; while there is something in it, the eye at its end shows
 * it, to be checked before it is given away. Only that: one already saved
 * never comes to this window. Emptied, as it is once it is taken, it is
 * dots again for the next, and so it is once the window is closed.
 */
import { createEffect, createSignal, createUniqueId, onCleanup, Show, type JSX } from "solid-js";
import { Sigil } from "../divora/sigils/Sigil";

export const SHOW_IT = "Show what's typed";

const fields = new Set<() => void>();
/** Every one of them dots again, as Settings is closed. */
export const hideSecrets = (): void => fields.forEach((hide) => hide());

export interface SecretProps {
  ref?(el: HTMLInputElement): void;
  /** What it is, for a screen reader. */
  label: string;
  value: string;
  set(value: string): void;
  /** Enter. */
  enter(): void;
  placeholder: string;
  /** Its width (control.css). */
  class?: string;
  maxLength?: number;
  disabled?: boolean;
}

export function Secret(props: SecretProps): JSX.Element {
  const id = createUniqueId();
  const [shown, setShown] = createSignal(false);
  const something = () => props.value !== "" && props.disabled !== true;
  const hide = () => setShown(false);
  createEffect(() => void (something() || hide()));
  fields.add(hide);
  onCleanup(() => fields.delete(hide));
  return (
    <span class="secret">
      <input
        ref={(el) => props.ref?.(el)}
        id={id}
        type={shown() ? "text" : "password"}
        class={`field mono ${props.class ?? ""}`}
        value={props.value}
        placeholder={props.placeholder}
        aria-label={props.label}
        maxLength={props.maxLength}
        spellcheck={false}
        autocomplete="off"
        disabled={props.disabled}
        onInput={(e) => props.set(e.currentTarget.value)}
        onKeyDown={(e) => {
          if (e.key !== "Enter") return;
          e.preventDefault();
          props.enter();
        }}
      />
      <Show when={something()}>
        <button
          type="button"
          class="icon-btn secret-eye"
          aria-label={SHOW_IT}
          aria-pressed={shown()}
          aria-controls={id}
          title={shown() ? "Hide it" : "Show it"}
          // A press leaves the focus, and the caret, in the field.
          onMouseDown={(e) => e.preventDefault()}
          onClick={() => setShown((s) => !s)}
        >
          <Sigil name={shown() ? "unseen" : "eye"} size={15} />
        </button>
      </Show>
    </span>
  );
}
