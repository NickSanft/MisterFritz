/**
 * A choice made from small pictures of what each brings (plan 28, F17), over
 * the radio buttons it is underneath (Segmented): the same keys, the same
 * names, and each says which it is in words too. What is in a picture wears
 * the look it stands for (looks.ts), so it is the real thing, small: his mark,
 * a card's plate, a button.
 */
import { createEffect, createMemo, createSignal, on, onCleanup, onMount, type JSX } from "solid-js";
import { Segmented } from "../divora/components/Segmented";
import { FMark } from "../shared/FMark";
import { drawBehind, tokensOf, type Behind, type Wearing } from "./looks";
import { pickedFrom } from "./moving";

/** How far below what shows a picture is drawn already, so none is blank as
 * it comes into view. */
const NEAR = "400px";

export function Picture(props: { look: Wearing; of: Behind; children?: JSX.Element }): JSX.Element {
  let at: HTMLSpanElement | undefined;
  let canvas: HTMLCanvasElement | undefined;
  const [near, setNear] = createSignal(false);
  // By what it is, not by the settings it came from, which change with every
  // word he is told: one look is read and drawn once.
  const look = createMemo(() => ({ theme: props.look.theme, mood: props.look.mood, accent: props.look.accent }), undefined, {
    equals: (a, b) => a.theme === b.theme && a.mood === b.mood && a.accent === b.accent,
  });
  const tokens = createMemo(() => tokensOf(look()));
  onMount(() => {
    if (typeof IntersectionObserver === "undefined") return;
    const seen = new IntersectionObserver(([e]) => {
      if (!e?.isIntersecting) return;
      setNear(true);
      seen.disconnect();
    }, { rootMargin: NEAR });
    seen.observe(at!);
    onCleanup(() => seen.disconnect());
  });
  createEffect(on([near, tokens, () => props.of], ([shown]) => {
    if (!shown) return;
    drawBehind(canvas!, props.of, look(), getComputedStyle(at!), at!.clientWidth, at!.clientHeight, window.devicePixelRatio || 1);
  }));
  return (
    <span class="look" ref={at} style={tokens()} aria-hidden="true">
      <canvas ref={canvas} />
      {props.children}
    </span>
  );
}

/** A card of the scene's, small: its plate, its words, and a rule in gold. */
export const Plate = (): JSX.Element => (
  <span class="look-plate">
    <b />
    <i />
    <i />
  </span>
);

/** What wears the accent: his mark, and a switch that is on. */
export const Marked = (): JSX.Element => (
  <>
    <span class="look-mark">
      <FMark size={26} as="disc" />
    </span>
    <span class="look-switch" />
  </>
);

export interface Pictured<T extends string> {
  value: T;
  label: string;
  picture: () => JSX.Element;
}

export function PictureChoice<T extends string>(props: {
  ariaLabel: string;
  options: readonly Pictured<T>[];
  value: T;
  disabled?: boolean;
  /** Picking one changes the window's colours: they come from its picture. */
  colours?: boolean;
  onChange(to: T): void;
}): JSX.Element {
  // Made once: a picture isn't drawn again for a choice made elsewhere.
  const options = props.options.map(({ value, label, picture }) => ({
    value,
    label: (
      <>
        {picture()}
        <span class="look-name">{label}</span>
      </>
    ),
  }));
  return (
    <div class="pictured">
      <Segmented
        ariaLabel={props.ariaLabel}
        options={options}
        value={props.value}
        disabled={props.disabled}
        onChange={(to) => {
          if (props.colours) pickedFrom(document.activeElement);
          props.onChange(to);
        }}
      />
    </div>
  );
}
