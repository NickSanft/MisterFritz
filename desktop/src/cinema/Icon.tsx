/** What is drawn on the page's buttons, in the colour of their words. */
import type { JSX } from "solid-js";

const DRAWN = {
  play: "M7 4.5v15l12-7.5z",
  pause: "M7 5h3.5v14H7zM13.5 5H17v14h-3.5z",
  back: "M11 6 4 12l7 6zM20 6l-7 6 7 6z",
  on: "M4 6l7 6-7 6zM13 6l7 6-7 6z",
  loud: "M4 9.5v5h3.5L12 18V6L7.5 9.5zM14.5 8.5a5 5 0 0 1 0 7M17 6a8.5 8.5 0 0 1 0 12",
  quiet: "M4 9.5v5h3.5L12 18V6L7.5 9.5zM15 9.5l5 5M20 9.5l-5 5",
  choose: "M4 7h9M17 7h3M4 17h3M11 17h9M13 7a2 2 0 1 0 4 0 2 2 0 1 0-4 0M7 17a2 2 0 1 0 4 0 2 2 0 1 0-4 0",
  large: "M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5",
  small: "M9 4v5H4M15 4v5h5M9 20v-5H4M15 20v-5h5",
} as const;
const FILLED = new Set<string>(["play", "pause", "back", "on"]);

export function Icon(props: { is: keyof typeof DRAWN }): JSX.Element {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" fill={FILLED.has(props.is) ? "currentColor" : "none"} stroke="currentColor"
      stroke-width={FILLED.has(props.is) ? 0 : 1.8} stroke-linecap="round" stroke-linejoin="round">
      <path d={DRAWN[props.is]} />
    </svg>
  );
}
