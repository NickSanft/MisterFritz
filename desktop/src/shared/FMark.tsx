// His mark: his bow tie in its ring (plan 28, F15). The strokes are his
// face's own (desktop/model/design/face.json, "bow"), which FMark.test.tsx
// holds this to, as art/build.py draws the app's icon from them. The design
// is all rights reserved (desktop/model/design/NOTICE); it is no sigil, and
// isn't lifted.
//
// `tile` is the app's icon: white on the brand's own colours, which no mood
// and no accent changes. `disc` is his face: the mark in the accent on ink.

import { Show, createUniqueId } from "solid-js";

/** Under this many px the ring round the tie is mush, so the tie goes alone,
 * as in the icon (build.py's `_tie`). */
const RING_FROM = 24;

export function FMark(props: { size: number; as: "tile" | "disc" }) {
  const id = createUniqueId();
  const ringed = () => props.size >= RING_FROM;
  return (
    <svg class="fmark" width={props.size} height={props.size} viewBox="0 0 30 30" aria-hidden="true">
      <Show
        when={props.as === "tile"}
        fallback={<circle cx="15" cy="15" r="15" style={{ fill: "var(--core-ink)" }} />}
      >
        <defs>
          {/* As CSS draws 120deg on a square. */}
          <linearGradient id={id} gradientUnits="userSpaceOnUse" x1="-2.745" y1="4.755" x2="32.745" y2="25.245">
            <stop offset="0" stop-color="#4F46E5" />
            <stop offset="0.42" stop-color="#7C5CF6" />
            <stop offset="1" stop-color="#DB2777" />
          </linearGradient>
        </defs>
        <rect width="30" height="30" rx="6" fill={`url(#${id})`} />
      </Show>
      <g
        transform={ringed() ? "translate(3 3)" : "translate(-5.4 -5.4) scale(1.7)"}
        fill="none"
        stroke-width={ringed() ? 2.1 : 0.4}
        stroke-linejoin="round"
        style={{ stroke: props.as === "tile" ? "#ffffff" : "var(--mark-ink)" }}
      >
        <Show when={ringed()}>
          <circle cx="12" cy="12" r="10" />
        </Show>
        <path d="M12 12 L6 16 V8 L12 12 L18 8 V16 Z" style={{ fill: props.as === "tile" ? "#ffffff" : "var(--mark-ink)" }} />
      </g>
    </svg>
  );
}
