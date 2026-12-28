// His mark: his bow tie in its ring (plan 28, F15). The strokes are his
// face's own (desktop/model/design/face.json, "bow"), which FMark.test.tsx
// holds this to, as art/build.py draws the app's icon from them. The design
// is all rights reserved (desktop/model/design/NOTICE); it is no sigil, and
// isn't lifted.
//
// `tile` is the app's icon: white on the brand's own colours, which no mood
// and no accent changes. `disc` is his face: the mark in the accent on ink.
// `stands` is the tray icon's word on him (tray.rs), for a disc: its ring whole
// while he has his brain, dotted while it is on its way, broken while it is out
// of reach, with the same amber dot; his tie lit while he has it, gone while he
// is hidden; and a stroke through it all while the microphone is off.

import { Show, createUniqueId } from "solid-js";

/** Under this many px the ring round the tie is mush, so the tie goes alone,
 * as in the icon (build.py's `_tie`). */
const RING_FROM = 24;

/** The tray's mark of a brain out of reach, whatever the look (tray.rs's
 * `DOT`). */
const ADRIFT = "#E9B14C";

export interface Stands {
  ring: "whole" | "dotted" | "broken";
  hidden: boolean;
  muted: boolean;
}

/** Round the ring in these many lengths, how long each stroke and gap is: a
 * dozen dots, or two arcs with a gap up right and down left. */
const RINGS = {
  whole: {},
  dotted: { pathLength: 12, "stroke-dasharray": "0 1", "stroke-linecap": "round" },
  broken: { pathLength: 8, "stroke-dasharray": "3 1", "stroke-dashoffset": 0.5 },
} as const;

export function FMark(props: { size: number; as: "tile" | "disc"; stands?: Stands }) {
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
          <circle cx="12" cy="12" r="10" {...RINGS[props.stands?.ring ?? "whole"]} />
        </Show>
        <Show when={!props.stands?.hidden}>
          <path
            d="M12 12 L6 16 V8 L12 12 L18 8 V16 Z"
            opacity={(props.stands?.ring ?? "whole") === "whole" ? 1 : 0.4}
            style={{ fill: props.as === "tile" ? "#ffffff" : "var(--mark-ink)" }}
          />
        </Show>
      </g>
      <Show when={props.stands?.muted}>
        <path class="fmark-muted" d="M5.1 24.9 L24.9 5.1" fill="none" stroke-width="7" style={{ stroke: "var(--core-ink)" }} />
        <path class="fmark-muted" d="M5.1 24.9 L24.9 5.1" fill="none" stroke-width="2.6" style={{ stroke: "var(--mark-ink)" }} />
      </Show>
      <Show when={props.stands?.ring === "broken"}>
        <circle class="fmark-adrift" cx="24.4" cy="24.4" r="5.6" style={{ fill: "var(--core-ink)" }} />
        <circle class="fmark-adrift" cx="24.4" cy="24.4" r="3.8" fill={ADRIFT} />
      </Show>
    </svg>
  );
}
