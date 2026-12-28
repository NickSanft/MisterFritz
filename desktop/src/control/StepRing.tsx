/** The first run, as his circle being drawn (plan 28, F19): each step a mark on
 * the ring, lit once it is done, with a thread to him; as he is summoned the
 * ring closes. To look at only: the list beneath it is what says where the run
 * stands, and is pressed. */
import { For, createUniqueId, type JSX } from "solid-js";
import { Sigil, type SigilName } from "../divora/sigils/Sigil";
import { FMark } from "../shared/FMark";
import type { WizardStep } from "./firstRun";
import { NAMED } from "./places";

/** Each step's mark: its section's in Settings, where it has one. */
export const STEP_MARKS: Record<WizardStep, SigilName> = {
  brain: NAMED.brain.sigil,
  models: "download",
  discord: NAMED.discord.sigil,
  you: NAMED.you.sigil,
  gw2: "shield",
  look: NAMED.appearance.sigil,
  keys: NAMED.hotkeys.sigil,
  ready: NAMED.fritz.sigil,
};

const SIDE = 220;
const MID = SIDE / 2;
/** The ring, a mark on it, and where a thread leaves him. */
const RING = 88;
const MARK = 15;
const CORE = 40;

const at = (turn: number, r: number): [number, number] => {
  const a = 2 * Math.PI * turn - Math.PI / 2;
  return [MID + r * Math.cos(a), MID + r * Math.sin(a)];
};
/** Where the `i`th of `n` marks is: from the top, round as a clock goes, as
 * far from each other whatever their number. */
export const markAt = (i: number, n: number): [number, number] => at(i / n, RING);

const put = (p: readonly number[]): string => p.map((v) => v.toFixed(2)).join(" ");
/** The ring from the `i`th mark to the next, the last one's back to the top. */
const arc = (i: number, n: number): string => `M${put(markAt(i, n))} A${RING} ${RING} 0 0 1 ${put(markAt(i + 1, n))}`;

export function StepRing(props: {
  steps: readonly WizardStep[];
  current: WizardStep;
  done(s: WizardStep): boolean;
  /** He is being summoned: every mark lit, and the ring closed. */
  closing: boolean;
  ref?(el: HTMLDivElement): void;
}): JSX.Element {
  const glow = createUniqueId();
  const lit = (s: WizardStep) => props.closing || props.done(s);
  const n = () => props.steps.length;
  return (
    <div class="step-ring" classList={{ "is-closing": props.closing }} aria-hidden="true" ref={(el) => props.ref?.(el)}>
      <svg viewBox={`0 0 ${SIDE} ${SIDE}`}>
        <radialGradient id={glow}>
          <stop offset="0" class="ring-glow" stop-opacity="0.9" />
          <stop offset="1" class="ring-glow" stop-opacity="0" />
        </radialGradient>
        <circle cx={MID} cy={MID} r={RING - 6} fill={`url(#${glow})`} />
        <circle class="ring-line" cx={MID} cy={MID} r={RING} pathLength={1} />
        <circle class="ring-line is-inner" cx={MID} cy={MID} r={RING - 7} pathLength={1} />
        <circle class="ring-halo" cx={MID} cy={MID} r={RING} />
        <For each={props.steps}>
          {(s, i) => {
            const thread = () => [...at(i() / n(), RING - MARK), ...at(i() / n(), CORE)];
            return (
              <>
                <path class="ring-arc" classList={{ "is-lit": lit(s), "is-last": i() === n() - 1 }} d={arc(i(), n())} pathLength={1} />
                <path class="ring-thread" classList={{ "is-lit": lit(s) }} d={`M${put(thread().slice(0, 2))} L${put(thread().slice(2))}`} />
              </>
            );
          }}
        </For>
        <For each={props.steps}>
          {(s, i) => (
            <g class="ring-mark" classList={{ "is-lit": lit(s), "is-current": s === props.current && !props.closing }} transform={`translate(${put(markAt(i(), n()))})`}>
              <circle r={MARK} />
              <g transform="translate(-8 -8)">
                <Sigil name={STEP_MARKS[s]} size={16} />
              </g>
            </g>
          )}
        </For>
      </svg>
      <FMark size={64} as="disc" />
    </div>
  );
}
