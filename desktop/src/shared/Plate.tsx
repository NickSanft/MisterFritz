/** The marks in the corners of his engraved plate (plate.css): a small
 * lozenge in each. */
import { For, type JSX } from "solid-js";
import "./plate.css";

const CORNERS = [["0", "0"], ["100%", "0"], ["0", "100%"], ["100%", "100%"]] as const;

export const PlateMarks = (): JSX.Element => (
  <svg class="plate-marks" aria-hidden="true">
    <For each={CORNERS}>
      {([x, y]) => (
        <svg x={x} y={y} overflow="visible">
          <path d="M0 -3 L3 0 L0 3 L-3 0 Z" />
        </svg>
      )}
    </For>
  </svg>
);
