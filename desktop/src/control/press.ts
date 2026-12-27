/**
 * A press of the mouse, for the pages' tests, as a browser counts them:
 * `count` is 2 for the second half of a double-click, and `ms` is how long
 * after the clock the test has stopped at `NOW` it comes.
 */
import { createEvent, fireEvent } from "@solidjs/testing-library";

export const NOW = 1000;

export function press(on: HTMLElement, count: number, ms: number): void {
  const e = createEvent.click(on, { detail: count });
  Object.defineProperty(e, "timeStamp", { value: NOW + ms });
  fireEvent(on, e);
}
