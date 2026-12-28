import { afterEach, describe, expect, it } from "vitest";
import { KEYS, byKeys, watchHand } from "./moving";

/** The pointer, moved by `x` and `y` px. */
function moved(x: number, y: number): Event {
  const e = new Event("pointermove", { bubbles: true });
  Object.defineProperties(e, { movementX: { value: x }, movementY: { value: y } });
  return e;
}

describe("which hand the owner last used", () => {
  let stop: (() => void) | undefined;
  afterEach(() => {
    stop?.();
    stop = undefined;
    document.body.innerHTML = "";
  });

  it("is the keys from a key pressed until the pointer is moved or pressed", () => {
    stop = watchHand();
    expect(byKeys()).toBe(false);
    document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
    expect(byKeys()).toBe(true);
    // The page went by under it: Chromium says it moved, by nothing.
    document.body.dispatchEvent(moved(0, 0));
    expect(byKeys()).toBe(true);
    document.body.dispatchEvent(moved(0, 3));
    expect(byKeys()).toBe(false);
    document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    document.body.dispatchEvent(new Event("pointerdown", { bubbles: true }));
    expect(byKeys()).toBe(false);
  });

  it("is known before what was pressed hears of it, though that keeps the press to itself", () => {
    stop = watchHand();
    const button = document.body.appendChild(document.createElement("button"));
    const knew: boolean[] = [];
    button.addEventListener("keydown", (e) => {
      knew.push(byKeys());
      e.stopPropagation();
    });
    button.addEventListener("pointerdown", (e) => {
      knew.push(byKeys());
      e.stopPropagation();
    });
    button.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    button.dispatchEvent(new Event("pointerdown", { bubbles: true }));
    expect(knew).toEqual([true, false]);
  });

  it("is told no more once nothing watches", () => {
    watchHand()();
    document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "a", bubbles: true }));
    expect(document.documentElement.hasAttribute(KEYS)).toBe(false);
  });
});
