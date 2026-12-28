/**
 * What the control window moves from code, and when it may: the one place for
 * it, as motion.css is for what its sheets move (plan 28, F16; motion.test.ts
 * holds every other module of the window to moving nothing).
 */

/** The attribute on the page's root while a key was the last thing pressed:
 * no change takes any time then (motion.css). */
export const KEYS = "data-keys";

/** Whether it was a key that was last pressed, not the pointer that was last
 * moved or pressed. */
export const byKeys = (root: Element = document.documentElement): boolean => root.hasAttribute(KEYS);

/** Keep `KEYS` on `doc`'s root as the owner goes from the pointer to the keys
 * and back. Heard before the page's own handlers, so what a press changes is
 * already told apart. Returns the way to stop. */
export function watchHand(doc: Document = document): () => void {
  const root = doc.documentElement;
  const keys = (): void => root.setAttribute(KEYS, "");
  const pointer = (e: Event): void => {
    // Chromium says the pointer moved when the page did, under it.
    const still = e.type === "pointermove" && (e as PointerEvent).movementX === 0 && (e as PointerEvent).movementY === 0;
    if (!still && byKeys(root)) root.removeAttribute(KEYS);
  };
  const heard = { capture: true, passive: true } as const;
  doc.addEventListener("keydown", keys, heard);
  doc.addEventListener("pointerdown", pointer, heard);
  doc.addEventListener("pointermove", pointer, heard);
  return () => {
    doc.removeEventListener("keydown", keys, heard);
    doc.removeEventListener("pointerdown", pointer, heard);
    doc.removeEventListener("pointermove", pointer, heard);
    root.removeAttribute(KEYS);
  };
}
