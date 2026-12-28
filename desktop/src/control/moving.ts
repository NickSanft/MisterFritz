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

/** Where the choice that changes the colours was made, and when. */
let picked: { x: number; y: number; at: number } | null = null;
/** How long after a pick its colours are still taken for its own: they come
 * back from the shell, which keeps them first. */
export const SOON_MS = 1000;
/** On the page's root while its colours spread. */
export const SPREADING = "spreading";

/** The colours about to change were picked on `el`: they spread from the
 * middle of its picture, or of itself. */
export function pickedFrom(el: Element | null): void {
  const box = (el?.querySelector(".look") ?? el)?.getBoundingClientRect();
  picked = box ? { x: box.left + box.width / 2, y: box.top + box.height / 2, at: performance.now() } : null;
}

/** Have the page change its colours by `change`: from where they were picked,
 * outwards, or at once where they weren't picked just now in this window, a
 * key picked them, or nothing is to move. `change` may be a frame late, so it
 * is to put on what is chosen by then. */
export function spread(change: () => void, root: HTMLElement = document.documentElement): void {
  const from = picked;
  picked = null;
  const doc = root.ownerDocument;
  const still = root.getAttribute("data-motion") === "functional";
  // The shell says a change twice, so it comes again before the page has taken
  // its old colours: put on now, the new would be taken for them, and nothing
  // be seen to spread. What waits puts on the newest.
  if (!from && begun !== null && performance.now() - begun.at < SOON_MS) return;
  if (!from || performance.now() - from.at > SOON_MS || byKeys(root) || still || !doc.startViewTransition) return change();
  const far = Math.hypot(Math.max(from.x, window.innerWidth - from.x), Math.max(from.y, window.innerHeight - from.y));
  root.style.setProperty("--from-x", `${from.x}px`);
  root.style.setProperty("--from-y", `${from.y}px`);
  root.style.setProperty("--spread-to", `${Math.ceil(far)}px`);
  root.classList.add(SPREADING);
  const its = { at: performance.now() };
  begun = its;
  const mine = doc.startViewTransition(() => {
    if (begun === its) begun = null;
    change();
  });
  latest = mine;
  const over = (): void => {
    if (latest !== mine) return;
    latest = null;
    root.classList.remove(SPREADING);
    for (const name of ["--from-x", "--from-y", "--spread-to"]) root.style.removeProperty(name);
  };
  // Skipped (another begun over it, the window hidden) it has changed all the
  // same: nothing went wrong.
  mine.ready.catch(() => {});
  mine.finished.then(over, over);
}
/** The one that has yet to take the old colours, and since when. */
let begun: { at: number } | null = null;
/** The one going on: an older one's end tidies nothing of a newer one's. */
let latest: ViewTransition | null = null;

/** Once the ceremony called `name` within `el` is over, or cut short by the
 * next press or key; null where it doesn't play: nothing is to move, the
 * window has no room for it, or a key began it. */
export function played(el: Element | undefined, name: string, root: HTMLElement = document.documentElement): Promise<void> | null {
  const parts = (el?.getAnimations?.({ subtree: true }) ?? []).filter((a) => (a as CSSAnimation).animationName === name);
  if (byKeys(root) || parts.length === 0) return null;
  return new Promise((done) => {
    const over = (): void => {
      clearTimeout(late);
      for (const e of ["keydown", "pointerdown"]) window.removeEventListener(e, over, true);
      done();
    };
    for (const e of ["keydown", "pointerdown"]) window.addEventListener(e, over, true);
    // A window out of sight draws none of it, and so ends none.
    const late = setTimeout(over, CEREMONY_MS);
    void Promise.allSettled(parts.map((a) => a.finished)).then(over);
  });
}
/** No ceremony takes longer (motion.css's rule). */
export const CEREMONY_MS = 900;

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
