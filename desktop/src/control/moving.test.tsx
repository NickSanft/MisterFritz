import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CEREMONY_MS, KEYS, SOON_MS, SPREADING, byKeys, pickedFrom, played, spread, watchHand } from "./moving";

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

describe("the window changing its colours", () => {
  const root = document.documentElement;
  /** Each transition begun: what it changes, and how it ends. */
  let begun: { change: () => void; end: () => void }[];
  let button: HTMLElement;

  beforeEach(() => {
    vi.useFakeTimers();
    begun = [];
    Object.assign(document, {
      startViewTransition(change: () => void) {
        let end = (): void => {};
        const finished = new Promise<void>((r) => (end = r));
        begun.push({ change, end });
        return { ready: Promise.reject(new Error("skipped")), finished, updateCallbackDone: finished, skipTransition() {} };
      },
    });
    button = document.body.appendChild(document.createElement("button"));
    button.innerHTML = '<span class="look"></span>';
    button.getBoundingClientRect = () => ({ left: 0, top: 0, width: 10, height: 10 }) as DOMRect;
    button.firstElementChild!.getBoundingClientRect = () => ({ left: 100, top: 40, width: 60, height: 20 }) as DOMRect;
  });
  afterEach(() => {
    vi.useRealTimers();
    Reflect.deleteProperty(document, "startViewTransition");
    pickedFrom(null);
    root.removeAttribute("data-motion");
    root.removeAttribute(KEYS);
    root.className = "";
    root.removeAttribute("style");
    document.body.innerHTML = "";
  });

  it("goes out from the middle of the picture picked, to the furthest corner, and tidies up", async () => {
    const change = vi.fn();
    pickedFrom(button);
    spread(change);
    expect(change, "the page's to call, once it has its old colours").not.toHaveBeenCalled();
    expect(begun).toHaveLength(1);
    expect(root.style.getPropertyValue("--from-x")).toBe("130px");
    expect(root.style.getPropertyValue("--from-y")).toBe("50px");
    expect(root.style.getPropertyValue("--spread-to")).toBe(`${Math.ceil(Math.hypot(window.innerWidth - 130, window.innerHeight - 50))}px`);
    expect(root.classList.contains(SPREADING)).toBe(true);
    begun[0]!.change();
    expect(change).toHaveBeenCalledOnce();
    begun[0]!.end();
    await vi.advanceTimersByTimeAsync(0);
    expect(root.classList.contains(SPREADING)).toBe(false);
    expect(root.style.getPropertyValue("--from-x")).toBe("");
  });

  it("comes at once where nothing was picked, a pick was used, or it was too long ago", () => {
    const change = vi.fn();
    spread(change);
    expect(change).toHaveBeenCalledTimes(1);
    pickedFrom(button);
    spread(() => {});
    begun[0]!.change();
    spread(change);
    expect(change, "one pick is one change").toHaveBeenCalledTimes(2);
    pickedFrom(button);
    vi.advanceTimersByTime(SOON_MS + 1);
    spread(change);
    expect(change).toHaveBeenCalledTimes(3);
    expect(begun).toHaveLength(1);
  });

  it("waits for a change told twice, the second before the old colours are taken, and puts on the newest", () => {
    let worn = "", chosen = "ember";
    const change = vi.fn(() => void (worn = chosen));
    pickedFrom(button);
    spread(change);
    chosen = "abyssal";
    spread(change);
    expect(worn, "or the new would be taken for the old").toBe("");
    begun[0]!.change();
    expect([worn, begun.length]).toEqual(["abyssal", 1]);
    // They are taken: what comes now comes at once.
    chosen = "brand";
    spread(change);
    expect(worn).toBe("brand");
  });

  it("doesn't wait for ever where the page draws nothing", () => {
    const change = vi.fn();
    pickedFrom(button);
    spread(change);
    vi.advanceTimersByTime(SOON_MS + 1);
    spread(change);
    expect(change).toHaveBeenCalledOnce();
  });

  it("lets another pick begin while one waits, whose end leaves the newer waiting", () => {
    const change = vi.fn();
    pickedFrom(button);
    spread(change);
    pickedFrom(button);
    spread(change);
    expect(begun).toHaveLength(2);
    begun[0]!.change();
    expect(change).toHaveBeenCalledTimes(1);
    spread(change);
    expect(change, "still waiting for the second").toHaveBeenCalledTimes(1);
  });

  it("comes at once for a key, at Functional, and where the page can't", () => {
    const change = vi.fn();
    root.setAttribute(KEYS, "");
    pickedFrom(button);
    spread(change);
    root.removeAttribute(KEYS);
    root.setAttribute("data-motion", "functional");
    pickedFrom(button);
    spread(change);
    root.removeAttribute("data-motion");
    Reflect.deleteProperty(document, "startViewTransition");
    pickedFrom(button);
    spread(change);
    expect(change).toHaveBeenCalledTimes(3);
    expect(begun).toHaveLength(0);
    expect(root.classList.contains(SPREADING)).toBe(false);
  });

  it("leaves a newer one its place as an older one ends", async () => {
    pickedFrom(button);
    spread(() => {});
    pickedFrom(button);
    spread(() => {});
    begun[0]!.end();
    await vi.advanceTimersByTimeAsync(0);
    expect(root.classList.contains(SPREADING)).toBe(true);
    begun[1]!.end();
    await vi.advanceTimersByTimeAsync(0);
    expect(root.classList.contains(SPREADING)).toBe(false);
  });
});

describe("a ceremony, waited for", () => {
  let ends: (() => void)[];
  const el = document.createElement("div");
  const part = (animationName: string) => ({ animationName, finished: new Promise<void>((r) => ends.push(r)) });
  let playing: unknown[];
  const over = vi.fn();
  const settle = () => vi.advanceTimersByTimeAsync(0);

  beforeEach(() => {
    vi.useFakeTimers();
    ends = [];
    over.mockClear();
    playing = [part("circle-closes"), part("circle-closes"), part("circle-drawn")];
    el.getAnimations = (how) => (how?.subtree ? playing : []) as Animation[];
  });
  afterEach(() => {
    vi.useRealTimers();
    document.documentElement.removeAttribute(KEYS);
  });

  it("is over once every part of it is, whatever else moves", async () => {
    void played(el, "circle-closes")!.then(over);
    ends[0]!();
    await settle();
    expect(over).not.toHaveBeenCalled();
    ends[1]!();
    await settle();
    expect(over).toHaveBeenCalledOnce();
  });

  it("is cut short by a key or a press, and by its time where nothing is drawn", async () => {
    for (const cut of [() => window.dispatchEvent(new KeyboardEvent("keydown", { key: "a" })), () => window.dispatchEvent(new Event("pointerdown")), () => vi.advanceTimersByTime(CEREMONY_MS)]) {
      over.mockClear();
      void played(el, "circle-closes")!.then(over);
      vi.advanceTimersByTime(CEREMONY_MS - 1);
      await settle();
      expect(over).not.toHaveBeenCalled();
      cut();
      await settle();
      expect(over).toHaveBeenCalledOnce();
    }
  });

  it("isn't waited for where it doesn't play, or a key began it", () => {
    expect(played(undefined, "circle-closes")).toBeNull();
    expect(played(document.createElement("div"), "circle-closes"), "a page that can't say").toBeNull();
    expect(played(el, "colours-spread")).toBeNull();
    document.documentElement.setAttribute(KEYS, "");
    expect(played(el, "circle-closes")).toBeNull();
  });
});
