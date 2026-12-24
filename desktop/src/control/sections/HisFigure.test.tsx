/** Settings › Model's turntable, over a figure that only notes what it is
 * told. figure.test.ts has the figure itself. */
import { fireEvent, render, waitFor, within } from "@solidjs/testing-library";
import { createSignal } from "solid-js";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import fixture from "../../avatar/wire.fixture.json";
import type { WornTheme } from "../../shared/settings";
import { ANIMATIONS, DOES, HIS_OWN, POSES } from "../../figure/poses";
import { CLOSER, CLOSEST, Turntable } from "../../figure/turntable";
import { HisFigure, LET_GO_MS, type HisFigureProps, type Opened } from "./HisFigure";
import { waits } from "../waits";

const THEME = { ...fixture.themeDefaults, motion: 1, motionUser: false } as WornTheme;

/** What watches the stage's place and its size, for the test to call. */
let sight: (inView: boolean) => void;
let resized: () => void;
let box: string | undefined;
/** Whether this window is the one in use. */
let focused: boolean;

beforeEach(() => {
  focused = true;
  vi.spyOn(document, "hasFocus").mockImplementation(() => focused);
  vi.stubGlobal("IntersectionObserver", class {
    constructor(cb: (e: { isIntersecting: boolean }[]) => void) {
      sight = (inView) => cb([{ isIntersecting: !inView }, { isIntersecting: inView }]);
    }
    observe() {}
    disconnect() {}
  });
  vi.stubGlobal("ResizeObserver", class {
    constructor(cb: () => void) {
      resized = cb;
    }
    observe(_: Element, how?: ResizeObserverOptions) {
      box = how?.box;
    }
    disconnect() {}
  });
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

/** A pointer event as Chromium sends one (jsdom has no PointerEvent). */
function pointer(stage: HTMLElement, type: string, x: number, { y = 0, button = 0, buttons = 1, id = 1 } = {}): void {
  const e = new MouseEvent(type, { clientX: x, clientY: y, button, buttons, bubbles: true, cancelable: true });
  Object.defineProperty(e, "pointerId", { value: id });
  fireEvent(stage, e);
}

function figure() {
  return {
    turntable: new Turntable(), load: vi.fn(async (): Promise<string | null> => null), wear: vi.fn(), strike: vi.fn(), resize: vi.fn(), see: vi.fn(), attend: vi.fn(), stir: vi.fn(), close: vi.fn(),
  } satisfies Opened;
}

function shown(f: Opened = figure(), more: Partial<HisFigureProps> = {}) {
  const open = vi.fn(async (_: HTMLCanvasElement, _turned?: Turntable) => f);
  const [loads, setLoads] = createSignal(0);
  const [theme, setTheme] = createSignal<WornTheme | null>(THEME);
  const [changed, setChanged] = createSignal(false);
  const [away, setAway] = createSignal(false);
  const view = render(() => <HisFigure theme={theme()} lessMotion={false} loads={loads()} changed={changed()} away={away()} open={open} {...more} />);
  const stage = view.getByRole("slider", { name: "Turn him round" });
  Object.defineProperty(stage, "clientWidth", { value: 640 });
  Object.defineProperty(stage, "clientHeight", { value: 400 });
  const button = (name: string) => view.getByRole("button", { name });
  const ready = async () => {
    sight(true);
    await waitFor(() => expect(waits(button("Front"))).toBe(false));
  };
  return { view, open, stage, button, ready, setLoads, setTheme, setChanged, setAway };
}

describe("Settings › Model's turntable", () => {
  it("opens him once he is in view, and no sooner", async () => {
    const f = figure();
    const { view, open, stage, button, ready } = shown(f);
    sight(false);
    expect(open).not.toHaveBeenCalled();
    expect(view.getByText("He's getting dressed…")).toBeInTheDocument();
    for (const name of ["Front", "Closer", "Further away"]) expect(waits(button(name))).toBe(true);
    expect(view.getByRole("radio", { name: "Bow" })).toBeDisabled();
    await ready();
    expect(open).toHaveBeenCalledWith(stage.querySelector("canvas"), undefined);
    expect(stage.querySelector("canvas")).toHaveClass("figure-canvas");
    expect(view.queryByText("He's getting dressed…")).toBeNull();
    expect(f.resize).toHaveBeenCalledWith(640, 400);
    expect(f.see).toHaveBeenLastCalledWith(true);
    sight(false);
    expect(f.see).toHaveBeenLastCalledWith(false);
    sight(true);
    await Promise.resolve();
    expect(open).toHaveBeenCalledOnce();
    expect(f.load).toHaveBeenCalledOnce();
  });

  it("tells him he is out of view, if he went while he was opening", async () => {
    const f = figure();
    shown(f);
    sight(true);
    sight(false);
    await waitFor(() => expect(f.load).toHaveBeenCalled());
    expect(f.see.mock.calls).toEqual([[false]]);
  });

  it("turns him with the pointer held down, and says which side shows", async () => {
    const f = figure();
    const { stage, ready } = shown(f);
    await ready();
    expect(stage).toHaveAttribute("aria-valuetext", "from the front");
    pointer(stage, "pointermove", 90);
    expect(f.turntable.facing, "not held").toBe(0);
    pointer(stage, "pointerdown", 0, { button: 2 });
    pointer(stage, "pointermove", 90);
    expect(f.turntable.facing, "the other button").toBe(0);
    pointer(stage, "pointerdown", 100);
    pointer(stage, "pointermove", 200);
    pointer(stage, "pointermove", 900, { id: 2 });
    pointer(stage, "pointermove", 250);
    expect(f.turntable.facing).toBe(90);
    expect(stage).toHaveAttribute("aria-valuenow", "90");
    expect(stage).toHaveAttribute("aria-valuetext", "from his right");
    expect(f.stir).toHaveBeenCalledTimes(2);
    for (const end of ["pointerup", "pointercancel"]) {
      pointer(stage, "pointerdown", 250);
      pointer(stage, end, 250);
      pointer(stage, "pointermove", 400);
      expect(f.turntable.facing, end).toBe(90);
    }
    // Let go of where this window heard nothing of it.
    pointer(stage, "pointerdown", 250);
    for (const buttons of [0, 1]) pointer(stage, "pointermove", 400, { buttons });
    expect(f.turntable.facing).toBe(90);
  });

  it("turns him to a side by its button", async () => {
    const { stage, button, ready } = shown();
    await ready();
    for (const [name, deg, words] of [["Back", "180", "from behind"], ["Side", "90", "from his right"], ["Front", "0", "from the front"]]) {
      fireEvent.click(button(name));
      expect(stage).toHaveAttribute("aria-valuenow", deg);
      expect(stage).toHaveAttribute("aria-valuetext", words);
    }
  });

  it("is worked by the keyboard, leaving the page its own keys", async () => {
    const f = figure();
    const { stage, button, ready } = shown(f);
    expect(stage).toHaveAttribute("tabindex", "0");
    await ready();
    /** Whether he took it. */
    const key = (k: string, more = {}) => !fireEvent.keyDown(stage, { key: k, ...more });
    expect([key("ArrowRight"), key("ArrowRight"), key("ArrowLeft")]).toEqual([true, true, true]);
    expect(f.turntable.facing).toBe(15);
    expect(key("Home")).toBe(true);
    expect(f.turntable.facing).toBe(0);
    expect([key("ArrowUp"), key("ArrowDown"), key("PageDown"), key("ArrowRight", { altKey: true })]).toEqual([false, false, false, false]);
    expect(f.turntable.facing).toBe(0);
    fireEvent.click(button("Closer"));
    expect(key("ArrowUp")).toBe(true);
    f.turntable.step(Infinity);
    expect(f.turntable.at.rise).toBeCloseTo(0.65);
    expect(key("ArrowDown")).toBe(true);
    f.turntable.step(Infinity);
    expect(f.turntable.at.rise).toBeCloseTo(0.5);
  });

  it("comes closer, says how to see the rest of him, and stops at each end", async () => {
    const f = figure();
    const { view, button, stage, ready } = shown(f);
    await ready();
    expect(waits(button("Further away"))).toBe(true);
    expect(view.getByText("Drag him to turn him.")).toBeInTheDocument();
    fireEvent.click(button("Closer"));
    expect(view.getByText("Drag him to turn him, and up or down to see the rest of him.")).toBeInTheDocument();
    pointer(stage, "pointerdown", 0);
    pointer(stage, "pointermove", 0, { y: 40 });
    f.turntable.step(Infinity);
    expect(f.turntable.at.rise, "by the stage's own height").toBeCloseTo(0.5 + 40 / 400 / (CLOSER - 1));
    const steps = Math.round(Math.log(CLOSEST) / Math.log(CLOSER));
    for (let i = 1; i < steps; i++) {
      expect(waits(button("Closer"))).toBe(false);
      fireEvent.click(button("Closer"));
    }
    expect(waits(button("Closer"))).toBe(true);
    for (let i = 0; i < steps; i++) fireEvent.click(button("Further away"));
    expect(waits(button("Further away"))).toBe(true);
  });

  it("puts him in a pose, standing at first", async () => {
    const f = figure();
    const { view, ready } = shown(f);
    await ready();
    expect(f.strike).toHaveBeenLastCalledWith(POSES[0]);
    fireEvent.click(view.getByRole("radio", { name: "Bent over" }));
    expect(f.strike).toHaveBeenLastCalledWith(POSES.find((p) => p.id === "bent"));
    expect(view.getByRole("radio", { name: "Bent over" })).toHaveAttribute("aria-checked", "true");
  });

  it("has him do one of his animations, in place of a pose", async () => {
    const f = figure();
    const { view, ready } = shown(f);
    await ready();
    const chosen = () => view.getAllByRole("radio").filter((r) => r.getAttribute("aria-checked") === "true").map((r) => r.textContent);
    expect(chosen()).toEqual(["Standing"]);
    const row = (name: string) => within(view.getByRole("radiogroup", { name })).getAllByRole("radio").map((r) => r.textContent);
    expect(row("What he does")).toEqual(["Bow", "Listen", "Read", "Write", "Check the time", "Conjure", "Snap his fingers",
      "Lay a note to the left", "Lay a note to the right", "Vanish"]);
    expect(row("His moods and habits")).toEqual(["Standing", "Pleased", "Alarmed", "Weary", "Cuff", "Cravat", "Glyphs"]);
    for (const { id, label } of ANIMATIONS) {
      fireEvent.click(view.getByRole("radio", { name: label }));
      expect(f.strike).toHaveBeenLastCalledWith(ANIMATIONS.find((d) => d.id === id));
      expect(chosen()).toEqual([label]);
    }
    fireEvent.click(view.getByRole("radio", { name: "Stride" }));
    expect(f.strike).toHaveBeenLastCalledWith(POSES.find((p) => p.id === "stride"));
    expect(chosen()).toEqual(["Stride"]);
  });

  it("keeps the poses he never takes under Advanced, and the way back from them in view (plan 22, R21)", async () => {
    const f = figure();
    const { view, ready } = shown(f);
    await ready();
    const fold = view.container.querySelector("details.fold")!;
    const radios = (at: Element) => [...at.querySelectorAll("[role=radio]")].map((r) => r.textContent);
    expect(radios(fold)).toEqual(POSES.slice(1).map((p) => p.label));
    expect(radios(view.container.querySelector(".figure")!)).toEqual([...DOES.map((d) => d.label), "Standing", ...HIS_OWN.map((d) => d.label)]);
    fireEvent.click(view.getByRole("radio", { name: "Fists" }));
    const standing = view.getByRole("radio", { name: "Standing" });
    expect(standing).toHaveAttribute("aria-checked", "false");
    fireEvent.click(standing);
    expect(f.strike).toHaveBeenLastCalledWith(POSES[0]);
  });

  /** Plan 22, R11. */
  it("is only to turn round in the first run", async () => {
    const f = figure();
    const { view, stage, button } = shown(f, { brief: true });
    sight(true);
    await waitFor(() => expect(waits(button("His front"))).toBe(false));
    expect(stage).toHaveClass("is-brief");
    // The first run has a Back of its own.
    expect(view.getAllByRole("button").map((b) => b.textContent)).toEqual(["His front", "His side", "His back"]);
    expect(view.queryAllByRole("radio")).toEqual([]);
    expect(view.container.querySelector("details.fold")).toBeNull();
    fireEvent.click(button("His back"));
    expect(f.turntable.facing).toBe(180);
    fireEvent.keyDown(stage, { key: "ArrowRight" });
    expect(f.stir).toHaveBeenCalledTimes(2);
  });

  it("says why a model can't do them, and stands him up if he was at one", async () => {
    const f = figure();
    const { view, ready, setLoads } = shown(f);
    await ready();
    const read = () => view.getByRole("radio", { name: "Read" });
    expect(view.queryByText(/can't do his animations/)).toBeNull();
    fireEvent.click(read());
    setLoads(1);
    await waitFor(() => expect(f.load).toHaveBeenCalledTimes(2));
    await Promise.resolve();
    expect(f.strike, "another that can").toHaveBeenLastCalledWith(ANIMATIONS.find((d) => d.id === "read"));
    f.load.mockResolvedValue("His bones have no names.");
    setLoads(2);
    await waitFor(() => expect(view.getByText(/He can't do his animations in this model: His bones have no names\./)).toBeInTheDocument());
    expect(read()).toBeDisabled();
    expect(f.strike).toHaveBeenLastCalledWith(POSES[0]);
    // Vanishing needs no bones of his: it is there all the same, and kept.
    const vanish = () => view.getByRole("radio", { name: "Vanish" });
    expect(vanish()).toBeEnabled();
    fireEvent.click(vanish());
    expect(f.strike).toHaveBeenLastCalledWith(ANIMATIONS.find((d) => d.id === "vanish"));
    setLoads(3);
    await waitFor(() => expect(f.load).toHaveBeenCalledTimes(4));
    await Promise.resolve();
    expect(f.strike, "kept").toHaveBeenLastCalledWith(ANIMATIONS.find((d) => d.id === "vanish"));
    fireEvent.click(view.getByRole("radio", { name: "Fists" }));
    setLoads(4);
    await waitFor(() => expect(f.load).toHaveBeenCalledTimes(5));
    expect(f.strike, "a pose is kept").toHaveBeenLastCalledWith(POSES.find((p) => p.id === "fists"));
    f.load.mockResolvedValue(null);
    setLoads(5);
    await waitFor(() => expect(read()).toBeEnabled());
    fireEvent.click(view.getByRole("radio", { name: "Cuff" }));
    f.load.mockResolvedValue("His bones have no names.");
    setLoads(6);
    await waitFor(() => expect(view.getByRole("radio", { name: "Cuff" })).toBeDisabled());
    expect(f.strike, "a habit of his no less").toHaveBeenLastCalledWith(POSES[0]);
    f.load.mockResolvedValue(null);
    setLoads(7);
    await waitFor(() => expect(read()).toBeEnabled());
    expect(view.queryByText(/can't do his animations/)).toBeNull();
  });

  it("wears the theme once it is known, with the motion the window has", async () => {
    const f = figure();
    const { ready, setTheme } = shown(f, { lessMotion: true });
    setTheme(null);
    await ready();
    expect(f.wear).not.toHaveBeenCalled();
    setTheme(THEME);
    expect(f.wear).toHaveBeenLastCalledWith(THEME, 0);
    const kept = { ...THEME, motionUser: true };
    setTheme(kept);
    expect(f.wear).toHaveBeenLastCalledWith(kept, 1);
    setTheme({ ...kept });
    expect(f.wear, "the same again, with some other setting").toHaveBeenCalledTimes(2);
  });

  it("puts on what he loads on the desktop", async () => {
    const f = figure();
    const { ready, setLoads, open } = shown(f);
    setLoads(1);
    expect(open, "not for what nobody looks at").not.toHaveBeenCalled();
    await ready();
    expect(f.load).toHaveBeenCalledOnce();
    setLoads(2);
    expect(f.load).toHaveBeenCalledTimes(2);
  });

  it("says so when that isn't what he wears yet", async () => {
    const { view, ready, setChanged, setLoads } = shown();
    const ahead = () => view.queryByText(/load it again and he wears it/) !== null;
    setChanged(true);
    await ready();
    expect(ahead()).toBe(true);
    setChanged(false);
    setLoads(1);
    await waitFor(() => expect(ahead()).toBe(false));
    // A file put there since: what is shown is still what he wears.
    setChanged(true);
    expect(ahead()).toBe(false);
  });

  it("says why he can't be shown, and tries again when he next loads", async () => {
    let why: unknown = new Error("Error creating WebGL context.");
    const f = figure();
    const open = vi.fn(async () => (why ? Promise.reject(why) : f));
    const { view, button, setLoads } = shown(f, { open });
    sight(true);
    expect(await view.findByRole("alert")).toHaveTextContent("He can't be shown here: Error creating WebGL context.");
    expect(view.getByRole("alert").closest("[role=slider]"), "which would keep it from being read out").toBeNull();
    expect(waits(button("Front"))).toBe(true);
    expect(view.container.querySelector("canvas")).toBeNull();
    why = null;
    setLoads(1);
    await waitFor(() => expect(waits(button("Front"))).toBe(false));
    expect(view.queryByRole("alert")).toBeNull();
    f.load.mockRejectedValueOnce("/fritz.vrm: 404");
    setLoads(2);
    expect(await view.findByRole("alert")).toHaveTextContent("/fritz.vrm: 404");
    setLoads(3);
    await waitFor(() => expect(view.queryByRole("alert")).toBeNull());
  });

  it("moves while the window is in use or the pointer is over him, and not else", async () => {
    const f = figure();
    const { stage, ready } = shown(f);
    focused = false;
    await ready();
    const last = () => f.attend.mock.lastCall;
    expect(last(), "opened behind another").toEqual([false]);
    fireEvent.focus(window);
    expect(last()).toEqual([true]);
    fireEvent.blur(window);
    expect(last()).toEqual([false]);
    fireEvent.pointerEnter(stage);
    expect(last()).toEqual([true]);
    fireEvent.pointerLeave(stage);
    expect(last()).toEqual([false]);
    focused = true;
    fireEvent.pointerLeave(stage);
    expect(last()).toEqual([true]);
  });

  it("leaves a finger's up and down to the page until he is closer", async () => {
    const { stage, button, ready } = shown();
    await ready();
    expect(stage).not.toHaveClass("is-closer");
    fireEvent.click(button("Closer"));
    expect(stage).toHaveClass("is-closer");
    fireEvent.click(button("Further away"));
    expect(stage).not.toHaveClass("is-closer");
  });

  it("follows the stage's size, on a monitor of another scale too", async () => {
    const f = figure();
    const { ready } = shown(f);
    expect(box).toBe("device-pixel-content-box");
    resized();
    await ready();
    f.resize.mockClear();
    resized();
    expect(f.resize).toHaveBeenCalledWith(640, 400);
  });

  /** Plan 26, E5. */
  describe("Settings closed, which only hides it", () => {
    beforeEach(() => void vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] }));
    afterEach(() => void vi.useRealTimers());
    /** Whatever is on its way arrives. */
    const settle = async () => {
      for (let i = 0; i < 10; i++) await Promise.resolve();
    };
    const opened = async (f = figure()) => {
      const one = shown(f);
      sight(true);
      await settle();
      expect(waits(one.button("Front"))).toBe(false);
      return one;
    };

    it("lets go of him a minute after, and no sooner", async () => {
      const f = figure();
      const { view, stage, button, setAway } = await opened(f);
      setAway(true);
      vi.advanceTimersByTime(LET_GO_MS - 1);
      expect(f.close).not.toHaveBeenCalled();
      vi.advanceTimersByTime(1);
      expect(f.close).toHaveBeenCalledOnce();
      expect(stage.querySelector("canvas")).toBeNull();
      expect(waits(button("Front"))).toBe(true);
      expect(view.getByText("He's getting dressed…")).toBeInTheDocument();
      // As the section goes, there is nothing more to close.
      view.unmount();
      expect(f.close).toHaveBeenCalledOnce();
    });

    it("keeps him if it is open again within the minute", async () => {
      const f = figure();
      const { open, setAway } = await opened(f);
      for (let i = 0; i < 3; i++) {
        setAway(true);
        vi.advanceTimersByTime(LET_GO_MS - 1);
        setAway(false);
      }
      vi.advanceTimersByTime(2 * LET_GO_MS);
      await settle();
      expect(f.close).not.toHaveBeenCalled();
      expect(open).toHaveBeenCalledOnce();
    });

    it("has him back as he was left, on a canvas of his own, when it is open again", async () => {
      const [first, next] = [figure(), figure()];
      const { view, open, stage, button, setAway, setTheme, setLoads } = await opened(first);
      fireEvent.click(button("Side"));
      fireEvent.click(button("Closer"));
      fireEvent.click(view.getByRole("radio", { name: "Bow" }));
      const canvas = stage.querySelector("canvas");
      setAway(true);
      vi.advanceTimersByTime(LET_GO_MS);
      // What goes on meanwhile is for nobody.
      open.mockImplementation(async () => next);
      const worn = { ...THEME, accent: "ember" } as WornTheme;
      setTheme(worn);
      setLoads(1);
      sight(true);
      await settle();
      expect(open).toHaveBeenCalledOnce();
      setAway(false);
      await settle();
      expect(open).toHaveBeenCalledTimes(2);
      expect(open).toHaveBeenLastCalledWith(stage.querySelector("canvas"), first.turntable);
      expect(stage.querySelectorAll("canvas")).toHaveLength(1);
      expect(stage.querySelector("canvas")).not.toBe(canvas);
      expect(next.load).toHaveBeenCalledOnce();
      expect(next.wear).toHaveBeenLastCalledWith(worn, expect.anything());
      expect(next.strike).toHaveBeenLastCalledWith(ANIMATIONS.find((d) => d.label === "Bow"));
      expect(next.see).toHaveBeenLastCalledWith(true);
      expect(next.resize).toHaveBeenCalledWith(640, 400);
      expect(stage).toHaveAttribute("aria-valuenow", "90");
      expect([waits(button("Front")), waits(button("Further away"))]).toEqual([false, false]);
    });

    it("waits for his section to be in view again, if it was scrolled away", async () => {
      const { open, setAway } = await opened();
      sight(false);
      setAway(true);
      vi.advanceTimersByTime(LET_GO_MS);
      setAway(false);
      await settle();
      expect(open).toHaveBeenCalledOnce();
      sight(true);
      await settle();
      expect(open).toHaveBeenCalledTimes(2);
    });

    it("lets go of one that was still opening, once he is there", async () => {
      const f = figure();
      let there!: (why: string | null) => void;
      f.load.mockImplementation(() => new Promise((r) => (there = r)));
      const { setAway } = shown(f);
      sight(true);
      await settle();
      setAway(true);
      vi.advanceTimersByTime(LET_GO_MS);
      expect(f.close).not.toHaveBeenCalled();
      there(null);
      await settle();
      vi.advanceTimersByTime(LET_GO_MS);
      expect(f.close).toHaveBeenCalledOnce();
    });

    it.each(["ended", "failed"])("isn't told of a load that %s after he was let go", async (how) => {
      const f = figure();
      const { view, button, setAway, setLoads } = await opened(f);
      let ends!: () => void;
      f.load.mockImplementation(() => new Promise((yes, no) => (ends = () => (how === "ended" ? yes(null) : no("closed")))));
      setLoads(1);
      setAway(true);
      vi.advanceTimersByTime(LET_GO_MS);
      expect(f.close).toHaveBeenCalledOnce();
      ends();
      await settle();
      expect(view.queryByRole("alert")).toBeNull();
      expect(waits(button("Front"))).toBe(true);
    });

    it("doesn't let go twice, if the section went first", async () => {
      const f = figure();
      const { view, setAway } = await opened(f);
      setAway(true);
      view.unmount();
      vi.advanceTimersByTime(LET_GO_MS);
      expect(f.close).toHaveBeenCalledOnce();
    });
  });

  it("lets go of him as the section goes, even one still opening", async () => {
    const f = figure();
    const one = shown(f);
    await one.ready();
    one.view.unmount();
    expect(f.close).toHaveBeenCalledOnce();
    const late = figure();
    const two = shown(late);
    sight(true);
    two.view.unmount();
    await waitFor(() => expect(late.close).toHaveBeenCalledOnce());
    expect(late.load).not.toHaveBeenCalled();
  });
});
