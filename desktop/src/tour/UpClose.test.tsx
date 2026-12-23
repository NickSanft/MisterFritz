/**
 * The tour's Up close, over a figure that only notes what it is told
 * (src/figure/figure.test.ts draws him).
 */
import { fireEvent, render, waitFor } from "@solidjs/testing-library";
import { Show, createSignal } from "solid-js";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import { ANIMATIONS, DOES, HIS_OWN, POSES } from "../figure/poses";
import { DEG_PER_PX, Turntable } from "../figure/turntable";
import type { WornTheme } from "../shared/settings";
import { TOUR } from "../shared/tour";
import { NO_FIGURE, SPIN, UpClose, type Look, type Reeled } from "./UpClose";

const THEME = { ...fixture.themeDefaults, motion: 1, motionUser: false } as WornTheme;

let resized: () => void;
let box: string | undefined;

beforeEach(() => {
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

function pointer(stage: Element, type: string, x: number, { y = 0, button = 0, buttons = 1, id = 1 } = {}): void {
  const e = new MouseEvent(type, { clientX: x, clientY: y, button, buttons, bubbles: true, cancelable: true });
  Object.defineProperty(e, "pointerId", { value: id });
  fireEvent(stage, e);
}

function figure() {
  return {
    turntable: new Turntable(), load: vi.fn(async (): Promise<string | null> => null), wear: vi.fn(), reel: vi.fn(), strike: vi.fn(), handled: vi.fn(), resize: vi.fn(), see: vi.fn(), attend: vi.fn(), close: vi.fn(),
  } satisfies Reeled;
}

const MOVING: Look = { theme: THEME, motion: 0.6 };

function shown(f = figure(), opens: (c: HTMLCanvasElement) => Promise<Reeled> = async () => f, first: Look | null = MOVING) {
  const [look, setLook] = createSignal<Look | null>(first);
  const [on, setOn] = createSignal(true);
  const open = vi.fn(opens);
  const r = render(() => (
    <Show when={on()}>
      <UpClose look={look} open={open} />
    </Show>
  ));
  const stage = () => r.container.querySelector(".tour-figure-stage");
  return { ...r, f, open, setLook, setOn, stage };
}

describe("the tour's Up close", () => {
  it("turns once round over the step", () => {
    const up = TOUR.steps.find((s) => s.upClose)!;
    expect(SPIN * up.seconds!).toBe(360);
    expect(ANIMATIONS).toEqual([...DOES, ...HIS_OWN]);
  });

  it("opens his figure on its canvas, and has him go through his animations, turning", async () => {
    const s = shown();
    await waitFor(() => expect(s.f.reel).toHaveBeenCalledWith(ANIMATIONS, SPIN));
    expect(s.open).toHaveBeenCalledWith(s.container.querySelector("canvas.tour-figure-canvas"));
    expect(s.f.resize).toHaveBeenCalled();
    // Shown, and moving on whoever has the keyboard: the tour's own show.
    expect(s.f.attend).toHaveBeenCalledWith(true);
    expect(s.f.see).toHaveBeenCalledWith(true);
    expect(s.f.load.mock.invocationCallOrder[0]).toBeLessThan(s.f.reel.mock.invocationCallOrder[0]);
    // Heard by a reader through the caption, never the picture.
    expect(s.stage()).toHaveAttribute("aria-hidden", "true");
    expect(s.stage()).not.toHaveAttribute("tabindex");
  });

  it("wears the theme as it comes, and each time it changes", async () => {
    const s = shown(figure(), undefined, null);
    await waitFor(() => expect(s.f.load).toHaveBeenCalled());
    expect(s.f.wear).not.toHaveBeenCalled();
    // Nothing gone through before the theme says how much may move.
    await Promise.resolve();
    expect(s.f.reel).not.toHaveBeenCalled();
    s.setLook({ theme: THEME, motion: 0.6 });
    expect(s.f.wear).toHaveBeenLastCalledWith(THEME, 0.6);
    expect(s.f.reel).toHaveBeenCalledWith(ANIMATIONS, SPIN);
    s.setLook({ theme: { ...THEME, accent: "ember" } as WornTheme, motion: 1 });
    expect(s.f.wear).toHaveBeenLastCalledWith(expect.objectContaining({ accent: "ember" }), 1);
    // Another look that moves: not begun again.
    expect(s.f.reel).toHaveBeenCalledTimes(1);
  });

  it("stands still with no motion, to be turned by hand, and goes on if the theme moves again", async () => {
    const s = shown(figure(), undefined, { theme: THEME, motion: 0 });
    await waitFor(() => expect(s.f.strike).toHaveBeenCalledWith(POSES[0]));
    expect(s.f.reel).toHaveBeenCalledWith(null);
    expect(s.f.reel).not.toHaveBeenCalledWith(ANIMATIONS, SPIN);
    expect(POSES[0]).toMatchObject({ pose: null });
    expect(POSES[0].act).toBeUndefined();
    // Turned by hand all the same.
    const stage = s.stage()!;
    pointer(stage, "pointerdown", 100);
    pointer(stage, "pointermove", 150);
    expect(s.f.turntable.facing).toBe(Math.round(50 * DEG_PER_PX));
    // Moving again, however little, and still again.
    s.setLook({ theme: THEME, motion: 0.3 });
    expect(s.f.reel).toHaveBeenLastCalledWith(ANIMATIONS, SPIN);
    s.setLook({ theme: THEME, motion: 0 });
    expect(s.f.reel).toHaveBeenLastCalledWith(null);
    expect(s.f.strike).toHaveBeenCalledTimes(2);
  });

  it("is turned by a drag, which rests his turning", async () => {
    const s = shown();
    await waitFor(() => expect(s.f.reel).toHaveBeenCalled());
    const stage = s.stage()!;
    pointer(stage, "pointerdown", 100);
    pointer(stage, "pointermove", 130);
    expect(s.f.turntable.facing).toBe(Math.round(30 * DEG_PER_PX));
    expect(s.f.handled).toHaveBeenCalledTimes(1);
    // Another finger moving meanwhile is no drag of his.
    pointer(stage, "pointermove", 300, { id: 2 });
    expect(s.f.handled).toHaveBeenCalledTimes(1);
    // Let go, or another button, or let go of elsewhere: no more.
    pointer(stage, "pointerup", 130);
    pointer(stage, "pointermove", 200);
    pointer(stage, "pointerdown", 100, { button: 2 });
    pointer(stage, "pointermove", 200, { buttons: 3 });
    pointer(stage, "pointerdown", 100);
    pointer(stage, "pointermove", 160, { buttons: 0 });
    pointer(stage, "pointermove", 220);
    expect(s.f.handled).toHaveBeenCalledTimes(1);
  });

  it("is sized as its stage is, in the monitor's own pixels", async () => {
    const s = shown();
    await waitFor(() => expect(s.f.reel).toHaveBeenCalled());
    expect(box).toBe("device-pixel-content-box");
    s.f.resize.mockClear();
    resized();
    expect(s.f.resize).toHaveBeenCalledTimes(1);
  });

  it("lets his figure go with the step, opened or still opening", async () => {
    const s = shown();
    await waitFor(() => expect(s.f.reel).toHaveBeenCalled());
    s.setOn(false);
    expect(s.f.close).toHaveBeenCalledTimes(1);
    let opened!: (f: Reeled) => void;
    const late = figure();
    const t = shown(late, () => new Promise((r) => (opened = r)));
    t.setOn(false);
    opened(late);
    await waitFor(() => expect(late.close).toHaveBeenCalledTimes(1));
    expect(late.load).not.toHaveBeenCalled();
    // Gone while he was being put on: no reel after.
    let loaded!: (why: string | null) => void;
    const slow = figure();
    slow.load.mockImplementation(() => new Promise((r) => (loaded = r)));
    const u = shown(slow);
    await waitFor(() => expect(slow.load).toHaveBeenCalled());
    u.setOn(false);
    loaded(null);
    await Promise.resolve();
    await Promise.resolve();
    expect(slow.reel).not.toHaveBeenCalled();
    // Or failing once gone: let go of once, by the step.
    vi.spyOn(console, "warn").mockImplementation(() => {});
    let failed!: (e: Error) => void;
    const lost = figure();
    lost.load.mockImplementation(() => new Promise((_, no) => (failed = no)));
    const v = shown(lost);
    await waitFor(() => expect(lost.load).toHaveBeenCalled());
    v.setOn(false);
    failed(new Error("nothing loads"));
    await waitFor(() => expect(console.warn).toHaveBeenCalled());
    expect(lost.close).toHaveBeenCalledTimes(1);
  });

  it("says so where he can't be drawn, and goes on with the tour", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    const s = shown(figure(), async () => {
      throw new Error("no WebGL here");
    });
    await waitFor(() => expect(s.getByText(NO_FIGURE)).toBeInTheDocument());
    expect(s.stage()).toBeNull();
    const f = figure();
    f.load.mockRejectedValue(new Error("nothing loads"));
    const t = shown(f);
    await waitFor(() => expect(t.getByText(NO_FIGURE)).toBeInTheDocument());
    expect(f.reel).not.toHaveBeenCalled();
    // Let go of at once, and once.
    expect(f.close).toHaveBeenCalledTimes(1);
    t.setOn(false);
    expect(f.close).toHaveBeenCalledTimes(1);
  });
});
