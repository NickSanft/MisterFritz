/**
 * The tour's panel (plans/20-demo-tour.md, T3): its keys, buttons, dots,
 * live caption and sound toggle.
 */
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, within } from "@solidjs/testing-library";
import { createSignal } from "solid-js";
import { TOUR, WHYS, mends } from "../shared/tour";
import type { PanelStatus } from "./api";
import { PANEL_TITLE, PAUSED, Panel, SOUND_LABEL, STARTING, TRY_AGAIN } from "./Panel";
import { MOST_MS, TICK_MS } from "./StepLine";
import { captionOf } from "./view";
import { Turntable } from "../figure/turntable";
import type { Reeled } from "./UpClose";

const N = TOUR.steps.length;
const status = (more: Partial<PanelStatus> = {}): PanelStatus => ({ seq: 1, phase: "step", step: 0, steps: N, turn: 1, paused: false, spoken: true, card: null, fallback: null, lastsMs: 0, placesOn: null, ...more });

function mount(first: PanelStatus | null = status(), keeps = true) {
  const [st, setSt] = createSignal<PanelStatus | null>(first);
  const press = vi.fn(async () => {});
  const sound = vi.fn(async () => keeps);
  const r = render(() => <Panel status={st} press={press} sound={sound} />);
  const button = (name: string | RegExp) => r.getByRole("button", { name }) as HTMLButtonElement;
  const key = (k: string, more: Record<string, unknown> = {}, on: EventTarget = document.body) => fireEvent.keyDown(on, { key: k, ...more });
  return { ...r, st, setSt, press, sound, button, key };
}

describe("Up close", () => {
  it("holds his figure for that step alone, and lets it go after", async () => {
    const up = TOUR.steps.findIndex((s) => s.upClose);
    const f = { turntable: new Turntable(), load: vi.fn(async () => null), wear: vi.fn(), reel: vi.fn(), strike: vi.fn(), handled: vi.fn(), resize: vi.fn(), see: vi.fn(), attend: vi.fn(), close: vi.fn() } satisfies Reeled;
    const open = vi.fn(async () => f);
    const [st, setSt] = createSignal<PanelStatus | null>(status({ step: up - 1 }));
    const look = () => ({ theme: { motion: 0.6 } as never, motion: 0.6 });
    const r = render(() => <Panel status={st} press={vi.fn(async () => {})} sound={vi.fn(async () => true)} look={look} openFigure={open} />);
    const main = r.getByRole("main");
    const stage = () => r.container.querySelector(".tour-figure-stage");
    expect([stage(), main.classList.contains("is-up-close")]).toEqual([null, false]);
    setSt(status({ step: up }));
    expect(stage()).not.toBeNull();
    expect(main).toHaveClass("is-up-close");
    await vi.waitFor(() => expect(f.reel).toHaveBeenCalled());
    // Paused, it stays.
    setSt(status({ step: up, paused: true }));
    expect(open).toHaveBeenCalledTimes(1);
    setSt(status({ step: up + 1 }));
    expect([stage(), main.classList.contains("is-up-close")]).toEqual([null, false]);
    expect(f.close).toHaveBeenCalledTimes(1);
    // Not while the tour ends from it.
    setSt(status({ step: up }));
    setSt(status({ phase: "ending", step: up }));
    expect(stage()).toBeNull();
  });
});

describe("the panel's buttons", () => {
  it("move the tour on, back, hold it and stop it", () => {
    const p = mount(status({ step: 3 }));
    fireEvent.click(p.button("Next"));
    fireEvent.click(p.button("Back"));
    fireEvent.click(p.button("Pause"));
    fireEvent.click(p.button("Stop"));
    expect(p.press.mock.calls.map((c) => c[0])).toEqual(["next", "back", "pause", "stop"]);
  });

  it("are Settings' own, Next the loudest and Stop the quietest, on a plate as his cards' (plan 28, F21)", () => {
    const p = mount(status({ step: 5, fallback: "covered" }));
    const looks = (name: string) => [...p.button(name).classList].filter((c) => c.startsWith("btn")).join(" ");
    expect(["Back", "Pause", "Next", "Stop", TRY_AGAIN].map(looks)).toEqual([
      "btn btn-sm btn-secondary", "btn btn-sm btn-secondary", "btn btn-sm btn-primary", "btn btn-sm btn-ghost", "btn btn-sm btn-secondary",
    ]);
    const main = p.getByRole("main");
    expect(main).toHaveClass("plate");
    expect(main.querySelector(":scope > svg.plate-marks")).toHaveAttribute("aria-hidden", "true");
  });

  it("go on while paused, and finish on the last step", () => {
    const p = mount(status({ step: N - 1, paused: true }));
    fireEvent.click(p.button("Go on"));
    fireEvent.click(p.button("Finish"));
    expect(p.press.mock.calls.map((c) => c[0])).toEqual(["resume", "next"]);
    expect(p.queryByRole("button", { name: "Pause" })).toBeNull();
  });

  it("only stop while he comes on screen, and do nothing with no tour", () => {
    const p = mount(status({ phase: "starting", step: null }));
    for (const name of ["Back", "Pause", "Next"]) expect(p.button(name), name).toBeDisabled();
    expect(p.button("Stop")).toBeEnabled();
    expect(p.getByText(STARTING)).toBeInTheDocument();
    p.setSt(status({ phase: "idle", step: null }));
    for (const name of ["Back", "Pause", "Next", "Stop"]) expect(p.button(name), name).toBeDisabled();
    p.setSt(null);
    for (const name of ["Back", "Pause", "Next", "Stop"]) expect(p.button(name), name).toBeDisabled();
    expect(p.getByRole("checkbox", { name: SOUND_LABEL })).toBeDisabled();
  });
});

describe("the panel's keys", () => {
  it("move it on, back, hold it and stop it, anywhere in the window", () => {
    const p = mount(status({ step: 2 }));
    p.key("ArrowRight");
    p.key("Enter");
    p.key("ArrowLeft");
    p.key(" ");
    p.key("Escape");
    expect(p.press.mock.calls.map((c) => c[0])).toEqual(["next", "next", "back", "pause", "stop"]);
    p.setSt(status({ step: 2, paused: true }));
    p.key(" ");
    expect(p.press).toHaveBeenLastCalledWith("resume");
  });

  it("take the keys they use from the page, and leave others alone", () => {
    const p = mount(status({ step: 2 }));
    expect(p.key(" ")).toBe(false);
    expect(p.key("ArrowRight", { ctrlKey: true })).toBe(true);
    expect(p.key("Tab")).toBe(true);
    expect(p.key("ArrowRight", { repeat: true })).toBe(true);
    expect(p.press).toHaveBeenCalledTimes(1);
  });

  it("leave Enter and Space on a button to the button", () => {
    const p = mount(status({ step: 2 }));
    p.key("Enter", {}, p.button("Back"));
    p.key(" ", {}, p.button("Stop"));
    p.key(" ", {}, p.getByRole("checkbox", { name: SOUND_LABEL }));
    expect(p.press).not.toHaveBeenCalled();
    // The arrows and Esc are the panel's wherever the keyboard is.
    p.key("ArrowLeft", {}, p.button("Stop"));
    p.key("Escape", {}, p.button("Next"));
    expect(p.press.mock.calls.map((c) => c[0])).toEqual(["back", "stop"]);
  });

  it("are the panel's again after a click with the pointer, and stay put for the keyboard's own", () => {
    const p = mount(status({ step: 2 }));
    const main = p.getByRole("main");
    for (const name of ["Next", "Back", "Pause", "Stop"]) {
      p.button(name).focus();
      fireEvent.click(p.button(name), { detail: 1 });
      expect(document.activeElement, name).toBe(main);
    }
    expect(p.press.mock.calls.map((c) => c[0])).toEqual(["next", "back", "pause", "stop"]);
    p.key(" ", {}, document.activeElement!);
    expect(p.press).toHaveBeenLastCalledWith("pause");
    // Enter or Space on a button is a click of its own, with no detail.
    p.button("Next").focus();
    fireEvent.click(p.button("Next"), { detail: 0 });
    expect(document.activeElement).toBe(p.button("Next"));
    // The sound toggle, on it or its words; and by Space.
    const box = p.getByRole("checkbox", { name: SOUND_LABEL });
    box.focus();
    fireEvent.pointerDown(p.getByText(SOUND_LABEL));
    fireEvent.click(box);
    expect(document.activeElement).toBe(main);
    box.focus();
    fireEvent.click(box);
    expect(document.activeElement).toBe(box);
    // Pressed on it and let go elsewhere: the next key forgets it.
    fireEvent.pointerDown(box);
    p.key(" ", {}, box);
    fireEvent.click(box);
    expect(document.activeElement).toBe(box);
  });

  it("do only what the tour can do now", () => {
    const p = mount(status({ phase: "starting", step: null }));
    p.key("ArrowRight");
    p.key(" ");
    p.key("ArrowLeft");
    expect(p.press).not.toHaveBeenCalled();
    p.key("Escape");
    expect(p.press.mock.calls.map((c) => c[0])).toEqual(["stop"]);
    p.setSt(status({ phase: "idle", step: null }));
    p.key("Escape");
    p.setSt(status({ phase: "ending", step: null }));
    p.key("Escape");
    expect(p.press).toHaveBeenCalledTimes(1);
  });

  it("start on the panel itself as a tour begins, not a control the last one left focused", () => {
    const p = mount(status({ phase: "idle", step: null }));
    const box = p.getByRole("checkbox", { name: SOUND_LABEL });
    box.focus();
    expect(document.activeElement).toBe(box);
    p.setSt(status({ phase: "starting", step: null }));
    const main = p.getByRole("main", { name: PANEL_TITLE });
    expect(document.activeElement).toBe(main);
    p.setSt(status({ step: 0 }));
    p.key(" ", {}, document.activeElement!);
    expect(p.press).toHaveBeenLastCalledWith("pause");
    expect(p.sound).not.toHaveBeenCalled();
    // Within a tour it stays where the person put it.
    p.button("Next").focus();
    p.setSt(status({ step: 1 }));
    expect(document.activeElement).toBe(p.button("Next"));
  });

  it("are let go once the panel is gone", () => {
    const p = mount(status({ step: 2 }));
    p.unmount();
    fireEvent.keyDown(document.body, { key: "ArrowRight" });
    expect(p.press).not.toHaveBeenCalled();
  });
});

describe("what the panel shows", () => {
  it("names the step and says its caption in a live region", () => {
    const p = mount(status({ step: 1 }));
    const step = TOUR.steps[1]!;
    const now = p.container.querySelector(".tour-now")!;
    expect(now).toHaveAttribute("aria-live", "polite");
    expect(now).toHaveAttribute("aria-atomic", "true");
    expect(p.getByRole("heading", { name: step.title })).toBeInTheDocument();
    expect(now).toHaveTextContent(captionOf(step)!);
    expect(p.getByText(`Step 2 of ${N}`)).toBeInTheDocument();
    expect(p.getByRole("main", { name: PANEL_TITLE })).toBeInTheDocument();
    // What his face shows, for whoever can't see it, or is looking here.
    const moods = TOUR.steps.findIndex((s) => s.id === "moods");
    p.setSt(status({ step: moods }));
    expect(p.getByRole("heading", { name: "Moods" })).toBeInTheDocument();
    for (const mood of ["alarmed", "weary", "pleased"]) expect(now).toHaveTextContent(mood);
    // Elsewhere: its places.
    const elsewhere = TOUR.steps.findIndex((s) => s.id === "elsewhere");
    p.setSt(status({ step: elsewhere }));
    expect(now).toHaveTextContent("Discord");
    expect(now).not.toHaveTextContent("in Settings");
    p.setSt(status({ step: elsewhere, placesOn: ["gw2"] }));
    expect(now).toHaveTextContent("Discord: in Settings · The web chat: in Settings · Guild Wars 2: on · Google: in Settings");
    // The study: each card's line as it is rung, and its fallback.
    const studyAt = TOUR.steps.findIndex((s) => s.id === "study");
    const study = TOUR.steps[studyAt]!;
    p.setSt(status({ step: studyAt, card: "weather" }));
    expect(now).toHaveTextContent(study.cardCaptions!.weather!);
    p.setSt(status({ step: studyAt, card: null }));
    expect(now.querySelector(".tour-caption"), "between two: its title alone").toBeNull();
    p.setSt(status({ step: studyAt, fallback: "covered" }));
    expect(now).toHaveTextContent(study.fallbackCaptions!.covered!);
    p.setSt(status({ step: studyAt, fallback: "off" }));
    expect(now).toHaveTextContent(study.fallbackCaptions!.off!);
    // No step on: the panel's name.
    p.setSt(status({ phase: "starting", step: null }));
    expect(p.getByRole("heading", { name: PANEL_TITLE })).toBeInTheDocument();
  });

  it("has a dot a step, the one on marked as the current step", () => {
    const p = mount(status({ step: 2 }));
    expect(p.getAllByRole("listitem")).toHaveLength(N);
    const dots = within(p.getByRole("list", { name: "Steps" })).getAllByRole("button") as HTMLButtonElement[];
    expect(dots).toHaveLength(N);
    expect(dots.map((d) => d.title)).toEqual(TOUR.steps.map((s) => s.title));
    expect(dots.map((d) => d.className)).toEqual(Array.from({ length: N }, (_, i) => `tour-dot ${i < 2 ? "done" : i === 2 ? "now" : "ahead"}`));
    expect(dots[2]).toHaveAttribute("aria-current", "step");
    expect(dots[1]).not.toHaveAttribute("aria-current");
    expect(dots[0]).toHaveAttribute("aria-label", `${TOUR.steps[0]!.title}, done`);
    expect(dots[2]).toHaveAttribute("aria-label", `${TOUR.steps[2]!.title}, on now`);
    expect(dots[3]).toHaveAttribute("aria-label", `${TOUR.steps[3]!.title}, to come`);
  });

  it("goes to a dot's step by a click, the keyboard back on the panel", () => {
    const p = mount(status({ step: 2 }));
    const dot = (i: number) => p.getByRole("button", { name: new RegExp(`^${TOUR.steps[i]!.title}, `) }) as HTMLButtonElement;
    const far = dot(9);
    for (const i of [9, 0, 2]) {
      dot(i).focus();
      fireEvent.click(dot(i));
      expect(p.press).toHaveBeenLastCalledWith("go", i);
      expect(document.activeElement).toBe(p.getByRole("main"));
    }
    // Space is Pause still, not the dot again.
    p.key(" ", {}, document.activeElement!);
    expect(p.press).toHaveBeenLastCalledWith("pause");
    // Not among the stops of Tab, which has the buttons.
    for (const [i] of TOUR.steps.entries()) expect(dot(i).tabIndex, String(i)).toBe(-1);
    // The same dots as the steps go by: a click begun on one isn't lost.
    p.setSt(status({ step: 9, turn: 2 }));
    expect(dot(9)).toBe(far);
    expect(far).toHaveAttribute("aria-current", "step");
    // None before a step is on.
    p.setSt(status({ phase: "starting", step: null, turn: 0 }));
    for (const [i] of TOUR.steps.entries()) expect(dot(i), String(i)).toBeDisabled();
  });

  it("offers to try again only what that may mend, from its start", () => {
    const hop = TOUR.steps.findIndex((s) => s.hop);
    const p = mount(status({ step: hop }));
    const again = () => p.queryByRole("button", { name: TRY_AGAIN });
    expect(again()).toBeNull();
    for (const why of WHYS) {
      p.setSt(status({ step: hop, fallback: why }));
      expect(again() !== null, why).toBe(mends(why));
    }
    p.setSt(status({ step: hop, fallback: "covered" }));
    again()!.focus();
    fireEvent.click(again()!);
    expect(p.press.mock.calls).toEqual([["go", hop]]);
    expect(document.activeElement).toBe(p.getByRole("main"));
    // Enter and Space on it are its own.
    p.key("Enter", {}, again()!);
    p.key(" ", {}, again()!);
    expect(p.press).toHaveBeenCalledTimes(1);
    // Not in what is read out as the step changes: its caption names it.
    expect(p.container.querySelector(".tour-now")!.contains(again())).toBe(false);
    p.setSt(status({ step: hop, turn: 2 }));
    expect(again()).toBeNull();
  });

  it("says it is paused, and tells a reader so", () => {
    const p = mount(status({ step: 2 }));
    const told = p.getByRole("status");
    expect(told).toBeEmptyDOMElement();
    p.setSt(status({ step: 2, paused: true }));
    expect(p.getByRole("status")).toBe(told);
    expect(told).toHaveTextContent(PAUSED);
    expect(p.getByText(`Step 3 of ${N}`)).toBeInTheDocument();
    p.setSt(status({ step: 2 }));
    expect(told).toBeEmptyDOMElement();
  });

  it("draws each button's key on it, its name still its own", () => {
    const p = mount(status({ step: 2 }));
    for (const [name, key, told] of [["Back", "←", "ArrowLeft"], ["Pause", "Space", "Space"], ["Next", "→", "ArrowRight"], ["Stop", "Esc", "Escape"]] as const) {
      expect(p.button(name), name).toHaveAttribute("aria-keyshortcuts", told);
      expect(p.button(name).textContent, name).toBe(`${name}${key}`);
      expect(within(p.button(name)).getByText(key)).toHaveAttribute("aria-hidden", "true");
    }
  });
});

describe("the line along its top", () => {
  const look = (motion: number) => () => ({ theme: { motion } as never, motion });
  const line = (r: { container: HTMLElement }) => r.container.querySelector<HTMLElement>(".tour-line-done");
  const far = (r: { container: HTMLElement }) => Number.parseFloat(line(r)!.style.width);

  it("goes as far as the step has, held with it, and begins again with another", () => {
    vi.useFakeTimers();
    try {
      const [st, setSt] = createSignal<PanelStatus | null>(status({ step: 3, turn: 5, lastsMs: 10_000 }));
      const r = render(() => <Panel status={st} press={vi.fn(async () => {})} sound={vi.fn(async () => true)} look={look(1)} />);
      expect(far(r)).toBe(0);
      vi.advanceTimersByTime(4000);
      expect(far(r)).toBeCloseTo(40, 0);
      // Another word of the same step: it goes on.
      setSt(status({ seq: 2, step: 3, turn: 5, lastsMs: 10_000, spoken: false }));
      vi.advanceTimersByTime(1000);
      expect(far(r)).toBeCloseTo(50, 0);
      setSt(status({ seq: 3, step: 3, turn: 5, lastsMs: 10_000, paused: true }));
      vi.advanceTimersByTime(60_000);
      expect(far(r)).toBeCloseTo(50, 0);
      setSt(status({ seq: 4, step: 3, turn: 5, lastsMs: 10_000 }));
      vi.advanceTimersByTime(1000);
      expect(far(r)).toBeCloseTo(60, 0);
      // The step again, how long not said yet; then it is.
      setSt(status({ seq: 5, step: 3, turn: 6 }));
      expect(far(r)).toBe(0);
      vi.advanceTimersByTime(500);
      expect(far(r)).toBe(0);
      setSt(status({ seq: 6, step: 3, turn: 6, lastsMs: 5000 }));
      vi.advanceTimersByTime(2500);
      expect(far(r)).toBeCloseTo(50, 0);
      // It turns out longer; and no further than its end.
      setSt(status({ seq: 7, step: 3, turn: 6, lastsMs: 10_000 }));
      expect(far(r)).toBeCloseTo(25, 0);
      vi.advanceTimersByTime(30_000);
      expect(far(r)).toBe(100);
      // A reader has the count.
      expect(line(r)!.parentElement).toHaveAttribute("aria-hidden", "true");
      // Over: it isn't there, nor its timer.
      setSt(status({ seq: 8, phase: "ending", step: null, turn: 0 }));
      expect(line(r)).toBeNull();
      expect(vi.getTimerCount()).toBe(0);
    } finally {
      vi.useRealTimers();
    }
  });

  it("isn't drawn with no motion, nor before the theme says", () => {
    const on = status({ step: 3, turn: 5, lastsMs: 10_000 });
    const [motion, setMotion] = createSignal(0);
    const r = render(() => <Panel status={() => on} press={vi.fn(async () => {})} sound={vi.fn(async () => true)} look={() => look(motion())()} />);
    expect(line(r)).toBeNull();
    setMotion(0.3);
    expect(line(r)).not.toBeNull();
    setMotion(0);
    expect(line(r)).toBeNull();
    const p = mount(on);
    expect(line(p)).toBeNull();
  });

  it("counts no more than a second of a gap: the step wasn't played in it", () => {
    vi.useFakeTimers();
    const now = vi.spyOn(performance, "now");
    try {
      let t = 0;
      now.mockImplementation(() => t);
      const r = render(() => <Panel status={() => status({ step: 3, turn: 5, lastsMs: 10_000 })} press={vi.fn(async () => {})} sound={vi.fn(async () => true)} look={look(1)} />);
      t = 3_600_000;
      vi.advanceTimersByTime(TICK_MS);
      expect(far(r)).toBe(MOST_MS / 100);
    } finally {
      now.mockRestore();
      vi.useRealTimers();
    }
  });
});

describe("the sound toggle", () => {
  it("shows tour.spoken, and asks the shell to change it", async () => {
    const p = mount(status({ spoken: true }));
    const box = p.getByRole("checkbox", { name: SOUND_LABEL }) as HTMLInputElement;
    expect(box.checked).toBe(true);
    fireEvent.click(box);
    expect(p.sound).toHaveBeenLastCalledWith(false);
    p.setSt(status({ seq: 2, spoken: false }));
    expect(box.checked).toBe(false);
  });

  it("goes back when the shell refuses", async () => {
    const p = mount(status({ spoken: true }), false);
    const box = p.getByRole("checkbox", { name: SOUND_LABEL }) as HTMLInputElement;
    fireEvent.click(box);
    expect(box.checked).toBe(false);
    await new Promise((r) => setTimeout(r, 0));
    expect(p.sound).toHaveBeenCalledWith(false);
    expect(box.checked).toBe(true);
  });
});
