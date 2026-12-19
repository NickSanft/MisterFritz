/**
 * The tour's panel (plans/20-demo-tour.md, T3): its keys, buttons, dots,
 * live caption and sound toggle.
 */
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render } from "@solidjs/testing-library";
import { createSignal } from "solid-js";
import { TOUR } from "../shared/tour";
import type { PanelStatus } from "./api";
import { PANEL_TITLE, Panel, SOUND_LABEL, STARTING } from "./Panel";
import { captionOf } from "./view";
import { Turntable } from "../figure/turntable";
import type { Reeled } from "./UpClose";

const N = TOUR.steps.length;
const status = (more: Partial<PanelStatus> = {}): PanelStatus => ({ seq: 1, phase: "step", step: 0, steps: N, paused: false, spoken: true, card: null, fallback: false, placesOn: null, ...more });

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
    // A step with no caption: its title alone.
    const moods = TOUR.steps.findIndex((s) => s.id === "moods");
    p.setSt(status({ step: moods }));
    expect(now.querySelector(".tour-caption")).toBeNull();
    expect(p.getByRole("heading", { name: "Moods" })).toBeInTheDocument();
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
    expect(now.querySelector(".tour-caption")).toBeNull();
    p.setSt(status({ step: studyAt, fallback: true }));
    expect(now).toHaveTextContent(study.fallbackCaption!);
    // No step on: the panel's name.
    p.setSt(status({ phase: "starting", step: null }));
    expect(p.getByRole("heading", { name: PANEL_TITLE })).toBeInTheDocument();
  });

  it("has a dot a step, the one on marked as the current step", () => {
    const p = mount(status({ step: 2 }));
    const dots = p.getAllByRole("listitem");
    expect(dots).toHaveLength(N);
    expect(p.getByRole("list", { name: "Steps" })).toBeInTheDocument();
    expect(dots.map((d) => d.className)).toEqual(Array.from({ length: N }, (_, i) => `tour-dot ${i < 2 ? "done" : i === 2 ? "now" : "ahead"}`));
    expect(dots[2]).toHaveAttribute("aria-current", "step");
    expect(dots[1]).not.toHaveAttribute("aria-current");
    expect(dots[0]).toHaveAttribute("aria-label", `${TOUR.steps[0]!.title}, done`);
    expect(dots[2]).toHaveAttribute("aria-label", `${TOUR.steps[2]!.title}, on now`);
    expect(dots[3]).toHaveAttribute("aria-label", `${TOUR.steps[3]!.title}, to come`);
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
