import { render } from "@solidjs/testing-library";
import { createSignal } from "solid-js";
import { describe, expect, it } from "vitest";
import { HERE_STEPS, WIZARD_STEPS, stepsWith, type WizardStep } from "./firstRun";
import { LOOKS, contrast, token } from "../shared/testContrast";
import { STEP_MARKS, StepRing, markAt } from "./StepRing";

const RUNS = [WIZARD_STEPS, stepsWith(true, false), HERE_STEPS] as const;

function mount(steps: readonly WizardStep[], current: WizardStep, been: readonly WizardStep[]) {
  const [closing, setClosing] = createSignal(false);
  const [done, setDone] = createSignal(been);
  const view = render(() => <StepRing steps={steps} current={current} done={(s) => done().includes(s)} closing={closing()} />);
  const lit = (part: string) => [...view.container.querySelectorAll(part)].map((el) => el.classList.contains("is-lit"));
  return { view, setClosing, setDone, lit };
}

describe("the first run's circle", () => {
  it("has a mark for each step there is, from the top round, evenly and whole on it", () => {
    for (const steps of RUNS) {
      const { view } = mount(steps, "brain", []);
      const side = Number(view.container.querySelector("svg")!.getAttribute("viewBox")!.split(" ")[2]);
      const marks = [...view.container.querySelectorAll(".ring-mark")];
      expect(marks).toHaveLength(steps.length);
      const r = Number(marks[0]!.querySelector("circle")!.getAttribute("r"));
      const placed = steps.map((_, i) => markAt(i, steps.length));
      expect(marks.map((m) => m.getAttribute("transform"))).toEqual(placed.map(([x, y]) => `translate(${x.toFixed(2)} ${y.toFixed(2)})`));
      expect(placed[0]![0], "the first at the top").toBeCloseTo(side / 2);
      expect(placed[1]![0], "and on round to the right").toBeGreaterThan(side / 2);
      const far = placed.map((p, i) => Math.hypot(p[0] - placed.at(i - 1)![0], p[1] - placed.at(i - 1)![1]));
      for (const d of far) expect(d).toBeCloseTo(far[0]!);
      expect(far[0], "no two touch").toBeGreaterThan(2 * r + 8);
      for (const [x, y] of placed) {
        for (const v of [x, y]) {
          expect(v - r).toBeGreaterThan(0);
          expect(v + r).toBeLessThan(side);
        }
      }
      view.unmount();
    }
  });

  it("lights a step's mark, its way on and its thread to him once it is done, and no other", () => {
    const { view, setDone, lit } = mount(WIZARD_STEPS, "look", ["brain"]);
    for (const part of [".ring-mark", ".ring-arc", ".ring-thread"]) expect(lit(part), part).toEqual([true, false, false, false]);
    expect([...view.container.querySelectorAll(".ring-mark")].map((m) => m.classList.contains("is-current"))).toEqual([false, true, false, false]);
    setDone(["brain", "look", "keys"]);
    expect(lit(".ring-mark")).toEqual([true, true, true, false]);
  });

  it("closes as he is summoned, whatever was left undone, and opens again if he wasn't", () => {
    const { view, setClosing, lit } = mount(WIZARD_STEPS, "ready", ["brain", "keys"]);
    setClosing(true);
    expect(view.container.querySelector(".step-ring")).toHaveClass("is-closing");
    for (const part of [".ring-mark", ".ring-arc", ".ring-thread"]) expect(lit(part), part).toEqual([true, true, true, true]);
    expect(view.container.querySelector(".is-current")).toBeNull();
    // The one that closes it: from the last mark to the first.
    const last = view.container.querySelectorAll(".ring-arc.is-last");
    expect(last).toHaveLength(1);
    expect(last[0]!.getAttribute("d")!.endsWith(markAt(0, 4).map((v) => v.toFixed(2)).join(" "))).toBe(true);
    setClosing(false);
    expect(lit(".ring-mark")).toEqual([true, false, true, false]);
  });

  it("is to look at only: no screen reader is told, and nothing in it is pressed", () => {
    const { view } = mount(HERE_STEPS, "you", []);
    expect(view.container.querySelector(".step-ring")).toHaveAttribute("aria-hidden", "true");
    expect(view.container.querySelectorAll("button, a, [tabindex]")).toHaveLength(0);
  });

  it("has a mark of its own for every step, seen in every look", () => {
    expect(new Set(HERE_STEPS.map((s) => STEP_MARKS[s])).size).toBe(HERE_STEPS.length);
    for (const [name, selectors] of Object.entries(LOOKS)) {
      const t = (n: string) => token(n, selectors);
      expect(contrast(t("--accent-ink"), t("--surface-1")), name).toBeGreaterThanOrEqual(3);
      expect(contrast(t("--text-mid"), t("--surface-2")), name).toBeGreaterThanOrEqual(3);
    }
  });
});
