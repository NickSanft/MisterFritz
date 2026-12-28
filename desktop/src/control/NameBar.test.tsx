import { fireEvent, render } from "@solidjs/testing-library";
import { createSignal } from "solid-js";
import { describe, expect, it, vi } from "vitest";
import { LOOKS, contrast, over, token } from "../shared/testContrast";
import { NameBar } from "./NameBar";
import type { Bearing } from "./bearing";

const DUTY: Bearing = { face: { ring: "whole", hidden: false, muted: false }, line: "On duty, on this PC", loud: false, fits: "ask" };
const LOST: Bearing = { face: { ring: "broken", hidden: false, muted: false }, line: "Can't reach his brain", loud: true, fits: "try" };
const TRYING: Bearing = { face: { ring: "dotted", hidden: false, muted: false }, line: "Connecting…", loud: false, fits: null };

function mount(first: Bearing, firstRun = false) {
  const [bearing, setBearing] = createSignal(first);
  const act = vi.fn();
  const view = render(() => <NameBar bearing={bearing()} firstRun={firstRun} act={act} />);
  return { view, act, setBearing, bar: () => view.container.querySelector(".namebar")!, line: () => view.container.querySelector(".namebar-line")?.textContent ?? null };
}

describe("his name bar", () => {
  it("is his face, his name, how he stands and the one thing to do", () => {
    const { view, act, setBearing, bar, line } = mount(DUTY);
    expect(view.getByText("Mister Fritz")).toBeInTheDocument();
    expect(line()).toBe("On duty, on this PC");
    expect(bar()).not.toHaveClass("is-loud");
    fireEvent.click(view.getByRole("button", { name: "Ask him…" }));
    setBearing(LOST);
    expect(bar()).toHaveClass("is-loud");
    expect(view.getAllByRole("button")).toHaveLength(1);
    fireEvent.click(view.getByRole("button", { name: "Try now" }));
    expect(act.mock.calls).toEqual([["ask"], ["try"]]);
  });

  it("keeps its button under the focus while there is nothing to press, and lets it go after", () => {
    const { view, act, setBearing } = mount(LOST);
    const button = view.getByRole("button", { name: "Try now" });
    button.focus();
    fireEvent.click(button);
    setBearing(TRYING);
    expect(view.getByRole("button", { name: "Try now" })).toBe(button);
    expect(button).toHaveFocus();
    expect(button).toHaveAttribute("aria-disabled", "true");
    fireEvent.click(button);
    expect(act).toHaveBeenCalledOnce();
    // As he comes on duty it is the same button, with something else to do.
    setBearing(DUTY);
    expect(view.getByRole("button", { name: "Ask him…" })).toBe(button);
    expect(button).not.toHaveAttribute("aria-disabled");
    setBearing(TRYING);
    button.blur();
    expect(view.queryByRole("button")).toBeNull();
  });

  it("says nothing of trouble in the first run, which has its own word on it", () => {
    const { view, setBearing, bar, line } = mount(LOST, true);
    expect(line()).toBeNull();
    expect(bar()).not.toHaveClass("is-loud");
    expect(view.container.querySelector(".fmark-adrift")).toBeNull();
    setBearing(TRYING);
    expect(line()).toBe("Connecting…");
    setBearing(DUTY);
    expect(line()).toBe("On duty, on this PC");
    expect(view.queryByRole("button")).toBeNull();
  });

  it("can be read while something is wrong, and so can Close under the pointer, in every look", () => {
    for (const [name, selectors] of Object.entries(LOOKS)) {
      const t = (n: string) => token(n, selectors);
      expect(contrast(t("--text-hi"), over(t("--danger-bg"), t("--surface-0"))), name).toBeGreaterThanOrEqual(4.5);
      expect(contrast("#ffffff", t("--danger")), name).toBeGreaterThanOrEqual(3);
    }
  });
});
