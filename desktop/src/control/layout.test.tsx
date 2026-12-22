/** The page's shape: a section's Advanced, closed until it is opened and
 * then left as it was (plan 22, R21). */
import { fireEvent, render, waitFor } from "@solidjs/testing-library";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { SectionId } from "./api";
import { Advanced, ADVANCED_KEY, Row } from "./layout";

const kept = (): unknown => JSON.parse(localStorage.getItem(ADVANCED_KEY) ?? "null");

function fold(id: SectionId = "brain") {
  const view = render(() => (
    <Advanced id={id}>
      <Row title="Who he is to it" />
    </Advanced>
  ));
  const details = view.container.querySelector("details")!;
  return { view, details, summary: details.querySelector("summary")! };
}

beforeEach(() => localStorage.clear());
afterEach(() => vi.restoreAllMocks());

describe("a section's Advanced", () => {
  it("is closed at first, named for its section, with its rows in it", () => {
    const { details, summary, view } = fold();
    expect(details.open).toBe(false);
    expect(summary).toHaveTextContent(/^Advanced$/);
    expect(summary).toHaveAccessibleName("Advanced, Brain");
    expect(view.getByText("Who he is to it").closest("details")).toBe(details);
  });

  it("is left as it was: open the next time, and closed again once closed", async () => {
    const first = fold();
    fireEvent.click(first.summary);
    await waitFor(() => expect(kept()).toEqual(["brain"]));
    first.view.unmount();
    const other = fold("model");
    expect(other.details.open, "each section's is its own").toBe(false);
    fireEvent.click(other.summary);
    await waitFor(() => expect(kept()).toEqual(["brain", "model"]));
    other.view.unmount();
    const again = fold();
    expect(again.details.open).toBe(true);
    // It says it opened as it is drawn, too: kept once all the same.
    await new Promise((r) => setTimeout(r, 0));
    expect((kept() as string[]).sort()).toEqual(["brain", "model"]);
    fireEvent.click(again.summary);
    await waitFor(() => expect(kept()).toEqual(["model"]));
    again.view.unmount();
    expect(fold().details.open).toBe(false);
  });

  it("opens all the same where nothing can be kept, or what was kept isn't a list", async () => {
    for (const not of ["{", "7", "null", '"brain"', '{"brain":true}']) {
      localStorage.setItem(ADVANCED_KEY, not);
      const { view, details } = fold();
      expect(details.open, not).toBe(false);
      view.unmount();
    }
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("no storage");
    });
    const set = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("no storage");
    });
    const { details, summary } = fold();
    expect(details.open).toBe(false);
    fireEvent.click(summary);
    await waitFor(() => expect(set).toHaveBeenCalled());
    expect(details.open).toBe(true);
  });
});
