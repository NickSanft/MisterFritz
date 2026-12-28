import { describe, expect, it } from "vitest";
import { fireEvent, render } from "@solidjs/testing-library";
import { LEAVES, LEAVES_LINE, LEAVES_REST, LEAVES_TITLE, WhatLeaves } from "./WhatLeaves";

/** Plan 28, F20. That the list is all of it is the brain's test to say
 * (tests/test_what_leaves_this_pc.py): this is that all of it is shown. */
describe("what leaves this PC", () => {
  it("is named whole before it is opened, and told when it is", () => {
    const view = render(() => <WhatLeaves />);
    const fold = view.container.querySelector("details")!;
    expect(fold.open).toBe(false);
    const summary = fold.querySelector("summary")!;
    expect(summary).toHaveTextContent(LEAVES_TITLE);
    expect(LEAVES.length).toBeGreaterThan(9);
    for (const { short } of LEAVES) expect(summary).toHaveTextContent(short);
    expect(LEAVES_LINE).toMatch(/^Only as it is needed: Discord, web searches, .*, and [^,]+\.$/);
    fireEvent.click(summary);
    expect([...fold.querySelectorAll("dt")].map((d) => d.textContent)).toEqual(LEAVES.map((l) => l.title));
    expect([...fold.querySelectorAll("dd")].map((d) => d.textContent)).toEqual(LEAVES.map((l) => l.text));
    expect(fold).toHaveTextContent(LEAVES_REST);
  });
});
