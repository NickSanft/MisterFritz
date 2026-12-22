/**
 * The signs over his head are the Sigil set's (DivoraVoice's `muted`, and
 * Fritz's own `unlinked` and `quiet`), drawn as DOM on his page, which has no Solid:
 * mark for mark the Sigil's own.
 */
import { describe, expect, it } from "vitest";
import { render } from "@solidjs/testing-library";
import { Sigil } from "../divora/sigils/Sigil";
import { mutedSigil, quietSigil, unlinkedSigil } from "./BubbleView";

describe("the signs' sigils", () => {
  it.each([["muted", mutedSigil], ["unlinked", unlinkedSigil], ["quiet", quietSigil]] as const)("%s is the Sigil set's, mark for mark", (name, drawn) => {
    const { container } = render(() => <Sigil name={name} size={16} />);
    const theirs = container.querySelector("svg")!;
    const ours = drawn(document, 16);
    expect(ours.querySelector("g")!.outerHTML).toBe(theirs.querySelector("g")!.outerHTML);
    for (const attr of ["width", "height", "viewBox", "aria-hidden"]) {
      expect(ours.getAttribute(attr), attr).toBe(theirs.getAttribute(attr));
    }
    expect(ours.namespaceURI).toBe("http://www.w3.org/2000/svg");
  });
});
