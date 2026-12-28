import { describe, expect, it } from "vitest";
import { plainly } from "./notes";
import { SHARING_REFUSED } from "./view";

/** Plan 28, F21. */
describe("a note about something wrong", () => {
  const cut = (text: string) => {
    const { plain, why } = plainly(text);
    return why ? [plain, why] : [plain];
  };

  it("says the plain sentence first, and why after it", () => {
    expect(cut("Couldn't open his log: his folder can't be made: Access is denied. (os error 5)")).toEqual(
      ["Couldn't open his log:", "his folder can't be made: Access is denied. (os error 5)"],
    );
    expect(cut("Not working: he couldn't have Ctrl+Alt+F (another app may hold it). Pick another.")).toEqual(
      ["Not working:", "he couldn't have Ctrl+Alt+F (another app may hold it). Pick another."],
    );
    expect(cut("Working on Ctrl+Alt+A: Ctrl+Alt+Q couldn't be used. Pick another, or press Default.")).toEqual(
      ["Working on Ctrl+Alt+A: Ctrl+Alt+Q couldn't be used.", "Pick another, or press Default."],
    );
    expect(cut("Is there a speaker? “Yes.” Then turn it on.")).toEqual(["Is there a speaker?", "“Yes.” Then turn it on."]);
  });

  it("cuts nothing that is one sentence, or no sentence at all", () => {
    for (const whole of [
      "", "He isn't running.", "No.", "Discord said no", "Google asks for these: Gmail, Drive and Calendar",
      "C:\\his\\fritz.vrm isn't a model of version 1.0 or later.", "He needs a file (e.g. one from VRoid) for that.",
      "Something at http://127.0.0.1:8001 answers",
    ]) expect(cut(whole), whole).toEqual([whole]);
  });

  it("changes no word", () => {
    for (const text of [SHARING_REFUSED, "It broke.  Twice.", "Couldn't: why"]) {
      const { plain, why } = plainly(text);
      expect([plain, why].join(" ").replace(/\s+/g, " ")).toBe(text.replace(/\s+/g, " "));
      expect(why, text).not.toBe("");
    }
  });
});
