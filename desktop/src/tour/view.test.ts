/**
 * The tour's panel (plans/20-demo-tour.md, T3): its captions, dots, labels
 * and keys.
 */
import { describe, expect, it } from "vitest";
import { TOUR, WHYS, type TourStep } from "../shared/tour";
import { KEYS, MARK_JOIN, PLACE_JOIN, captionOf, dots, keyPress, nextLabel, pauseLabel, stepLabel, type PanelKey } from "./view";

const step = (id: string): TourStep => TOUR.steps.find((s) => s.id === id)!;
const key = (k: string, more: Partial<PanelKey> = {}): PanelKey => ({ key: k, ctrlKey: false, altKey: false, metaKey: false, repeat: false, onControl: false, ...more });

describe("a step's caption", () => {
  it("is its own where it has one", () => {
    for (const s of TOUR.steps.filter((s) => s.caption !== null)) expect(captionOf(s), s.id).toBe(s.caption);
  });

  it("is its places' names where it has none, in their order", () => {
    expect(captionOf(step("elsewhere"))).toBe(["Discord", "The web chat", "Guild Wars 2", "Google"].join(PLACE_JOIN));
    expect(captionOf({ ...step("elsewhere"), places: ["gw2", "nowhere", "web"] })).toBe(`Guild Wars 2${PLACE_JOIN}The web chat`);
  });

  it("is none for a step with neither", () => {
    expect(captionOf({ ...step("moods"), caption: null })).toBeNull();
    // The study's cards are captioned one by one with its ring (T4).
    expect(captionOf(step("study"))).toBeNull();
    expect(captionOf({ ...step("elsewhere"), places: [] })).toBeNull();
    expect(captionOf({ ...step("elsewhere"), placeNames: { discord: "" } })).toBeNull();
  });

  it("marks each place on or in Settings where Fritz knows", () => {
    const elsewhere = step("elsewhere");
    const marked = (placesOn: readonly string[] | null) => captionOf(elsewhere, { card: null, fallback: null, placesOn });
    expect(marked(["discord", "gw2"])).toBe(
      [`Discord${MARK_JOIN}on`, `The web chat${MARK_JOIN}in Settings`, `Guild Wars 2${MARK_JOIN}on`, `Google${MARK_JOIN}in Settings`].join(PLACE_JOIN),
    );
    expect(marked([])).toBe(["Discord", "The web chat", "Guild Wars 2", "Google"].map((n) => `${n}${MARK_JOIN}in Settings`).join(PLACE_JOIN));
    // Not known: named alone; and alone where the script has no marks.
    expect(marked(null)).toBe(["Discord", "The web chat", "Guild Wars 2", "Google"].join(PLACE_JOIN));
    expect(captionOf({ ...elsewhere, placeMarks: undefined }, { card: null, fallback: null, placesOn: ["gw2"] })).toBe(
      ["Discord", "The web chat", "Guild Wars 2", "Google"].join(PLACE_JOIN),
    );
  });

  it("fits the panel, whatever it shows: three lines of it at most", () => {
    // About 48 of its characters to a line, 328 px over a 13 px character.
    const all = TOUR.steps.flatMap((s) => [
      captionOf(s),
      ...WHYS.map((fallback) => captionOf(s, { card: null, fallback })),
      captionOf(s, { card: null, fallback: null, placesOn: [] }),
      ...(s.cards ?? []).map((card) => captionOf(s, { card, fallback: null })),
    ]);
    for (const c of all) if (c !== null) expect(c.length, c).toBeLessThanOrEqual(140);
  });

  it("is the study's card's own as it is rung, and none between", () => {
    const study = step("study");
    for (const card of study.cards!) {
      expect(captionOf(study, { card, fallback: null }), card).toBe(study.cardCaptions![card]);
    }
    expect(captionOf(study, { card: null, fallback: null })).toBeNull();
    // A card it has no line for: its own caption, if any.
    expect(captionOf(study, { card: "nowhere", fallback: null })).toBeNull();
    expect(captionOf(step("hop"), { card: "desk", fallback: null })).toBe(step("hop").caption);
  });

  it("says why a step can't be shown, if it has a line for that", () => {
    const lines = { study: step("study").fallbackCaptions!, hop: step("hop").fallbackCaptions! };
    expect(captionOf(step("study"), { card: null, fallback: "covered" })).toBe(lines.study.covered);
    expect(captionOf(step("study"), { card: "clock", fallback: "off" })).toBe(lines.study.off);
    expect(captionOf(step("study"), { card: null, fallback: "room" }), "none of its own").toBe(lines.study.other);
    for (const why of WHYS) expect(captionOf(step("hop"), { card: null, fallback: why }), why).toBe(lines.hop[why]);
    // Without one, as if it could be.
    expect(captionOf(step("talk"), { card: null, fallback: "covered" })).toBe(step("talk").caption);
    expect(captionOf({ ...step("hop"), fallbackCaptions: { other: "" } }, { card: null, fallback: "covered" })).toBe(step("hop").caption);
  });
});

describe("where it stands", () => {
  it("names the step, and Next is Finish on the last", () => {
    const n = TOUR.steps.length;
    expect(stepLabel(0)).toBe(`Step 1 of ${n}`);
    expect(stepLabel(n - 1)).toBe(`Step ${n} of ${n}`);
    expect(stepLabel(2, 5)).toBe("Step 3 of 5");
    expect(nextLabel(0)).toBe("Next");
    expect(nextLabel(n - 2)).toBe("Next");
    expect(nextLabel(n - 1)).toBe("Finish");
    expect(nextLabel(3, 4)).toBe("Finish");
    expect(pauseLabel(false)).toBe("Pause");
    expect(pauseLabel(true)).toBe("Go on");
  });

  it("has a dot a step: done, on, or to come", () => {
    expect(dots(2, 5)).toEqual(["done", "done", "now", "ahead", "ahead"]);
    expect(dots(0, 3)).toEqual(["now", "ahead", "ahead"]);
    expect(dots(2, 3)).toEqual(["done", "done", "now"]);
    expect(dots(null, 3)).toEqual(["ahead", "ahead", "ahead"]);
    expect(dots(0)).toHaveLength(TOUR.steps.length);
    expect(dots(1, 0)).toEqual([]);
  });
});

describe("its keys", () => {
  it("move it on, back, hold it and stop it", () => {
    expect(keyPress(key("ArrowRight"), false)).toBe("next");
    expect(keyPress(key("Enter"), false)).toBe("next");
    expect(keyPress(key("ArrowLeft"), false)).toBe("back");
    expect(keyPress(key("Escape"), false)).toBe("stop");
    expect(keyPress(key(" "), false)).toBe("pause");
    expect(keyPress(key(" "), true)).toBe("resume");
    expect(keyPress(key("Spacebar"), true)).toBe("resume");
    // Held: the press that began it is all.
    expect(keyPress(key("ArrowRight", { repeat: true }), false)).toBeNull();
  });

  it("leave Enter and Space to its own buttons, and the arrows and Esc never", () => {
    expect(keyPress(key("Enter", { onControl: true }), false)).toBeNull();
    expect(keyPress(key(" ", { onControl: true }), false)).toBeNull();
    expect(keyPress(key("ArrowRight", { onControl: true }), false)).toBe("next");
    expect(keyPress(key("ArrowLeft", { onControl: true }), false)).toBe("back");
    expect(keyPress(key("Escape", { onControl: true }), false)).toBe("stop");
  });

  it("are not themselves with Ctrl, Alt or the Windows key, and nothing else is one", () => {
    for (const mod of ["ctrlKey", "altKey", "metaKey"] as const) {
      expect(keyPress(key("ArrowRight", { [mod]: true }), false), mod).toBeNull();
      expect(keyPress(key("Escape", { [mod]: true }), false), mod).toBeNull();
    }
    // Each button's key, as it is drawn on it, does what the button does.
    expect(Object.entries(KEYS).map(([does, k]) => [does, keyPress(key(k.told === "Space" ? " " : k.told), false)])).toEqual(
      ["back", "pause", "next", "stop"].map((does) => [does, does]),
    );
    expect(Object.values(KEYS).map((k) => k.drawn)).toEqual(["←", "Space", "→", "Esc"]);
    // Shift changes nothing.
    expect(keyPress({ ...key("ArrowLeft"), shiftKey: true } as PanelKey, false)).toBe("back");
    for (const other of ["a", "Tab", "ArrowUp", "ArrowDown", "Backspace", "F5"]) expect(keyPress(key(other), false), other).toBeNull();
  });
});
