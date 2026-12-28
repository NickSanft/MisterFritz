import { describe, expect, it, onTestFinished, vi } from "vitest";
import { createSignal } from "solid-js";
import { fireEvent, render, within } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import { SCENES, THEMES, parseTheme, wornTheme, type Moments, type Scene, type Theme } from "../../shared/settings";
import { wearTheme } from "../wear";
import { HOLD_MAX_MS, HOLD_MS, LONGER } from "../../shared/motion";
import * as looks from "../looks";
import { Appearance, ZOOM_WAIT_MS, momentsLine, motionLine, sceneLine, themeLine, wordsLine } from "./Appearance";

const DEFAULTS: Theme = parseTheme(fixture.themeDefaults)!;
const theme = (more: Partial<Theme> = {}): Theme => ({ ...DEFAULTS, ...more });

function mount(t: Theme | null, lessMotion = false, wallpaper: boolean | null = t ? true : null, windowsLight = false, scene: Scene = "study", moments: Moments = "all") {
  const set = vi.fn();
  const view = render(() => <Appearance theme={t} wallpaper={wallpaper} scene={wallpaper === null ? null : scene} moments={wallpaper === null ? null : moments} visitor lessMotion={lessMotion} windowsLight={windowsLight} set={set} />);
  return { view, set };
}

/** The checked option of the radio group named `name`. */
function picked(view: ReturnType<typeof render>, name: string): string | null {
  const group = view.getByRole("radiogroup", { name });
  const on = within(group).getAllByRole("radio").filter((r) => r.getAttribute("aria-checked") === "true");
  expect(on.length, name).toBeLessThanOrEqual(1);
  return on[0]?.textContent ?? null;
}

describe("Settings › Appearance", () => {
  it("is the section FRITZ_SHOW_SETTINGS=appearance opens, under its sigil", () => {
    const { view } = mount(DEFAULTS);
    const section = view.container.querySelector("section#appearance");
    expect(section).not.toBeNull();
    expect(fixture.controlSections).toContain(section!.id);
    expect(section!.querySelector("svg.section-sigil")).not.toBeNull();
  });

  it("shows where the theme stands, the defaults first", () => {
    const { view } = mount(DEFAULTS);
    expect(picked(view, "Theme")).toBe("Dark");
    expect(picked(view, "Colour mood")).toBe("Ink + candle");
    expect(picked(view, "Accent")).toBe("Brand");
    expect(picked(view, "Motion")).toBe("Ambient");
    expect(picked(view, "His words stay")).toBe("Briefly");
    expect(view.getByRole("switch", { name: "Parchment grain" })).toHaveAttribute("aria-checked", "true");
    expect(view.getByRole("switch", { name: "Keep his motion when Windows asks for less" }))
      .toHaveAttribute("aria-checked", "false");
    view.unmount();
    const other = mount(theme({ theme: "light", mood: "midnight", accent: "ember", motion: 1, grain: false, motionUser: true }));
    expect(picked(other.view, "Theme")).toBe("Light");
    expect(picked(other.view, "Colour mood")).toBe("Midnight");
    expect(picked(other.view, "Accent")).toBe("Ember");
    expect(picked(other.view, "Motion")).toBe("Rich");
    expect(picked(other.view, "His words stay")).toBe("Briefly");
    expect(other.view.getByRole("switch", { name: "Parchment grain" })).toHaveAttribute("aria-checked", "false");
    expect(other.view.getByRole("switch", { name: "Keep his motion when Windows asks for less" }))
      .toHaveAttribute("aria-checked", "true");
  });

  it("offers every theme the settings take, and says which Windows has for one left to it", () => {
    const { view, set } = mount(DEFAULTS, false, true, true);
    const group = view.getByRole("radiogroup", { name: "Theme" });
    const radios = within(group).getAllByRole("radio");
    expect(radios.map((r) => r.textContent)).toEqual(["Dark", "Light", "Same as Windows"]);
    const line = () => group.closest(".row")!.querySelector(".row-desc")!.textContent;
    expect(line()).toBe("Light, for a bright room.");
    fireEvent.click(radios[2]);
    fireEvent.click(radios[1]);
    expect(set.mock.calls).toEqual([["theme.theme", "system"], ["theme.theme", "light"]]);
    expect(THEMES).toEqual(["dark", "light", "system"]);
    view.unmount();
    for (const light of [true, false]) {
      const m = mount(theme({ theme: "system" }), false, true, light);
      expect(picked(m.view, "Theme")).toBe("Same as Windows");
      expect(m.view.getByText(`As Windows has its apps: ${light ? "light" : "dark"}, just now.`)).toBeInTheDocument();
      m.view.unmount();
    }
    expect(themeLine(null, true)).toBe("Light, for a bright room.");
  });

  it("shows and sets the study scene behind the icons, on by default", () => {
    const on = mount(DEFAULTS);
    const sw = on.view.getByRole("switch", { name: "Study scene behind the icons" });
    expect(sw).toHaveAttribute("aria-checked", "true");
    expect(sw.closest(".row")!.textContent).toContain("in place of your wallpaper");
    fireEvent.click(sw);
    expect(on.set).toHaveBeenCalledWith("wallpaper.on", false);
    on.view.unmount();
    const off = mount(DEFAULTS, false, false);
    const offSw = off.view.getByRole("switch", { name: "Study scene behind the icons" });
    expect(offSw).toHaveAttribute("aria-checked", "false");
    fireEvent.click(offSw);
    expect(off.set).toHaveBeenCalledWith("wallpaper.on", true);
    off.view.unmount();
    // The theme known, the switch not yet: it waits.
    const waiting = mount(DEFAULTS, false, null);
    const w = waiting.view.getByRole("switch", { name: "Study scene behind the icons" });
    expect(w).toBeDisabled();
    fireEvent.click(w);
    expect(waiting.set).not.toHaveBeenCalled();
  });

  it("has the study's rare moments, with the visitor's own switch, while the study is the scene", () => {
    const asked = (view: ReturnType<typeof render>) => [view.queryByRole("radiogroup", { name: "Rare moments" }), view.queryByRole("switch", { name: "The visitor" })].map((e) => e !== null);
    for (const [moments, label, press] of [["all", "All", "Still only"], ["still", "Still only", "None"], ["none", "None", "All"]] as const) {
      const { view, set } = mount(DEFAULTS, false, true, false, "study", moments);
      expect(picked(view, "Rare moments")).toBe(label);
      expect(view.getByRole("radiogroup", { name: "Rare moments" }).closest(".row")).toHaveTextContent(momentsLine(moments));
      expect(asked(view), moments).toEqual([true, moments === "all"]);
      fireEvent.click(view.getByRole("radio", { name: press }));
      expect(set.mock.calls).toEqual([["wallpaper.moments", press === "Still only" ? "still" : press.toLowerCase()]]);
      view.unmount();
    }
    const { view, set } = mount(DEFAULTS);
    const visitor = view.getByRole("switch", { name: "The visitor" });
    expect(visitor.closest(".row")).toHaveTextContent("on a night with no moon, about once a month");
    fireEvent.click(visitor);
    expect(set.mock.calls).toEqual([["wallpaper.visitor", false]]);
    view.unmount();
    // They are outside the study's window, and nowhere else.
    for (const off of [mount(DEFAULTS, false, true, false, "quiet"), mount(DEFAULTS, false, false), mount(null)]) {
      expect(asked(off.view)).toEqual([false, false]);
      off.view.unmount();
    }
  });

  it("shows and sets which of the scenes it is, and says what that one is", () => {
    const names = { study: "His study", quiet: "Quiet", orrery: "Orrery" } as const;
    expect(new Set(SCENES.map(sceneLine)).size).toBe(3);
    for (const [scene, to] of [["study", "quiet"], ["quiet", "orrery"], ["orrery", "study"]] as const) {
      const [label, other] = [names[scene], names[to]];
      const { view, set } = mount(DEFAULTS, false, true, false, scene);
      expect(picked(view, "Which scene")).toBe(label);
      expect(view.getByRole("radiogroup", { name: "Which scene" }).closest(".row")).toHaveTextContent(sceneLine(scene));
      fireEvent.click(view.getByRole("radio", { name: other }));
      expect(set.mock.calls).toEqual([["wallpaper.scene", to]]);
      view.unmount();
    }
    // The owner's wallpaper is there: neither is, to choose between.
    const off = mount(DEFAULTS, false, false);
    expect(picked(off.view, "Which scene")).toBe("His study");
    expect(off.view.getByRole("radio", { name: "Quiet" })).toBeDisabled();
  });

  /** Plan 28, F17: what each picture shows is what picking it brings. */
  it("has a picture for each colour and scene, wearing what the rest of the look is", () => {
    const draw = vi.spyOn(looks, "drawBehind").mockImplementation(() => {});
    vi.stubGlobal("IntersectionObserver", class {
      constructor(private readonly cb: (e: { isIntersecting: boolean }[]) => void) {}
      observe() {
        this.cb([{ isIntersecting: true }]);
      }
      disconnect() {}
    });
    onTestFinished(() => {
      vi.unstubAllGlobals();
      draw.mockRestore();
    });
    // Left to Windows, which has light.
    const { view } = mount(theme({ theme: "system", mood: "dusk", accent: "ember" }), false, true, true);
    const drawn = (name: string) =>
      within(view.getByRole("radiogroup", { name })).getAllByRole("radio").map((r) => {
        const call = draw.mock.calls.find(([canvas]) => r.contains(canvas));
        return [r.textContent, call?.[1], call?.[2]];
      });
    const look = (more: object) => ({ theme: "light", mood: "dusk", accent: "ember", ...more });
    expect(drawn("Colour mood")).toEqual([
      ["Ink + candle", "quiet", look({ mood: "ink" })],
      ["Dusk violet", "quiet", look({ mood: "dusk" })],
      ["Midnight", "quiet", look({ mood: "midnight" })],
    ]);
    expect(drawn("Accent")).toEqual([
      ["Brand", "circle", look({ accent: "brand" })],
      ["Abyssal", "circle", look({ accent: "abyssal" })],
      ["Ember", "circle", look({ accent: "ember" })],
    ]);
    expect(drawn("Which scene")).toEqual([["His study", "study", look({})], ["Quiet", "quiet", look({})], ["Orrery", "orrery", look({})]]);
  });

  it("shows motion at the level the windows snap it to", () => {
    const label = { functional: "Functional", ambient: "Ambient", rich: "Rich" } as const;
    for (const [m, level] of fixture.motionSnap as [number, keyof typeof label][]) {
      const { view } = mount(theme({ motion: m }));
      expect(picked(view, "Motion"), String(m)).toBe(label[level]);
      view.unmount();
    }
  });

  it("sets what each pick names, motion as its level's own value", () => {
    const { view, set } = mount(theme({ motion: 0 }));
    fireEvent.click(view.getByRole("radio", { name: "Light" }));
    fireEvent.click(view.getByRole("radio", { name: "Midnight" }));
    fireEvent.click(view.getByRole("radio", { name: "Dusk violet" }));
    fireEvent.click(view.getByRole("radio", { name: "Ember" }));
    fireEvent.click(view.getByRole("radio", { name: "Abyssal" }));
    fireEvent.click(view.getByRole("radio", { name: "Ambient" }));
    fireEvent.click(view.getByRole("radio", { name: "Rich" }));
    fireEvent.click(view.getByRole("radio", { name: "Functional" }));
    fireEvent.click(view.getByRole("switch", { name: "Keep his motion when Windows asks for less" }));
    fireEvent.click(view.getByRole("radio", { name: "Until I clear them" }));
    fireEvent.click(view.getByRole("radio", { name: "Longer" }));
    fireEvent.click(view.getByRole("radio", { name: "130%" }));
    fireEvent.click(view.getByRole("radio", { name: "115%" }));
    fireEvent.click(view.getByRole("switch", { name: "Parchment grain" }));
    expect(set.mock.calls).toEqual([
      ["theme.theme", "light"],
      ["theme.mood", "midnight"],
      ["theme.mood", "dusk"],
      ["theme.accent", "ember"],
      ["theme.accent", "abyssal"],
      ["theme.motion", fixture.motionLevels.ambient],
      ["theme.motion", fixture.motionLevels.rich],
      ["theme.motion", fixture.motionLevels.functional],
      ["theme.motionUser", true],
      ["theme.wordsStay", "untilCleared"],
      ["theme.wordsStay", "longer"],
      ["theme.textSize", "130"],
      ["theme.textSize", "115"],
      ["theme.grain", false],
    ]);
  });

  it("keeps the Text size row in view as the window it zooms changes size, and only then", () => {
    vi.useFakeTimers();
    onTestFinished(() => void vi.useRealTimers());
    const { view } = mount(DEFAULTS);
    expect(picked(view, "Text size")).toBe("100%");
    expect(picked(mount(theme({ textSize: "115" })).view, "Text size")).toBe("115%");
    const row = view.getByRole("radiogroup", { name: "Text size" }).closest(".row")!;
    const seen = vi.fn();
    row.scrollIntoView = seen;
    const resized = () => window.dispatchEvent(new Event("resize"));
    const pick = (name: string) => {
      const radio = view.getByRole("radio", { name });
      radio.focus();
      fireEvent.click(radio);
    };
    // The one it has already zooms nothing.
    pick("100%");
    resized();
    expect(seen).not.toHaveBeenCalled();
    // Two in a row: after each of their zooms, once each.
    pick("115%");
    pick("130%");
    expect(seen).not.toHaveBeenCalled();
    resized();
    resized();
    expect(seen.mock.calls).toEqual([[{ block: "nearest" }], [{ block: "nearest" }]]);
    // A size the owner gives the window later moves nothing.
    vi.advanceTimersByTime(ZOOM_WAIT_MS);
    resized();
    expect(seen).toHaveBeenCalledTimes(2);
  });

  it("shows what the settings say, not what was clicked", () => {
    const set = vi.fn();
    const [t, setT] = createSignal<Theme>(DEFAULTS);
    const view = render(() => <Appearance theme={t()} wallpaper={true} scene="study" moments="all" visitor={false} lessMotion={false} windowsLight={false} set={set} />);
    fireEvent.click(view.getByRole("radio", { name: "Midnight" }));
    expect(set).toHaveBeenCalledWith("theme.mood", "midnight");
    expect(picked(view, "Colour mood")).toBe("Ink + candle");
    // The shell's settings:changed, from here or the tray.
    setT(theme({ mood: "midnight" }));
    expect(picked(view, "Colour mood")).toBe("Midnight");
  });

  it("waits for the settings before it changes anything", () => {
    const { view, set } = mount(null);
    for (const r of view.getAllByRole("radio")) {
      expect(r).toBeDisabled();
      fireEvent.click(r);
    }
    for (const s of view.getAllByRole("switch")) {
      expect(s).toBeDisabled();
      fireEvent.click(s);
    }
    expect(set).not.toHaveBeenCalled();
  });

  it("says when Windows has him keeping still, and when keeping his motion lifts it", () => {
    const motionRow = (v: ReturnType<typeof render>) =>
      v.getByRole("radiogroup", { name: "Motion" }).closest(".row")!.textContent!;
    const held = mount(theme({ motion: 1 }), true);
    expect(motionRow(held.view)).toContain("Windows is asking for less motion, so");
    expect(held.view.container.textContent).toContain("Windows is asking for less motion right now.");
    held.view.unmount();
    const kept = mount(theme({ motion: 1, motionUser: true }), true);
    expect(motionRow(kept.view)).toContain("He sways freely.");
    kept.view.unmount();
    const free = mount(theme({ motion: 1 }), false);
    expect(motionRow(free.view)).toContain("He sways freely.");
    expect(free.view.container.textContent).not.toContain("right now");
  });

  /** His words stay (plan 22, R14): each choice as the settings say it,
   * and what it does, in the bubble's own numbers. */
  it("shows how long his words stay, and says what each choice does", () => {
    const row = (v: ReturnType<typeof render>) => v.getByRole("radiogroup", { name: "His words stay" }).closest(".row")!.textContent!;
    for (const [stay, label] of [["briefly", "Briefly"], ["longer", "Longer"], ["untilCleared", "Until I clear them"]] as const) {
      const { view } = mount(theme({ wordsStay: stay }));
      expect(picked(view, "His words stay")).toBe(label);
      expect(row(view)).toContain(wordsLine(stay));
      view.unmount();
    }
    expect(wordsLine("briefly")).toContain(`${HOLD_MS / 1000} to ${HOLD_MAX_MS / 1000} seconds`);
    expect(wordsLine("longer")).toContain(`${(HOLD_MS * LONGER) / 1000} seconds to a minute and a half`);
    expect(HOLD_MAX_MS * LONGER).toBe(90_000);
    expect(wordsLine("longer")).toMatch(/^Three times/);
    expect(LONGER).toBe(3);
    expect(wordsLine("untilCleared")).toContain("Never mind");
    expect(wordsLine("untilCleared")).toContain("A reminder still comes.");
    // Before the settings: Briefly, waiting.
    const none = mount(null);
    expect(row(none.view)).toContain(wordsLine("briefly"));
  });

  it("says what each level does", () => {
    expect(motionLine(theme({ motion: 0 }), false)).toContain("only blinks and breathes");
    expect(motionLine(theme({ motion: 0.6 }), false)).toBe("He sways a little.");
    expect(motionLine(theme({ motion: 1 }), false)).toBe("He sways freely.");
    expect(motionLine(theme({ motion: 0.6 }), true)).toContain("Windows is asking");
    expect(motionLine(theme({ motion: 0.6, motionUser: true }), true)).toBe("He sways a little.");
    expect(motionLine(null, true)).toBe("He sways a little.");
  });
});

describe("the theme on the control window", () => {
  it("puts the grain on this window only while the setting is on", () => {
    wearTheme(document, wornTheme(theme({ grain: true }), false), false);
    expect(document.body.classList.contains("grain")).toBe(true);
    expect(document.documentElement.getAttribute("data-mood")).toBe("ink");
    wearTheme(document, wornTheme(theme({ grain: false, mood: "midnight" }), false), false);
    expect(document.body.classList.contains("grain")).toBe(false);
    expect(document.documentElement.getAttribute("data-mood")).toBe("midnight");
  });

  it("takes the shared attributes, reduced motion included", () => {
    wearTheme(document, wornTheme(theme({ motion: 1 }), false), true);
    expect(document.documentElement.getAttribute("data-motion")).toBe("functional");
    wearTheme(document, wornTheme(theme({ motion: 1, motionUser: true }), false), true);
    expect(document.documentElement.getAttribute("data-motion")).toBe("rich");
    expect(document.documentElement.style.getPropertyValue("--motion")).toBe("");
  });
});
