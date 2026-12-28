import { fireEvent, render, within } from "@solidjs/testing-library";
import { readFileSync } from "node:fs";
import path from "node:path";
import { createSignal } from "solid-js";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { WornTheme } from "../shared/settings";
import { LOOKS, token } from "../shared/testContrast";
import * as backdrop from "../wallpaper/backdrop";
import { css } from "../wallpaper/study/pen";
import { DARKS } from "../wallpaper/study/room";
import { stubCanvases, testPen } from "../wallpaper/study/testPen";
import { PictureChoice, Picture } from "./Pictured";
import * as looks from "./looks";
import { drawBehind, tokensOf, type Wearing } from "./looks";
import * as moving from "./moving";

/** The two sheets a look is made of, on the page as main.tsx puts them. */
const SHEETS = ["src/divora/tokens.css", "src/shared/inks.css"].map((f) => readFileSync(path.resolve(f), "utf8"));
beforeEach(() => {
  for (const css of SHEETS) document.head.appendChild(document.createElement("style")).textContent = css;
});
afterEach(() => {
  document.head.innerHTML = "";
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

/** "ink light, ember", as testContrast.ts names its looks. */
const lookNamed = (name: string): Wearing => {
  const [mood, theme, accent] = name.split(/,? /) as [WornTheme["mood"], WornTheme["theme"], WornTheme["accent"]];
  return { theme, mood, accent };
};

describe("a look the window isn't wearing", () => {
  it("is read as the browser would pick it, every one of the eighteen", () => {
    expect(Object.keys(LOOKS)).toHaveLength(18);
    for (const [name, selectors] of Object.entries(LOOKS)) {
      const tokens = tokensOf(lookNamed(name));
      const read = (t: string): string => tokens[t]!.replace(/^var\((--[\w-]+)\)$/, (_, other: string) => read(other));
      for (const t of ["--bg", "--surface-0", "--surface-1", "--surface-2", "--line-strong", "--text-hi", "--text-mid", "--accent-ink", "--accent-fill", "--on-accent", "--mark-ink", "--core-ink", "--card-edge", "--line-glow", "--gold-line"]) {
        expect(read(t), `${t}, ${name}`).toBe(token(t, selectors));
      }
    }
  });

  it("leaves what the page wears as it is, and how much moves to the page", () => {
    const before = document.documentElement.outerHTML.length;
    const tokens = tokensOf({ theme: "light", mood: "midnight", accent: "ember" });
    expect(document.documentElement.outerHTML.length).toBe(before);
    expect(tokens).not.toHaveProperty("--motion");
    expect(Object.keys(tokens).every((t) => t.startsWith("--"))).toBe(true);
  });

  it("follows the sheets, whichever they are", () => {
    document.head.appendChild(document.createElement("style")).textContent = ':root[data-mood="ink"] { --bg: #123456; } :root { --bg: #000001; }';
    expect(tokensOf({ theme: "dark", mood: "ink", accent: "brand" })["--bg"]).toBe("#123456");
    expect(tokensOf({ theme: "dark", mood: "dusk", accent: "brand" })["--bg"]).toBe("#000001");
  });
});

describe("a picture", () => {
  const bg = (view: ReturnType<typeof render>) => view.container.querySelector<HTMLElement>(".look")!.style.getPropertyValue("--bg");

  it("wears its look itself, a new one as it is given it, and says nothing to a reader", () => {
    const [look, setLook] = createSignal<Wearing>({ theme: "dark", mood: "midnight", accent: "brand" });
    const view = render(() => <Picture look={look()} of="quiet" />);
    expect(bg(view)).toBe(token("--bg", LOOKS["midnight dark, brand"]!));
    expect(view.container.querySelector(".look")).toHaveAttribute("aria-hidden", "true");
    setLook({ theme: "light", mood: "midnight", accent: "brand" });
    expect(bg(view)).toBe(token("--bg", LOOKS["midnight light, brand"]!));
  });

  it("is drawn once it is near what shows, once for a look, and again in another", () => {
    const draw = vi.spyOn(looks, "drawBehind").mockImplementation(() => {});
    let near = (_: boolean): void => {};
    let margin = "";
    const left = vi.fn();
    vi.stubGlobal("IntersectionObserver", class {
      constructor(cb: (e: { isIntersecting: boolean }[]) => void, how: { rootMargin: string }) {
        near = (is) => cb([{ isIntersecting: is }]);
        margin = how.rootMargin;
      }
      observe() {}
      disconnect() {
        left();
      }
    });
    const [look, setLook] = createSignal<Wearing>({ theme: "dark", mood: "ink", accent: "ember" });
    const view = render(() => <Picture look={look()} of="study" />);
    near(false);
    expect(draw).not.toHaveBeenCalled();
    expect(margin).toMatch(/^[1-9]\d*px$/);
    near(true);
    expect(draw).toHaveBeenCalledOnce();
    expect(draw.mock.lastCall!.slice(1, 3)).toEqual(["study", { theme: "dark", mood: "ink", accent: "ember" }]);
    expect(left, "it needn't watch any more").toHaveBeenCalled();
    // The same look, as every word of the settings brings it.
    setLook({ theme: "dark", mood: "ink", accent: "ember" });
    expect(draw).toHaveBeenCalledOnce();
    setLook({ theme: "dark", mood: "ink", accent: "abyssal" });
    expect(draw).toHaveBeenCalledTimes(2);
    // It wore the new look by then: what is drawn is read off the picture.
    expect(draw.mock.lastCall![3].getPropertyValue("--accent-ink")).toBe(view.container.querySelector<HTMLElement>(".look")!.style.getPropertyValue("--accent-ink"));
  });

  it("has his scenes behind it by their own code, over all of it, in its look's colours", () => {
    const made = stubCanvases();
    const paint = vi.spyOn(backdrop, "paint");
    for (const [name, selectors] of Object.entries(LOOKS)) {
      const look = lookNamed(name);
      const tokens = tokensOf(look);
      const style = { getPropertyValue: (t: string) => (tokens[t] ?? "").replace(/^var\((--[\w-]+)\)$/, (_, other: string) => tokens[other]!) } as CSSStyleDeclaration;
      for (const of of ["study", "quiet", "orrery", "circle"] as const) {
        const canvas = { width: 0, height: 0, getContext: () => pen };
        const fills: unknown[] = [];
        const { pen: real, seen } = testPen(canvas);
        const pen = new Proxy(real, { get: (t, k) => Reflect.get(t, k), set: (t, k, v) => (k === "fillStyle" && fills.push(v), Reflect.set(t, k, v)) });
        drawBehind(canvas as unknown as HTMLCanvasElement, of, look, style, 102, 64, 1.25);
        expect([canvas.width, canvas.height], `${of}, ${name}`).toEqual([128, 80]);
        expect(seen.left, `${of}, ${name}`).toBeLessThanOrEqual(0);
        expect(seen.right, `${of}, ${name}`).toBeGreaterThanOrEqual(127);
        expect(seen.bottom, `${of}, ${name}`).toBeGreaterThanOrEqual(80);
        expect(seen.marks, `${of}, ${name}`).toBeGreaterThan(5);
        // The study and the orrery are on their mood's dark whatever the theme.
        if (of === "orrery") expect(fills[0], name).toBe(css(DARKS[look.mood]));
        if (of === "study" || of === "orrery") continue;
        expect(fills[0], `${of}, ${name}`).toBe(token("--bg", selectors));
        expect(paint.mock.lastCall![3].core, `${of}, ${name}`).toBe(token(look.theme === "light" ? "--surface-0" : "--surface-2", selectors));
      }
    }
    expect(made.length, "the study's own canvases").toBeGreaterThan(0);
    // With no colours to go by, nothing.
    const none = { width: 0, height: 0, getContext: vi.fn() };
    drawBehind(none as unknown as HTMLCanvasElement, "quiet", lookNamed("ink dark, brand"), { getPropertyValue: () => "" } as unknown as CSSStyleDeclaration, 102, 64, 1);
    expect(none.getContext).not.toHaveBeenCalled();
  });

  it("is a radio button's, named by its words, and picks as one does", () => {
    const picked = vi.fn();
    const from = vi.spyOn(moving, "pickedFrom");
    const options = (["a", "b"] as const).map((value) => ({
      value, label: `Look ${value}`, picture: () => <Picture look={{ theme: "dark", mood: "ink", accent: "brand" }} of="circle" />,
    }));
    const view = render(() => <PictureChoice ariaLabel="Look" colours options={options} value="a" onChange={picked} />);
    const radios = within(view.getByRole("radiogroup", { name: "Look" })).getAllByRole("radio");
    expect(radios.map((r) => [r.getAttribute("aria-checked"), r.textContent])).toEqual([["true", "Look a"], ["false", "Look b"]]);
    expect(view.getByRole("radio", { name: "Look b" })).toBe(radios[1]);
    radios[1]!.focus();
    fireEvent.click(radios[1]!);
    expect(picked).toHaveBeenCalledExactlyOnceWith("b");
    expect(from).toHaveBeenCalledExactlyOnceWith(radios[1]);
  });

  it("spreads no colours where none are chosen", () => {
    const from = vi.spyOn(moving, "pickedFrom");
    const view = render(() => (
      <PictureChoice ariaLabel="Scene" options={[{ value: "a", label: "A", picture: () => <i /> }, { value: "b", label: "B", picture: () => <i /> }]} value="a" onChange={() => {}} />
    ));
    fireEvent.click(view.getByRole("radio", { name: "B" }));
    expect(from).not.toHaveBeenCalled();
  });
});
