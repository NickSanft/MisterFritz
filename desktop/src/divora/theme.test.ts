import { describe, expect, it } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import { MOMENTS, SCENES, TEXT_SIZES, THEMES, WORDS_STAY, parseTheme, textScale, wornTheme, type WornTheme } from "../shared/settings";
import {
  MOTION_LEVELS, applyTheme, effectiveMotion, motionLevel, reducedMotion, themeAttributes, watchTheme, windowsLight, type Asked,
} from "./theme";

const defaults = fixture.themeDefaults as WornTheme;

/** A root that records its attributes, and anything set inline. */
function fakeRoot() {
  const attrs = new Map<string, string>();
  const inline: string[] = [];
  return {
    attrs,
    inline,
    setAttribute: (n: string, v: string) => void attrs.set(n, v),
    removeAttribute: (n: string) => void attrs.delete(n),
    style: { setProperty: (n: string) => void inline.push(n) },
  };
}

describe("the theme contract", () => {
  it("reads the shell's defaults, and nothing it doesn't know", () => {
    expect(parseTheme(defaults)).toEqual(defaults);
    expect(parseTheme({ ...defaults, mood: "violet" })).toBeNull();
    expect(parseTheme({ ...defaults, accent: "teal" })).toBeNull();
    expect(parseTheme({ ...defaults, theme: "sepia" })).toBeNull();
    expect(parseTheme({ ...defaults, motion: 1.5 })).toBeNull();
    expect(parseTheme({ ...defaults, motion: "0.6" })).toBeNull();
    expect(parseTheme({ ...defaults, grain: undefined })).toBeNull();
    expect(parseTheme({ ...defaults, motionUser: 1 })).toBeNull();
    for (const theme of THEMES) expect(parseTheme({ ...defaults, theme })?.theme).toBe(theme);
    for (const bad of ["System", "auto", null]) expect(parseTheme({ ...defaults, theme: bad }), String(bad)).toBeNull();
    expect(THEMES).toEqual(fixture.themes);
    for (const stay of WORDS_STAY) expect(parseTheme({ ...defaults, wordsStay: stay })?.wordsStay).toBe(stay);
    for (const bad of ["forever", "Briefly", true, undefined]) expect(parseTheme({ ...defaults, wordsStay: bad }), String(bad)).toBeNull();
    expect(WORDS_STAY).toEqual(fixture.wordsStay);
    for (const size of TEXT_SIZES) expect(parseTheme({ ...defaults, textSize: size })?.textSize).toBe(size);
    for (const bad of ["200", 115, undefined]) expect(parseTheme({ ...defaults, textSize: bad }), String(bad)).toBeNull();
    expect(TEXT_SIZES).toEqual(fixture.textSizes);
    expect(SCENES).toEqual(fixture.scenes);
    expect(MOMENTS).toEqual(fixture.moments);
    expect(TEXT_SIZES.map((textSize) => textScale({ textSize }))).toEqual([1, 1.15, 1.3]);
    expect(parseTheme(null)).toBeNull();
  });

  /** Plan 22, R35: which it is, is Windows' to say, only for "system". */
  it("wears what Windows has for a theme left to it, and what was picked otherwise", () => {
    for (const light of [true, false]) {
      expect(wornTheme({ ...defaults, theme: "system", mood: "dusk" }, light)).toEqual({ ...defaults, theme: light ? "light" : "dark", mood: "dusk" });
      for (const theme of ["dark", "light"] as const) expect(wornTheme({ ...defaults, theme }, light).theme).toBe(theme);
    }
  });

  it("asks the page for less motion and for light, and hears each change until let go", () => {
    const media = new Map<string, { matches: boolean; cbs: Set<() => void> }>();
    const win = {
      matchMedia: (query: string) => {
        const m = { matches: false, cbs: new Set<() => void>() };
        media.set(query, m);
        return {
          get matches() {
            return m.matches;
          },
          addEventListener: (_: string, cb: () => void) => void m.cbs.add(cb),
          removeEventListener: (_: string, cb: () => void) => void m.cbs.delete(cb),
        };
      },
    } as unknown as Pick<Window, "matchMedia">;
    for (const [asked, query] of [
      [reducedMotion(win), "(prefers-reduced-motion: reduce)"],
      [windowsLight(win), "(prefers-color-scheme: light)"],
    ] as const) {
      const m = media.get(query)!;
      let heard = 0;
      const off = asked.onChange(() => (heard += 1));
      expect(asked.now()).toBe(false);
      m.matches = true;
      m.cbs.forEach((cb) => cb());
      expect([asked.now(), heard]).toEqual([true, 1]);
      off();
      expect(m.cbs.size).toBe(0);
    }
  });

  it("snaps motion to the levels tokens.css knows", () => {
    expect(MOTION_LEVELS).toEqual(fixture.motionLevels);
    for (const [m, level] of fixture.motionSnap as [number, string][]) expect(motionLevel(m), String(m)).toBe(level);
  });

  it("sets every mood, accent and theme as the tokens key on them", () => {
    for (const theme of ["dark", "light"] as const) {
      for (const mood of ["ink", "dusk", "midnight"] as const) {
        for (const accent of ["brand", "abyssal", "ember"] as const) {
          const a = themeAttributes({ ...defaults, theme, mood, accent }, false);
          expect(a["data-theme"]).toBe(theme === "light" ? "light" : null);
          // Dusk and brand are DivoraVoice's plain :root.
          expect(a["data-mood"]).toBe(mood === "dusk" ? null : mood);
          expect(a["data-accent"]).toBe(accent === "brand" ? null : accent);
        }
      }
    }
  });

  it("goes functional when Windows asks for less motion, unless he keeps his", () => {
    const rich = { ...defaults, motion: 1 };
    expect(effectiveMotion(rich, false)).toEqual({ level: "rich", factor: 1 });
    expect(effectiveMotion(rich, true)).toEqual({ level: "functional", factor: 0 });
    expect(themeAttributes(rich, true)["data-motion"]).toBe("functional");
    expect(themeAttributes(rich, true)["data-motion-user"]).toBeNull();
    const kept = { ...rich, motionUser: true };
    expect(effectiveMotion(kept, true)).toEqual({ level: "rich", factor: 1 });
    expect(themeAttributes(kept, true)["data-motion"]).toBe("rich");
    expect(themeAttributes(kept, true)["data-motion-user"]).toBe("true");
    expect(effectiveMotion({ ...defaults, motion: 0 }, false)).toEqual({ level: "functional", factor: 0 });
  });

  it("removes what no longer applies, and never sets --motion inline", () => {
    const root = fakeRoot();
    applyTheme(root, { ...defaults, theme: "light", mood: "midnight", accent: "ember", motionUser: true }, false);
    expect(Object.fromEntries(root.attrs)).toEqual({
      "data-theme": "light", "data-mood": "midnight", "data-accent": "ember", "data-motion": "ambient",
      "data-motion-user": "true",
    });
    applyTheme(root, { ...defaults, mood: "dusk" }, false);
    expect(Object.fromEntries(root.attrs)).toEqual({ "data-motion": "ambient" });
    expect(root.inline).toEqual([]);
  });
});

describe("watching the theme", () => {
  function deps(answer: unknown) {
    let hear: (s: unknown) => void = () => {};
    let release: (v: unknown) => void = () => {};
    const answered = new Promise((r) => (release = r));
    const heard = new Set<() => void>();
    /** One of Windows' switches, and its change. */
    const flag = () => {
      let on = false;
      const cbs = new Set<() => void>();
      const asked: Asked = {
        now: () => on,
        onChange: (cb) => {
          cbs.add(cb);
          heard.add(cb);
          return () => void (cbs.delete(cb), heard.delete(cb));
        },
      };
      return { asked, set: (to: boolean) => ((on = to), cbs.forEach((cb) => cb())) };
    };
    const [reduced, light] = [flag(), flag()];
    return {
      deps: {
        listen: async (cb: (s: unknown) => void) => ((hear = cb), () => {}),
        ask: () => answered,
        reduced: reduced.asked,
        light: light.asked,
      },
      /** How many of them it still hears. */
      hears: () => heard.size,
      hear: (s: unknown) => hear(s),
      answer: async () => {
        release(answer);
        await answered;
        await Promise.resolve();
      },
      setReduced: reduced.set,
      setLight: light.set,
    };
  }

  it("takes the answer when nothing was heard while asking", async () => {
    const d = deps({ theme: { ...defaults, mood: "midnight" } });
    const root = fakeRoot();
    const seen: string[] = [];
    await watchTheme(root, (t) => seen.push(t.mood), d.deps);
    await d.answer();
    expect(seen).toEqual(["midnight"]);
    expect(root.attrs.get("data-mood")).toBe("midnight");
  });

  it("keeps an event heard while asking over the older answer", async () => {
    const d = deps({ theme: { ...defaults, mood: "midnight" } });
    const root = fakeRoot();
    const seen: string[] = [];
    await watchTheme(root, (t) => seen.push(t.mood), d.deps);
    d.hear({ theme: { ...defaults, mood: "dusk" } });
    await d.answer();
    expect(seen).toEqual(["dusk"]);
    expect(root.attrs.has("data-mood")).toBe(false);
  });

  it("follows Windows' reduced-motion switch, and ignores a theme it can't read", async () => {
    const d = deps({ theme: { ...defaults, motion: 1 } });
    const root = fakeRoot();
    const factors: number[] = [];
    await watchTheme(root, (_t, m) => factors.push(m.factor), d.deps);
    await d.answer();
    d.setReduced(true);
    d.hear({ theme: { ...defaults, mood: "violet" } });
    expect(factors).toEqual([1, 0]);
    expect(root.attrs.get("data-motion")).toBe("functional");
  });

  it("follows Windows' light and dark for a theme left to it, and only then", async () => {
    const d = deps({ theme: { ...defaults, theme: "system" } });
    const root = fakeRoot();
    const seen: string[] = [];
    const stop = await watchTheme(root, (t) => seen.push(t.theme), d.deps);
    // Before it knows the theme there is nothing to wear.
    d.setLight(true);
    expect(seen).toEqual([]);
    await d.answer();
    expect([seen, root.attrs.get("data-theme")]).toEqual([["light"], "light"]);
    d.setLight(false);
    expect(root.attrs.has("data-theme")).toBe(false);
    d.setLight(true);
    expect([seen, root.attrs.get("data-theme")]).toEqual([["light", "dark", "light"], "light"]);
    d.hear({ theme: { ...defaults, theme: "dark" } });
    d.setLight(false);
    d.setLight(true);
    expect(seen, "picked: Windows' is no matter").toEqual(["light", "dark", "light", "dark"]);
    expect(root.attrs.has("data-theme")).toBe(false);
    expect(d.hears()).toBe(2);
    stop();
    expect(d.hears()).toBe(0);
  });
});
