/**
 * A setting followed on his page: whether push-to-talk is muted, for the
 * sign over his head, and whether he reads typed answers aloud. Read
 * strictly from the settings, and followed as the theme is (an event wins
 * over a slower answer to the question asked at start).
 */
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { mutedOf, readTypedOf, watchSetting, type SettingWatchDeps } from "./watchSetting";

const settings = (muted: unknown, readTyped: unknown = false) => ({ audio: { inputDevice: null, outputDevice: null, muted, ttsVoice: "bm_george", readTyped } });

/** Deps whose event and answer the test gives. */
function deps(answer: unknown) {
  let emit: (s: unknown) => void = () => {};
  let answered: (s: unknown) => void = () => {};
  const asked = new Promise<unknown>((ok) => (answered = ok));
  const d: SettingWatchDeps = {
    listen: async (cb) => {
      emit = cb;
      return () => {
        emit = () => {};
      };
    },
    ask: () => asked,
  };
  return { d, emit: (s: unknown) => emit(s), answer: () => answered(answer) };
}

const settle = () => new Promise((r) => setTimeout(r, 0));

describe("a setting followed on his page", () => {
  it("is read strictly from the settings", () => {
    expect(mutedOf(settings(true))).toBe(true);
    expect(mutedOf(settings(false))).toBe(false);
    for (const bad of [settings("yes"), settings(undefined), { audio: null }, {}, null, 3]) {
      expect(mutedOf(bad), JSON.stringify(bad)).toBeNull();
    }
    expect(readTypedOf(settings(false, true))).toBe(true);
    expect(readTypedOf(settings(true, false))).toBe(false);
    expect(readTypedOf(settings(true, null))).toBeNull();
  });

  /** What is typed is answered aloud by that setting, never while he is to
   * be quiet, and only a question of the owner's (plan 22, R32). */
  it("has him read typed answers aloud, unless he is quiet", () => {
    const main = readFileSync("src/avatar/main.ts", "utf8").replaceAll("\r\n", "\n");
    expect(main).toContain("await watchSetting(readTypedOf, (on) => {\n    readTyped = on;\n  });");
    expect(main.match(/companion\.say\(/g)).toHaveLength(1);
    expect(main).toContain("  const speak = readTyped && !quiet && companion.speaks();\n  const id = companion.say(text, speak);\n");
  });

  it("is told from the answer when no event came first, and from every event", async () => {
    const seen: boolean[] = [];
    const { d, emit, answer } = deps(settings(true));
    const off = await watchSetting(mutedOf, (m) => seen.push(m), d);
    answer();
    await settle();
    expect(seen).toEqual([true]);
    emit(settings(false));
    emit({ theme: {} });
    emit(settings(true));
    expect(seen).toEqual([true, false, true]);
    off();
    emit(settings(false));
    expect(seen, "no longer listening").toEqual([true, false, true]);
  });

  it("keeps an event over the answer that comes after it", async () => {
    const seen: boolean[] = [];
    const { d, emit, answer } = deps(settings(false));
    await watchSetting(mutedOf, (m) => seen.push(m), d);
    emit(settings(true));
    answer();
    await settle();
    expect(seen).toEqual([true]);
  });

  it("waits for an event when the question goes unanswered", async () => {
    const seen: boolean[] = [];
    const d: SettingWatchDeps = { listen: async () => () => {}, ask: () => Promise.reject(new Error("no shell")) };
    await watchSetting(mutedOf, (m) => seen.push(m), d);
    await settle();
    expect(seen).toEqual([]);
  });
});
