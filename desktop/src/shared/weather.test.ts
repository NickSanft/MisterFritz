import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { weatherOf } from "../wallpaper/study/hour";
import { SKY_PATHS, fallingBy, skyOf, type SkySigil } from "./weather";

/** Every code the brain has words for, from its own table (widgets.py). */
const TABLE = /\nWMO = \{\n([\s\S]*?)\n\}/.exec(readFileSync(join(process.cwd(), "..", "widgets.py"), "utf8").replace(/\r\n/g, "\n"))![1]!;
const WMO = new Map([...TABLE.matchAll(/(\d+): "([^"]+)"/g)].map((m) => [Number(m[1]), m[2]!]));

describe("the weather's marks (plan 28, F10)", () => {
  it("have one for every code the brain has words for, which agrees with them", () => {
    expect(WMO.size).toBeGreaterThan(25);
    const by: [SkySigil, RegExp][] = [
      ["skyClear", /^(Clear|Mainly clear)$/], ["weather", /^Partly cloudy$/], ["skyCloud", /^Overcast$/], ["skyFog", /fog$/i],
      ["skyThunder", /thunder/i], ["skySnow", /snow/i], ["skyRain", /rain|drizzle|showers/i],
    ];
    for (const [code, words] of WMO) {
      const mark = skyOf({ code, is_day: true });
      expect(mark, `${code}: ${words}`).toBe(by.find(([, re]) => re.test(words))![0]);
    }
  });

  it("tell night from day where the sky is seen, and nowhere else", () => {
    expect([0, 1, 2].map((code) => skyOf({ code, is_day: false }))).toEqual(["skyNight", "skyNight", "skyBrokenNight"]);
    for (const code of [3, 45, 63, 75, 95]) expect(skyOf({ code, is_day: false })).toBe(skyOf({ code, is_day: true }));
  });

  it("have a plain one for a code none of it knows, and the weather's own for none told", () => {
    for (const code of [-1, 4, 44, 50, 83, 90, 100]) expect(skyOf({ code, is_day: true }), String(code)).toBe("skyUnknown");
    expect(skyOf(null)).toBe("weather");
  });

  it("agree with what falls past the study's window", () => {
    const window = { rain: "rain", "freezing rain": "rain", snow: "snow", thunder: "storm" } as const;
    for (const code of WMO.keys()) {
      const falls = fallingBy(code);
      const seen = weatherOf({ code });
      if (falls) expect(seen, String(code)).toBe(window[falls]);
      else expect(["rain", "snow", "storm"], String(code)).not.toContain(seen);
    }
    expect([56, 57, 66, 67].map(fallingBy)).toEqual(Array(4).fill("freezing rain"));
  });

  it("are ten, each its own, inside the sigils' 24-unit box", () => {
    const all = Object.entries(SKY_PATHS);
    expect(all).toHaveLength(10);
    expect(new Set(all.map(([, p]) => p.join(" "))).size).toBe(10);
    for (const [name, paths] of all) {
      for (const n of paths.join(" ").match(/-?\d+(\.\d+)?/g)!.map(Number)) {
        expect(n, name).toBeGreaterThanOrEqual(0);
        expect(n, name).toBeLessThanOrEqual(21.5);
      }
    }
  });
});
