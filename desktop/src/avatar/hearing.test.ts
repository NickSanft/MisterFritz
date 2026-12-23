/**
 * What he says of what he hears while push-to-talk is held (plan 22, R32):
 * the seconds left, that it is too quiet, and Esc. The shell's levels come
 * every 50 ms, the first 50 ms after the microphone began.
 */
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  CLIP_S, COUNT_FROM_S, ESC_AFTER_MS, ESC_THROWS, FAINT, HARDLY, HEARD, Hearing, LEVEL_EVERY_MS, NO_SOUND, QUIET_AFTER_MS, SILENT, heardBy,
} from "./hearing";
import fixture from "./wire.fixture.json";

/** The microphone began at `BEGAN`: what he says `s` seconds in, having
 * heard `levels` as they came. */
const BEGAN = 10_000;
const at = (s: number): number => BEGAN + s * 1000;
function listening(...levels: number[]): Hearing {
  const h = new Hearing();
  levels.forEach((l, i) => h.hear(1, l, BEGAN + (i + 1) * LEVEL_EVERY_MS));
  return h;
}

describe("what he hears while push-to-talk is held", () => {
  it("goes by the shell's limits", () => {
    expect({ clipSeconds: CLIP_S, levelEveryMs: LEVEL_EVERY_MS, faint: FAINT, silent: SILENT }).toEqual(fixture.pttLimits);
    expect(fixture.triedSamples.map((s) => s.heard).filter((h) => h !== null)).toEqual(HEARD);
    expect([1, FAINT, FAINT - 1e-6, SILENT, SILENT - 1e-6, 0].map(heardBy)).toEqual(["well", "well", "faint", "faint", "nothing", "nothing"]);
  });

  it("counts the seconds left from 25 on, and never past the last", () => {
    const h = listening(0.1);
    const left = (s: number) => h.view(1, at(s)).left;
    expect([0.05, 3, 24.99].map(left)).toEqual([null, null, null]);
    expect([COUNT_FROM_S, 25.01, 26, 28.5, 29, 29.99].map(left)).toEqual([5, 5, 4, 2, 1, 1]);
    // Its clip on its way, a moment late.
    expect([30, 31].map(left)).toEqual([1, 1]);
  });

  it("says he hardly hears, or not at all, once the owner has had time to begin; and no more once he does", () => {
    const line = (h: Hearing, s: number) => h.view(1, at(s)).line;
    expect(line(listening(0.002), QUIET_AFTER_MS / 1000 - 0.01)).toBeNull();
    expect(line(listening(0.002), QUIET_AFTER_MS / 1000)).toBe(HARDLY);
    expect(line(listening(0, 0.0001, 0), 3)).toBe(NO_SOUND);
    expect(line(listening(0.002, 0.0001), 3), "the loudest counts").toBe(HARDLY);
    const h = listening(0.002);
    h.hear(1, 0.05, at(4));
    expect(line(h, 4)).toBeNull();
    h.hear(1, 0, at(4.5));
    expect(line(h, 4.5), "a pause after isn't too quiet").toBeNull();
  });

  it("says Esc throws it away, once it is his and the press goes on; too quiet comes first", () => {
    const h = listening(0.1);
    const line = (s: number) => h.view(1, at(s)).line;
    expect(line(9), "another app has it").toBeNull();
    h.esc(1);
    expect(line(ESC_AFTER_MS / 1000 - 0.01)).toBeNull();
    expect(line(ESC_AFTER_MS / 1000)).toBe(ESC_THROWS);
    expect(h.view(1, at(26))).toEqual({ left: 4, line: ESC_THROWS });
    const quiet = listening(0.002);
    quiet.esc(1);
    expect(quiet.view(1, at(6)).line).toBe(HARDLY);
    // Told before the first level of its press, as it mostly is.
    const first = new Hearing();
    first.esc(1);
    first.hear(1, 0.1, BEGAN + LEVEL_EVERY_MS);
    expect(first.view(1, at(6)).line).toBe(ESC_THROWS);
  });

  it("starts afresh for a newer press, and lets an older one's late level go", () => {
    const h = listening(0.1);
    h.esc(1);
    expect(h.view(2, at(26)), "not heard yet").toEqual({ left: null, line: null });
    h.hear(2, 0.002, at(26) + LEVEL_EVERY_MS);
    h.hear(1, 1, at(26.1));
    expect(h.view(2, at(26.2))).toEqual({ left: null, line: null });
    expect(h.view(2, at(29))).toEqual({ left: null, line: HARDLY });
    expect(h.view(1, at(29)), "over").toEqual({ left: null, line: null });
    h.hear(2, 0.1, at(29));
    expect(h.view(2, at(26 + 6)).line, "Esc was the last one's").toBeNull();
  });

  /** His page (main.ts), read from the source: it has no test of its own. */
  it("is fed by the shell, and shown in his bubble with the meter", () => {
    const main = readFileSync("src/avatar/main.ts", "utf8").replaceAll("\r\n", "\n");
    expect(main).toContain("  meter.hear(l.press, l.level, at);\n  hearing.hear(l.press, l.level, at);\n");
    expect(main).toContain("void listen<unknown>(PTT_ESC_EVENT, (e) => {\n  const press = parseListening(e.payload);\n  if (press !== null) hearing.esc(press);\n});");
    expect(main).toContain("press === null ? null : { ...meter.view(press, now), ...hearing.view(press, now) }");
    // What the clip was like goes with the turn asked with it, and a clip
    // thrown away is told as that.
    expect(main).toContain('apply({ kind: "asked", turnId: id, clip: { full, heard } });');
    expect(main).toContain('if (n !== null) apply({ kind: "unheard", ...n });');
  });
});
