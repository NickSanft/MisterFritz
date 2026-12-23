/**
 * His mouth from his voice: a level as how open, eased quick to open and
 * slower to close, shut when he is quiet, the same at any frame rate.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  ATTACK_MS, BEAT_MS, DECAY_MS, FLOOR, GAIN, LINGER_MS, LipSync, MURMUR, Murmur, SHUT, ease, openness, rmsOf, type AnalyserLike,
} from "./lipSync";

/** An analyser whose window holds `level` everywhere (so its RMS is |level|). */
function analyser(level: number, size = 1024): AnalyserLike & { level: number; reads: number } {
  return {
    fftSize: size,
    level,
    reads: 0,
    getFloatTimeDomainData(into: Float32Array) {
      this.reads += 1;
      expect(into.length).toBe(this.fftSize);
      into.fill(this.level);
    },
  };
}

describe("his mouth from his voice", () => {
  it("opens with the level: shut under the floor, wide at Kokoro's loudest", () => {
    expect([FLOOR, GAIN]).toEqual([0.02, 6]);
    expect(openness(0)).toBe(0);
    expect(openness(0.02)).toBe(0);
    // Kokoro's middle, its 90th percentile and its loudest, as measured.
    expect(openness(0.06)).toBeCloseTo(0.24);
    expect(openness(0.14)).toBeCloseTo(0.72);
    expect(openness(0.22)).toBe(1);
    expect(openness(5)).toBe(1);
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, -1]) expect(openness(bad)).toBe(0);
  });

  it("reads the level as the window's RMS", () => {
    expect(rmsOf(new Float32Array([0.5, -0.5, 0.5, -0.5]))).toBeCloseTo(0.5);
    expect(rmsOf(new Float32Array([0.3, 0.4]))).toBeCloseTo(Math.sqrt(0.125));
    expect(rmsOf(new Float32Array(0))).toBe(0);
    expect(rmsOf(new Float32Array([Number.NaN, 1]))).toBe(0);
  });

  it("opens quicker than it closes, by its time constants", () => {
    expect(ease(0, 1, ATTACK_MS)).toBeCloseTo(1 - Math.exp(-1));
    expect(ease(1, 0, DECAY_MS)).toBeCloseTo(Math.exp(-1));
    expect(ATTACK_MS).toBeLessThan(DECAY_MS);
    expect(ease(0.4, 0.4, 100)).toBe(0.4);
    expect(ease(0.4, 1, 0)).toBe(0.4);
    expect(ease(0.4, 1, Number.NaN)).toBe(0.4);
    expect(ease(0.4, 1, -50)).toBe(0.4);
  });

  it("is the same at any frame rate", () => {
    const a = ease(ease(0, 1, 16), 1, 17);
    expect(a).toBeCloseTo(ease(0, 1, 33), 10);
  });

  it("follows his voice while he speaks, and shuts when he stops", () => {
    const lips = new LipSync();
    const loud = analyser(0.14);
    let v = 0;
    for (let i = 0; i < 30; i++) v = lips.sample(33, loud, true);
    expect(v).toBeCloseTo(openness(0.14), 3);
    expect(lips.value).toBe(v);
    expect(loud.reads).toBe(30);
    // Quiet between words: it closes, slower than it opened.
    loud.level = 0;
    const after = lips.sample(33, loud, true);
    expect(after).toBeLessThan(v);
    expect(after).toBeGreaterThan(v * 0.5);
    // He stops: it isn't read, and it settles shut.
    const reads = loud.reads;
    for (let i = 0; i < 60; i++) lips.sample(33, loud, false);
    expect(loud.reads).toBe(reads);
    expect(lips.value).toBe(0);
  });

  it("stays shut with nothing to read, and settles to exactly shut", () => {
    const lips = new LipSync();
    expect(lips.sample(33, null, true)).toBe(0);
    for (let i = 0; i < 10; i++) lips.sample(33, analyser(0.2), true);
    let v = lips.value;
    let steps = 0;
    while (v > 0 && steps < 1000) {
      v = lips.sample(33, null, true);
      steps += 1;
      if (v > 0) expect(v).toBeGreaterThanOrEqual(SHUT);
    }
    expect(v).toBe(0);
  });

  it("reads a window the analyser's size, whatever it is", () => {
    const lips = new LipSync();
    lips.sample(33, analyser(0.1, 512), true);
    lips.sample(33, analyser(0.1, 2048), true);
  });
});

describe("his beat to words with no voice", () => {
  /** The beat each 10 ms, `length(ms)` of the answer in. */
  function beats(ms: number, length: (ms: number) => number | null, m = new Murmur()): number[] {
    return Array.from({ length: ms / 10 }, (_, i) => m.sample(10, length((i + 1) * 10)));
  }

  it("is none while no words come, and none of another's", () => {
    expect(beats(500, () => 0).every((v) => v === 0)).toBe(true);
    expect(beats(500, () => null).every((v) => v === 0)).toBe(true);
  });

  it("goes up and down with each beat while they come in", () => {
    const v = beats(4 * BEAT_MS, (ms) => Math.floor(ms / 50) + 1);
    const peaks = v.filter((x, i) => x > (v[i - 1] ?? 0) && x >= (v[i + 1] ?? 1)).length;
    expect(peaks).toBe(4);
    expect(Math.max(...v)).toBeCloseTo(MURMUR, 2);
    expect(Math.min(...v.slice(BEAT_MS / 10)), "well down between").toBeLessThan(MURMUR / 2);
  });

  it("stops a little after the last of them, and starts again with the next", () => {
    const m = new Murmur();
    beats(1000, (ms) => ms, m);
    const after = beats(2000, () => 1000, m);
    expect(Math.max(...after.slice(0, LINGER_MS / 10))).toBeGreaterThan(MURMUR / 2);
    expect(after.at(-1)).toBe(0);
    expect(Math.max(...beats(BEAT_MS, (ms) => 1000 + ms, m))).toBeGreaterThan(MURMUR / 2);
  });

  it("goes on for one more beat at most, and no longer", () => {
    expect(LINGER_MS).toBeLessThan(BEAT_MS);
    const m = new Murmur();
    beats(BEAT_MS, (ms) => ms, m);                   // ends between two beats
    const after = beats(LINGER_MS + 500, () => BEAT_MS, m);
    expect(Math.max(...after.slice(0, LINGER_MS / 10)), "the next beat still comes").toBeGreaterThan(0.9 * MURMUR);
    const late = after.slice(LINGER_MS / 10);
    late.forEach((v, i) => expect(v, `${i}`).toBeLessThanOrEqual(late[i - 1] ?? 1));
  });

  it("is let go at once when his voice takes over, the turn is done, or another begins, with no jump", () => {
    for (const next of [null, 0]) {
      const m = new Murmur();
      let was = beats(BEAT_MS / 2, (ms) => ms, m).at(-1)!;
      for (const v of beats(1500, () => next, m)) {
        expect(v).toBeLessThanOrEqual(was);
        expect(was - v).toBeLessThan(0.05);
        was = v;
      }
      expect(was).toBe(0);
    }
  });

  it("takes an answer begun again, shorter, for words still coming", () => {
    const m = new Murmur();
    beats(300, (ms) => 1000 + ms, m);
    const again = beats(LINGER_MS + 2 * BEAT_MS, (ms) => ms / 10, m);
    expect(Math.max(...again.slice(-BEAT_MS / 10)), "past what the first left going").toBeGreaterThan(MURMUR / 2);
  });

  it("is for an answer he isn't giving aloud, from the paced tick", () => {
    const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
    expect(main).toContain("const asked = turn.heard !== null || (spokenTurn !== null && turn.turnId === spokenTurn);\n  const aloud = asked && companion.speaks();");
    // A typed one he says aloud too (plan 22, R32) isn't mouthed first.
    expect(main).toContain("  if (speak) spokenTurn = id;\n");
    expect(main.match(/spokenTurn = /g)).toHaveLength(1);
    expect(main).toContain('const silent = !turn.ended && !aloud && turn.phase !== "speaking" && !speech.busy;');
    expect(main).toContain("const murmur = words.sample(dt * 1000, silent ? turn.reply.length : null);");
    expect(main.indexOf("    actor.setMurmur(murmur);\n")).toBeGreaterThan(main.indexOf("const murmur = "));
    expect(main.split("setMurmur(").length - 1).toBe(1);
  });
});
