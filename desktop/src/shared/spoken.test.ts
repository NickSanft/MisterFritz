/** What the shell gives back when asked to speak: strictly, or why not. */
import { describe, expect, it } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import { spokenBy, TTS_SAMPLE_RATE } from "./spoken";

describe("a line spoken by the shell", () => {
  it("is at the shell's rate", () => {
    expect(TTS_SAMPLE_RATE).toBe(fixture.voice.sampleRate);
  });

  it("is its samples as they are, or the shell's own words", async () => {
    const got = await spokenBy(async () => new Float32Array([0, 0.5, -1]).buffer);
    expect("samples" in got && [...got.samples]).toEqual([0, 0.5, -1]);
    for (const bad of [null, "x", new ArrayBuffer(0), new ArrayBuffer(5)]) expect(await spokenBy(async () => bad)).toEqual({ why: "his voice gave back no sound" });
    expect(await spokenBy(async () => Promise.reject("his voice isn't installed"))).toEqual({ why: "his voice isn't installed" });
    expect(await spokenBy(async () => Promise.reject(new Error("no")))).toEqual({ why: "his voice failed" });
  });
});
