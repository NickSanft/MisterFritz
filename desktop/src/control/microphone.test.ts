/**
 * Settings' microphone (plan 22, R32): the shell's list of them and its try
 * of the one chosen, as the page has them.
 */
import { beforeEach, describe, expect, it, vi } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import { createMicrophone, type Microphone } from "./microphone";

let answers: Record<string, () => unknown>;
let calls: string[];
let level: (payload: unknown) => void;
const settle = () => new Promise((r) => setTimeout(r, 0));

vi.mock("@tauri-apps/api/core", () => ({
  invoke: async (cmd: string) => {
    calls.push(cmd);
    return answers[cmd]!();
  },
}));
vi.mock("@tauri-apps/api/event", () => ({
  listen: async (event: string, heard: (e: { payload: unknown }) => void) => {
    expect(event).toBe("mic:level");
    level = (payload) => heard({ payload });
    return () => {};
  },
}));

describe("Settings' microphone", () => {
  let mic: Microphone;
  let end: (tried: unknown) => void;
  let fail: (why: string) => void;
  beforeEach(async () => {
    calls = [];
    answers = {
      microphones: () => fixture.microphonesSample,
      try_microphone: () => new Promise((yes, no) => ((end = yes), (fail = no))),
      stop_trying: () => null,
    };
    mic = createMicrophone();
    await mic.hear();
  });

  it("names those there are, or says why it can't", async () => {
    expect(mic.list()).toBeNull();
    mic.read();
    await settle();
    expect(mic.list()).toEqual(fixture.microphonesSample);
    answers.microphones = () => Promise.reject("Windows' audio service isn't running.");
    mic.read();
    await settle();
    expect(mic.unread()).toBe("Couldn't tell which microphones there are: Windows' audio service isn't running.");
    expect(mic.list(), "what it was last told").toEqual(fixture.microphonesSample);
    answers.microphones = () => ({ default: null, names: [] });
    mic.read();
    await settle();
    expect([mic.unread(), mic.list()]).toEqual([null, { default: null, names: [] }]);
  });

  it("keeps the latest answer, whichever comes last", async () => {
    let late!: (m: unknown) => void;
    answers.microphones = () => new Promise((r) => (late = r));
    mic.read();
    await settle();
    answers.microphones = () => ({ default: null, names: ["New"] });
    mic.read();
    await settle();
    late({ default: null, names: ["Old"] });
    await settle();
    expect(mic.list()).toEqual({ default: null, names: ["New"] });
  });

  it("shows how loud he hears while it is tried, then how well he heard", async () => {
    level(fixture.micLevelSample);
    expect(mic.level().level, "none is on").toBe(0);
    void mic.start();
    expect(mic.trying()).toBe(true);
    void mic.start();
    await settle();
    expect(calls.filter((c) => c === "try_microphone"), "one at a time").toHaveLength(1);
    level({ level: "loud" });
    expect(mic.level().level).toBe(0);
    level(fixture.micLevelSample);
    expect(mic.level().level).toBeGreaterThan(0);
    expect(mic.level().peak).toBeGreaterThan(0);
    end({ heard: "well" });
    await settle();
    expect([mic.trying(), mic.heard()]).toEqual([false, "well"]);
    void mic.start();
    expect([mic.heard(), mic.level()], "afresh").toEqual([null, { level: 0, peak: 0 }]);
    end({ heard: null });
    await settle();
    expect([mic.trying(), mic.heard()]).toEqual([false, null]);
  });

  it("is stopped only while one is on, and says why one failed", async () => {
    mic.stop();
    expect(calls).toEqual([]);
    void mic.start();
    mic.stop();
    expect(calls).toEqual(["try_microphone", "stop_trying"]);
    fail("There's no microphone for him to listen with.");
    await settle();
    expect([mic.trying(), mic.why()]).toEqual([false, "Couldn't try it: There's no microphone for him to listen with."]);
    mic.forget();
    expect(mic.why()).toBeNull();
  });

  it("says nothing of a try that was forgotten as it went", async () => {
    for (const over of [() => end({ heard: "nothing" }), () => fail("no")]) {
      void mic.start();
      mic.stop();
      mic.forget();
      over();
      await settle();
      expect([mic.trying(), mic.heard(), mic.why()]).toEqual([false, null, null]);
    }
  });
});
