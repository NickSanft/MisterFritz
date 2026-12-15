import { describe, expect, it } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import {
  EYES, MINDS, MIND_NEEDS, PAGES, SETUP_CMD, SETUP_MODELS_EVENT, TOKENS, failure, parseBot, parseSetupModels, parseSetupOllama, parseSetupStatus, setupArgs,
} from "./setup";

describe("setting him up, by the shell's contract", () => {
  const samples = fixture.setupSamples;

  it("asks by the shell's commands and their keys", () => {
    for (const [key, name] of Object.entries(SETUP_CMD)) {
      const c = fixture.commands[key as keyof typeof SETUP_CMD];
      expect(c.name).toBe(name);
      const its: Record<string, object> = {
        setupModels: setupArgs.setupModels("large", true),
        checkDiscord: setupArgs.checkDiscord("x"),
        keepDiscord: setupArgs.keepDiscord(null),
        openPage: setupArgs.openPage("ollama"),
      };
      expect(Object.keys(its[key] ?? {}), key).toEqual(c.args);
    }
    expect(SETUP_MODELS_EVENT).toBe(fixture.events.setupModels);
    expect([...MINDS]).toEqual(fixture.setupMinds);
    expect(MIND_NEEDS).toEqual(fixture.setupNeeds);
    expect(EYES).toBe(fixture.setupEyes);
    expect([...TOKENS]).toEqual(fixture.setupTokens);
    expect([...PAGES]).toEqual(fixture.setupPages);
  });

  it("reads what the shell says", () => {
    for (const s of [samples.fresh, samples.done]) expect(parseSetupStatus(s)).toEqual(s);
    for (const s of [samples.downloading, samples.failed, samples.done.models]) expect(parseSetupModels(s)).toEqual(s);
    expect(parseSetupOllama(samples.ollama)).toEqual(samples.ollama);
    expect(parseBot(samples.bot)).toEqual(samples.bot);
    expect(parseBot({ ...samples.bot, owner: null })).toEqual({ ...samples.bot, owner: null });
  });

  it("takes nothing else for it", () => {
    const { token: _, ...short } = samples.done;
    for (const bad of [
      null, [], "done", short,
      { ...samples.done, extra: 1 },
      { ...short, extra: 1 },
      { ...samples.done, advised: null },
      { ...samples.done, mind: "huge" },
      { ...samples.done, token: true },
      { ...samples.done, card: { name: "A card" } },
      { ...samples.done, card: { name: "A card", memory: -1 } },
      { ...samples.done, models: null },
      { ...samples.done, owner: 1 },
    ]) {
      expect(parseSetupStatus(bad), JSON.stringify(bad)).toBeNull();
    }
    for (const more of [{ done: 1.5 }, { total: "1" }, { names: [1] }, { failed: "no" }, { failed: { why: "x" } }, { running: 1 }, { model: 3 }]) {
      expect(parseSetupModels({ ...samples.downloading, ...more }), JSON.stringify(more)).toBeNull();
    }
    for (const bad of [{ version: 1, models: [] }, { version: "1", models: [{ name: "a", ready: "yes", download: 0 }] }, { version: "1" }]) {
      expect(parseSetupOllama(bad)).toBeNull();
    }
    for (const more of [{ messageContent: "on" }, { owner: "Nick" }, { owner: { id: 1, name: "Nick" } }, { applicationId: 1 }]) {
      expect(parseBot({ ...samples.bot, ...more }), JSON.stringify(more)).toBeNull();
    }
  });

  it("reads a refusal, however it was said", () => {
    const said = samples.failed.failed;
    expect(failure(said)).toEqual(said);
    expect(failure("No.")).toEqual({ why: "refused", say: "No." });
    expect(failure(new Error("No."))).toEqual({ why: "refused", say: "No." });
    expect(failure({ why: "x" }).why).toBe("refused");
  });
});
