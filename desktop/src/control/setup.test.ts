import { describe, expect, it } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import {
  BRING_STATUS_EVENT, EYES, GW2_PERMISSIONS, MINDS, MIND_NEEDS, MIND_SEES, PAGES, SETUP_CMD, SETUP_MODELS_EVENT, TOKENS, UNITS, failure, parseBot,
  parseBringStatus, parseOllamaMemory, parsePlaces, parseSetupModels, parseSetupOllama, parseSetupStatus, setupArgs, type Choice,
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
        setupChoose: setupArgs.setupChoose({ gw2: true }),
        findPlace: setupArgs.findPlace("Paris"),
        setupOllamaMemory: setupArgs.setupOllamaMemory(true),
      };
      expect(Object.keys(its[key] ?? {}), key).toEqual(c.args);
    }
    expect(SETUP_MODELS_EVENT).toBe(fixture.events.setupModels);
    expect(BRING_STATUS_EVENT).toBe(fixture.events.bringStatus);
    expect([...MINDS]).toEqual(fixture.setupMinds);
    expect(MIND_NEEDS).toEqual(fixture.setupNeeds);
    expect(EYES).toBe(fixture.setupEyes);
    expect(MIND_SEES).toEqual(fixture.setupSees);
    expect([...TOKENS]).toEqual(fixture.setupTokens);
    expect([...PAGES]).toEqual(fixture.setupPages);
    expect([...UNITS]).toEqual(fixture.setupUnits);
    expect([...GW2_PERMISSIONS]).toEqual(fixture.gw2Permissions);
  });

  it("chooses a setting as the shell takes it", () => {
    // One of each the shell reads in its own test of the same list.
    const place = { name: "Paris, Île-de-France, France", latitude: 48.85, longitude: 2.35 };
    const all: Choice[] = [{ timeZone: "Europe/Paris" }, { timeZone: null }, { place }, { place: null }, { unit: "celsius" }, { gw2: true }, { plex: true }, { documents: true }, { chat: true }];
    expect(all).toEqual(fixture.setupChoices);
  });

  it("reads what the shell says", () => {
    for (const s of [samples.fresh, samples.done]) expect(parseSetupStatus(s)).toEqual(s);
    for (const s of [samples.downloading, samples.failed, samples.done.models]) expect(parseSetupModels(s)).toEqual(s);
    expect(parseSetupOllama(samples.ollama)).toEqual(samples.ollama);
    expect(parseBot(samples.bot)).toEqual(samples.bot);
    expect(parseBot({ ...samples.bot, owner: null })).toEqual({ ...samples.bot, owner: null });
    expect(parsePlaces(samples.places)).toEqual(samples.places);
    expect(parsePlaces([])).toEqual([]);
    // A place by where it is alone, and a unit he wouldn't start with.
    const odd = { ...samples.done, choices: { ...samples.done.choices, place: { name: "", latitude: -90, longitude: 180 }, unit: null } };
    expect(parseSetupStatus(odd)).toEqual(odd);
  });

  it("takes nothing else for it", () => {
    const { token: _, ...short } = samples.done;
    for (const bad of [
      null, [], "done", short,
      { ...samples.done, extra: 1 },
      { ...short, extra: 1 },
      { ...samples.done, advised: null },
      { ...samples.done, mind: "huge" },
      { ...samples.done, own: 3 },
      { ...samples.done, token: true },
      { ...samples.done, card: { name: "A card" } },
      { ...samples.done, card: { name: "A card", memory: -1 } },
      { ...samples.done, models: null },
      { ...samples.done, owner: 1 },
      { ...samples.done, choices: null },
      { ...samples.done, choices: { ...samples.done.choices, gw2: "true" } },
      { ...samples.done, choices: { ...samples.done.choices, unit: "kelvin" } },
      { ...samples.done, choices: { ...samples.done.choices, timeZone: 1 } },
      { ...samples.done, choices: { ...samples.done.choices, place: { name: "Paris" } } },
    ]) {
      expect(parseSetupStatus(bad), JSON.stringify(bad)).toBeNull();
    }
    for (const more of [{ done: 1.5 }, { total: "1" }, { names: [1] }, { failed: "no" }, { failed: { why: "x" } }, { running: 1 }, { model: 3 }]) {
      expect(parseSetupModels({ ...samples.downloading, ...more }), JSON.stringify(more)).toBeNull();
    }
    for (const more of [{ latitude: "48.85" }, { latitude: 90.01 }, { longitude: -180.01 }, { longitude: NaN }, { name: null }]) {
      expect(parsePlaces([{ ...samples.places[0], ...more }]), JSON.stringify(more)).toBeNull();
    }
    for (const bad of [{ version: 1, models: [] }, { version: "1", models: [{ name: "a", ready: "yes", download: 0 }] }, { version: "1" }]) {
      expect(parseSetupOllama(bad)).toBeNull();
    }
    for (const more of [{ public: "on" }, { owner: "Nick" }, { owner: { id: 1, name: "Nick" } }, { applicationId: 1 }]) {
      expect(parseBot({ ...samples.bot, ...more }), JSON.stringify(more)).toBeNull();
    }
  });

  it("reads what Ollama may hold, and takes nothing else for it", () => {
    const [none, theirs, his] = fixture.ollamaMemorySamples;
    for (const m of [none, theirs, his]) expect(parseOllamaMemory(m)).toEqual(m);
    for (const memory of [his, null]) expect(parseSetupOllama({ ...samples.ollama, memory })?.memory).toEqual(memory);
    for (const bad of [null, {}, { ...none, on: 1 }, { ...none, his: null }, { ...none, theirs: ["A"] }, { ...none, theirs: [{ name: "A", value: 8 }] }, { ...none, more: 1 }]) {
      expect(parseOllamaMemory(bad), JSON.stringify(bad)).toBeNull();
      if (bad) expect(parseSetupOllama({ ...samples.ollama, memory: bad })).toBeNull();
    }
    const { memory: _, ...without } = samples.ollama;
    expect(parseSetupOllama(without)).toBeNull();
  });

  it("reads how bringing him over stands, and takes nothing else for it", () => {
    for (const s of Object.values(fixture.bringSamples)) expect(parseBringStatus(s)).toEqual(s);
    const { found } = fixture.bringSamples;
    for (const bad of [
      null, "found", { ...found, extra: 1 }, { ...found, brought: null }, { ...found, failed: 1 }, { ...found, bringing: { done: 1 } },
      { ...found, bringing: { done: -1, total: 1 } }, ...[{ used: "today" }, { missed: "none" }, { missed: [1] }, { running: 0 }, { running: null },
        { conversations: 1.5 }, { folder: null }, { discord: "the token" }, { discord: null }].map((more) => ({ ...found, found: { ...found.found, ...more } })),
    ]) {
      expect(parseBringStatus(bad), JSON.stringify(bad)).toBeNull();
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
