/**
 * He goes easy on the PC (easy.ts; plan 26, E6): the shell's word, and what
 * his page and the study's do with it.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { beforeEach, describe, expect, it, vi } from "vitest";

const ask = vi.hoisted(() => vi.fn());
vi.mock("@tauri-apps/api/core", () => ({ invoke: ask }));

import { EASY_CMD, EASY_EVENT, fetchEasy, parseEasy } from "./easy";
import fixture from "./wire.fixture.json";

const read = (rel: string): string => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8").replace(/\r\n/g, "\n");

describe("whether he is to go easy on the PC", () => {
  beforeEach(() => ask.mockReset());

  it("is the shell's wire", () => {
    expect(EASY_EVENT).toBe(fixture.events.easy);
    expect(EASY_CMD).toBe(fixture.commands.powerEasy.name);
    expect(fixture.commands.powerEasy.args).toEqual([]);
  });

  it("is a yes or a no, or nothing", () => {
    expect(parseEasy(true)).toBe(true);
    expect(parseEasy(false)).toBe(false);
    for (const bad of [null, undefined, 1, "true", {}]) expect(parseEasy(bad), String(bad)).toBeNull();
  });

  it("is what the shell answers, and no if it can't", async () => {
    ask.mockResolvedValueOnce(true);
    expect(await fetchEasy()).toBe(true);
    expect(ask).toHaveBeenLastCalledWith(EASY_CMD);
    ask.mockResolvedValueOnce("yes");
    expect(await fetchEasy()).toBe(false);
    ask.mockRejectedValueOnce(new Error("no shell"));
    expect(await fetchEasy()).toBe(false);
  });

  it("is heard by his page before it asks, an event winning over the answer", () => {
    const main = read("./main.ts");
    const [heard, asked] = [
      "  await getCurrentWindow().listen<unknown>(EASY_EVENT, (e) => {\n    const on = parseEasy(e.payload);\n    if (on === null) return;\n    easyEvents += 1;\n    easy = on;\n  });",
      "  const easyHeard = easyEvents;\n  void fetchEasy().then((on) => {\n    easy = afterAsking(on, easyHeard, easyEvents, easy);\n  });",
    ].map((s) => main.indexOf(s));
    expect(heard).toBeGreaterThan(-1);
    expect(asked).toBeGreaterThan(heard!);
  });

  it("is heard by the study's likewise", () => {
    const main = read("../wallpaper/main.ts");
    expect(main).toContain("  const goEasy = (on: boolean): void => {\n    easy = on;\n    run.setEasy(on);\n  };\n");
    const [heard, asked] = [
      "  await me.listen<unknown>(EASY_EVENT, (e) => {\n    const on = parseEasy(e.payload);\n    if (on === null) return;\n    easyEvents += 1;\n    goEasy(on);\n  });",
      "  const heardEasy = easyEvents;\n  goEasy(afterAsking(await fetchEasy(), heardEasy, easyEvents, easy));",
    ].map((s) => main.indexOf(s));
    expect(heard).toBeGreaterThan(-1);
    expect(asked).toBeGreaterThan(heard!);
  });
});
