/**
 * Whether the owner is away (away.ts; plan 22, R13): the shell's word,
 * read strictly, and his page holding a reminder up meanwhile.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));
import { invoke } from "@tauri-apps/api/core";
import { AWAY_CMD, AWAY_EVENT, fetchAway, parseAway } from "./away";
import fixture from "./wire.fixture.json";

const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");

describe("whether the owner is away", () => {
  it("uses the event and command the shell has", () => {
    expect(AWAY_EVENT).toBe(fixture.events.away);
    expect(AWAY_CMD).toBe(fixture.commands.avatarAway.name);
    expect(fixture.commands.avatarAway.args).toEqual([]);
  });

  it("reads the shell's word strictly", () => {
    expect(parseAway(true)).toBe(true);
    expect(parseAway(false)).toBe(false);
    for (const junk of [0, 1, "true", null, undefined, {}]) expect(parseAway(junk)).toBeNull();
  });

  it("asks the shell, and counts the owner there if it can't say", async () => {
    const ask = vi.mocked(invoke);
    ask.mockResolvedValueOnce(true);
    expect(await fetchAway()).toBe(true);
    expect(ask).toHaveBeenLastCalledWith(AWAY_CMD);
    ask.mockResolvedValueOnce(false);
    expect(await fetchAway()).toBe(false);
    ask.mockResolvedValueOnce("yes");
    expect(await fetchAway()).toBe(false);
    ask.mockRejectedValueOnce(new Error("no window"));
    expect(await fetchAway()).toBe(false);
  });

  it("is heard by his page, and asked as it starts without undoing a newer word", () => {
    expect(main).toContain(
      "  await listen<unknown>(AWAY_EVENT, (e) => {\n    const a = parseAway(e.payload);\n    if (a === null) return;\n    awayEvents += 1;\n    away = a;\n  });",
    );
    expect(main).toContain(
      "  const awayHeard = awayEvents;\n  void fetchAway().then((a) => {\n    away = afterAsking(a, awayHeard, awayEvents, away);\n  });",
    );
  });

  it("holds a reminder up, and only a reminder, and the reminders know", () => {
    expect(main).toContain("const held = hovered || speech.busy || tour.holding || (away && isReminder(turn.turnId));");
    expect(main).toContain("standing: bubbleClock.standing, away, quiet });");
  });
});
