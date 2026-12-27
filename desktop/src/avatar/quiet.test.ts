/**
 * Whether he is to be quiet (quiet.ts; plan 22, R16): the shell's word, read
 * strictly, and what his page does while he is.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));
import { invoke } from "@tauri-apps/api/core";
import { QUIET_CMD, QUIET_EVENT, fetchQuiet, parseQuiet } from "./quiet";
import fixture from "./wire.fixture.json";

const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");

describe("whether he is to be quiet", () => {
  it("uses the event and command the shell has", () => {
    expect(QUIET_EVENT).toBe(fixture.events.quiet);
    expect(QUIET_CMD).toBe(fixture.commands.avatarQuiet.name);
    expect(fixture.commands.avatarQuiet.args).toEqual([]);
  });

  it("reads the shell's word strictly", () => {
    expect(parseQuiet(true)).toBe(true);
    expect(parseQuiet(false)).toBe(false);
    for (const junk of [0, 1, "true", null, undefined, {}]) expect(parseQuiet(junk)).toBeNull();
  });

  it("asks the shell, and isn't quiet if it can't say", async () => {
    const ask = vi.mocked(invoke);
    ask.mockResolvedValueOnce(true);
    expect(await fetchQuiet()).toBe(true);
    expect(ask).toHaveBeenLastCalledWith(QUIET_CMD);
    ask.mockResolvedValueOnce(false);
    expect(await fetchQuiet()).toBe(false);
    ask.mockResolvedValueOnce("yes");
    expect(await fetchQuiet()).toBe(false);
    ask.mockRejectedValueOnce(new Error("no window"));
    expect(await fetchQuiet()).toBe(false);
  });

  it("is heard by his page, and asked as it starts without undoing a newer word", () => {
    expect(main).toContain(
      "  await listen<unknown>(QUIET_EVENT, (e) => {\n    const q = parseQuiet(e.payload);\n    if (q === null) return;\n    quietEvents += 1;\n    quiet = q;\n  });",
    );
    expect(main).toContain(
      "  const quietHeard = quietEvents;\n  void fetchQuiet().then((q) => {\n    quiet = afterAsking(q, quietHeard, quietEvents, quiet);\n  });",
    );
  });

  /** His habits, his hops and his reminders alone: a question, its answer,
   * his voice and his bow go on, but for reading aloud what was typed. Each line's own test holds its place
   * (acts, hop, away and adrift.test.ts); this one, that there are no more. */
  it("stops his habits, his hops, his reminders, his tips and his reading aloud, says so over his head, and nothing else", () => {
    const code = main.replace(/\/\*[\s\S]*?\*\/|^\s*\/\/.*$/gm, "");
    const uses = code.split("\n").filter((l) => /\bquiet\b/.test(l)).map((l) => l.trim());
    expect(uses).toEqual([
      'import { QUIET_EVENT, fetchQuiet, parseQuiet } from "./quiet";',
      "let quiet = false;",
      "const speak = readTyped && !quiet && companion.speaks();",
      // What a turn they stopped had done is said all the same.
      "free: mayTip({ ended: turn.ended, speaking: speech.busy, standing: bubbleClock.standing, touring: tour.active || tourLeaving, quiet: false, hidden: status?.parked === true }),",
      "if (!reminders.hear(frame.schedule_id, frame.text, quiet, frame.once)) return;",
      'companion.on("widget", (frame) => hop.heard(frame.name, frame.payload, turn.ended ? null : turn.turnId, quiet));',
      "const may = mayTip({ ended: turn.ended, speaking: speech.busy, standing: bubbleClock.standing, touring: tour.active || tourLeaving, quiet, hidden: status?.parked === true });",
      "const signs = { muted, adrift: !onTour && adrift.at(now), quiet: !onTour && quiet };",
      "alone: !busy && !quiet && !bubbleClock.standing && !arranging(),",
      "const due = reminders.tick(dt, { turnId: turn.turnId, ended: turn.ended, speaking: speech.busy && !tour.active, standing: bubbleClock.standing, away, quiet });",
      'place: rehearsal ? "desk" : tour.active ? tour.place : quiet ? null : turn.place,',
      "quiet = q;",
      "quiet = afterAsking(q, quietHeard, quietEvents, quiet);",
    ]);
  });
});
