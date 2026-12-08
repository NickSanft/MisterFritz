import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import { COMPANION_STATUS_EVENT } from "../shared/link";
import { Freshness, GONE_EVENT, MAX_DELAY_MS, NOW_CMD, SEEN_EVENT, STATUS_CMD, delayOf, parseGone, parseSeen } from "./feed";

const here = path.dirname(fileURLToPath(import.meta.url));

describe("the widgets as the shell passes them on", () => {
  it("are the shell's wire", () => {
    expect(SEEN_EVENT).toBe(fixture.events.widgetSeen);
    expect(GONE_EVENT).toBe(fixture.events.widgetGone);
    expect(NOW_CMD).toBe(fixture.commands.widgetsNow.name);
    expect(STATUS_CMD).toBe(fixture.commands.companionStatus.name);
    expect(COMPANION_STATUS_EVENT).toBe(fixture.events.companionStatus);
  });

  it("are read strictly", () => {
    expect(parseSeen({ name: "clock", ttlS: 120, ageMs: 0, payload: { now: "x" } }))
      .toEqual({ name: "clock", ttlS: 120, ageMs: 0, payload: { now: "x" } });
    for (const bad of [null, [], { name: "", ttlS: 1, ageMs: 0, payload: {} }, { name: "x", ttlS: -1, ageMs: 0, payload: {} },
                       { name: "x", ttlS: 1.5, ageMs: 0, payload: {} }, { name: "x", ttlS: 1 }, { ttlS: 1, ageMs: 0 }]) {
      expect(parseSeen(bad), JSON.stringify(bad)).toBeNull();
    }
  });
});

describe("which widgets are fresh", () => {
  it("holds each for its ttl, and none while the link is down", () => {
    const f = new Freshness();
    f.hear({ name: "clock", ttlS: 120, ageMs: 0, payload: {} }, 1_000);
    expect(f.lit("clock", 1_000, true)).toBe(true);
    expect(f.lit("clock", 120_999, true)).toBe(true);
    expect(f.lit("clock", 121_000, true)).toBe(false);
    expect(f.lit("clock", 2_000, false)).toBe(false);
    expect(f.lit("weather", 2_000, true)).toBe(false);
  });

  it("knows which it has heard at all, fresh or not", () => {
    const f = new Freshness();
    expect(f.known("agenda")).toBe(false);
    f.hear({ name: "agenda", ttlS: 600, ageMs: 0, payload: {} }, 0);
    expect(f.known("agenda")).toBe(true);
    expect(f.lit("agenda", 600_000, true)).toBe(false);
    expect(f.known("agenda"), "stale, still heard").toBe(true);
    expect(f.known("inbox")).toBe(false);
    // One already stale when it came.
    f.hear({ name: "inbox", ttlS: 240, ageMs: 300_000, payload: {} }, 0);
    expect(f.lit("inbox", 0, true)).toBe(false);
    expect(f.known("inbox")).toBe(true);
  });

  it("lets go of one the brain no longer feeds, and of no word of it from before", () => {
    const f = new Freshness();
    f.hear({ name: "inbox", ttlS: 240, ageMs: 0, payload: {} }, 1_000);
    f.hear({ name: "clock", ttlS: 120, ageMs: 0, payload: {} }, 1_000);
    f.forget("inbox", 2_000);
    expect([f.known("inbox"), f.lit("inbox", 2_000, true)]).toEqual([false, false]);
    expect(f.known("clock"), "the others kept").toBe(true);
    expect(f.untilStale(2_000)).toBe(119_000);
    // widgets_now's late answer, with what the shell kept before.
    f.hear({ name: "inbox", ttlS: 240, ageMs: 1_500, payload: {} }, 3_000);
    expect(f.known("inbox")).toBe(false);
    // Fed again since.
    f.hear({ name: "inbox", ttlS: 240, ageMs: 0, payload: {} }, 4_000);
    expect(f.lit("inbox", 4_000, true)).toBe(true);
    // One let go of that was never heard.
    f.forget("agenda", 5_000);
    expect(f.known("agenda")).toBe(false);
  });

  it("are let go of by name, as the shell says", () => {
    expect(parseGone(["agenda", "inbox"])).toEqual(["agenda", "inbox"]);
    expect(parseGone([])).toEqual([]);
    for (const bad of [null, "agenda", { names: ["agenda"] }, ["agenda", 1]]) expect(parseGone(bad), String(bad)).toBeNull();
    // The scene lets go of each, its card and its node (the page itself
    // isn't run here).
    const main = readFileSync(path.join(here, "main.ts"), "utf8");
    const gone = main.slice(main.indexOf("me.listen<unknown>(GONE_EVENT"), main.indexOf("me.listen<unknown>(SEEN_EVENT"));
    expect(gone).toContain("const names = parseGone(e.payload);");
    expect(gone).toContain("fresh.forget(name, now);");
    expect(gone).toContain("if (isWidget(name)) widgets.forget(name, now);");
    expect(gone).toContain("refreshLit();");
    expect(gone).toContain("redrawSoon();");
  });

  it("holds one with no ttl until the next", () => {
    const f = new Freshness();
    f.hear({ name: "desk", ttlS: 0, ageMs: 0, payload: {} }, 0);
    expect(f.lit("desk", 10 ** 12, true)).toBe(true);
    expect(f.untilStale(5)).toBeNull();
  });

  it("counts a late answer's age, and never lets it undo a newer event", () => {
    const f = new Freshness();
    f.hear({ name: "clock", ttlS: 120, ageMs: 0, payload: {} }, 50_000);
    // widgets_now answers after: the clock it knew was heard 90 s ago.
    f.hear({ name: "clock", ttlS: 120, ageMs: 90_000, payload: {} }, 60_000);
    expect(f.lit("clock", 169_000, true)).toBe(true);
    // A weather 119 s old holds for one more second.
    f.hear({ name: "weather", ttlS: 120, ageMs: 119_000, payload: {} }, 60_000);
    expect(f.lit("weather", 60_999, true)).toBe(true);
    expect(f.lit("weather", 61_000, true)).toBe(false);
  });

  it("says when the soonest lit one goes stale", () => {
    const f = new Freshness();
    expect(f.untilStale(0)).toBeNull();
    f.hear({ name: "clock", ttlS: 120, ageMs: 0, payload: {} }, 0);
    f.hear({ name: "weather", ttlS: 1800, ageMs: 0, payload: {} }, 0);
    expect(f.untilStale(10_000)).toBe(110_000);
    expect(f.untilStale(200_000)).toBe(1_600_000);
    expect(f.untilStale(2_000_000)).toBeNull();
  });
});

describe("a timer's wait", () => {
  it("is never longer than a timer can wait", () => {
    expect(MAX_DELAY_MS).toBe(2_147_483_647);
    expect(delayOf(60_050)).toBe(60_050);
    // A widget held for 35 days.
    expect(delayOf(35 * 86_400_000)).toBe(MAX_DELAY_MS);
  });
});
