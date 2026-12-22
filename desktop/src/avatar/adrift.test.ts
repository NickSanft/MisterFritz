/**
 * Whether he has been without his brain a while (adrift.ts; plan 22, R4),
 * and his page showing it over his head.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { ADRIFT_AFTER_MS, Adrift } from "./adrift";
import fixture from "./wire.fixture.json";

const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
const LATER = 1_000 + ADRIFT_AFTER_MS;

describe("whether he has been without his brain a while", () => {
  it("waits as long as the tray's icon does", () => {
    expect(ADRIFT_AFTER_MS).toBe(fixture.adriftAfterMs);
  });

  it("starts without it, and says so ten seconds on", () => {
    const a = new Adrift(1_000);
    expect(a.at(1_000)).toBe(false);
    expect(a.at(LATER - 1)).toBe(false);
    expect(a.at(LATER)).toBe(true);
  });

  it("never says so once he has it, until it has been gone as long again", () => {
    const a = new Adrift(1_000);
    a.heard(true, 1_500);
    expect(a.at(LATER * 10)).toBe(false);
    a.heard(false, 50_000);
    expect(a.at(50_000 + ADRIFT_AFTER_MS - 1)).toBe(false);
    expect(a.at(50_000 + ADRIFT_AFTER_MS)).toBe(true);
    a.heard(true, 70_000);
    expect(a.at(70_000)).toBe(false);
  });

  it("counts from when it went, not from the last try", () => {
    const a = new Adrift(0);
    a.heard(true, 0);
    // Offline, connecting, offline again: still without it since the first.
    for (const t of [1_000, 3_000, 9_000]) a.heard(false, t);
    expect(a.at(LATER - 1)).toBe(false);
    expect(a.at(LATER)).toBe(true);
    // Trying again leaves it up.
    a.heard(false, LATER + 5);
    expect(a.at(LATER + 5)).toBe(true);
    // A link that dropped and mended in between shows nothing.
    const b = new Adrift(0);
    b.heard(true, 0);
    b.heard(false, 1_000);
    b.heard(true, 2_000);
    expect(b.at(LATER)).toBe(false);
    b.heard(false, 9_000);
    expect(b.at(LATER)).toBe(false);
  });

  it("says how long until it says so, for a page that must be woken for it", () => {
    const a = new Adrift(1_000);
    expect(a.untilAdrift(1_000)).toBe(ADRIFT_AFTER_MS);
    expect(a.untilAdrift(LATER - 1)).toBe(1);
    expect(a.untilAdrift(LATER), "already").toBeNull();
    a.heard(true, LATER);
    expect(a.untilAdrift(LATER), "he has it").toBeNull();
    a.heard(false, 50_000);
    expect(a.untilAdrift(53_000)).toBe(ADRIFT_AFTER_MS - 3_000);
  });
});

describe("his page", () => {
  it("counts from its start, and from every change of the link", () => {
    expect(main).toContain("const adrift = new Adrift(performance.now());");
    expect(main).toContain('  wasOnline = s.link === "online";\n  adrift.heard(wasOnline, performance.now());\n});');
  });

  it("shows it over his head, but not while the tour plays, which needs no brain", () => {
    expect(main).toContain("  const onTour = tour.active || tourLeaving;\n  const signs = { muted, adrift: !onTour && adrift.at(now), quiet: !onTour && quiet };\n  bubble.paint(turn, env, anchor, view, signs, press === null");
  });
});
