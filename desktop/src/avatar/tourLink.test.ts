/**
 * The tour on the wire (plans/20-demo-tour.md, T2): the names the shell
 * has, and the page's three answers.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";
import fixture from "./wire.fixture.json";
import {
  TOUR_APPEAR_EVENT,
  TOUR_GONE_CMD,
  TOUR_HALT_EVENT,
  TOUR_LEAVE_EVENT,
  TOUR_PAUSE_EVENT,
  TOUR_RESUME_EVENT,
  TOUR_SHOWS_CMD,
  TOUR_SOUND_EVENT,
  TOUR_STAY_EVENT,
  TOUR_STEP_DONE_CMD,
  TOUR_STEP_EVENT,
  TOUR_STOP_CMD,
  parseHalt,
  parseSound,
  sendShows,
  sendStepDone,
  sendTourGone,
  sendTourStop,
  showsArgs,
  stepDoneArgs,
  tourGoneArgs,
  tourStopArgs,
} from "./tourLink";

describe("the tour's names", () => {
  it("are the shell's", () => {
    const e = fixture.events;
    expect([TOUR_STEP_EVENT, TOUR_PAUSE_EVENT, TOUR_RESUME_EVENT, TOUR_HALT_EVENT, TOUR_APPEAR_EVENT, TOUR_LEAVE_EVENT, TOUR_STAY_EVENT]).toEqual([
      e.tourStep,
      e.tourPause,
      e.tourResume,
      e.tourHalt,
      e.tourAppear,
      e.tourLeave,
      e.tourStay,
    ]);
    expect(TOUR_SOUND_EVENT).toBe(e.tourSound);
    const c = fixture.commands;
    expect([TOUR_STEP_DONE_CMD, TOUR_STOP_CMD, TOUR_GONE_CMD]).toEqual([c.tourStepDone.name, c.tourStop.name, c.tourGone.name]);
    expect(Object.keys(stepDoneArgs(1, 2))).toEqual(c.tourStepDone.args);
    expect(Object.keys(tourStopArgs(1, "turn"))).toEqual(c.tourStop.args);
    expect(Object.keys(tourGoneArgs(1))).toEqual(c.tourGone.args);
    expect(TOUR_SHOWS_CMD).toBe(c.tourShows.name);
    expect(Object.keys(showsArgs(1, { turn: 2, card: null, fallback: null, lastsMs: 1 }))).toEqual(c.tourShows.args);
    // The stops the page may ask for are the shell's (tour.rs's from_page).
    expect(fixture.tourPageStops).toEqual(["turn", "reminder"]);
    expect(fixture.tourPageStops.every((s) => fixture.tourStops.includes(s))).toBe(true);
  });
});

describe("the panel's sound toggle", () => {
  it("is on or off, or nothing", () => {
    expect(parseSound(true)).toBe(true);
    expect(parseSound(false)).toBe(false);
    for (const bad of [null, "false", 0, {}, undefined]) expect(parseSound(bad), String(bad)).toBeNull();
  });
});

describe("why the tour stopped", () => {
  it("is one of the shell's stops, or nothing", () => {
    for (const why of fixture.tourStops) expect(parseHalt({ why })).toBe(why);
    for (const bad of [null, "turn", {}, { why: "later" }, { why: 3 }, { why: "Turn" }]) {
      expect(parseHalt(bad), JSON.stringify(bad)).toBeNull();
    }
  });
});

describe("the page's answers", () => {
  it("send what the shell reads, and a failure is only logged", async () => {
    const call = vi.fn(async () => null);
    await sendStepDone(4, 7, call);
    await sendTourStop(4, "reminder", call);
    await sendTourGone(4, call);
    await sendShows(4, { turn: 8, card: "desk", fallback: "covered", lastsMs: 9400 }, call);
    expect(call.mock.calls).toEqual([
      [TOUR_STEP_DONE_CMD, { instance: 4, turn: 7 }],
      [TOUR_STOP_CMD, { instance: 4, why: "reminder" }],
      [TOUR_GONE_CMD, { instance: 4 }],
      [TOUR_SHOWS_CMD, { instance: 4, turn: 8, card: "desk", fallback: "covered", lastsMs: 9400 }],
    ]);
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const fails = vi.fn(async () => {
      throw "window 3 isn't his now";
    });
    await expect(sendStepDone(3, 1, fails)).resolves.toBeUndefined();
    await expect(sendTourStop(3, "turn", fails)).resolves.toBeUndefined();
    await expect(sendTourGone(3, fails)).resolves.toBeUndefined();
    await expect(sendShows(3, { turn: 1, card: null, fallback: "other", lastsMs: 1 }, fails)).resolves.toBeUndefined();
    expect(warn).toHaveBeenCalledTimes(4);
    expect(String(warn.mock.calls[0]![0])).toContain(TOUR_STEP_DONE_CMD);
    warn.mockRestore();
  });
});

describe("his page, as main.ts carries the tour out", () => {
  const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
  const of = (from: string, to: string) => {
    const at = main.indexOf(from);
    expect(at, from).toBeGreaterThanOrEqual(0);
    return main.slice(at, main.indexOf(to, at));
  };
  const tick = of("const loop = new PacedLoop(", "}, FPS);");

  it("times his acts by the theme's motion", () => {
    expect(of("const tour = new Tour({", "});")).toContain("  actSeconds: (a) => clips?.[a]?.duration ?? 0,\n  motion: () => motionFactor,\n");
  });

  it("listens for each of the shell's events", () => {
    for (const heard of [
      "await listen<unknown>(TOUR_STEP_EVENT, (e) => perform(e.payload));",
      "await listen(TOUR_PAUSE_EVENT, () => tour.pause());",
      "await listen(TOUR_RESUME_EVENT, () => tour.resume());",
      "const why = parseHalt(e.payload);\n    if (why !== null) leaveOff(why !== \"finished\");",
      "await listen(TOUR_APPEAR_EVENT, () => {\n    tourLeaving = false;\n    dissolve?.jump(true);\n  });",
      "await listen(TOUR_LEAVE_EVENT, () => {\n    if (status?.parked === true) {\n      void sendTourGone(instance);\n      return;\n    }\n    tourLeaving = true;\n    tourGoneTold = false;\n  });",
      "await listen(TOUR_STAY_EVENT, () => {\n    tourLeaving = false;\n    if (status?.parked === true) dissolve?.jump(false);\n  });",
      "await listen<unknown>(TOUR_SOUND_EVENT, (e) => {\n    if (parseSound(e.payload) === false && tour.active) speech.stop();\n  });",
    ]) expect(main).toContain(heard);
  });

  it("performs a step only over a turn that is over, and gives way to the brain's", () => {
    const perform = of("function perform(", "\n}\n");
    const order = [
      "const m = parseStep(payload);\n  if (m === null) return;",
      "if (!turn.ended && !touring(turn.turnId)) {\n    void sendTourStop(instance, \"turn\");\n    return;\n  }",
      "speech.stop();",
      "const begun = tour.perform(m);",
      "if (begun.bubble !== null) apply({ kind: \"tour\", turnId: begun.turnId, text: begun.bubble });",
      "else if (touring(turn.turnId)) bubbleClock.end(0);",
      "if (say === null) return line(false);",
    ];
    const at = order.map((s) => perform.indexOf(s));
    expect(at.every((i) => i >= 0), JSON.stringify(at)).toBe(true);
    expect([...at].sort((a, b) => a - b)).toEqual(at);
    expect(main).toContain("const touring = (id: string | null): boolean => id !== null && id.startsWith(TOUR_PREFIX);");
  });

  it("stops it for a question or a reminder, in the shell too, and cuts his line", () => {
    expect(of("function stopTour(", "\n}\n")).toContain("if (tour.active || tourLeaving) leaveOff(true);\n");
    // In the shell though its first step has yet to come here.
    expect(of("function stopTour(", "\n}\n")).toMatch(/\n  void sendTourStop\(instance, why\);$/);
    expect(of("function stopTour(", "\n}\n")).not.toContain("return");
    expect(of("function leaveOff(", "\n}\n")).toContain("tour.halt();\n  if (cut && touring(turn.turnId)) speech.stop();");
    expect(of("function ask(", "\n}\n")).toContain("speech.stop();\n  stopTour(\"turn\");");
    expect(tick).toContain("if (due) {\n    stopTour(\"reminder\");\n    apply({ kind: \"reminder\", ...due });\n  }");
  });

  it("tells each step done once he is home from any hop, and his going once he is gone", () => {
    const hopped = tick.indexOf("  hop.tick({");
    const done = tick.indexOf("  const done = tour.tick(dt, hop.busy);\n  if (done !== null) void sendStepDone(instance, done);");
    expect(hopped).toBeGreaterThan(0);
    expect(done).toBeGreaterThan(hopped);
    // What the step shows is told before it is done, while its turn is the one in hand.
    const shows = tick.indexOf("  const shows = tour.showsNow();\n  if (shows !== null) void sendShows(instance, shows);\n");
    expect(shows).toBeGreaterThan(hopped);
    expect(shows).toBeLessThan(done);
    // A hop done where he stands makes the step fall back, for the reason
    // he had, before what it shows is told.
    const fell = tick.indexOf("  const stayed = tour.active ? hop.stayedFor(tour.turn) : null;\n  if (stayed !== null) tour.fallBack(stayed);\n");
    expect(fell).toBeGreaterThan(hopped);
    expect(fell).toBeLessThan(shows);
    expect(tick).toContain("if (tourLeaving && !tourGoneTold && (dissolve === null || vanished)) {\n    tourGoneTold = true;\n    void sendTourGone(instance);\n  }");
    expect(tick.indexOf("void sendTourGone(instance);")).toBeGreaterThan(tick.indexOf("const vanished = dissolve?.vanished ?? false;"));
  });

  it("has him whole again once he is hidden after it", () => {
    expect(of("function onStatus(", "\n}\n")).toContain("if (next.parked && tourLeaving) {\n    tourLeaving = false;\n    dissolve?.jump(false);\n  }");
  });

  it("names no one, and logs none of his lines", () => {
    for (const quiet of ["console.log", "console.info", "console.debug"]) expect(main).not.toContain(quiet);
    const perform = of("function perform(", "\n}\n");
    expect(perform).not.toContain("console.");
  });
});
