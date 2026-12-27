/** What a stopped turn had done, where its reply isn't shown (plan 27). */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { BY_THEN_WAITS_MS, ByThen } from "./byThen";

const SET = "By then I had already set a reminder for four.";
const NOTHING = { show: null, keep: [] };

describe("what a stopped turn had done", () => {
  it("is said once nothing of his is there, each by itself", () => {
    const b = new ByThen();
    b.hear(` ${SET} `, 0);
    b.hear("By then I had already put up the poll.", 5);
    expect(b.next(10, { asking: false, free: false })).toEqual(NOTHING);
    expect(b.next(20, { asking: false, free: true })).toEqual({ show: SET, keep: [] });
    expect(b.next(30, { asking: false, free: false })).toEqual(NOTHING);
    expect(b.next(40, { asking: false, free: true })).toEqual({ show: "By then I had already put up the poll.", keep: [] });
    expect(b.next(50, { asking: false, free: true })).toEqual(NOTHING);
  });

  it("is only kept once they have asked something else, which he answers knowing it", () => {
    const b = new ByThen();
    b.hear(SET, 0);
    b.hear("Another.", 1);
    expect(b.next(10, { asking: true, free: false })).toEqual({ show: null, keep: [SET, "Another."] });
    expect(b.next(20, { asking: false, free: true })).toEqual(NOTHING);
  });

  it("is only kept when it has waited too long", () => {
    const b = new ByThen();
    b.hear(SET, 1000);
    expect(b.next(1000 + BY_THEN_WAITS_MS, { asking: false, free: false })).toEqual(NOTHING);
    expect(b.next(1001 + BY_THEN_WAITS_MS, { asking: false, free: true })).toEqual({ show: null, keep: [SET] });
  });

  it("is nothing for a turn that had done nothing, or an older brain's", () => {
    const b = new ByThen();
    for (const none of [undefined, "", " "]) b.hear(none, 0);
    expect(b.next(1, { asking: false, free: true })).toEqual(NOTHING);
  });

  /** The page: from a turn whose reply isn't shown alone, as that says it
   * itself; parked too; never over a reminder, his voice or the tour. */
  it("is heard and told by the page", () => {
    const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
    expect(main).toContain("if (ofHushed(frame) || frame.turn_id !== turn.turnId) byThen.hear(frame.by_then, performance.now());");
    const timer = main.slice(main.indexOf("const then = byThen.next("));
    const body = timer.slice(0, timer.indexOf("}, 250);"));
    expect(body).toContain("asking: cancelFirst(turn) !== null,");
    expect(body).toContain(
      "free: mayTip({ ended: turn.ended, speaking: speech.busy, standing: bubbleClock.standing, touring: tour.active || tourLeaving, quiet: false, hidden: status?.parked === true }),",
    );
    expect(body).toContain("for (const text of then.keep) void said.send(noteReport(text));");
    expect(body).toContain('if (then.show !== null) apply({ kind: "tip", text: then.show });');
  });
});
