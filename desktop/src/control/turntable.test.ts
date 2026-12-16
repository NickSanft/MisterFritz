import { describe, expect, it } from "vitest";
import { CLOSEST, DEG_PER_PX, Turntable, facing, seenFrom } from "./turntable";

const there = (t: Turntable) => {
  t.step(Infinity);
  return t.at;
};

describe("the turntable", () => {
  it("counts a turn from the front, either way round", () => {
    for (const [deg, is] of [[0, 0], [90, 90], [180, 180], [181, -179], [-180, 180], [-90, -90], [360, 0], [-450, -90]]) {
      expect(facing(deg), `${deg}`).toBe(is);
    }
  });

  it("says which side of him shows", () => {
    expect([0, 30, 90, 180, 270, -30, 400].map(seenFrom)).toEqual([
      "from the front", "from the front", "from his right", "from behind", "from his left", "from the front", "from the front",
    ]);
  });

  it("turns him the way he is dragged, and on past his back", () => {
    const t = new Turntable();
    t.drag(100, 0, 400);
    expect(there(t).yaw).toBeCloseTo(100 * DEG_PER_PX);
    for (let i = 0; i < 5; i++) t.drag(100, 0, 400);
    expect(there(t).yaw, "never unwound").toBeCloseTo(600 * DEG_PER_PX);
    t.drag(-600, 0, 400);
    expect(there(t).yaw).toBeCloseTo(0);
  });

  it("turns him to a side the shorter way round", () => {
    const t = new Turntable();
    t.turn(350);
    t.face(0);
    expect(there(t).yaw).toBe(360);
    t.face(90);
    expect(there(t).yaw).toBe(450);
    expect(t.facing).toBe(90);
  });

  it("comes closer by steps, so far and no further, and back to all of him", () => {
    const t = new Turntable();
    expect([t.whole, t.closest]).toEqual([true, false]);
    for (let i = 0; i < 9; i++) t.closer(1);
    expect(there(t).zoom).toBeCloseTo(CLOSEST);
    expect([t.whole, t.closest]).toEqual([false, true]);
    for (let i = 0; i < 9; i++) t.closer(-1);
    expect(there(t).zoom).toBe(1);
    expect([t.whole, t.closest]).toEqual([true, false]);
  });

  it("moves up and down him only when closer than all of him, and stops at his crown and his feet", () => {
    const t = new Turntable();
    t.drag(0, 50, 400);
    expect(there(t).rise).toBe(0.5);
    t.closer(1);
    // Half as close again, a third of him is out of view: a quarter of the
    // stage is half of that third, from his middle to his crown.
    t.drag(0, 100, 400);
    expect(there(t).rise).toBeCloseTo(1);
    t.drag(0, 400, 400);
    expect(there(t).rise).toBe(1);
    t.drag(0, -4000, 400);
    expect(there(t).rise).toBe(0);
  });

  it("eases there, and says when it has", () => {
    const t = new Turntable();
    expect(t.still).toBe(true);
    t.face(180);
    t.step(1 / 60);
    expect(t.still).toBe(false);
    expect(t.at.yaw).toBeGreaterThan(5);
    expect(t.at.yaw).toBeLessThan(60);
    for (let i = 0; i < 120; i++) t.step(1 / 60);
    expect(t.still).toBe(true);
    expect(t.at.yaw).toBeCloseTo(180, 1);
  });

  it("makes room for a pose", () => {
    const t = new Turntable();
    t.room(1.25);
    expect(t.still).toBe(false);
    expect(there(t).tall).toBe(1.25);
  });
});
