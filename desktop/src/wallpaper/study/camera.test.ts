import { describe, expect, it } from "vitest";
import { EYE_X, FLOOR_Y, HIGH, ROSE, UNASKED, WALL, at, fallOn, floorAt, sheetOn, swept, thrown, toSheet, wallY, type Fall } from "./camera";
import { PANE, WINDOW } from "./tracery";

/** Where a point of the glass comes to on the floor. */
function landing(x: number, y: number, fall: Fall): [number, number] {
  // The rows of the floor each take a height of the glass: the one that takes
  // this one.
  let [near, far] = [FLOOR_Y + 0.5, 4000];
  for (let i = 0; i < 60; i++) {
    const row = (near + far) / 2;
    if (thrown(row, row + 1, fall, PANE.x).glass > y) near = row;
    else far = row;
  }
  const row = thrown(near, near + 1, fall, PANE.x);
  return [row.x + (x - PANE.x) * row.scale, near];
}

describe("the study's camera", () => {
  it("has the far wall end where the floor begins, and the floor as far off as it was put", () => {
    expect(wallY(0)).toBeCloseTo(FLOOR_Y);
    for (const away of [2.6, 4, WALL]) expect(floorAt(at(1, 0, away)[1])).toBeCloseTo(away);
    // Straight ahead stays straight ahead, however far.
    for (const away of [2, 5]) expect(at(0, 1, away)[0]).toBe(EYE_X);
  });

  it.each([
    [1920, 1200], [1886, 1103], [1920, 1080], [3440, 1440], [2560, 1440], [1280, 1024], [1080, 1920], [900, 1600], [1366, 768], [5120, 1440],
  ])("stands the whole window on a page %d by %d, from its top to its foot", (width, height) => {
    const s = sheetOn(width, height, 1.5);
    expect(s.left).toBeLessThanOrEqual(WINDOW.x + (width / height < 0.7 ? 80 : -20));
    expect(s.right).toBeGreaterThanOrEqual(WINDOW.x + WINDOW.width + (width / height < 0.7 ? -80 : 20));
    expect((s.right - s.left) * s.unit).toBeCloseTo(width);
    expect(HIGH * s.unit).toBe(height);
    const foot = toSheet(s, 0, height);
    expect([foot[0] - s.left, foot[1] - HIGH].map(Math.round)).toEqual([0, 0].map((v) => expect.closeTo(v)));
  });

  it("has the rose fall round whatever point of the floor it is put on", () => {
    for (const [x, y] of [[1390, 1074], [1250, 1000], [1500, 1100], [1100, 1040]] as const) {
      const [fx, fy] = landing(ROSE.x, ROSE.y, fallOn(x, y)!);
      expect(Math.abs(fx - x), `${x}, ${y}`).toBeLessThan(1.5);
      expect(Math.abs(fy - y), `${x}, ${y}`).toBeLessThan(1.5);
    }
  });

  it("keeps it on the floor and in the room for one it can't reach, and has none off the floor", () => {
    for (const y of [0, 500, FLOOR_Y, Number.NaN]) expect(fallOn(1200, y), String(y)).toBeNull();
    for (const [x, y] of [[-900, 1000], [3000, 1000], [1250, 5000], [1250, FLOOR_Y + 7]] as const) {
      const fall = fallOn(x, y)!;
      const [, fy] = landing(ROSE.x, ROSE.y, fall);
      expect(Math.abs(fall.across)).toBeLessThanOrEqual(0.42);
      expect(fy).toBeGreaterThan(FLOOR_Y + 40);
      expect(fy).toBeLessThan(HIGH);
    }
    expect(UNASKED).toEqual(fallOn(1390, 1074));
  });

  it("carries the light through the air from the glass to where it falls", () => {
    // At the glass it is the glass; as it lands, a point is where the floor has it.
    const start = swept(0, UNASKED, PANE.x, PANE.y);
    expect([start.x, start.y, start.scale]).toEqual([expect.closeTo(PANE.x), expect.closeTo(PANE.y), 1]);
    const [fx, fy] = landing(ROSE.x, ROSE.y, UNASKED);
    const into = 7.02 - floorAt(fy);
    const w = swept(into, UNASKED, PANE.x, PANE.y);
    expect(w.x + (ROSE.x - PANE.x) * w.scale).toBeCloseTo(fx, 0);
    expect(w.y + (ROSE.y - PANE.y) * w.scale).toBeCloseTo(fy, 0);
    expect(w.foot).toBeCloseTo(ROSE.y, 0);
  });
});
