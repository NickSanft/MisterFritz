import { describe, expect, it } from "vitest";
import { NODES, threadLong, type NodeName } from "./circle";
import { SPARK_REST_S, SPARK_S, SPARK_STEP, SPARK_TAIL, Spark, drawSpark, sparkAt } from "./spark";

const ALL: readonly NodeName[] = NODES;
/** The threads it runs, in order, over `seconds`, looked at `every` so often. */
function ran(s: Spark, lit: readonly NodeName[], seconds: number, from = 0, every = 0.25): NodeName[] {
  const seen: NodeName[] = [];
  for (let t = from; t < from + seconds; t += every) {
    const at = s.at(t, lit);
    if (at && at.name !== seen.at(-1)) seen.push(at.name);
  }
  return seen;
}
const TURN = SPARK_S + SPARK_REST_S;

describe("the spark", () => {
  it("runs out along each lit thread in its turn, one at a time, with a rest between", () => {
    const s = new Spark();
    expect(s.at(0, ALL)).toBeNull();
    expect(s.next(300)).toBe(SPARK_REST_S);
    expect(s.at(SPARK_REST_S - 0.01, ALL)).toBeNull();
    expect(s.at(SPARK_REST_S, ALL)).toEqual({ name: NODES[0], along: 0 });
    expect(s.at(SPARK_REST_S + SPARK_S / 2, ALL)).toEqual({ name: NODES[0], along: 0.5 });
    expect(s.at(TURN, ALL)).toBeNull();
    expect(s.next(300)).toBe(TURN + SPARK_REST_S);
    expect(s.at(TURN + SPARK_REST_S + 1, ALL)?.name).toBe(NODES[1]);
    expect(ran(new Spark(), ALL, 6 * TURN + 1)).toEqual([...NODES, NODES[0]]);
    expect(ran(new Spark(), ["desk", "agenda"], 3 * TURN + 1)).toEqual(["agenda", "desk", "agenda"]);
    expect(ran(new Spark(), ["weather"], TURN)).toEqual(["weather"]);
  });

  it("goes out with its thread, and the next one is another's", () => {
    const s = new Spark();
    expect(s.at(SPARK_REST_S + 1, ["clock", "desk"])?.name).toBe("clock");
    s.at(SPARK_REST_S + 2, ["clock", "desk"]);
    expect(s.at(SPARK_REST_S + 3, ["desk"])).toBeNull();
    expect(s.next(300)).toBe(2 * SPARK_REST_S + 3);
    expect(s.at(2 * SPARK_REST_S + 3, ["clock", "desk"])?.name).toBe("desk");
  });

  it("waits while no thread is lit", () => {
    const s = new Spark();
    expect(s.at(50, [])).toBeNull();
    expect(s.next(300)).toBe(50 + SPARK_REST_S);
    expect(s.at(50 + SPARK_REST_S, ["inbox"])?.name).toBe("inbox");
  });

  it("is drawn again at each few pixels of its way", () => {
    const s = new Spark();
    s.at(SPARK_REST_S, ALL);
    const long = threadLong(285);
    const step = s.next(long) - SPARK_REST_S;
    expect((step / SPARK_S) * long).toBeCloseTo(SPARK_STEP, 9);
    s.at(SPARK_REST_S + 1, ALL);
    expect(s.next(long)).toBeCloseTo(SPARK_REST_S + 1 + step, 9);
    // Its tail reaches past where it was: it runs, and doesn't hop.
    expect(SPARK_TAIL).toBeGreaterThan(SPARK_STEP);
    // A thread of no length is no reason to draw it without end.
    expect(s.next(0) - SPARK_REST_S - 1).toBe(SPARK_S);
  });
});

describe("drawing it", () => {
  const thread = { from: { x: 0, y: 0 }, to: { x: 100, y: 0 } };
  /** Its parts: how light each is, and from where to where along x. */
  function parts(along: number, presence = 1): { alpha: number; from: number; to: number }[] {
    const out: { alpha: number; from: number; to: number }[] = [];
    let [x0, x1] = [0, 0];
    const c = {
      globalAlpha: 1,
      save() {}, restore() {}, beginPath() {},
      moveTo: (x: number) => void (x0 = x),
      lineTo: (x: number) => void (x1 = x),
      arc: (x: number, _y: number, r: number) => void ([x0, x1] = [x - r, x + r]),
      stroke() { out.push({ alpha: this.globalAlpha, from: x0, to: x1 }); },
      fill() { out.push({ alpha: this.globalAlpha, from: x0, to: x1 }); },
    };
    drawSpark(c as unknown as CanvasRenderingContext2D, thread, along, presence, "accent");
    return out;
  }

  it("is a faint head with its tail going out behind it", () => {
    const [head, ...tail] = parts(0.5);
    expect(sparkAt(thread, 0.5)).toEqual({ x: 50, y: 0 });
    expect(head!.alpha).toBeCloseTo(0.3, 9);
    expect(tail[0]!.from).toBe(50);
    expect(tail.at(-1)!.to).toBeCloseTo(50 - SPARK_TAIL, 9);
    const lights = [head!, ...tail].map((p) => p.alpha);
    expect(lights).toEqual([...lights].sort((a, b) => b - a));
  });

  it("comes up and goes out along its way, and fades with the circle", () => {
    expect(parts(0)[0]!.alpha).toBe(0);
    expect(parts(1)[0]!.alpha).toBeCloseTo(0, 9);
    expect(parts(0.1)[0]!.alpha).toBeLessThan(parts(0.3)[0]!.alpha);
    expect(parts(0.5, 0.5)[0]!.alpha).toBeCloseTo(0.15, 9);
  });
});
