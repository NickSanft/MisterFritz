import { describe, expect, it } from "vitest";
import { Choice } from "./rungs";

const [DISC, LARGE, SMALL] = [{ name: "original", bits: 24e6 }, { name: "large", bits: 8e6 }, { name: "small", bits: 3e6 }];
const here = { now: 100, line: 50e6, ahead: 12 };

describe("which picture a friend gets", () => {
  it("is the best one the line carries with some room, else the smallest", () => {
    const choice = new Choice([DISC, LARGE, SMALL]);
    expect([460e6, 34e6, 33e6, 12e6, 11e6, 3e6, 1e5].map((line) => choice.best(line, 0)))
      .toEqual(["original", "original", "large", "large", "small", "small", "small"]);
  });

  it("is a small file's own, though more is made of it than is in it", () => {
    const choice = new Choice([{ name: "original", bits: 2e6 }, LARGE, SMALL]);
    expect(choice.best(50e6, 0)).toBe("original");
    expect(choice.best(1e6, 0)).toBe("original");
  });

  it("gets better once enough of the film is here, and not before", () => {
    const choice = new Choice([DISC, LARGE, SMALL]);
    expect(choice.look({ ...here, at: "large", ahead: 9 })).toBe("large");
    expect(choice.look({ ...here, at: "large" })).toBe("original");
  });

  it("stays through a slow piece, and gives way before it runs dry", () => {
    const choice = new Choice([DISC, LARGE, SMALL]);
    expect(choice.look({ ...here, at: "original", line: 10e6 })).toBe("original");
    // Little is here, but the line carries it.
    expect(choice.look({ ...here, at: "original", line: 27e6, ahead: 3 })).toBe("original");
    expect(choice.look({ ...here, at: "original", line: 12e6, ahead: 7 })).toBe("large");
  });

  it("isn't tried again at once where it failed, and later each time", () => {
    const choice = new Choice([DISC, LARGE, SMALL]);
    choice.failed("original", 0);
    expect([1, 29, 30].map((now) => choice.best(50e6, now))).toEqual(["large", "large", "original"]);
    choice.failed("original", 40);
    expect([99, 100].map((now) => choice.best(50e6, now))).toEqual(["large", "original"]);
    for (let i = 0; i < 9; i++) choice.failed("original", 100);
    expect([699, 700].map((now) => choice.best(50e6, now)), "ten minutes at the longest").toEqual(["large", "original"]);
  });

  it("leaves at once one that failed, and has the smallest where they all did", () => {
    const choice = new Choice([DISC, LARGE, SMALL]);
    choice.failed("original", 0);
    expect(choice.look({ ...here, now: 1, at: "original" })).toBe("large");
    choice.failed("large", 0);
    choice.failed("small", 0);
    expect(choice.best(50e6, 1)).toBe("small");
    expect(choice.look({ ...here, now: 1, at: "small" })).toBe("small");
    expect(choice.look({ ...here, now: 1, at: "gone" })).toBe("small");
  });
});
