import { describe, expect, it } from "vitest";
import type { Film } from "./inStep";
import { called, clock, lobby, type Now, state, unplayable, who } from "./words";

const FILM: Film = {
  at: 0, since: null, plays: false, place: 1, lasts: 5400, for: 0, here: 2, named: 5, holds: false, host: false, anyone: false, wait: false,
};
const NOW: Now = { film: FILM, where: 0, out: false, waits: false, early: false, lost: 0, trouble: "" };
const said = (film: Partial<Film>, now: Partial<Now> = {}) => state({ ...NOW, film: { ...FILM, ...film }, ...now });

describe("the cinema's words", () => {
  it("tells the time as a player does", () => {
    expect([0, 7.9, 754, 3723, -1].map(clock)).toEqual(["0:00", "0:07", "12:34", "1:02:03", "0:00"]);
  });

  it("counts who is here", () => {
    expect([[1, 1], [1, 5], [3, 5]].map(([here, named]) => who({ ...FILM, here, named })))
      .toEqual(["Only you are here", "1 of 5 is here", "3 of 5 are here"]);
  });

  it("says before they join where the film is", () => {
    const at = (film: Partial<Film>) => lobby({ ...FILM, ...film }, 754);
    expect([lobby(null, 0), at({ lasts: 0 }), at({}), at({ plays: true }), at({ at: 754 }), at({ at: 5400 })]).toEqual([
      "One moment…", "There is no film in here yet.", "It hasn't begun yet.", "It is on: 12:34 of 1:30:00.", "It stands at 12:34 of 1:30:00.",
      "It has come to its end.",
    ]);
  });

  it("says nothing while the film runs", () => {
    expect(said({ plays: true, since: 5 })).toBe("");
    expect(said({ plays: true, since: 5 }, { waits: true })).toBe("Fetching the film…");
    expect(said({ plays: true, since: 5 }, { early: true }), "but why it stands still").toMatch(/missing here/);
  });

  it("tells a host what to press, and the others whom they wait for", () => {
    expect([said({ holds: true }), said({}), said({ holds: true, at: 9 }), said({ at: 9 }), said({ at: 5400 })]).toEqual([
      "Press play when everybody is here.", "It begins when a host presses play.", "It stands for everybody.",
      "It stands. It goes on when a host presses play.", "The end.",
    ]);
    expect([2, 1, 0].map((n) => said({ plays: true, for: n }))).toEqual(["Starts once 2 more are ready…", "Starts once one more is ready…", "Starts…"]);
  });

  it("puts what is wrong before what is on", () => {
    expect(said({ plays: true, since: 5 }, { lost: 2 }), "it comes back by itself, mostly").toBe("");
    expect(said({ plays: true, since: 5 }, { lost: 3 })).toMatch(/doesn't answer/);
    expect(said({}, { trouble: "cant", lost: 3 })).toMatch(/can't play the film.*iPhone needs iOS 17\.1/);
    expect(said({}, { trouble: "enough" })).toMatch(/more than once/);
    expect([said({ lasts: 0 }), said({}, { trouble: "none" })]).toEqual(Array(2).fill("There is no film in here yet. It comes up by itself."));
    expect(said({ plays: true, since: 5 }, { out: true, where: 754 })).toBe("You have stopped it for yourself. The others are at 12:34.");
  });

  it("names the pictures, and why one isn't for them", () => {
    const one = (name: string, height: number, bright = false) => called({ name, height, bright, plays: true });
    expect([one("original", 2160, true), one("original", 804), one("large", 1080)]).toEqual(["Original, 4K HDR", "Original, 804p", "1080p"]);
    const chrome = "Mozilla/5.0 (X11) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/150.0.0.0 Safari/537.36";
    expect(unplayable(`${chrome} Edg/150.0.0.0`)).toMatch(/HEVC Video Extensions/);
    expect(unplayable(chrome)).toBe("This browser can't play the film's own picture.");
    expect(unplayable("Mozilla/5.0 (X11; rv:150.0) Gecko/20100101 Firefox/150.0")).toMatch(/Chrome or Edge/);
  });
});
