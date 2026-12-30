import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { type Bye, type Film, InStep, Line, RoomClock, type Said } from "./inStep";
import { TestPlayer, type Ways } from "./testPlayer";

const LASTS = 7200;
/** The same every time: a run that fails can be looked at. */
function chance(seed: number): () => number {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** As much of the cinema as a page sees: cinema/clock.py without its waiting. */
class Cinema {
  film: Film = { at: 0, since: null, plays: false, place: 1, lasts: LASTS, for: 0, here: 1, named: 1, holds: true, host: true, anyone: false, wait: false };
  sockets = new Set<Socket>();
  heard: Said[] = [];
  asked = 0;
  deaf = false;

  now = () => performance.now() / 1000 - 3;
  where = () => (this.film.since === null ? this.film.at : this.film.at + Math.max(0, this.now() - this.film.since));

  says(what: Partial<Film>): void {
    this.film = { ...this.film, ...what };
    for (const one of this.sockets) one.told(this.film);
  }
  play = (at = this.where()) => this.says({ at, since: this.now() + 0.3, plays: true });
  pause = () => this.says({ at: this.where(), since: null, plays: false });
  jump = (at: number) => this.says({ at, since: this.film.plays ? this.now() + 0.3 : null, place: this.film.place + 1 });
}

/** A line with a delay each way, that keeps what it carries in its order. */
class Socket {
  readyState = 0;
  onopen: (() => void) | null = null;
  onmessage: ((event: { data: string }) => void) | null = null;
  onclose: (() => void) | null = null;
  #last = { up: 0, down: 0 };
  #cinema: Cinema;
  #delay: Record<"up" | "down", () => number>;

  constructor(cinema: Cinema, up: () => number, down: () => number) {
    this.#cinema = cinema;
    this.#delay = { up, down };
    this.#carry("up", () => {
      if (cinema.deaf) return;
      cinema.sockets.add(this);
      this.#carry("down", () => {
        this.readyState = 1;
        this.onopen?.();
      });
      this.told(cinema.film);
    });
  }

  send(text: string): void {
    this.#carry("up", () => {
      if (this.#cinema.deaf) return;
      const said = JSON.parse(text) as Said;
      if ("t" in said) this.#cinema.asked++;
      if ("t" in said) this.told({ t: said.t, came: this.#cinema.now(), now: this.#cinema.now() });
      else this.#cinema.heard.push(said);
    });
  }

  told(what: object): void {
    this.#carry("down", () => this.onmessage?.({ data: JSON.stringify(what) }));
  }

  close(): void {
    this.readyState = 3;
    this.#cinema.sockets.delete(this);
  }

  breaks(): void {
    this.close();
    this.onclose?.();
  }

  #carry(way: "up" | "down", what: () => void): void {
    const now = performance.now();
    this.#last[way] = Math.max(this.#last[way], now + this.#delay[way]());
    setTimeout(what, this.#last[way] - now);
  }
}

let cinema: Cinema;
beforeEach(() => {
  vi.useFakeTimers();
  vi.advanceTimersByTime(10_000);
  cinema = new Cinema();
});
afterEach(() => {
  vi.useRealTimers();
});
const pass = (seconds: number) => vi.advanceTimersByTimeAsync(seconds * 1000);

interface More extends Ways {
  up?: () => number;
  down?: () => number;
  ahead?: number;
  slow?: number;
}
function guest({ up = () => 30, down = () => 30, ahead = 500, slow = 0, ...ways }: More = {}) {
  const player = new TestPlayer({ lasts: LASTS, ...ways });
  const clock = new RoomClock(() => (performance.now() / 1000) * (1 + slow) + ahead);
  const byes: Bye[] = [];
  const lost: number[] = [];
  const sockets: Socket[] = [];
  const line = new Line(
    "wss://cinema.test/x/clock",
    clock,
    { film: (film) => step.film(film), open: () => step.open(), lost: (tries) => lost.push(tries), bye: (why) => byes.push(why) },
    () => {
      sockets.push(new Socket(cinema, up, down));
      return sockets.at(-1) as unknown as WebSocket;
    },
  );
  const step = new InStep(player, clock, (what) => line.say(what));
  const off = () => player.currentTime - cinema.where();
  return { player, clock, line, step, byes, lost, sockets, off };
}

/** One whose line brings so many seconds of the film in one, in pieces of six:
 * where it jumps to what it hasn't got, it begins there. */
function fed(pace: number) {
  let [from, began] = [0, performance.now()];
  const gone = () => (performance.now() - began) / 1000;
  const until = () => from + 6 * Math.floor((gone() * pace) / 6);
  const one = guest({
    jumps: (at) => {
      if (at >= from && at < until()) return 0.1;
      [from, began] = [6 * Math.floor(at / 6), performance.now()];
      return 6 / pace;
    },
  });
  setInterval(() => {
    const { player } = one;
    if (!player.paused && player.readyState > 2 && player.currentTime > until() - 0.06) player.stall((until() + 6 - from) / pace - gone());
  }, 50);
  return one;
}
/** For how many of so many seconds its picture moves. */
async function moves(player: TestPlayer, seconds: number): Promise<number> {
  let moved = 0;
  for (let n = 0; n < seconds * 4; n++) {
    const before = player.currentTime;
    await pass(0.25);
    const by = player.currentTime - before;
    if (by > 0.1 && by < 0.4) moved += 0.25;
  }
  return moved;
}

describe("what time it is there", () => {
  it("is within the narrowest of the bounds, on however uneven a line", () => {
    const random = chance(1);
    let [mine, theirs] = [1000, 40];
    const clock = new RoomClock(() => mine);
    const pass = (seconds: number) => ([mine, theirs] = [mine + seconds, theirs + seconds * (1 + 50e-6)]);
    expect(clock.now()).toBe(null);
    let worst = 0;
    for (let n = 0; n < 200; n++) {
      const asked = mine;
      pass(0.02 + (random() < 0.3 ? 0 : random() * 0.4));
      const came = theirs;
      pass(0.03 + (random() < 0.3 ? 0 : random() * 3));
      expect(clock.heard(asked, came, came)).toBe(true);
      if (n > 25) worst = Math.max(worst, Math.abs(clock.now()! - theirs));
      pass(n < 6 ? 0.1 : 10);
    }
    // Half of what the quickest way there and the quickest back differ by, and
    // what two clocks may drift apart until a quick round comes again. An
    // answer three seconds late does no harm.
    expect(worst).toBeLessThan(0.025);
  });

  it("takes two clocks that drift apart for the same as before", () => {
    let [mine, theirs] = [1000, 40];
    const clock = new RoomClock(() => mine);
    for (let n = 0; n < 100; n++) {
      expect(clock.heard(mine - 0.002, theirs - 0.001, theirs - 0.001)).toBe(true);
      [mine, theirs] = [mine + 10, theirs + 10 * (1 + 80e-6)];
    }
  });

  it("forgets what it knew once this device has slept", () => {
    let [mine, theirs] = [1000, 40];
    const clock = new RoomClock(() => mine);
    clock.heard(mine - 0.04, theirs - 0.02, theirs - 0.02);
    [mine, theirs] = [mine + 1, theirs + 3600];             // its own clock stood still
    expect(clock.heard(mine - 0.04, theirs - 0.02, theirs - 0.02)).toBe(false);
    expect(clock.now()).toBeCloseTo(theirs, 3);
  });
});

describe("a player in step", () => {
  it("starts with the others, and stands where they do", async () => {
    const [near, far] = [guest(), guest({ up: () => 140, down: () => 90, ahead: -3, starts: 0.12 })];
    await pass(3);
    expect(near.player.paused).toBe(true);
    expect(cinema.heard).toEqual([{ is: "ready", place: 1 }, { is: "ready", place: 1 }]);
    cinema.play();
    await pass(0.8);
    for (const one of [near, far]) expect(Math.abs(one.off())).toBeLessThan(0.15);
    await pass(12);
    for (const one of [near, far]) {
      expect(Math.abs(one.off())).toBeLessThan(0.045);
      expect(one.player.jumped).toEqual([]);
    }
    cinema.pause();
    await pass(1);
    for (const one of [near, far]) {
      expect(one.player.paused).toBe(true);
      expect(Math.abs(one.player.currentTime - cinema.film.at)).toBeLessThan(0.041);
      expect(one.step.out).toBe(false);
    }
    cinema.play();
    await pass(1);
    for (const one of [near, far]) expect(Math.abs(one.off())).toBeLessThan(0.13);
    await pass(14);
    for (const one of [near, far]) expect(Math.abs(one.off())).toBeLessThan(0.045);
  });

  it("goes where a host jumps, and says when it is there", async () => {
    const one = guest({ jumps: () => 1.2 });
    await pass(2);
    cinema.play();
    await pass(5);
    cinema.heard = [];
    cinema.says({ at: 3000, since: null, place: 2 });
    await pass(1);
    expect(one.player.jumped).toEqual([3000]);
    expect(cinema.heard).toEqual([]);
    await pass(0.5);
    expect(cinema.heard).toEqual([{ is: "ready", place: 2 }]);
    cinema.play(3000);
    await pass(4);
    expect(Math.abs(one.off())).toBeLessThan(0.05);
    expect(one.player.jumped).toEqual([3000]);
    cinema.pause();
    cinema.jump(100);
    await pass(2);
    expect(one.player.currentTime).toBe(100);
  });

  it("joins where the others are, and learns what a jump takes it", async () => {
    cinema.play(500);
    const one = guest({ jumps: () => 1.8 });
    await pass(12);
    expect(Math.abs(one.off())).toBeLessThan(0.05);
    const first = one.player.jumped.length;
    expect(first).toBeLessThanOrEqual(2);
    one.player.stall(6);
    await pass(10.5);
    expect(one.player.jumped.length).toBe(first + 1);
    expect(Math.abs(one.off())).toBeLessThan(0.05);
  });

  it("catches up on a little by playing faster, and on much by a jump", async () => {
    const one = guest();
    await pass(2);
    cinema.play();
    await pass(10);
    one.player.stall(0.7);
    await pass(3);
    expect(one.player.playbackRate).toBeGreaterThan(1.02);
    expect(one.player.playbackRate).toBeLessThanOrEqual(1.05);
    await pass(25);
    expect(one.player.playbackRate).toBe(1);
    expect(Math.abs(one.off())).toBeLessThan(0.045);
    expect(one.player.jumped).toEqual([]);
    expect(cinema.heard.slice(1)).toEqual([]);
    one.player.stall(3);
    await pass(5);
    expect(cinema.heard.slice(1)).toEqual([{ is: "stalled" }, { is: "ready", place: 1 }]);
    expect(one.player.jumped.length).toBe(1);
    expect(Math.abs(one.off())).toBeLessThan(0.05);
  });

  it("has nobody told of a hiccup, nor of its catching up", async () => {
    const one = guest({ jumps: () => 1.5 });
    await pass(2);
    cinema.play();
    await pass(5);
    cinema.heard = [];
    one.player.stall(0.4);
    await pass(5);
    cinema.pause();
    cinema.says({ at: 60, since: cinema.now() - 5, plays: true });       // word of it came late
    await pass(6);
    expect(one.player.jumped.length).toBeGreaterThan(0);
    expect(cinema.heard).toEqual([]);
    expect(Math.abs(one.off())).toBeLessThan(0.05);
  });

  it("shows its film however slowly it starts or jumps", async () => {
    const those: [Ways, number, number][] = [
      [{ starts: 1.1 }, 110, 0.05], [{ starts: 1.9 }, 105, 0.05], [{ jumps: () => 4.5 }, 105, 0.05], [{ jumps: () => 8 }, 95, 0.05],
      [{ starts: 1.5, jumps: () => 6 }, 90, 0.05], [{ jumps: () => 14 }, 40, 5],
    ];
    for (const [ways, least, near] of those) {
      cinema = new Cinema();
      cinema.play(500);
      const one = guest(ways);
      expect(await moves(one.player, 120), JSON.stringify(ways)).toBeGreaterThan(least);
      expect(Math.abs(one.off())).toBeLessThan(near);
      one.step.close();
      one.line.close();
    }
  });

  it("shows it on a line that barely carries it", async () => {
    for (const pace of [1.05, 1.1, 1.3, 2, 6]) {
      cinema = new Cinema();
      cinema.play(500);
      const one = fed(pace);
      expect(await moves(one.player, 120), `${pace}`).toBeGreaterThan(95);
      expect(Math.abs(one.off())).toBeLessThan(0.05);
      one.step.close();
      one.line.close();
    }
  });

  it("doesn't take one slow jump for what they all take", async () => {
    let takes = 0.3;
    const one = guest({ jumps: () => takes });
    await pass(2);
    for (takes of [0.3, 0.3, 6, 0.3]) {
      cinema.play(1000);
      cinema.jump(3000);
      await pass(20);
    }
    one.player.stall(3);
    await pass(4.5);
    expect(one.player.paused).toBe(false);
    expect(Math.abs(one.off())).toBeLessThan(0.3);
  });

  it("starts earlier once it knows how long a start takes", async () => {
    const one = guest({ starts: 0.25 });                     // word of it comes 0.3 s ahead
    await pass(2);
    cinema.play();
    await pass(0.7);
    expect(one.off()).toBeLessThan(-0.2);
    await pass(30);
    cinema.pause();
    await pass(2);
    cinema.play();
    await pass(0.7);
    expect(Math.abs(one.off())).toBeLessThan(0.05);
  });

  it("isn't out where the film stops before its player had begun", async () => {
    const one = guest({ starts: 0.6 });
    await pass(2);
    cinema.play();
    await pass(0.5);
    expect(one.player.paused).toBe(false);
    cinema.pause();
    await pass(2);
    expect([one.step.out, one.player.paused]).toEqual([false, true]);
  });

  it("goes there again where nothing comes", async () => {
    const one = guest();
    await pass(2);
    cinema.play();
    await pass(5);
    one.player.hang();
    await pass(13);
    expect(one.player.jumped.length).toBe(1);
    expect(Math.abs(one.off())).toBeLessThan(0.06);
  });

  it("waits after a place where the film is broken for the others to come by", async () => {
    const [one, other] = [guest({ hole: [20, 24] }), guest()];
    await pass(2);
    cinema.play();
    await pass(22);
    expect(one.player.jumped).toEqual([24.1]);
    expect([one.player.paused, one.step.out, one.player.currentTime]).toEqual([true, false, 24.1]);
    await pass(4);
    expect(one.player.jumped).toEqual([24.1]);
    expect(one.player.paused).toBe(false);
    for (const each of [one, other]) expect(Math.abs(each.off())).toBeLessThan(0.05);
  });

  it("goes on behind it where it is sent into it", async () => {
    const one = guest({ hole: [20, 24] });
    await pass(2);
    cinema.play();
    await pass(2);
    cinema.jump(21);
    await pass(8);
    expect(one.player.paused).toBe(false);
    expect(Math.abs(one.off())).toBeLessThan(0.05);
    cinema.jump(10);
    await pass(2);
    cinema.jump(20.5);
    await pass(3.6);
    expect(one.player.currentTime).toBeGreaterThan(24);
    expect(one.byes).toEqual([]);
  });

  it("doesn't take a slow line for such a place, with what comes later here already", async () => {
    // hls.js keeps what lies ahead when it is sent back.
    let slow = 0.15;
    const one = guest({ jumps: () => slow });
    let has = [[90, 130]];
    Object.defineProperty(one.player, "buffered", { get: () => ({ length: has.length, start: (n: number) => has[n][0], end: (n: number) => has[n][1] }) });
    await pass(2);
    cinema.play(94);
    await pass(9);
    slow = 9;
    one.player.jumped = [];
    cinema.jump(70);
    await pass(8.8);
    expect(one.player.jumped).toHaveLength(1);
    [has, slow] = [[[70, 130]], 0.15];
    await pass(20);
    expect(Math.abs(one.off())).toBeLessThan(0.05);
    expect(one.player.paused).toBe(false);
  });

  it("is stopped by its person where it stands and waits, too", async () => {
    const one = guest({ hole: [20, 40] });
    await pass(2);
    cinema.play();
    await pass(25);
    expect([one.step.early, one.player.paused, one.step.out]).toEqual([true, true, false]);
    one.step.stop();
    await pass(20);
    expect([one.step.early, one.player.paused, one.step.out, cinema.heard.at(-1)]).toEqual([false, true, true, { is: "out" }]);
    one.step.back();
    await pass(8);
    expect(Math.abs(one.off())).toBeLessThan(0.05);
  });

  it("goes back to the others where it is ahead for no such reason", async () => {
    const one = guest();
    await pass(2);
    cinema.play();
    await pass(5);
    one.player.currentTime += 15;                               // the buttons of a phone's own player
    await pass(2);
    expect(Math.abs(one.off())).toBeLessThan(0.05);
  });

  it("leaves alone whom their phone or they themselves have stopped, until they come back", async () => {
    const one = guest();
    await pass(2);
    cinema.play();
    await pass(5);
    one.player.pause();
    await pass(30);
    expect([one.player.paused, one.step.out, cinema.heard.at(-1)]).toEqual([true, true, { is: "out" }]);
    one.step.back();
    await pass(4);
    expect([one.player.paused, one.step.out, cinema.heard.at(-1)]).toEqual([false, false, { is: "ready", place: 1 }]);
    expect(Math.abs(one.off())).toBeLessThan(0.05);
  });

  it("is out where the browser wants a click first", async () => {
    const one = guest();
    one.player.refuses = true;
    await pass(2);
    cinema.play();
    await pass(5);
    expect([one.step.out, cinema.heard.at(-1)]).toEqual([true, { is: "out" }]);
    one.player.refuses = false;
    one.step.back();
    await pass(3);
    expect(Math.abs(one.off())).toBeLessThan(0.05);
  });

  it("comes to the film's end and stays there", async () => {
    const one = guest({ lasts: LASTS - 0.1 });
    await pass(2);
    cinema.jump(LASTS - 5);
    await pass(1);
    cinema.play();
    await pass(5.25);
    cinema.heard = [];
    await pass(0.2);
    cinema.says({ at: LASTS, since: null, plays: false });
    await pass(10);
    expect(one.player.ended).toBe(true);
    expect(one.step.out).toBe(false);
    expect(cinema.heard.filter((said) => "is" in said && said.is !== "ready")).toEqual([]);
  });

  it("leaves nothing running once it is closed", async () => {
    const one = guest();
    await pass(2);
    cinema.play();
    await pass(5);
    one.step.close();
    one.player.pause();
    await pass(1);
    one.line.look();
    cinema.says({ place: 2 });
    one.step.back();
    await pass(1);
    expect([one.player.paused, one.player.jumped, one.step.out]).toEqual([true, [], false]);        // it is its page's again
    one.line.look();                                          // and is still to be answered
    one.line.close();
    await pass(0.2);                                          // what was on its way
    expect(vi.getTimerCount()).toBe(0);
    await pass(60);
    expect(one.sockets.length).toBe(1);
  });
});

describe("the line", () => {
  it("is opened again, and the film runs on meanwhile", async () => {
    const one = guest();
    await pass(2);
    cinema.play();
    await pass(5);
    cinema.deaf = true;
    one.sockets[0].breaks();
    await pass(20);
    expect(one.sockets.length).toBeGreaterThan(1);
    expect(one.player.paused).toBe(false);
    expect(Math.abs(one.off())).toBeLessThan(0.05);
    cinema.jump(900);                                         // it can't know
    cinema.deaf = false;
    cinema.heard = [];
    await pass(25);
    expect(cinema.sockets.size).toBe(1);
    expect(Math.abs(one.off())).toBeLessThan(0.05);
    expect(cinema.heard.at(-1)).toEqual({ is: "ready", place: 2 });
  });

  it("says how it gets on to a cinema that has forgotten it", async () => {
    const one = guest();
    await pass(2);
    cinema.play();
    await pass(5);
    cinema.heard = [];
    one.sockets[0].breaks();
    await pass(5);
    expect(cinema.heard).toEqual([{ is: "ready", place: 1 }]);
  });

  it("asks for the time anew where this device has slept", async () => {
    let slept = 0;
    const one = guest();
    const mine = one.clock.mine;
    Object.assign(one.clock, { mine: () => mine() - slept });
    await pass(8);
    slept = 3600;                                             // its own clock stood still
    const before = cinema.asked;
    await pass(12);
    expect(cinema.asked - before).toBeGreaterThan(5);
    expect(one.clock.now()).toBeCloseTo(cinema.now(), 1);
  });

  // Firefox tells a page the time to a millisecond or two, and to 17 or 100 in
  // its strict ways; on a line within a house a round takes less than one.
  it.each([1, 2, 17, 100])("isn't asked without end by a clock that tells %i ms at the finest", async (coarse) => {
    const random = chance(coarse);
    const one = guest({ up: () => 0, down: () => 0 });
    Object.assign(one.clock, { mine: () => (coarse * Math.floor(performance.now() / coarse + random())) / 1000 });
    let most = 0;
    for (let second = 0; second < 120; second++) {
      const before = cinema.asked;
      await pass(1);
      most = Math.max(most, cinema.asked - before);
    }
    expect(most).toBeLessThan(10);
    expect(cinema.asked).toBeLessThan(80);
    expect(one.byes).toEqual([]);
    expect(Math.abs((one.clock.now() ?? 9) - cinema.now())).toBeLessThan(Math.max(4, 2 * coarse) / 1000);
    one.line.close();
  });

  it("is given up where no answer comes, though nobody said it was broken", async () => {
    const one = guest();
    await pass(30);
    expect(one.sockets.length).toBe(1);
    cinema.deaf = true;
    await pass(60);
    expect(one.sockets.length).toBeGreaterThan(1);
    expect(cinema.sockets.size).toBe(0);
  });

  it("waits longer each time, and not as long as the others", async () => {
    cinema.deaf = true;
    const one = guest();
    await pass(300);
    const often = one.sockets.length;
    expect(often).toBeGreaterThan(12);
    expect(often).toBeLessThan(35);
    expect(one.lost.slice(0, 5)).toEqual([0, 1, 2, 3, 4]);    // for its page to ask whether there still is an evening
    cinema.deaf = false;
    await pass(25);                                           // ten until it gives one up, and twelve to the next
    one.sockets.at(-1)!.breaks();                             // and it is there again soon
    expect(one.lost.at(-1)).toBe(0);
    await pass(1);
    expect(cinema.sockets.size).toBe(1);
  });

  it("is opened at once where this device is online again", async () => {
    const one = guest();
    await pass(2);
    cinema.deaf = true;
    one.sockets[0].breaks();
    await pass(300);
    while (one.sockets.at(-1)!.readyState !== 3) await pass(0.1);   // it waits long until its next try
    cinema.deaf = false;
    const before = one.sockets.length;
    one.line.look();
    one.line.look();
    await pass(0.2);
    expect(cinema.sockets.size).toBe(1);
    const often = one.sockets.length;
    expect(often - before, "one line, however often it is asked").toBe(1);
    one.line.look();                                          // and is left alone where it is open
    await pass(60);
    expect(one.sockets.length).toBe(often);
  });

  it("stays shut after a goodbye", async () => {
    const one = guest();
    await pass(2);
    one.line.look();
    one.sockets[0].told({ bye: "over" });
    await pass(60);
    expect([one.byes, one.sockets.length, cinema.sockets.size]).toEqual([["over"], 1, 0]);
  });
});

describe("many of them", () => {
  it("are together for half an hour on slow and uneven lines, whoever stalls", async () => {
    const random = chance(22);
    const between = (from: number, to: number) => from + random() * (to - from);
    /** So long at the least, mostly a little more, and at times much more. */
    const uneven = (least: number, more: number) => () => least - more * Math.log(1 - random()) + (random() < 0.02 ? between(500, 3000) : 0);
    const all = Array.from({ length: 12 }, () => {
      const least = between(5, 150);
      return guest({
        up: uneven(least, between(2, 60)), down: uneven(least * between(0.7, 1.4), between(2, 60)), ahead: between(-1e6, 1e6),
        slow: between(-50e-6, 50e-6), starts: between(0.02, 0.15), jumps: () => between(0.1, 1.5), drift: between(-100e-6, 100e-6),
      });
    });
    await pass(5);
    cinema.play();
    let settled = performance.now();
    const quiet = new Map(all.map((one) => [one, 0]));       // when it last stalled
    const apart: number[] = [];
    for (let second = 0; second < 1800; second++) {
      await pass(1);
      const now = performance.now();
      if (second % 400 === 399) {
        cinema.jump(between(0, 5000));
        settled = now;
      } else if (random() < 0.05) {
        const one = all[Math.floor(random() * all.length)];
        one.player.stall(between(0.3, 8));
        quiet.set(one, now);
      }
      if (now - settled < 25_000) continue;
      const there = all.filter((one) => now - quiet.get(one)! > 30_000).map((one) => one.off());
      apart.push(Math.max(...there) - Math.min(...there));
    }
    apart.sort((a, b) => a - b);
    expect(apart.length).toBeGreaterThan(1000);
    expect(apart[Math.floor(apart.length / 2)]).toBeLessThan(0.1);
    expect(apart.at(-1)).toBeLessThan(0.25);
  }, 30_000);
});
