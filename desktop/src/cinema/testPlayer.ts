// A player for the tests and for scripts/try_cinema_clock.py's guests: it takes its
// time to start and to jump, its clock isn't quite right, and it runs dry when
// told to. Everything else is as a browser's.
import type { Player } from "./inStep.ts";

export interface Ways {
  /** Seconds from `play()` until it moves. */
  starts?: number;
  /** Seconds a jump to there takes. */
  jumps?: (at: number) => number;
  /** Its seconds are longer or shorter by so much of one. */
  drift?: number;
  lasts?: number;
  /** From there to there the film is broken. It plays up to it and is then put
   * after it, as hls.js does; it can be sent into it, and nothing comes but
   * what is behind it. */
  hole?: [number, number];
}

export class TestPlayer extends EventTarget implements Player {
  paused = true;
  seeking = false;
  readyState = 4;
  refuses = false;
  jumped: number[] = [];
  #ways: Required<Ways>;
  #at = 0;
  #since: number | null = null;
  #rate = 1;
  #behind = false;      // what comes after the hole is here
  #dry = 0;             // nothing comes until then, wherever it is sent
  #stopped = () => {};  // that it was, to whoever had it play
  #timers: Record<string, ReturnType<typeof setTimeout> | undefined> = {};

  constructor(ways: Ways = {}) {
    super();
    this.#ways = { starts: 0.05, jumps: () => 0.15, drift: 0, lasts: 7200, hole: [Infinity, Infinity], ...ways };
  }

  get buffered(): TimeRanges {
    const { hole: [from, to], lasts } = this.#ways;
    const has = [[0, Math.min(from, lasts)], [to, lasts]].filter(([a, b], n) => a < b && ((n && this.#behind) || (this.#at >= a && this.#at < b)));
    return { length: has.length, start: (n) => has[n][0], end: (n) => has[n][1] };
  }

  get ended(): boolean {
    return this.currentTime >= this.#ways.lasts;
  }

  get currentTime(): number {
    if (this.#since === null) return this.#at;
    const ran = (performance.now() / 1000 - this.#since) * this.#rate * (1 + this.#ways.drift);
    return Math.min(this.#ways.lasts, this.#at + ran);
  }

  set currentTime(at: number) {
    this.#settle();
    this.#at = at;
    this.jumped.push(at);
    this.seeking = true;
    this.readyState = 1;
    this.#stand();
    clearTimeout(this.#timers.jump);
    this.#behind = false;
    if (at >= this.#ways.hole[0] && at < this.#ways.hole[1]) {
      this.#later("jump", this.#ways.jumps(at), () => (this.#behind = true));
      return;
    }
    this.#later("jump", Math.max(this.#ways.jumps(at), this.#dry - performance.now() / 1000), () => {
      this.seeking = false;
      this.#has("seeked");
    });
  }

  get playbackRate(): number {
    return this.#rate;
  }

  set playbackRate(rate: number) {
    this.#settle();
    this.#rate = rate;
    if (this.#since !== null) this.#ends();
  }

  play(): Promise<void> {
    if (this.refuses) return Promise.reject(new DOMException("a click first", "NotAllowedError"));
    this.paused = false;
    this.#run();
    return new Promise((moves, stopped) => {
      this.#stopped = () => stopped(new DOMException("stopped before it moved", "AbortError"));
      this.addEventListener("playing", () => moves(), { once: true });
    });
  }

  pause(): void {
    if (this.paused) return;
    this.paused = true;
    this.#stand();
    this.#stopped();
    this.#later("pause", 0.001, () => this.dispatchEvent(new Event("pause")));
  }

  /** It runs dry for so long. */
  stall(seconds: number): void {
    this.#dry = performance.now() / 1000 + seconds;
    this.hang();
    this.#later("jump", seconds, () => this.#has("playing"));
  }

  /** What it asked for never comes: only a jump has it ask again. */
  hang(): void {
    this.readyState = 2;
    this.#stand();
    this.dispatchEvent(new Event("waiting"));
  }

  #has(event: string): void {
    this.readyState = 4;
    if (!this.paused) this.#run();
    this.dispatchEvent(new Event(event));
    this.dispatchEvent(new Event("canplay"));
  }

  #run(): void {
    this.#later("start", this.#ways.starts, () => {
      if (this.paused || this.readyState < 3) return;
      this.#since ??= performance.now() / 1000;
      this.#ends();
      this.dispatchEvent(new Event("playing"));
    });
  }

  /** At its end a browser's stops by itself, and says so as if it had been stopped. */
  #ends(): void {
    const [from, to] = this.#ways.hole;
    if (this.currentTime < from && from < this.#ways.lasts) {
      this.#later("hole", (from - this.currentTime) / this.#rate + 0.01, () => {
        if (this.#since === null) return;
        if (this.currentTime < from) return this.#ends();
        this.hang();
        this.currentTime = to + 0.1;
      });
    }
    this.#later("end", (this.#ways.lasts - this.currentTime) / this.#rate + 0.01, () => {
      if (this.#since === null) return;
      if (!this.ended) return this.#ends();
      this.pause();
      this.dispatchEvent(new Event("ended"));
    });
  }

  #stand(): void {
    this.#settle();
    this.#since = null;
    clearTimeout(this.#timers.end);
    clearTimeout(this.#timers.hole);
  }

  #settle(): void {
    this.#at = this.currentTime;
    if (this.#since !== null) this.#since = performance.now() / 1000;
  }

  #later(what: string, seconds: number, then: () => void): void {
    clearTimeout(this.#timers[what]);
    this.#timers[what] = setTimeout(then, seconds * 1000);
  }
}
