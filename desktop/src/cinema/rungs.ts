// Which of a film's pictures a friend gets (plan 29, C23): the file's own, or
// one of those made from it. The best one this device plays and this line
// carries, looked at again and again, unless they have chosen one by hand.
//
// hls.js has a choice of its own, but it never goes from one kind of picture
// to another: from HEVC to H.264, or from HDR to ordinary colours. That is
// just what the original and the made ones are to each other.

export interface Rung {
  name: string;
  /** Bits a second, on average. */
  bits: number;
}

/** What a look goes by. */
export interface Seen {
  /** Seconds, by any clock. */
  now: number;
  /** The rung that is fetched. */
  at: string;
  /** Bits a second the line brings. */
  line: number;
  /** Seconds of film that are here already. */
  ahead: number;
}

/** A line has to bring so much more than a better rung takes, or it would be
 * left again; and so much more than the one it is at, to keep it. */
const UP = 1.4;
const KEEP = 1.1;
/** With so much film here a better one is tried; and with so little it is a
 * matter of the line, and no longer of one large piece. */
const CALM = 10;
const LOW = 8;
/** One that failed isn't tried again for so long, and then for twice that. */
const BARRED = 30;
const LONGEST = 600;

export class Choice {
  /** The best first. It needn't be the one that takes most: a small file's
   * own picture is better than a wider one made from it. */
  readonly rungs: Rung[];
  #barred = new Map<string, { until: number; by: number }>();

  constructor(rungs: Rung[]) {
    this.rungs = rungs;
  }

  /** The best the line carries, else the one that takes least; and that one
   * where they are all barred. */
  best(line: number, now: number): string {
    const free = this.rungs.filter((one) => !this.#isBarred(one.name, now));
    const least = (free.length ? free : this.rungs).reduce((least, one) => (one.bits < least.bits ? one : least));
    return (free.find((one) => one.bits * UP <= line) ?? least).name;
  }

  /** The one to fetch from here on. */
  look({ now, at, line, ahead }: Seen): string {
    const here = this.rungs.findIndex((one) => one.name === at);
    const best = this.best(line, now);
    if (here < 0 || this.#isBarred(at, now)) return best;
    if (this.rungs.findIndex((one) => one.name === best) < here) return ahead >= CALM ? best : at;
    if (best === at || ahead >= LOW || line >= this.rungs[here].bits * KEEP) return at;
    this.failed(at, now);
    return this.best(line, now);
  }

  /** It ran dry, or broke: another one for a while. */
  failed(name: string, now: number, least = BARRED): void {
    const by = Math.min(LONGEST, Math.max(least, 2 * (this.#barred.get(name)?.by ?? 0)));
    this.#barred.set(name, { until: now + by, by });
  }

  #isBarred(name: string, now: number): boolean {
    return now < (this.#barred.get(name)?.until ?? -Infinity);
  }
}
