// A guest's half of the cinema's clock (plan 29, C22): cinema/clock.py knows
// where the film is, and this has a player be there. For the cinema's page
// (C23), which joins the three:
//
// - Line       the socket at the evening's link, opened again when it is lost;
// - RoomClock  what time it is at the cinema, by this device's own clock;
// - InStep     the player: started with the others, put right by a little
//              where it is a little out, and by a jump where it is far out.
//
// Nothing of the desk's is used here, and Node runs it as it is
// (scripts/try_cinema_clock.py has it do so).

/** What the cinema says of the film (cinema/clock.py, `said`). */
export interface Film {
  /** Seconds into the film, at the moment `since`, or where it stands. */
  at: number;
  /** By the cinema's clock; it may lie a little ahead. Null: the film stands. */
  since: number | null;
  /** It is wanted to run. With no `since`, it waits for a few. */
  plays: boolean;
  /** Goes up with every jump. */
  place: number;
  lasts: number;
  /** How many a start waits for. */
  for: number;
  /** So many of those who are on the list have a page open. */
  here: number;
  named: number;
  /** You may play, pause and jump: as a host, or as they let anyone. */
  holds: boolean;
  host: boolean;
  anyone: boolean;
  wait: boolean;
}

/** Why the cinema says goodbye (cinema/in_step.py). */
export type Bye = "over" | "out" | "elsewhere" | "odd";

export type Said =
  | { t: number }
  | { is: "ready"; place: number }
  | { is: "stalled" | "out" }
  | { do: "play" | "pause" }
  | { do: "seek"; at: number }
  | { do: "anyone" | "wait"; on: boolean };

export type Player = Pick<
  HTMLMediaElement,
  | "currentTime" | "playbackRate" | "paused" | "ended" | "seeking" | "readyState" | "buffered"
  | "play" | "pause" | "addEventListener" | "removeEventListener"
>;

// ── What time it is there ───────────────────────────────────────────────────

/** Two clocks grow apart by so much of the time that goes by, at the most. */
const DRIFT = 100e-6;
const KEPT = 40;
/** A browser tells the time to a millisecond or so, up or down, so that nobody
 * can measure too finely with it: on a short line that is more than a round
 * takes, and its bounds then cross by as much. */
const COARSE = 0.004;

/** The cinema's clock, by what it answered. A question arrives no earlier than
 * it was asked, and an answer no earlier than it was given: so each round sets
 * two bounds to how far apart the clocks are, and the truth lies within the
 * narrowest of all of them, however uneven the line. */
export class RoomClock {
  readonly mine: () => number;
  #rounds: { when: number; least: number; most: number }[] = [];

  constructor(mine: () => number = () => performance.now() / 1000) {
    this.mine = mine;
  }

  /** One round: asked by this clock, arrived and answered by theirs, and heard
   * by this one just now. False where it can't be true of the same clocks as
   * those before, which are then forgotten: this device has slept. */
  heard(asked: number, came: number, answered: number): boolean {
    const when = this.mine();
    const round = { when, least: answered - when, most: came - asked };
    this.#rounds = [...this.#rounds.slice(1 - KEPT), round];
    const [least, most] = this.#bounds(when);
    if (least <= most + COARSE) return true;
    this.#rounds = [round];
    return false;
  }

  /** What time it is there, in seconds; null before the first answer. */
  now(): number | null {
    if (!this.#rounds.length) return null;
    const when = this.mine();
    const [least, most] = this.#bounds(when);
    return when + (least + most) / 2;
  }

  #bounds(when: number): [number, number] {
    let [least, most] = [-Infinity, Infinity];
    for (const round of this.#rounds) {
      const older = (when - round.when) * DRIFT;
      least = Math.max(least, round.least - older);
      most = Math.min(most, round.most + older);
    }
    return [least, most];
  }
}

// ── The socket ──────────────────────────────────────────────────────────────

/** The time is asked for at once and a few times more, then every so often. */
const ASKS_MS = [100, 200, 400, 800, 1600];
const ASK_MS = 10_000;
/** An answer that takes this long doesn't come: the line is dead. */
const DEAD_MS = 10_000;
const AGAIN_MS = [500, 1000, 2000, 4000, 8000];

export interface Hears {
  /** Where the film is, whenever that is something else. */
  film(film: Film): void;
  /** The line is there, for the first time or again. */
  open(): void;
  /** It is down, and is opened again: so many tries in a row have come to
   * nothing. The evening may be over, as nobody without a pass is told: after
   * a few, ask for its page. */
  lost(tries: number): void;
  /** It has ended for good, and why. */
  bye(why: Bye): void;
}

export class Line {
  #url: string;
  #clock: RoomClock;
  #hears: Hears;
  #make: (url: string) => WebSocket;
  #socket: WebSocket | null = null;
  #film: Film | null = null;
  #tries = 0;
  #asked = 0;
  #closed = false;
  #next: ReturnType<typeof setTimeout> | undefined;
  #dead: ReturnType<typeof setTimeout> | undefined;

  constructor(url: string, clock: RoomClock, hears: Hears, make = (to: string) => new WebSocket(to)) {
    this.#url = url;
    this.#clock = clock;
    this.#hears = hears;
    this.#make = make;
    this.#open();
  }

  /** Whether it went off. */
  say(what: Said): boolean {
    if (this.#socket?.readyState !== 1) return false;
    this.#socket.send(JSON.stringify(what));
    return true;
  }

  /** This device may have slept, or be online again: ask for the time as if
   * anew, and wait no longer where the line is to be opened again. */
  look(): void {
    if (this.#closed) return;
    if (this.#socket?.readyState === 1) this.#ask(0);
    else if (!this.#socket) this.#open();
  }

  close(): void {
    this.#closed = true;
    this.#drop();
    this.#hears = { film() {}, open() {}, lost() {}, bye() {} };
  }

  #open(): void {
    clearTimeout(this.#next);
    const socket = (this.#socket = this.#make(this.#url));
    this.#dead = setTimeout(() => this.#lost(), DEAD_MS);
    socket.onopen = () => {
      this.#answered();
      this.#ask(0);
      this.#hears.open();
    };
    socket.onmessage = (event: MessageEvent) => {
      const said = JSON.parse(String(event.data)) as Film | { bye: Bye } | { t: number; came: number; now: number };
      this.#tries = 0;
      if ("t" in said) {
        this.#answered();
        // Anew, but for a clock so coarse that no two answers agree: it would
        // ask without end. Where it is asked often as it is, that will do.
        if (!this.#clock.heard(said.t, said.came, said.now) && this.#asked >= ASKS_MS.length) this.#ask(0);
        if (this.#film) this.#hears.film(this.#film);
      } else if ("bye" in said) {
        const hears = this.#hears;
        this.close();
        hears.bye(said.bye);
      } else {
        this.#film = said;
        this.#hears.film(said);
      }
    };
    socket.onclose = () => this.#lost();
  }

  #ask(n: number): void {
    clearTimeout(this.#next);
    this.#asked = n;
    this.#dead ??= setTimeout(() => this.#lost(), DEAD_MS);
    this.say({ t: this.#clock.mine() });
    this.#next = setTimeout(() => this.#ask(n + 1), ASKS_MS[n] ?? ASK_MS);
  }

  #answered(): void {
    clearTimeout(this.#dead);
    this.#dead = undefined;
  }

  #drop(): void {
    clearTimeout(this.#next);
    this.#answered();
    const socket = this.#socket;
    this.#socket = null;
    if (!socket) return;
    socket.onopen = socket.onmessage = socket.onclose = null;
    socket.close();
  }

  /** The film runs on meanwhile, by what was said last. */
  #lost(): void {
    this.#drop();
    const after = AGAIN_MS[Math.min(this.#tries, AGAIN_MS.length - 1)];
    this.#next = setTimeout(() => this.#open(), after * (0.5 + Math.random()));
    this.#hears.lost(this.#tries++);
  }
}

// ── The player ──────────────────────────────────────────────────────────────

const LOOK_MS = 250;
/** So far out nobody minds. Put right from NEAR on, until it is within CLOSE. */
const NEAR = 0.04;
const CLOSE = 0.015;
/** Further out than this it jumps. */
const FAR = 1;
/** Faster or slower by so much at the most, and right in about so long. */
const MOST = 0.05;
const SOON = 4;
/** Nobody is told of a gap this short: it may have everyone waited for. */
const GAP = 0.5;
/** What a jump takes, in seconds, before it is known from the last two: the
 * quicker is what the first will take, as one may have met a bad moment, and
 * the slower what another right after it will. No more than this. */
const COST = 0.4;
const MOST_COST = 9;
/** What a start takes, from the word to its moving: learned as well. */
const MOST_LEAD = 2;
/** One that is on its way somewhere is given so long before anybody is told. */
const GOING = 3;
/** The second jump knows what the first took. Where that one comes to nothing
 * either, it shows what it has for so long before the next, and twice as long
 * after another: it may catch up by itself. */
const AGAIN = 5;
/** A player that has had nothing to show for so long is sent there again; and
 * the next time after twice as long. */
const STUCK = 10;
const LONGEST = 60;

/** A player kept where the film is. It is this one's alone to start, stop and
 * move: whoever holds the film says so to the cinema (`Line.say`), which says
 * it to everybody. */
export class InStep {
  /** Stopped here and not by the cinema: by its person, by their phone for a
   * call, or as the browser wants a click first. `back` has it join again. */
  out = false;
  /** Seconds ahead of the film, or behind it where negative. */
  off = 0;
  /** It stands where the film goes on behind a hole, until it is there. */
  early = false;

  #player: Player;
  #clock: RoomClock;
  #say: (what: Said) => void;
  #film: Film | null = null;
  #place = 0;
  #told: "" | "ready" | "stalled" | "out" = "";
  #held = true;
  #righting = false;
  #closed = false;
  #took = [COST, COST];
  #lead = 0;
  /** Told to start, then and there, and not seen to move yet. */
  #starting: { since: number; at: number } | null = null;
  /** On its way to where it was sent: since when, and whether from far off. */
  #going: { since: number; far: boolean } | null = null;
  /** So many jumps since it was with the others, and no other before then,
   * unless the film itself jumps. */
  #jumps = 0;
  #notBefore = -Infinity;
  #patience = STUCK;
  #stuck: number | null = null;
  #stood: number | null = null;
  /** Where something of the film was here already, further on than where it was sent. */
  #before = Infinity;
  #timer: ReturnType<typeof setTimeout> | undefined;

  constructor(player: Player, clock: RoomClock, say: (what: Said) => void) {
    this.#player = player;
    this.#clock = clock;
    this.#say = say;
    for (const one of ["seeked", "canplay", "playing", "waiting"]) player.addEventListener(one, this.look);
    player.addEventListener("pause", this.#paused);
  }

  /** What the cinema says of the film now. */
  film(film: Film): void {
    this.#film = film;
    this.look();
  }

  /** The line is there again, to a cinema that knows nothing of this page. */
  open(): void {
    this.#told = "";
    this.look();
  }

  /** Its person stops it for themselves, whether it moves just now or not. */
  stop(): void {
    this.#hold();
    this.#leave();
    this.look();
  }

  /** From a click, so that the browser lets it. */
  back(): void {
    this.out = false;
    this.#told = "";
    this.#anew();
    this.look();
  }

  /** The player is its page's again. */
  close(): void {
    clearTimeout(this.#timer);
    this.#closed = true;
    for (const one of ["seeked", "canplay", "playing", "waiting"]) this.#player.removeEventListener(one, this.look);
    this.#player.removeEventListener("pause", this.#paused);
  }

  look = (): void => {
    clearTimeout(this.#timer);
    const now = this.#clock.now();
    if (this.#closed || !this.#film || now === null) return;
    this.#timer = setTimeout(this.look, this.#step(this.#film, now));
  };

  #paused = (): void => {
    if (this.#held || !this.#player.paused || this.#player.ended) return;
    this.#leave();
    this.look();
  };

  #leave(): void {
    this.out = true;
    this.#held = true;
  }

  /** Do what is to be done now. In how many milliseconds to look again. */
  #step(film: Film, now: number): number {
    const player = this.#player;
    const where = film.since === null ? film.at : film.at + now - film.since;
    this.off = player.currentTime - where;
    this.early = false;
    if (film.place !== this.#place) {
      this.#place = film.place;
      this.#told = "";
      this.#stuck = null;
      this.#anew();
      if (film.since === null) this.#goTo(film.at, now);
      else this.#jump(film, where, now);
    }
    if (this.#can()) this.#arrived(now);
    if (this.out) {
      this.#going = null;
      this.#tell("out");
      return LOOK_MS;
    }
    if (film.since === null) {
      this.#hold();
      this.#stuck = null;
      // To the very picture the others have before them. Once: where it ends
      // up is the browser's to say.
      if (this.#stood !== film.at && Math.abs(player.currentTime - film.at) > NEAR) this.#goTo(film.at, now);
      this.#stood = film.at;
      if (this.#can()) this.#tell("ready");
      return LOOK_MS;
    }
    this.#stood = null;
    if (player.ended || where >= film.lasts) return LOOK_MS;
    if (!this.#can()) {
      this.#stuck ??= now;
      this.#starting = null;
      const [dry, next] = [now - this.#stuck, this.#next()];
      if (dry > this.#patience) {
        // Once, it may be a request that got lost. Twice, it is a slow line.
        if (this.#patience > STUCK) this.#took = [MOST_COST, MOST_COST];
        this.#patience = Math.min(LONGEST, 2 * this.#patience);
        this.#jump(film, where, now);
      }
      // Nothing comes here, and further on something has: the film is broken.
      // Where that was there before, it is only a slow line, at first.
      else if (dry > GOING && next < player.currentTime + LONGEST && (next !== this.#before || this.#patience > STUCK)) this.#goTo(next + 0.1, now);
      // One that was sent somewhere is on its way, and at its very end a player
      // has nothing more to come.
      else if (dry > (this.#going ? GOING : GAP) && film.lasts - player.currentTime > GAP) this.#tell("stalled");
      return LOOK_MS;
    }
    this.#stuck = null;
    this.#patience = STUCK;
    this.#tell("ready");
    this.#started(now);
    // hls.js passes over such a place by itself. The film has yet to come to
    // where it goes on, and there is nothing to go back to.
    const back = this.#has(where);
    this.early = this.off > FAR && this.off < LONGEST && !back;
    if (this.early) this.#hold();
    const far = this.off < -FAR || (this.off > FAR && (!this.#held || this.off > (back ? 2 * MOST_COST : LONGEST)));
    if (far && now >= this.#notBefore) {
      this.#jump(film, where, now);
    } else if (!this.#held) {
      if (!far && !this.#starting) this.#jumps = 0;
      this.#right();
    } else if (this.off - this.#lead > 0.004) {
      return Math.min((this.off - this.#lead) * 1000, LOOK_MS);     // and then the film is here
    } else {
      this.#start(now);
    }
    return LOOK_MS;
  }

  /** It could play on from here. */
  #can(): boolean {
    return !this.#player.seeking && this.#player.readyState >= 3;
  }

  /** The film is here from there on. */
  #has(at: number): boolean {
    const { buffered } = this.#player;
    for (let n = 0; n < buffered.length; n++) {
      if (buffered.start(n) <= at && at < buffered.end(n)) return true;
    }
    return false;
  }

  /** Where the next of what is here begins. */
  #next(at = this.#player.currentTime): number {
    const { buffered } = this.#player;
    for (let n = 0; n < buffered.length; n++) {
      if (buffered.start(n) > at) return buffered.start(n);
    }
    return Infinity;
  }

  /** It may jump at once. */
  #anew(): void {
    this.#notBefore = -Infinity;
    this.#jumps = 0;
  }

  /** It is where it was sent. */
  #arrived(now: number): void {
    if (this.#going?.far) this.#took = [this.#took[1], Math.min(MOST_COST, now - this.#going.since)];
    if (this.#going && this.#jumps > 1) this.#notBefore = now + Math.min(LONGEST, AGAIN * 2 ** (this.#jumps - 2));
    this.#going = null;
  }

  /** It moves: what that took is what the next start will take. */
  #started(now: number): void {
    const moved = this.#starting && this.#player.currentTime - this.#starting.at;
    if (!this.#starting || !moved || moved < 0.02) return;
    const took = Math.min(MOST_LEAD, Math.max(0, now - this.#starting.since - moved));
    this.#lead = this.#lead ? (this.#lead + took) / 2 : took;
    this.#starting = null;
  }

  #tell(what: "ready" | "stalled" | "out"): void {
    if (what === this.#told || (what === "stalled" && this.#told !== "ready")) return;
    this.#told = what;
    this.#say(what === "ready" ? { is: what, place: this.#place } : { is: what });
  }

  #right(): void {
    const { off } = this;
    this.#righting = Math.abs(off) > (this.#righting ? CLOSE : NEAR);
    // In steps, so that it isn't another rate at every look.
    const by = this.#righting ? Math.max(-MOST, Math.min(MOST, -off / SOON)) : 0;
    const rate = 1 + Math.round(by * 200) / 200;
    if (this.#player.playbackRate !== rate) this.#player.playbackRate = rate;
  }

  #hold(): void {
    this.#held = true;
    this.#righting = false;
    this.#starting = null;
    if (!this.#player.paused) this.#player.pause();
  }

  #start(now: number): void {
    this.#held = false;
    this.#starting = { since: now, at: this.#player.currentTime };
    this.#player.playbackRate = 1;
    this.#player.play()?.catch((why: unknown) => {
      // Stopped again before it had begun, by us; anything else is the
      // browser's no.
      if ((why as Error)?.name === "AbortError" || this.#held) return;
      this.#leave();
      this.look();
    });
  }

  /** To where the film will be once it can play there. */
  #jump(film: Film, where: number, now: number): void {
    this.#hold();
    this.#stuck = null;
    const takes = this.#jumps++ ? Math.max(...this.#took) : Math.min(...this.#took);
    this.#goTo(Math.min(where + takes, film.lasts), now);
  }

  #goTo(at: number, now: number): void {
    const by = Math.abs(this.#player.currentTime - at);
    if (by < 0.001) return;
    this.#going = { since: now, far: by > FAR };
    this.#before = this.#next(at);
    this.#player.currentTime = at;
  }
}
