/**
 * The reminders he has still to give (plan 18, M5): the brain's `reminder`
 * frames, each shown in his bubble, and never spoken, as a turn of the page's
 * own (state.ts).
 *
 * - One waits for the turn in flight to end, for his voice to be done, and
 *   for the bubble that is up to go, so it takes no reply away unread; but
 *   not for ever, since the cursor left on him holds a bubble up, and so
 *   does *His words stay: Until I clear them* (plan 22, R14). It waits
 *   longer than any bubble holds by itself, at *Longer* too.
 * - One taken away before it had been up for SEEN_S (a question asked, or
 *   push-to-talk, in that moment) is given again.
 * - Moved on only by the page's tick, as his bubble is: while he is parked
 *   or the display is off it waits. One shown a while after it came says
 *   when that was; and one whose bubble was up all that while (he was parked
 *   with it, or the cursor was left on him) is given again, to say so.
 * - Of one schedule's, only the newest waits, so that a night away from a
 *   half-hourly one leaves one to show, and not eighteen.
 * - While the owner is away (no key or mouse for a minute, the shell says:
 *   plan 22, R13), the one up holds (main.ts), and those that come wait
 *   behind it; once the owner is back they are given with it, gathered in
 *   one bubble, "While you were away" (with it only if it hadn't been read
 *   before they went). Those that waited for a bubble while the owner was
 *   away, or came while he wasn't drawn (hidden, the lock screen, the
 *   display off: the tick stopped for GAP_MS or more), are gathered too.
 *   Gathered, each says when it came. As many as his bubble has room for
 *   (`fits`), the oldest first; the rest are to come, as they came, once
 *   that bubble is gone.
 * - While he is to be quiet (the owner's word, or Windows': plan 22, R16),
 *   none is given; those that come are gathered as it ends, "While I kept
 *   quiet", with any the owner was away for. One already up keeps its time.
 * - One set at the desk (`once`) is kept by his brain until it is told that
 *   it was shown (plan 22): so one that waits here when he is quit comes
 *   again. It is told once it has been up for SEEN_S (`read`). One it sends
 *   meanwhile, to a new connection, is one he has already.
 * - Each time one is given is a turn of its own, so he looks at his watch
 *   each time (acts.ts).
 *
 * Kept pure: main.ts shows what it says.
 */

/** Seconds one has to have been up to count as seen. */
export const SEEN_S = 3;
/** Seconds the next waits, at the most, for a bubble that is held up:
 * longer than any holds by itself (90 s, at Longer). */
export const WAITS_S = 100;
/** How long one stays up at the least, at Briefly (three times it at
 * Longer): nothing is heard of it, so it has to be there when the owner
 * next looks. */
export const REMINDER_HOLD_MS = 30_000;
/** One that came longer ago than this says when. */
export const LATE_MS = 2 * 60_000;
/** No tick for this long: he wasn't drawn meanwhile (the loop runs many
 * times a second while he is), so the owner couldn't have seen him. */
export const GAP_MS = 10_000;

export interface Given {
  id: number;
  /** One's words; gathered, each one's on a line of its own, after when it
   * came. */
  text: string;
  /** When it came, if that is a while ago: one alone. */
  late: string | null;
  /** How many it gathers: more than one, while you were away, or he kept
   * quiet; and how many of those are still to come, for want of room. */
  count: number;
  more: number;
  /** One of them waited for his quiet to end. */
  quiet: boolean;
  /** The one that is up and has been read, given only to say when it came:
   * a screen reader isn't told it twice (announce.ts). */
  again?: true;
}

/** How things stand this frame. */
export interface Shown {
  /** The turn the bubble shows. */
  turnId: string | null;
  ended: boolean;
  speaking: boolean;
  /** Up, and not going (`BubbleClock.standing`). */
  standing: boolean;
  /** The owner is away: no key or mouse for a minute (the shell's word). */
  away: boolean;
  /** He is to be quiet (the shell's word, quiet.ts). */
  quiet: boolean;
}

interface Heard {
  schedule: string;
  text: string;
  at: number;
  /** Set at the desk: his brain is told once it has been read. */
  once: boolean;
}

export const REMINDER_PREFIX = "reminder-";

/** A time of day as the owner's PC writes it, with the day if that is past. */
export function clockTime(at: number, now: number): string {
  const [then, today] = [new Date(at), new Date(now)];
  const day = then.toDateString() === today.toDateString() ? {} : ({ weekday: "long" } as const);
  return then.toLocaleString([], { ...day, hour: "numeric", minute: "2-digit" });
}

/** What was last given, and what it gives. */
interface Up {
  given: Given;
  items: Heard[];
}

export class Reminders {
  private waiting: Heard[] = [];
  private ids = 0;
  /** What was last given, and how long it has been up. */
  private on: Up | null = null;
  private up = 0;
  /** When it was given, or last looked at for how long ago it came. */
  private looked = 0;
  /** How long the next has waited for the bubble alone. */
  private waited = 0;
  /** The owner was away, or he wasn't drawn, while one waited; or he was to
   * be quiet, which is said rather than the other: the next given gathers
   * every one that waits. */
  private gather: "away" | "quiet" | null = null;
  /** The one that is up had no room for some of those that wait. */
  private rest = false;
  /** When the tick last ran, for a gap in it: from the start, since a page
   * that starts with him hidden doesn't tick until he is shown, and those
   * heard meanwhile came while he wasn't drawn. */
  private ticked: number;
  /** Those of the desk's that have been read, and those his brain is to be
   * told so of. */
  private readonly seen = new Set<string>();
  private untold: string[] = [];

  constructor(
    private readonly now: () => number = Date.now,
    /** Whether his bubble has room for all of it. */
    private readonly fits: (given: Given) => boolean = () => true,
  ) {
    this.ticked = now();
  }

  /** One fired; `quiet` if he is to be, whether he is drawn or not; `once`
   * if it was set at the desk. False for one that is nothing new. */
  hear(schedule: string, text: string, quiet = false, once = false): boolean {
    if (text.trim() === "") return false;
    if (once) {
      if (this.seen.has(schedule)) {
        this.untold.push(schedule);
        return false;
      }
      if ([...this.waiting, ...(this.on?.items ?? [])].some((held) => held.schedule === schedule)) return false;
    }
    this.waiting = this.waiting.filter((other) => other.schedule !== schedule);
    this.waiting.push({ schedule, text, at: this.now(), once });
    if (quiet) this.gather = "quiet";
    return true;
  }

  /** The desk's that have been read since last asked, for his brain. */
  read(): string[] {
    return this.untold.splice(0);
  }

  /** The one to give now, if any. */
  tick(dt: number, shown: Shown): Given | null {
    const on = this.on;
    const mine = on !== null && shown.turnId === `${REMINDER_PREFIX}${on.given.id}`;
    if (on && !mine) {
      // Taken away before it could be read: given again, before any other,
      // and gathered again if it was.
      if (this.up < SEEN_S) {
        for (const item of [...on.items].reverse()) {
          if (!this.waiting.some((other) => other.schedule === item.schedule)) this.waiting.unshift(item);
        }
        if (on.items.length > 1) this.gather = on.given.quiet ? "quiet" : (this.gather ?? "away");
      }
      this.on = null;
    }
    // One that waits while he is to be quiet, or while the owner is away, or
    // that came while he wasn't drawn, is gathered with the rest.
    const now = this.now();
    const gap = now - this.ticked >= GAP_MS;
    this.ticked = now;
    if (this.waiting.length > 0) {
      if (shown.quiet) this.gather = "quiet";
      else if (shown.away || gap) this.gather ??= "away";
    }
    // Up only counts while there is someone to read it.
    if (mine && !shown.away) this.up += dt;
    if (on && mine && this.up >= SEEN_S) this.wasRead(on.items);
    // Quiet: none until it is over, and then as if they had just come.
    if (shown.quiet) {
      this.waited = 0;
      return null;
    }
    const free = shown.ended && !shown.speaking;
    if (on && mine) {
      // Back, his own still up, and more came meanwhile: all of them, now,
      // with his own if it hadn't been read; but behind his own if that had
      // no room for more.
      if (shown.standing && !shown.away && this.gather !== null && this.waiting.length > 0 && free && !this.rest) {
        const unread = this.up < SEEN_S;
        if (unread && on.given.quiet) this.gather = "quiet";
        return this.give([...(unread ? on.items : []), ...this.waiting.splice(0)]);
      }
      if (!shown.away && now - this.looked > LATE_MS) {
        this.looked = now;
        const alone = on.items.length === 1 ? on.items[0]! : null;
        if (shown.standing && alone && clockTime(alone.at, now) !== on.given.late) {
          const read = this.up >= SEEN_S || on.given.again === true;
          const given = this.give([alone, ...(this.rest ? this.waiting.splice(0) : [])]);
          return Object.assign(given, read && given.count === 1 && this.on?.items[0] === alone ? { again: true as const } : {});
        }
      }
    }
    if (this.waiting.length === 0 || !free) {
      this.waited = 0;
      return null;
    }
    this.waited += dt;
    // Away, his own up: the rest wait for the owner, to come with it.
    if (mine && shown.standing && shown.away) return null;
    if (shown.standing && this.waited < WAITS_S) return null;
    // Cleared by the owner, however soon: they have seen it.
    if (on && mine && !shown.away) this.wasRead(on.items);
    return this.give(this.gather !== null ? this.waiting.splice(0) : [this.waiting.shift()!]);
  }

  /** Of the desk's among them, his brain is to be told, each once. */
  private wasRead(items: Heard[]): void {
    for (const { schedule, once } of items) {
      if (!once || this.seen.has(schedule)) continue;
      this.seen.add(schedule);
      this.untold.push(schedule);
    }
  }

  /** `items` given, as one or gathered: of one schedule's, the newest; and
   * of them all, the oldest there is room for, one at the least. */
  private give(items: Heard[]): Given {
    const now = (this.looked = this.now());
    const newest = new Map<string, Heard>();
    for (const item of items) {
      const other = newest.get(item.schedule);
      if (!other || item.at >= other.at) newest.set(item.schedule, item);
    }
    const kept = [...newest.values()].sort((a, b) => a.at - b.at);
    const id = ++this.ids;
    const quiet = this.gather === "quiet";
    const oldest = (count: number): Given => {
      const [first] = kept;
      const more = kept.length - count;
      return count === 1 && first
        ? { id, text: first.text, late: now - first.at > LATE_MS ? clockTime(first.at, now) : null, count, more, quiet }
        : { id, text: kept.slice(0, count).map((item) => `${clockTime(item.at, now)}: ${item.text}`).join("\n"), late: null, count, more, quiet };
    };
    let count = kept.length;
    if (count > 1 && !this.fits(oldest(count))) {
      count = 1;
      while (count + 1 < kept.length && this.fits(oldest(count + 1))) count += 1;
    }
    const given = oldest(count);
    this.on = { given, items: kept.slice(0, count) };
    this.up = this.waited = 0;
    this.rest = given.more > 0;
    if (this.rest) this.waiting.unshift(...kept.slice(count));
    else this.gather = null;
    return given;
  }
}
