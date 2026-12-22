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
 *   Gathered, each says when it came.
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
  /** How many it gathers: more than one, while you were away. */
  count: number;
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
}

interface Heard {
  schedule: string;
  text: string;
  at: number;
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
  /** The owner was away, or he wasn't drawn, while one waited: the next
   * given gathers every one that waits. */
  private gather = false;
  /** When the tick last ran, for a gap in it: from the start, since a page
   * that starts with him hidden doesn't tick until he is shown, and those
   * heard meanwhile came while he wasn't drawn. */
  private ticked: number;

  constructor(private readonly now: () => number = Date.now) {
    this.ticked = now();
  }

  hear(schedule: string, text: string): void {
    if (text.trim() === "") return;
    this.waiting = this.waiting.filter((other) => other.schedule !== schedule);
    this.waiting.push({ schedule, text, at: this.now() });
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
        if (on.items.length > 1) this.gather = true;
      }
      this.on = null;
    }
    // One that waits while the owner is away, or that came while he wasn't
    // drawn, is gathered with the rest.
    const now = this.now();
    const gap = now - this.ticked >= GAP_MS;
    this.ticked = now;
    if ((shown.away || gap) && this.waiting.length > 0) this.gather = true;
    const free = shown.ended && !shown.speaking;
    if (on && mine) {
      // Up only counts while there is someone to read it.
      if (!shown.away) this.up += dt;
      // Back, his own still up, and more came meanwhile: all of them, now,
      // with his own if it hadn't been read.
      if (shown.standing && !shown.away && this.gather && this.waiting.length > 0 && free) {
        return this.give([...(this.up < SEEN_S ? on.items : []), ...this.waiting.splice(0)]);
      }
      if (!shown.away && now - this.looked > LATE_MS) {
        this.looked = now;
        const alone = on.items.length === 1 ? on.items[0]! : null;
        if (shown.standing && alone && clockTime(alone.at, now) !== on.given.late) return this.give([alone]);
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
    return this.give(this.gather ? this.waiting.splice(0) : [this.waiting.shift()!]);
  }

  /** `items` given, as one or gathered: of one schedule's, the newest. */
  private give(items: Heard[]): Given {
    const now = (this.looked = this.now());
    const newest = new Map<string, Heard>();
    for (const item of items) {
      const other = newest.get(item.schedule);
      if (!other || item.at >= other.at) newest.set(item.schedule, item);
    }
    const kept = [...newest.values()].sort((a, b) => a.at - b.at);
    const id = ++this.ids;
    const [first] = kept;
    const given: Given =
      kept.length === 1 && first
        ? { id, text: first.text, late: now - first.at > LATE_MS ? clockTime(first.at, now) : null, count: 1 }
        : { id, text: kept.map((item) => `${clockTime(item.at, now)}: ${item.text}`).join("\n"), late: null, count: kept.length };
    this.on = { given, items: kept };
    this.up = this.waited = 0;
    this.gather = false;
    return given;
  }
}
