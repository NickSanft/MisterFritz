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

export interface Given {
  id: number;
  text: string;
  /** When it came, if that is a while ago. */
  late: string | null;
}

/** How things stand this frame. */
export interface Shown {
  /** The turn the bubble shows. */
  turnId: string | null;
  ended: boolean;
  speaking: boolean;
  /** Up, and not going (`BubbleClock.standing`). */
  standing: boolean;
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

export class Reminders {
  private waiting: Heard[] = [];
  private ids = 0;
  /** The one last given, and how long it has been up. */
  private on: (Heard & Given) | null = null;
  private up = 0;
  /** When it was given, or last looked at for how long ago it came. */
  private looked = 0;
  /** How long the next has waited for the bubble alone. */
  private waited = 0;

  constructor(private readonly now: () => number = Date.now) {}

  hear(schedule: string, text: string): void {
    if (text.trim() === "") return;
    this.waiting = this.waiting.filter((other) => other.schedule !== schedule);
    this.waiting.push({ schedule, text, at: this.now() });
  }

  /** The one to give now, if any. */
  tick(dt: number, shown: Shown): Given | null {
    const on = this.on;
    if (on && shown.turnId === `${REMINDER_PREFIX}${on.id}`) {
      this.up += dt;
      const now = this.now();
      if (now - this.looked > LATE_MS) {
        this.looked = now;
        if (shown.standing && clockTime(on.at, now) !== on.late) return this.give(on);
      }
    } else if (on) {
      if (this.up < SEEN_S && !this.waiting.some((other) => other.schedule === on.schedule)) this.waiting.unshift(on);
      this.on = null;
    }
    const next = this.waiting[0];
    if (!next || !shown.ended || shown.speaking) {
      this.waited = 0;
      return null;
    }
    this.waited += dt;
    if (shown.standing && this.waited < WAITS_S) return null;
    this.waiting.shift();
    return this.give(next);
  }

  private give({ schedule, text, at }: Heard): Given {
    const now = (this.looked = this.now());
    const given = { id: ++this.ids, text, late: now - at > LATE_MS ? clockTime(at, now) : null };
    this.on = { schedule, at, ...given };
    this.up = this.waited = 0;
    return given;
  }
}
