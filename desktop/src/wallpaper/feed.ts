/**
 * Which of the brain's widgets are fresh, for the study circle's threads.
 * The shell passes on each widget the avatar's page hears (`widget:seen`)
 * and keeps the newest of each for a page that starts later
 * (`widgets_now`, each with its age); a widget holds for its `ttlS`
 * seconds (0: until the next), and none is fresh while the brain's link
 * isn't online. One the brain no longer feeds this desk is let go of
 * (`widget:gone`).
 */

export const SEEN_EVENT = "widget:seen";
export const GONE_EVENT = "widget:gone";
export const NOW_CMD = "widgets_now";
/** The brain's link now, for a page that starts after its last word. */
export const STATUS_CMD = "companion_status";

/** A widget as the shell passes it on: its payload is checked by the
 * card that shows it (protocol.ts `isWidgetPayload`). */
export interface Seen {
  name: string;
  ttlS: number;
  ageMs: number;
  payload: unknown;
}

function obj(v: unknown): Record<string, unknown> | null {
  return typeof v === "object" && v !== null && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
}

const whole = (v: unknown): v is number => typeof v === "number" && Number.isSafeInteger(v) && v >= 0;

/** A `widget:seen`, or an item of `widgets_now`; null when it isn't one. */
export function parseSeen(v: unknown): Seen | null {
  const o = obj(v);
  if (!o || typeof o.name !== "string" || o.name === "" || !whole(o.ttlS) || !whole(o.ageMs)) return null;
  return { name: o.name, ttlS: o.ttlS, ageMs: o.ageMs, payload: o.payload };
}

/** A `widget:gone`: the names let go of; null when it isn't one. */
export function parseGone(v: unknown): string[] | null {
  return Array.isArray(v) && v.every((n) => typeof n === "string") ? (v as string[]) : null;
}

/** What was heard of each widget, by the page's clock (milliseconds). */
export class Freshness {
  private heard = new Map<string, { ttlS: number; at: number }>();
  /** When each widget let go of was, by the page's clock. */
  private gone = new Map<string, number>();

  /** `s` heard at `now`: kept unless what is kept already came later (a
   * late answer to `widgets_now` never undoes a newer event), or it came
   * before the widget was let go of (one the shell kept then). */
  hear(s: Seen, now: number): void {
    const at = now - s.ageMs;
    const left = this.gone.get(s.name);
    if (left !== undefined && at < left) return;
    const was = this.heard.get(s.name);
    if (!was || at >= was.at) this.heard.set(s.name, { ttlS: s.ttlS, at });
  }

  /** Widget `name` let go of at `now` (the brain no longer feeds this
   * desk it): unheard, until it is heard again after `now`. */
  forget(name: string, now: number): void {
    this.heard.delete(name);
    this.gone.set(name, now);
  }

  /** Whether widget `name` has been heard, fresh or not, and not let go of
   * since (`forget`). */
  known(name: string): boolean {
    return this.heard.has(name);
  }

  /** Whether widget `name` is fresh at `now`, the link `online`. */
  lit(name: string, now: number, online: boolean): boolean {
    if (!online) return false;
    const h = this.heard.get(name);
    if (!h) return false;
    return h.ttlS === 0 || now - h.at < h.ttlS * 1000;
  }

  /** How long until a widget fresh at `now` stops being, in milliseconds
   * (for a timer: delayOf):
   * the soonest; null when none will (none fresh with a ttl). */
  untilStale(now: number): number | null {
    let soonest: number | null = null;
    for (const { ttlS, at } of this.heard.values()) {
      if (ttlS === 0) continue;
      const left = at + ttlS * 1000 - now;
      if (left > 0 && (soonest === null || left < soonest)) soonest = left;
    }
    return soonest;
  }
}

/** The longest a timer can wait: Chromium keeps its delay in 32 bits,
 * and fires a longer one at once. */
export const MAX_DELAY_MS = 2 ** 31 - 1;

/** `ms` as a timer's delay: never longer than a timer can wait (a
 * widget held for weeks would otherwise wake it at once, forever). */
export function delayOf(ms: number): number {
  return Math.min(ms, MAX_DELAY_MS);
}
