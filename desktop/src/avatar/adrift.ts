/**
 * Whether he has been without his brain for a while (plan 22, R4): his page
 * then shows a struck-through link over his head, still, until the link is
 * back (BubbleView.ts). Not at once, so a link that drops and mends in a
 * moment, or a brain that answers as he starts, shows nothing. The tray's
 * icon keeps the same ten seconds (tray.rs's `ADRIFT_AFTER`; the wire
 * fixture holds both to them), for a narrower case: a brain only on its way
 * doesn't start its count. The study's cards keep them too, before one says
 * he is without it and the rest say when they were last heard (plan 22,
 * R25).
 *
 * Counted whether he is drawn or not, by the page's clock, so one hidden
 * meanwhile comes back with it.
 */
export const ADRIFT_AFTER_MS = 10_000;

export class Adrift {
  /** Since when he has been without his brain; null while he has it. */
  private since: number | null;

  /** He starts without it. */
  constructor(now: number) {
    this.since = now;
  }

  /** The link changed: he has his brain (`online`), or not. Every other
   * state is without it, so trying again doesn't start the count anew. */
  heard(online: boolean, now: number): void {
    this.since = online ? null : (this.since ?? now);
  }

  at(now: number): boolean {
    return this.since !== null && now - this.since >= ADRIFT_AFTER_MS;
  }

  /** How long from `now` until he counts as without it, for a timer, in
   * milliseconds; null while he has it, or once he does. */
  untilAdrift(now: number): number | null {
    return this.since === null || this.at(now) ? null : this.since + ADRIFT_AFTER_MS - now;
  }
}
