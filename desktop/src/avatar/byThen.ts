/**
 * What a turn that was stopped had done by then (its `done`'s by_then: a
 * reminder set, say), where its reply isn't shown: after Never mind, or when
 * another turn took its place. It stands, so the owner is to know.
 *
 * With a question of theirs on by now he goes by it for that, and may have
 * undone it already: it is only kept, in What he said. Else his bubble says
 * it as a note, once nothing of his is there; it waits for a reminder, a
 * press or the tour, but not for long, as by then it would come out of
 * nowhere: after that it too is only kept.
 */
export const BY_THEN_WAITS_MS = 60_000;

export interface Then {
  /** For his bubble, now. It is kept as any note is. */
  show: string | null;
  /** For What he said alone. */
  keep: string[];
}

export class ByThen {
  private waiting: { text: string; at: number }[] = [];

  /** A stopped turn's by_then, come at `at`: none from an older brain, or
   * of a turn that had done nothing. */
  hear(text: string | undefined, at: number): void {
    const said = text?.trim() ?? "";
    if (said !== "") this.waiting.push({ text: said, at });
  }

  /** What becomes of them now: `asking`, a question to the brain is on;
   * `free`, nothing of his is there. */
  next(now: number, { asking, free }: { asking: boolean; free: boolean }): Then {
    const stale = (w: { at: number }): boolean => asking || now - w.at > BY_THEN_WAITS_MS;
    const keep = this.waiting.filter(stale).map((w) => w.text);
    this.waiting = this.waiting.filter((w) => !stale(w));
    const show = free ? (this.waiting.shift()?.text ?? null) : null;
    return { show, keep };
  }
}
