/**
 * What went wrong, and where it is said (plan 22, R23). Each thing the
 * owner can do here has a name, and the row that does it has the same one
 * (Row's `act`): what goes wrong is said on that row, and stays there until
 * it is tried again. What has no row on the page as it goes wrong (the
 * first run's last step, how he is) is the window's to say, at its foot,
 * until it is put away: a name no row has is said there, never lost.
 */
import { createMemo, createSignal, untrack, type Accessor } from "solid-js";

export interface Failure {
  act: string;
  say: string;
  /** Worth knowing, but nothing broke. */
  info: boolean;
  /** A row has said it: it is that row's from then on, there or not. */
  onRow: boolean;
}

export interface Failures {
  fail(act: string, say: string, info?: boolean): void;
  /** It is being tried again, went through, or was put away. */
  clear(act: string): void;
  /** Every one has been read: the window was closed. */
  clearAll(): void;
  /** How often that was, for what a section keeps itself (layout.tsx's
   * createRefusals). */
  closed: Accessor<number>;
  /** What went wrong doing `act`, for its row. */
  said(act: string | undefined): string | null;
  /** The row that does `act` is on the page, until what this gives back is
   * called. */
  shows(act: string): () => void;
  /** The newest one no row has said. */
  elsewhere: Accessor<Failure | null>;
}

export function createFailures(): Failures {
  const [all, setAll] = createSignal<readonly Failure[]>([]);
  const [closed, setClosed] = createSignal(0);
  /** How many rows on the page do each thing. */
  const rows = new Map<string, number>();
  // What tells of a failure doesn't follow them: an effect that tries
  // something, or a row that shows, isn't run again by the next one.
  const now = () => untrack(all);
  const without = (act: string) => now().filter((f) => f.act !== act);
  return {
    fail: (act, say, info = false) => {
      setAll([...without(act), { act, say, info, onRow: rows.has(act) }]);
    },
    clear: (act) => void (now().some((f) => f.act === act) && setAll(without(act))),
    clearAll: () => {
      setAll([]);
      setClosed((n) => n + 1);
    },
    closed,
    said: (act) => all().find((f) => f.act === act)?.say ?? null,
    shows: (act) => {
      rows.set(act, (rows.get(act) ?? 0) + 1);
      if (now().some((f) => f.act === act && !f.onRow)) {
        setAll(now().map((f) => (f.act === act ? { ...f, onRow: true } : f)));
      }
      return () => {
        const left = rows.get(act)! - 1;
        if (left > 0) rows.set(act, left);
        else rows.delete(act);
      };
    },
    elsewhere: createMemo(() => all().filter((f) => !f.onRow).at(-1) ?? null),
  };
}
