/**
 * What he says aloud because his bubble can't be seen: hidden, or stood
 * aside for a fullscreen app, he still hears push-to-talk, and answers it
 * aloud; why he couldn't is as much of an answer. Drawn, it would wait with
 * his bubble and come up as he is next shown, perhaps an hour later, as if
 * it were new.
 */
import type { TurnEvent, TurnView } from "./state";

/** His voice's own turn for it, so that one stopped, or half said, doesn't
 * keep it from being heard. */
export const WHY_TURN = "#why";

/** Why talking to him came to nothing, as the turn moved from `was` to `now`
 * on `e`: a press refused, or one nothing came of, or a question asked aloud
 * that failed. Null for the rest: a typed question's failure waits for him as
 * its answer would, a clip thrown away is no news, and a notice over a reply
 * still coming isn't the end of it. Pure. */
export function whyNot(was: TurnView, now: TurnView, e: TurnEvent): string | null {
  if (!now.ended || (was.ended && was.turnId === now.turnId)) return null;
  return e.kind === "unheard" || now.clip !== null ? now.apology : null;
}
