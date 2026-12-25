/**
 * A first run left for later (plan 22, R22), above everything else in
 * Settings until it is done: where it goes on from, *Continue setup*, and
 * *Skip the rest*, asked about once, as nothing brings it back but a replay.
 * Coming from the first run the focus lands here, so what was put off is
 * the first thing read out.
 */
import { createSignal, Show, type JSX } from "solid-js";
import { STEP_TITLES, type WizardStep } from "../firstRun";
import { Act, Confirm, Row } from "../layout";

export interface UnfinishedProps {
  /** The step it goes on from. */
  at: WizardStep;
  /** What it waits for, where that is known: said in the step's place. */
  waits?: string | null;
  /** He has a brain to connect to: without one the first run shows at each
   * start, skipped or not. */
  hasBrain: boolean;
  resume(): void;
  /** Forget it: whether it was. */
  skip(): Promise<boolean>;
}

export const SKIP_REST =
  "What you've set so far is kept, and the rest is in Settings, under its own names. Replay, under About, has the first run again.";
export const SKIP_REST_NO_BRAIN = "He has no brain to connect to yet: until he does, the first run opens each time Fritz starts.";

export function Unfinished(props: UnfinishedProps): JSX.Element {
  const [asking, setAsking] = createSignal(false);
  let skip: HTMLButtonElement | undefined;
  /** The row back, as it was before it asked. */
  const back = (): void => {
    setAsking(false);
    skip?.focus();
  };
  return (
    <div class="panel unfinished" role="group" aria-label={`Setup isn't finished: it goes on from “${STEP_TITLES[props.at]}”`} tabindex={-1}>
      <Show
        when={asking()}
        fallback={
          <Row title="Setup isn't finished" desc={`${props.waits ?? `It goes on from “${STEP_TITLES[props.at]}”.`} What you've set so far is kept.`} act="setup">
            <div class="row-line">
              <Act ref={skip} class="btn btn-ghost" onClick={() => setAsking(true)}>
                Skip the rest
              </Act>
              <Act class="btn btn-primary" onClick={() => props.resume()}>
                Continue setup
              </Act>
            </div>
          </Row>
        }
      >
        <Confirm
          title="Skip the rest of setup?"
          desc={props.hasBrain ? SKIP_REST : `${SKIP_REST} ${SKIP_REST_NO_BRAIN}`}
          keep="Keep it"
          act="Skip the rest"
          onKeep={back}
          // Gone, its page puts the focus elsewhere; not, it is back here.
          onAct={() => void props.skip().then((gone) => gone || back())}
        />
      </Show>
    </div>
  );
}
