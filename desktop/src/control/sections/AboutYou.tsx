/**
 * Settings › About you (plan 22, R29): what he knows of the owner, in one
 * place. For the brain Fritz runs, the few settings of his that are about
 * them (You.tsx), and Guild Wars 2's key once they say they play; for one
 * the owner runs, that key, as the rest is in its .env. And, for either, a
 * new conversation (plan 27).
 */
import { createMemo, Show, type JSX } from "solid-js";
import type { BrainHost } from "../api";
import { Row, Section } from "../layout";
import type { SetupStore } from "../setupStore";
import { Afresh, type AfreshProps } from "./Afresh";
import { Gw2Rows, type Gw2Props } from "./Gw2";
import { You } from "./You";

export function AboutYou(props: {
  setup: SetupStore;
  /** The brain Fritz runs, or could; null before the shell has said. */
  host: BrainHost | null;
  gw2: Gw2Props;
  afresh: AfreshProps["begin"];
}): JSX.Element {
  const his = createMemo(() => props.host?.available === true && props.host.hosted);
  /** Whether they play, as far as is known: of a brain of their own, he is
   * asked himself (Gw2Rows). */
  const plays = createMemo(() => (his() ? props.setup.status()?.choices.gw2 === true : props.host !== null));
  return (
    <Section
      id="you"
      line="What he knows of you"
      desc={
        his()
          ? "Each is kept as you choose it, and he starts again with it, which takes a few seconds."
          : "So that what he looks up is about where you are, and what you play."
      }
      more={
        <>
          <Show when={plays()}>
            <h3 class="part">Your Guild Wars 2 account</h3>
            <p class="part-desc">
              With an API key of yours, he reads it when you ask about it. The key stays with his brain: only its last four characters are ever
              shown.
            </p>
            <div class="panel gw2-rows">
              <Gw2Rows {...props.gw2} />
            </div>
          </Show>
          <h3 class="part">Your conversation with him</h3>
          <div class="panel">
            <Afresh link={props.gw2.link} begin={props.afresh} />
          </div>
        </>
      }
    >
      <Show
        when={his()}
        fallback={
          <Row
            title="Time zone, weather and units"
            desc={props.host ? "The brain you run yourself has these in its own settings file: the README says how." : "Looking…"}
          />
        }
      >
        <You setup={props.setup} keyGoes="Once this is on, you give it to him below." host={props.host} />
      </Show>
    </Section>
  );
}
