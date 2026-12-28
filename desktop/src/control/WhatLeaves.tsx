/**
 * What leaves this PC: all of it, in a fold whose line names each before it
 * is opened. Settings › About has it, and the first run's last page (plan
 * 28, F20). What it says is leaves.json's, which a test holds to his tools
 * and to every address and library in his code, so that nothing new of his
 * can be left out of it (tests/test_what_leaves_this_pc.py).
 */
import { For, type JSX } from "solid-js";
import list from "./leaves.json";

export const LEAVES: readonly { id: string; title: string; short: string; text: string }[] = list.leaves;

export const LEAVES_TITLE = "What leaves this PC";
const shorts = LEAVES.map((l) => l.short);
/** Its one line: all there is, in a few words each. */
export const LEAVES_LINE = `Only as it is needed: ${shorts.slice(0, -1).join(", ")}, and ${shorts.at(-1)}.`;
export const LEAVES_REST =
  "Nothing else he does leaves it. Whoever is asked sees the internet address you have, as any site you visit does.";

export function WhatLeaves(): JSX.Element {
  return (
    <details class="fold leaves">
      <summary>
        <span class="leaves-title">{LEAVES_TITLE}</span>
        <span class="leaves-line">{LEAVES_LINE}</span>
      </summary>
      <dl class="leaves-list">
        <For each={LEAVES}>
          {(l) => (
            <div>
              <dt>{l.title}</dt>
              <dd>{l.text}</dd>
            </div>
          )}
        </For>
      </dl>
      <p class="leaves-rest">{LEAVES_REST}</p>
    </details>
  );
}
