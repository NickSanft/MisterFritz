/**
 * Changing a setting of the brain Fritz runs, from a row: each is kept as
 * it is chosen, and he starts anew to read it; given his brain, a line under
 * the rows says so, and when he is back (plan 22, R9). For About you's rows
 * (sections/You.tsx) and Documents & data's (sections/HisSetup.tsx).
 */
import { createEffect, createSignal, on, onCleanup, Show, type JSX } from "solid-js";
import type { BrainHost } from "./api";
import { createRefusals, Row } from "./layout";
import type { Choice, Choices } from "./setup";
import type { SetupStore } from "./setupStore";
import { hostLines } from "./view";

/** How long "He's back" stays under the rows. */
export const BACK_MS = 10_000;

export function createChoosing(props: {
  setup: SetupStore;
  /** The brain Fritz runs, for the row saying he is started again with
   * what was chosen; none where something else says how he stands (the
   * first run). */
  host?: BrainHost | null;
}) {
  /** Why what was chosen on a row isn't so. */
  const refused = createRefusals<keyof Choices>();
  /** Where his restart for what was chosen here is: sent (not yet
   * answered, so a refusal shows nothing of it), kept (he is to go),
   * under way, or done (he is back). Null before anything is chosen, a
   * while after he is back, and once something else stops him then: it is
   * no restart of this row's. */
  const [restart, setRestart] = createSignal<"sent" | "kept" | "under way" | "done" | null>(null);
  /** Each choice counted: only the newest one's answer moves the row. */
  let chosen = 0;
  let back: ReturnType<typeof setTimeout> | undefined;
  const choose = async (row: keyof Choices, choice: Choice): Promise<boolean> => {
    refused.say(row, null);
    clearTimeout(back);
    const mine = (chosen += 1);
    const before = restart() === "done" ? null : restart();
    setRestart("sent");
    const no = await props.setup.choose(choice);
    refused.say(row, no);
    if (mine === chosen && restart() === "sent") {
      // Refused, nothing was kept, and he isn't started again for it. Kept,
      // he is to go; gone already, or going, the next he is up is the end.
      setRestart(no ? before : props.host?.state === "running" ? "kept" : "under way");
    }
    return no === null;
  };
  createEffect(
    on(
      () => props.host?.state,
      (state) => {
        const now = restart();
        if (now === null || state === undefined) return;
        if (now === "done") {
          if (state !== "running") setRestart(null);
          return;
        }
        if (state !== "running") setRestart("under way");
        else if (now === "under way") {
          setRestart("done");
          back = setTimeout(() => setRestart(null), BACK_MS);
        }
      },
      { defer: true },
    ),
  );
  onCleanup(() => clearTimeout(back));
  const restartLine = (): { title: string; desc: string } | null => {
    const [now, host] = [restart(), props.host];
    if (now === null || now === "sent" || !host?.hosted || host.state === "off") return null;
    if (now === "done") return { title: "He's back", desc: "With what you chose." };
    // Stopped or failed, his own words say so.
    const said = hostLines(host);
    if (said && (host.state === "waiting" || host.state === "failed")) return { title: said.title, desc: said.detail };
    return { title: "Starting his brain again…", desc: "With what you chose. It takes a few seconds." };
  };
  return {
    choose,
    refused,
    /** The line that says so. Always there, so its first words are read out
     * too. */
    Restarting: (): JSX.Element => (
      <div class="row-said" aria-live="polite">
        <Show when={restartLine()}>{(line) => <Row title={line().title} desc={line().desc} />}</Show>
      </div>
    ),
  };
}
