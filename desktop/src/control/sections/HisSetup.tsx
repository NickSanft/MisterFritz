/**
 * Settings › Brain, for the brain Fritz runs (plan 19, I5): what the first
 * run set up, to change at any time. His models and his bot are opened by
 * their rows, as each looks around when it shows: for Ollama, or with
 * Discord. His settings file, his documents and his panel are the owner's
 * to look into.
 */
import { createEffect, createMemo, createSignal, Match, on, Show, Switch, type JSX } from "solid-js";
import { Row } from "../layout";
import type { SetupStore } from "../setupStore";
import { discordLine, modelsLine } from "../setupView";
import type { BrainProps } from "./Brain";
import { BringOver } from "./BringOver";
import { Discord } from "./Discord";
import { Models } from "./Models";
import { You } from "./You";

type Opened = "models" | "discord";

export function HisSetup(props: {
  setup: SetupStore;
  brain: BrainProps;
  /** Open the folder he looks for documents in. */
  openDocuments(): void;
}): JSX.Element {
  const { setup } = props;
  const runsHere = createMemo(() => props.brain.host?.available === true && props.brain.host.hosted);
  createEffect(() => {
    if (!runsHere()) return;
    void setup.read();
    void setup.readBring();
  });
  const [opened, setOpened] = createSignal<Opened | null>(null);
  /** Why his file or his panel didn't open. */
  const [refused, setRefused] = createSignal<{ what: "file" | "panel"; why: string } | null>(null);
  const why = (what: string) => (refused()?.what === what ? refused()!.why : null);
  const open = async (what: "file" | "panel"): Promise<void> => {
    setRefused(null);
    const no = await (what === "file" ? setup.openSettings() : setup.openPanel());
    if (no) setRefused({ what, why: no });
  };
  const up = createMemo(() => props.brain.host?.state === "running");
  // What was brought over is in its place, and his, once he has started.
  createEffect(on(up, (is) => void (is && runsHere() && setup.bring()?.brought && setup.read()), { defer: true }));
  const Opener = (its: { what: Opened; label: string }) => (
    <button
      type="button"
      class="btn btn-secondary"
      aria-expanded={opened() === its.what}
      aria-label={its.label}
      onClick={() => setOpened(opened() === its.what ? null : its.what)}
    >
      {opened() === its.what ? "Done" : "Change"}
    </button>
  );

  return (
    <Show when={runsHere()}>
      <h3 class="part">What he has</h3>
      <div class="panel">
        <Show when={setup.status()} fallback={<Row title="How he is set up" desc="Looking…" alert={setup.unread()} />}>
          {(status) => (
            <>
              <Row title="His models" desc={modelsLine(status(), setup.models())}>
                <Opener what="models" label="Change his models" />
              </Row>
              <Row id="brain-discord" title="Discord" desc={discordLine(status())}>
                <Opener what="discord" label="Change how he is on Discord" />
              </Row>
            </>
          )}
        </Show>
      </div>
      <Switch>
        <Match when={opened() === "models"}>
          <Models setup={setup} />
        </Match>
        <Match when={opened() === "discord"}>
          <Discord setup={setup} brain={props.brain} />
        </Match>
      </Switch>
      <h3 class="part" id="brain-you" tabindex="-1">What he knows of you</h3>
      <p class="part-desc">Each is kept as you choose it, and he starts again with it, which takes a few seconds.</p>
      <You setup={setup} keyGoes="Settings › Guild Wars 2 takes it." host={props.brain.host} />
      <h3 class="part">His things</h3>
      <div class="panel">
        <Row title="His documents" desc="What you put in this folder, he reads, and can find again when you ask.">
          <button type="button" class="btn btn-secondary" aria-label="Open his documents" onClick={() => props.openDocuments()}>
            Open
          </button>
        </Row>
        <Row
          title="His panel"
          desc="His documents, his schedules and the people he knows, in your browser. It asks for a password: Fritz copies it, so paste it there. Any name will do."
          alert={why("panel")}
        >
          <button
            type="button"
            class="btn btn-secondary"
            aria-label="Open his panel"
            aria-disabled={!up() || undefined}
            onClick={() => up() && void open("panel")}
          >
            Open
          </button>
        </Row>
        <Row
          title="His settings file"
          desc="Everything else, by the names in the README. Save it, then press Restart above: he reads it as he starts."
          alert={why("file")}
        >
          <button type="button" class="btn btn-secondary" aria-label="Open his settings file" onClick={() => void open("file")}>
            Open
          </button>
        </Row>
      </div>
      <h3 class="part">If you ran him yourself before</h3>
      <BringOver setup={setup} />
    </Show>
  );
}
