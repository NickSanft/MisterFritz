/**
 * The first run's second step, for a brain Fritz runs (plan 19, I4): Ollama,
 * and the models he thinks with. It looks for Ollama, and looks again
 * whenever the owner comes back from installing it; then it proposes models
 * for this PC's graphics card, and gets them on a click. The download is the
 * shell's, and goes on whichever step shows (setupStore.ts).
 *
 * Last comes a switch for what Ollama may hold of this PC's memory (plan 26,
 * E1), off until the owner turns it on, as it is for all that Ollama runs.
 *
 * What it says comes from setupView.ts.
 */
import { createEffect, createMemo, createSignal, on, onCleanup, onMount, Show, type JSX } from "solid-js";
import { Segmented, type SegmentedOption } from "../../divora/components/Segmented";
import { Toggle } from "../../divora/components/Toggle";
import { Act, createRefusals, Row } from "../layout";
import { EYES, MINDS, type Mind } from "../setup";
import type { SetupStore } from "../setupStore";
import { MIND_LABEL, SPARING, bytesSaid, fetchRow, halfHere, mindLine, mindOf, sightRow, sparingRow } from "../setupView";

const OPTIONS: SegmentedOption<Mind>[] = MINDS.map((m) => ({ value: m, label: MIND_LABEL[m] }));
/** Why the choice waits, once a download has begun. */
export const WHILE_FETCHING = "His models are coming. Press Stop below to choose another.";
/** How often it looks for an Ollama that isn't there yet, and how many
 * times after each thing the owner does: it takes a while to start. */
export const LOOK_AGAIN_MS = 5000;
export const LOOKS = 24;

export function Models(props: { setup: SetupStore }): JSX.Element {
  const { setup } = props;
  const [pickedMind, pickMind] = createSignal<Mind | null>(null);
  const [pickedEyes, pickEyes] = createSignal<boolean | null>(null);
  /** Why a press came to nothing. */
  const refused = createRefusals<"ollama" | "models" | "memory">();
  let panel: HTMLDivElement | undefined;

  const asked = () => setup.models()?.names ?? [];
  const running = () => setup.models()?.running === true;
  const eyesHere = () => setup.ollama()?.models.find((m) => m.name === EYES)?.ready === true;
  const eyesBytes = () => setup.ollama()?.models.find((m) => m.name === EYES)?.download ?? 0;
  // What is being got is what is chosen, until something else is.
  const mind = (): Mind => {
    const s = setup.status();
    return pickedMind() ?? mindOf(asked()) ?? s?.mind ?? s?.advised ?? "small";
  };
  // Already there, they cost nothing, and are got ready with the rest.
  const eyes = () => pickedEyes() ?? (asked().includes(EYES) || eyesHere());
  const row = () => {
    const [status, models] = [setup.status(), setup.models()];
    return status && models ? fetchRow(status, models, setup.ollama(), mind(), eyes()) : null;
  };

  let timer: ReturnType<typeof setTimeout> | undefined;
  let left = 0;
  let gone = false;
  const look = async (): Promise<void> => {
    await setup.look();
    clearTimeout(timer);
    if (gone || setup.ollama() || left <= 0) return;
    left -= 1;
    timer = setTimeout(() => void look(), LOOK_AGAIN_MS);
  };
  const lookAfresh = (): void => {
    left = LOOKS;
    // While it downloads, Ollama is there: its word comes with that.
    if (!running()) void look();
  };
  onMount(() => {
    void setup.read();
    lookAfresh();
    window.addEventListener("focus", lookAfresh);
  });
  onCleanup(() => {
    gone = true;
    clearTimeout(timer);
    window.removeEventListener("focus", lookAfresh);
  });

  let pressing = false;
  const press = async (): Promise<void> => {
    const act = row()?.act;
    if (!act || pressing) return;
    pressing = true;
    refused.say("models", null);
    refused.say("models", act === "stop" ? await setup.stop() : await setup.get(mind(), eyes()));
    pressing = false;
  };
  let sparing = false;
  const spare = async (on: boolean): Promise<void> => {
    if (sparing) return;
    sparing = true;
    refused.say("memory", null);
    refused.say("memory", await setup.sparing(on));
    sparing = false;
  };
  const openOllama = async (): Promise<void> => {
    const why = await setup.open("ollama");
    if (!there()) refused.say("ollama", why);
    lookAfresh();
  };

  // While it downloads, Ollama is there, whether or not it was looked for.
  const there = createMemo(() => setup.ollama() !== null || running());
  const missing = () => !there() && setup.noOllama()?.why === "no_ollama";
  const ollamaLine = () => {
    if (there()) return setup.ollama() ? `Version ${setup.ollama()!.version}. It runs his models.` : "It runs his models.";
    const why = setup.noOllama();
    if (!why) return "Looking for it. It runs his models.";
    return `It is the free program that runs his models. Install it from its page, or start it if you have it: Fritz looks again when you come back here. ${why.say}`;
  };
  createEffect(
    on(there, (is) => {
      refused.say("ollama", null);
      refused.say("models", null);
      if (!is) lookAfresh();
      // The rows are others now: what had the focus may have gone with them.
      if (document.activeElement === document.body) panel?.querySelector<HTMLElement>("button:not([tabindex='-1'])")?.focus();
    }, { defer: true }),
  );

  return (
    <div class="panel" ref={panel}>
      <Row
        live
        title={there() ? "Ollama is running" : missing() ? "Ollama isn't here yet" : "Ollama"}
        desc={ollamaLine()}
        alert={there() || missing() ? null : setup.noOllama()?.say}
        failed={refused.said("ollama")}
      >
        <Show
          when={!there() && setup.noOllama()}
          fallback={<span classList={{ dot: true, "tone-ok": there(), "tone-quiet": !there() }} />}
        >
          <div class="row-line">
            <Act class="btn btn-secondary" onClick={lookAfresh}>
              Look again
            </Act>
            <Show when={missing()}>
              <Act class="btn btn-primary" onClick={() => void openOllama()}>
                Get Ollama
              </Act>
            </Show>
          </div>
        </Show>
      </Row>
      <Show when={there()}>
        <Show when={setup.status()} fallback={<Row title="His models" desc="Looking at this PC…" alert={setup.unread()} />}>
          {(status) => (
            <>
              <Row title="What he thinks with" desc={running() ? WHILE_FETCHING : mindLine(status(), mind())}>
                <Segmented ariaLabel="What he thinks with" options={OPTIONS} value={mind()} disabled={running()} onChange={pickMind} />
              </Row>
              <Show
                when={sightRow(status(), setup.ollama(), mind(), running())}
                fallback={
                  <Row
                    title="Let him look at pictures"
                    desc={`With llava${eyesBytes() > 0 ? `, ${bytesSaid(eyesBytes())} more` : ""}. Without it, he can't see the ones you send him.`}
                  >
                    <Toggle ariaLabel="Let him look at pictures" on={eyes()} disabled={running()} onChange={pickEyes} />
                  </Row>
                }
              >
                {(sight) => (
                  <Row title={sight().title} desc={sight().detail}>
                    <span classList={{ dot: true, "tone-ok": sight().ok, "tone-quiet": !sight().ok }} />
                  </Row>
                )}
              </Show>
              <Show when={row()}>
                {(r) => (
                  <>
                    <Row live title={r().title} desc={r().detail || undefined} alert={r().alert} failed={refused.said("models")}>
                      <Act
                        classList={{ btn: true, "btn-primary": r().act === "get", "btn-secondary": r().act !== "get" }}
                        can={r().act !== null}
                        onClick={() => void press()}
                      >
                        {r().label}
                      </Act>
                    </Row>
                    <Show when={r().share !== null}>
                      <div
                        class="fetching"
                        role="progressbar"
                        aria-label={r().title}
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-valuenow={Math.floor(r().share! * 100)}
                        style={{ "--share": `${r().share! * 100}%` }}
                      />
                    </Show>
                  </>
                )}
              </Show>
            </>
          )}
        </Show>
        <Show when={setup.ollama()?.memory}>
          {(memory) => {
            const its = () => sparingRow(memory(), halfHere(setup.models()));
            return (
              <Row title={its().title} desc={its().detail} failed={refused.said("memory")}>
                <Show when={its().can} fallback={<span class="dot tone-ok" />}>
                  <Toggle ariaLabel={SPARING} on={its().on} onChange={(on) => void spare(on)} />
                </Show>
              </Row>
            );
          }}
        </Show>
      </Show>
    </div>
  );
}
