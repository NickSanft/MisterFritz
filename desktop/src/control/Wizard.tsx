/**
 * The first run, in the control window in place of its sections: connect
 * his brain, choose his look, learn his keys, then summon him. A brain
 * Fritz runs himself also has to have models, and may be on Discord: two
 * steps more, after the first (plan 19, I4). Fritz's own
 * code, following the layout of DivoraVoice's first-run wizard (a rail of
 * steps, the step, a footer of Skip, Back and Continue).
 *
 * The steps are the sections' own rows (Brain, the Model rows, Hotkeys),
 * so the first run sets up exactly what Settings does. Each step's heading
 * takes the focus as it comes (inside the page only), and a live line says
 * where the run stands. Esc does nothing here, and nothing is kept: the
 * first run shows whenever there is no token yet, or from About.
 */
import { createEffect, createMemo, createSignal, For, Match, onMount, Show, Switch, type JSX } from "solid-js";
import { Sigil } from "../divora/sigils/Sigil";
import type { HotkeysBound, ModelInfo } from "./api";
import type { LinkStatus } from "../shared/companion";
import { StartWithWindows, type StartWithWindowsProps } from "./sections/Autostart";
import { Brain, HowHeStands, RUNS_HERE, WhereHeRuns, type BrainProps, type Runs } from "./sections/Brain";
import { Discord } from "./sections/Discord";
import { Hotkeys, type HotkeysProps } from "./sections/Hotkeys";
import { ModelRows, type ModelRowsProps } from "./sections/Model";
import { Models } from "./sections/Models";
import { Row } from "./layout";
import type { SetupStore } from "./setupStore";
import { HERE_STEPS, hereLines, readyLines, STEP_TITLES, stepAfter, stepBefore, stepLine, WIZARD_STEPS, type WizardStep } from "./firstRun";

/** What each step says under its heading. */
const INTROS: Record<WizardStep, string> = {
  brain: "Paste the COMPANION_TOKEN from his brain's .env, and he connects. Then try him with a question.",
  models: "He thinks with models that Ollama runs, on this PC unless you have pointed him at another, and not with a company's. They are large: go on with the rest while they come.",
  discord: "If you want him to be. With a bot of his own he answers on Discord too. Without one he is on your desktop alone, and his recurring schedules don't run.",
  look: "He has a body of his own. To dress him in a model of yours instead, put it in his folder.",
  keys: "These work in every app. Change any now, or later in Settings.",
  ready: "Summon him, and he appears on your desktop. Anything below that isn't ready yet can be seen to in Settings.",
};

/** The first step's, for a Fritz who came with a brain to run. */
const BRAIN_CHOICE = "His brain does the thinking. Fritz came with one he can run here, or he can connect to one you run yourself.";
/** The last step's, for that Fritz: Settings has no rows for those yet. */
const READY_HERE =
  "Summon him, and he appears on your desktop. Anything below that isn't ready yet can be seen to now, or later: Settings › About has these steps again.";
/** Under the choice, by what is chosen and whether it is so yet. */
const RUNS_NEXT = "On this PC, with nothing to paste. Press Continue, and Fritz starts it.";
const RUNS_MINE = "Paste the COMPANION_TOKEN from its .env below, and he connects.";
const RUNS_ANOTHER =
  "One is answering on this PC already. If it's yours, paste its COMPANION_TOKEN below: the one Fritz runs would have a memory of its own.";

export interface WizardProps {
  brain: BrainProps;
  /** How far a brain Fritz runs is set up. */
  setup: SetupStore;
  model: ModelRowsProps;
  hotkeys: HotkeysProps;
  /** The last step offers it, off until the owner turns it on. */
  autostart: StartWithWindowsProps;
  /** For the last step's lines. */
  link: LinkStatus | null;
  modelInfo: ModelInfo | null;
  bound: HotkeysBound | null;
  tokenPresent: boolean | null;
  /** Leave the first run for the sections. */
  skip(): void;
  /** Bring him onto the desktop and close the first run; refused, the
   * first run stays and the window's banner says why. */
  summon(): Promise<void>;
}

export function Wizard(props: WizardProps): JSX.Element {
  const [step, setStep] = createSignal<WizardStep>("brain");
  const [busy, setBusy] = createSignal(false);
  const [picked, pick] = createSignal<Runs | null>(null);
  let heading: HTMLHeadingElement | undefined;
  const available = () => props.brain.host?.available === true;
  const hosted = () => props.brain.host?.hosted === true;
  /** Where his brain is to run. Fritz runs it unless the owner has one:
   * said here, saved already, or answering on this PC. */
  const runs = (): Runs =>
    picked() ?? (hosted() || (props.brain.tokenPresent === false && !props.setup.another()) ? "fritz" : "mine");
  const here = () => available() && runs() === "fritz";
  const steps = () => (here() ? HERE_STEPS : WIZARD_STEPS);
  const at = () => steps().indexOf(step());
  const intro = () => {
    if (step() === "brain" && available()) return BRAIN_CHOICE;
    return step() === "ready" && here() ? READY_HERE : INTROS[step()];
  };
  const runsDesc = () => {
    if (here()) return hosted() ? RUNS_HERE : RUNS_NEXT;
    return props.setup.another() && !props.brain.tokenPresent ? RUNS_ANOTHER : RUNS_MINE;
  };
  // A Fritz who could run his brain looks for one that is here already,
  // before it offers that; run by him, how far it is set up is asked.
  const unlinked = createMemo(() => available() && !hosted() && props.brain.tokenPresent === false);
  const runsHere = createMemo(() => available() && hosted());
  createEffect(() => void (unlinked() && props.setup.lookForAnother()));
  createEffect(() => void (runsHere() && props.setup.read()));
  const choose = (v: Runs) => {
    pick(v);
    // Its step goes, and the button that would stop it.
    if (v === "mine" && props.setup.models()?.running) void props.setup.stop();
    void props.brain.setHosted?.(v === "fritz");
  };
  const go = (s: WizardStep | null) => {
    if (!s) return;
    setStep(s);
    heading?.focus();
  };
  onMount(() => heading?.focus());
  const next = async () => {
    if (busy()) return;
    setBusy(true);
    try {
      if (step() === "brain" && here() && !hosted()) {
        // Nobody has chosen, so not before it's known that none is here.
        if (!picked()) await props.setup.lookForAnother();
        if (!here()) {
          heading?.focus();
          return;
        }
        // Fritz runs it from now on. Refused, this stays at its step, and
        // the window's banner says why.
        pick("fritz");
        if (!(await props.brain.setHosted?.(true))) return;
      }
      // Left as it is: nothing heard later changes the steps after it.
      if (step() === "brain") pick(here() ? "fritz" : "mine");
      const after = stepAfter(step(), steps());
      if (after) go(after);
      else await props.summon();
    } finally {
      setBusy(false);
    }
  };
  /** In the steps' order: what a brain Fritz runs needs after the brain. */
  const lines = () => {
    const [brain, ...rest] = readyLines(props.link, props.modelInfo, props.bound, props.tokenPresent);
    return [brain, ...(here() ? hereLines(props.setup.status(), props.setup.models()) : []), ...rest];
  };
  const nextLabel = () => {
    if (!stepAfter(step(), steps())) return "Summon Fritz";
    return step() === "discord" && props.setup.status()?.token !== "yes" ? "Continue without it" : "Continue";
  };

  return (
    <div class="wizard" data-view="wizard">
      <nav class="wizard-rail" aria-label="First run">
        <div class="wizard-brand">
          <Sigil name="butler" size={22} /> Mister Fritz
        </div>
        <ol class="wizard-steps">
          <For each={steps()}>
            {(s, i) => (
              <li
                classList={{ "wizard-step": true, "is-current": s === step(), "is-done": i() < at() }}
                aria-current={s === step() ? "step" : undefined}
              >
                <span class="wizard-num" aria-hidden="true">
                  <Show when={i() < at()} fallback={String(i() + 1)}>
                    <Sigil name="check" size={12} />
                  </Show>
                </span>
                <span>{STEP_TITLES[s]}</span>
              </li>
            )}
          </For>
        </ol>
      </nav>

      <div class="wizard-main">
        <div class="wizard-content">
          <p class="wizard-count" aria-live="polite">
            {stepLine(step(), steps())}
          </p>
          <h2 class="wizard-title" tabindex="-1" ref={heading}>
            {STEP_TITLES[step()]}
          </h2>
          <p class="wizard-intro">{intro()}</p>
          <Switch>
            <Match when={step() === "brain"}>
              <Show when={available()}>
                <div class="panel">
                  <WhereHeRuns value={runs()} desc={runsDesc()} pick={choose} />
                  <Show when={here() && hosted()}>
                    <HowHeStands {...props.brain} />
                  </Show>
                </div>
              </Show>
              <Show when={!here()}>
                <Brain {...props.brain} host={null} />
              </Show>
            </Match>
            <Match when={step() === "models"}>
              <Models setup={props.setup} />
            </Match>
            <Match when={step() === "discord"}>
              <Discord setup={props.setup} brain={props.brain} />
            </Match>
            <Match when={step() === "look"}>
              <div class="panel">
                <ModelRows {...props.model} />
              </div>
            </Match>
            <Match when={step() === "keys"}>
              <Hotkeys {...props.hotkeys} />
            </Match>
            <Match when={step() === "ready"}>
              <div class="panel">
                <For each={lines()}>
                  {(line) => (
                    <Row title={line.text}>
                      <span classList={{ dot: true, [`tone-${line.tone}`]: true }} />
                    </Row>
                  )}
                </For>
              </div>
              <div class="panel">
                <StartWithWindows {...props.autostart} />
              </div>
            </Match>
          </Switch>
        </div>

        <div class="wizard-footer">
          <button type="button" class="btn btn-ghost btn-sm" onClick={() => props.skip()}>
            Skip setup
          </button>
          <span class="wizard-spacer" />
          <Show when={at() > 0}>
            <button type="button" class="btn btn-secondary" onClick={() => go(stepBefore(step(), steps()))}>
              Back
            </button>
          </Show>
          <button type="button" class="btn btn-primary" aria-disabled={busy() || undefined} onClick={() => void next()}>
            {nextLabel()}
          </button>
        </div>
      </div>
    </div>
  );
}
