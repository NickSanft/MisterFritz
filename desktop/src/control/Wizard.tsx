/**
 * The first run, in the control window in place of its sections: connect
 * his brain, choose his look, learn his keys, then summon him. Fritz's own
 * code, following the layout of DivoraVoice's first-run wizard (a rail of
 * steps, the step, a footer of Skip, Back and Continue).
 *
 * The steps are the sections' own rows (Brain, the Model rows, Hotkeys),
 * so the first run sets up exactly what Settings does. Each step's heading
 * takes the focus as it comes (inside the page only), and a live line says
 * where the run stands. Esc does nothing here, and nothing is kept: the
 * first run shows whenever there is no token yet, or from About.
 */
import { createSignal, For, Match, onMount, Show, Switch, type JSX } from "solid-js";
import { Sigil } from "../divora/sigils/Sigil";
import type { HotkeysBound, ModelInfo } from "./api";
import type { LinkStatus } from "../shared/companion";
import { StartWithWindows, type StartWithWindowsProps } from "./sections/Autostart";
import { Brain, type BrainProps } from "./sections/Brain";
import { Hotkeys, type HotkeysProps } from "./sections/Hotkeys";
import { ModelRows, type ModelRowsProps } from "./sections/Model";
import { Row } from "./layout";
import { readyLines, STEP_TITLES, stepAfter, stepBefore, stepLine, WIZARD_STEPS, type WizardStep } from "./firstRun";

/** What each step says under its heading. */
const INTROS: Record<WizardStep, string> = {
  brain: "Paste the COMPANION_TOKEN from his brain's .env, and he connects. Then try him with a question.",
  look: "He has a body of his own. To dress him in a model of yours instead, put it in his folder.",
  keys: "These work in every app. Change any now, or later in Settings.",
  ready: "Summon him, and he appears on your desktop. Anything below that isn't ready yet can be seen to in Settings.",
};

/** The first step's, for a Fritz who came with a brain to run. */
const BRAIN_HERE = "Fritz runs his brain on this PC, so there is nothing to paste. Once he's connected, try him with a question.";
const BRAIN_CHOICE =
  "Have Fritz run his brain here, or connect him to one you run: paste the COMPANION_TOKEN from its .env. Then try him with a question.";

export interface WizardProps {
  brain: BrainProps;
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
  const [step, setStep] = createSignal<WizardStep>(WIZARD_STEPS[0]);
  const [summoning, setSummoning] = createSignal(false);
  let heading: HTMLHeadingElement | undefined;
  const at = () => WIZARD_STEPS.indexOf(step());
  const intro = () => {
    const host = props.brain.host;
    if (step() !== "brain" || !host?.available) return INTROS[step()];
    return host.hosted ? BRAIN_HERE : BRAIN_CHOICE;
  };
  const go = (s: WizardStep | null) => {
    if (!s) return;
    setStep(s);
    heading?.focus();
  };
  onMount(() => heading?.focus());
  const next = async () => {
    const after = stepAfter(step());
    if (after) {
      go(after);
      return;
    }
    if (summoning()) return;
    setSummoning(true);
    try {
      await props.summon();
    } finally {
      setSummoning(false);
    }
  };

  return (
    <div class="wizard" data-view="wizard">
      <nav class="wizard-rail" aria-label="First run">
        <div class="wizard-brand">
          <Sigil name="butler" size={22} /> Mister Fritz
        </div>
        <ol class="wizard-steps">
          <For each={WIZARD_STEPS}>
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
            {stepLine(step())}
          </p>
          <h2 class="wizard-title" tabindex="-1" ref={heading}>
            {STEP_TITLES[step()]}
          </h2>
          <p class="wizard-intro">{intro()}</p>
          <Switch>
            <Match when={step() === "brain"}>
              <Brain {...props.brain} />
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
                <For each={readyLines(props.link, props.modelInfo, props.bound, props.tokenPresent)}>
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
            <button type="button" class="btn btn-secondary" onClick={() => go(stepBefore(step()))}>
              Back
            </button>
          </Show>
          <button type="button" class="btn btn-primary" disabled={summoning()} onClick={() => void next()}>
            {stepAfter(step()) ? "Continue" : "Summon Fritz"}
          </button>
        </div>
      </div>
    </div>
  );
}
