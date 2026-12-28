/**
 * The first run, in the control window in place of its sections: connect
 * his brain, choose his look, learn his keys, then summon him. A brain
 * Fritz runs himself also has to have models, may be on Discord, and is
 * told a little of its owner: those steps come after the first (plan 19, I4
 * and I5). Fritz's own code, following the layout of DivoraVoice's
 * first-run wizard (a rail of steps, the step, a footer of the way out,
 * Back and Continue).
 *
 * The steps are the sections' own rows (Brain, the Model rows, Hotkeys),
 * so the first run sets up exactly what Settings does. Each step's heading
 * takes the focus as it comes (inside the page only), and a live line says
 * where the run stands. Esc does nothing here. The first run shows whenever
 * there is no token yet, from About, and again at the step it was left at
 * when Fritz was quit in the middle of it (`from`, `reached`). *Finish
 * later* leaves it for Settings, which has it go on from there (plan 22,
 * R22). The steps it has been to can be gone to again, by the rail and by
 * what the last one says isn't ready.
 *
 * Its last step is one page (plan 28, F20): what is ready, what he promises,
 * and all that leaves this PC (WhatLeaves.tsx). It ends by offering the tour (plan 20, T5): *Show me* summons
 * him and gives it once he is on screen, *Not now* says where it lives, and
 * the tickbox beneath says whether he speaks its lines. Asked on a replay
 * always, else until it has been answered.
 */
import { createEffect, createMemo, createSignal, For, Index, Match, on, onCleanup, onMount, Show, Switch, untrack, type JSX } from "solid-js";
import { Segmented } from "../divora/components/Segmented";
import { Sigil } from "../divora/sigils/Sigil";
import { StepRing } from "./StepRing";
import { WhatLeaves } from "./WhatLeaves";
import { played } from "./moving";
import type { HotkeysBound, ModelInfo } from "./api";
import type { LinkStatus } from "../shared/companion";
import { StartWithWindows, type StartWithWindowsProps } from "./sections/Autostart";
import { Brain, HowHeStands, RUNS_HERE, WhereHeRuns, type BrainProps, type Runs } from "./sections/Brain";
import { Discord } from "./sections/Discord";
import { Gw2Step, type Gw2Props } from "./sections/Gw2";
import { Hotkeys, type HotkeysProps } from "./sections/Hotkeys";
import { Colours, type ColoursProps } from "./sections/Appearance";
import { HisFigure, type HisFigureProps } from "./sections/HisFigure";
import { ModelRows, type ModelRowsProps } from "./sections/Model";
import { Models } from "./sections/Models";
import { FetchHisVoice, LetHimHear, type HearingProps, type VoiceProps } from "./sections/Voice";
import { You } from "./sections/You";
import { Act, Row } from "./layout";
import {
  SPOKEN_DESC, SPOKEN_LABEL, STUDY_ABOUT, STUDY_CHOICE, STUDY_DESC, STUDY_KEEP, STUDY_MINE, STUDY_OFF, STUDY_OFF_DESC, STUDY_ON, TOUR_ASK,
  TOUR_ASK_DESC, TOUR_LATER,
} from "./view";
import { hasMind } from "./setup";
import type { SetupStore } from "./setupStore";
import {
  beenTo, hereLines, leftAt, promises, readyLines, STEP_TITLES, stepAfter, stepBefore, stepIn, stepLine, stepsWith, thinksHere,
  type WizardStep,
} from "./firstRun";

/** What each step says under its heading. */
const INTROS: Record<WizardStep, string> = {
  brain: "Paste his brain's access code and press Connect. Then try him with a question.",
  models: "He thinks with models that Ollama runs, on this PC unless you have pointed him at another, and not with a company's. They are large: go on with the rest while they come.",
  discord: "If you want him to be. With a bot of his own he answers on Discord too. Without one he is on your desktop alone, and can still remind you of things there.",
  you: "Each is kept as you choose it, and he starts again with it, which takes a few seconds. Settings › About you has these too.",
  gw2: "With a key you make, he looks at your account when you ask about it. You can also give him one later, in Settings › About you.",
  look: "He has a body of his own. These colours are his and this window's, and change as you pick. A model of yours can take his body's place.",
  keys: "These work in every app. Change any now, or later in Settings.",
  ready: "Summon him, and he appears on your desktop. Anything below that isn't ready yet can be seen to now, or later in Settings.",
};

/** Summon him's line for Google, which the first run leaves to Settings. */
export const GOOGLE_LATER = "Gmail, Calendar and Drive can be his too";
export const GOOGLE_LATER_DESC = "Settings › Google, when you have a quarter of an hour.";

/** The first step's, for a Fritz who came with a brain to run. */
const BRAIN_CHOICE = "His brain does the thinking. Fritz came with one he can run here, or he can connect to one you run yourself.";
/** Under the choice, by what is chosen and whether it is so yet. */
const RUNS_NEXT = "On this PC, with nothing to paste. Press Continue, and Fritz starts it.";
const RUNS_MINE = "Paste its access code below and press Connect.";
const RUNS_ANOTHER =
  "One is answering on this PC already. If it's yours, paste its access code below: the one Fritz runs would have a memory of its own.";

export interface WizardProps {
  brain: BrainProps;
  /** How far a brain Fritz runs is set up. */
  setup: SetupStore;
  model: ModelRowsProps;
  /** Him to turn round, and the colours he wears. */
  look: Omit<HisFigureProps, "brief">;
  colours: ColoursProps;
  hotkeys: HotkeysProps;
  gw2: Gw2Props;
  /** The last step offers both, off until the owner turns them on. */
  autostart: StartWithWindowsProps;
  voice: VoiceProps;
  /** null where Fritz runs no brain. */
  hearing: HearingProps | null;
  /** For the last step's lines. */
  link: LinkStatus | null;
  modelInfo: ModelInfo | null;
  bound: HotkeysBound | null;
  /** Clicks on him are his (Settings › Fritz). */
  clicks: boolean;
  /** He is quiet by himself when the owner is busy (Settings › Fritz). */
  quiet: boolean;
  tokenPresent: boolean | null;
  /** The step it was left at, to go on from there. */
  from?: string | null;
  /** Each step it comes to, for the next time; null once there is nothing
   * left to do in it. */
  reached?(step: WizardStep | null): void;
  /** It is kept where it is left (the first run itself, not a replay). */
  keeps: boolean;
  /** Leave the first run for the sections, to go on from `step` another
   * time; null once there is nothing left to do in it. */
  later(step: WizardStep | null): Promise<unknown>;
  /** Bring him onto the desktop and close the first run; refused, the
   * first run stays and the window's banner says why. */
  summon(): Promise<unknown>;
  /** The tour offered on the last step. */
  tour: TourOffer;
  /** The study scene, as Choose his look offers it. */
  study: StudyChoice;
}

/** The study scene behind the icons (`wallpaper.on`), as the first run's
 * Choose his look says it is there and offers the wallpaper back (plan 22,
 * R1): what Settings › Appearance's switch reads and sets. */
export interface StudyChoice {
  /** null until the settings are read. */
  on: boolean | null;
  set(on: boolean): void;
}

/** The tour, as the first run's last step offers it (plan 20, T5). */
export interface TourOffer {
  /** It is asked: read as the first run opens, so an answer kept
   * meanwhile doesn't take it away. */
  ask: boolean;
  /** He speaks his lines (`tour.spoken`): the tickbox. */
  spoken: boolean;
  setSpoken(on: boolean): void;
  /** Kept as answered (`tour.offered`): Show me, Not now, or summoning him
   * past it. */
  answered(): void;
  /** Show me: summon him as Summon Fritz does, then give the tour once he
   * is on screen. */
  show(): Promise<void>;
}

/** A step in the rail: its number, or a tick, and its name. */
function StepName(props: { step: WizardStep; n: number; done: boolean }): JSX.Element {
  return (
    <>
      <span class="wizard-num" aria-hidden="true">
        <Show when={props.done} fallback={String(props.n)}>
          <Sigil name="check" size={12} />
        </Show>
      </span>
      <span class="wizard-name">{STEP_TITLES[props.step]}</span>
    </>
  );
}

export function Wizard(props: WizardProps): JSX.Element {
  const [wanted, setStep] = createSignal<WizardStep>(untrack(() => leftAt(props.from)) ?? "brain");
  const [busy, setBusy] = createSignal(false);
  const [picked, pick] = createSignal<Runs | null>(null);
  let heading: HTMLHeadingElement | undefined;
  let primary: HTMLButtonElement | undefined;
  const offer = untrack(() => props.tour.ask);
  /** Not now was said: where the tour lives shows in its place. */
  const [later, setLater] = createSignal(false);
  /** He is being summoned, the tour after or not: nothing else here acts
   * meanwhile, which the summon would undo as it puts the first run away. */
  const [leaving, setLeaving] = createSignal(false);
  /** Summoned, his ring closes first: whoever can't wait presses a key. */
  const [closing, setClosing] = createSignal(false);
  let ring: HTMLDivElement | undefined;
  const leave = async (how: () => Promise<unknown>, summoned = false): Promise<void> => {
    setLeaving(true);
    setClosing(summoned);
    try {
      const closes = summoned && played(ring, "circle-closes");
      if (closes) await closes;
      await how();
    } finally {
      setClosing(false);
      setLeaving(false);
    }
  };
  let kept = false;
  const answered = (): void => {
    if (kept) return;
    kept = true;
    props.tour.answered();
  };
  const available = () => props.brain.host?.available === true;
  const hosted = () => props.brain.host?.hosted === true;
  /** The code of one of the owner's own, pasted in Settings and not saved
   * as this opened. Read once: refused, it is emptied, and the choice stays. */
  const pasted = untrack(() => (props.brain.draft?.[0]() ?? "").trim() !== "");
  /** Where his brain is to run. Fritz runs it unless the owner has one:
   * said here, saved already, answering on this PC, or its code pasted. */
  const runs = (): Runs =>
    picked() ?? (hosted() || (props.brain.tokenPresent === false && !props.setup.another() && !pasted) ? "fritz" : "mine");
  const here = () => available() && runs() === "fritz";
  const plays = () => props.setup.status()?.choices.gw2 === true;
  const steps = () => stepsWith(here(), plays());
  const step = createMemo(() => stepIn(wanted(), steps()));
  const at = () => steps().indexOf(step());
  /** The steps it has been to, and the last of them: those before are done,
   * but for one the last step says something is wrong with. */
  const [been, setBeen] = createSignal<readonly WizardStep[]>(untrack(() => beenTo(wanted())));
  const furthest = () => steps().filter((s) => been().includes(s)).at(-1);
  const wrong = (s: WizardStep) => lines().some((l) => l.step === s && l.tone === "warn");
  const done = (s: WizardStep) => s !== step() && s !== furthest() && been().includes(s) && !wrong(s);
  /** At the first step, Continue is what has Fritz run his brain: no way
   * past it to the steps that need one. */
  const hosting = () => step() === "brain" && here() && !hosted();
  const free = () => !busy() && !leaving() && !hosting();
  /** The end of it, unless he has nothing to think with yet, or to connect
   * to. */
  const over = (s: WizardStep) => s === "ready" && (here() ? hasMind(props.setup.status(), props.setup.ollama()) : props.tokenPresent !== false);
  /** What is kept of it, said once: the step, or null at the end of it. */
  let told: WizardStep | null | undefined;
  const tell = (at: WizardStep | null): void => {
    if (at === told) return;
    told = at;
    props.reached?.(at);
  };
  // His models come, or his access code, while the last step shows, or came
  // before it was taken up again: the end of it, with nobody going anywhere.
  createEffect(on(createMemo(() => over(step())), (is) => step() === "ready" && tell(is ? null : "ready")));
  const intro = () => (step() === "brain" && available() ? BRAIN_CHOICE : INTROS[step()]);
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
  // The last page says where he thinks: gone to straight, nothing has asked.
  createEffect(() => void (step() === "ready" && runsHere() && untrack(props.setup.ollama) === null && props.setup.look()));
  const choose = (v: Runs) => {
    pick(v);
    // Run by Fritz, or once a code is pasted, he would pass for set up.
    tell("brain");
    void props.brain.setHosted?.(v === "fritz");
  };
  const go = (s: WizardStep | null) => {
    if (!s) return;
    // Left as it is: nothing heard later changes the steps after it.
    if (step() === "brain") pick(here() ? "fritz" : "mine");
    setStep(s);
    setBeen((was) => (was.includes(s) ? was : [...was, s]));
    tell(over(s) ? null : s);
    heading?.focus();
  };
  onMount(() => heading?.focus());
  /** Left while something was being waited for: nothing comes of it. */
  let gone = false;
  onCleanup(() => (gone = true));
  const left = () => leaving() || gone;
  /** How to save an access code pasted at the first step and not saved yet:
   * its field goes with the step, so moving on saves it, by Continue, the
   * list or Finish later. Refused, the step stays, and its row says why. A
   * replay's Go to Settings goes on to nothing: it leaves the code as it
   * was, in Settings' own field. */
  let unsaved: (() => Promise<boolean>) | null = null;
  const revisit = async (s: WizardStep): Promise<void> => {
    if (!free()) return;
    if (unsaved !== null) {
      setBusy(true);
      try {
        if (!(await unsaved()) || left()) return;
      } finally {
        setBusy(false);
      }
    }
    go(s);
  };
  const finishLater = async (): Promise<void> => {
    if (props.keeps && unsaved !== null && !(await unsaved())) return;
    await props.later(over(step()) ? null : step());
  };
  const next = async () => {
    if (busy()) return;
    setBusy(true);
    try {
      if (unsaved !== null && (!(await unsaved()) || left())) return;
      if (step() === "brain" && here() && !hosted()) {
        // Nobody has chosen, so not before it's known that none is here.
        if (!picked()) await props.setup.lookForAnother();
        if (left()) return;
        if (!here()) {
          heading?.focus();
          return;
        }
        // Fritz runs it from now on. Refused, this stays at its step, and
        // its row says why.
        pick("fritz");
        if (!(await props.brain.setHosted?.(true))) return;
      }
      // What was just chosen says which step is next.
      if (step() === "you") await props.setup.settled();
      if (left()) return;
      const after = stepAfter(step(), steps());
      if (after) go(after);
      else {
        if (offer) answered();
        await leave(() => props.summon(), true);
      }
    } finally {
      setBusy(false);
    }
  };
  const showMe = async () => {
    if (busy()) return;
    setBusy(true);
    try {
      answered();
      await leave(() => props.tour.show(), true);
    } finally {
      setBusy(false);
    }
  };
  const notNow = (): void => {
    if (leaving()) return;
    answered();
    setLater(true);
    // Its buttons gone, the focus goes to what is left to do.
    primary?.focus();
  };
  const tick = (e: Event & { currentTarget: HTMLInputElement }): void => {
    const want = e.currentTarget.checked;
    // It waits for the shell's word, as the step's switches do.
    e.currentTarget.checked = props.tour.spoken;
    props.tour.setSpoken(want);
  };
  /** In the steps' order: what a brain Fritz runs needs after the brain. */
  const lines = () => {
    const [brain, ...rest] = readyLines(props.link, props.modelInfo, props.bound, props.tokenPresent, props.clicks);
    return [brain, ...(here() ? hereLines(props.setup.status(), props.setup.models(), props.setup.ollama()) : []), ...rest];
  };
  const nextLabel = () => {
    if (!stepAfter(step(), steps())) return "Summon Fritz";
    return step() === "discord" && props.setup.status()?.token !== "yes" ? "Continue without it" : "Continue";
  };

  return (
    <div class="wizard" data-view="wizard">
      <nav class="wizard-rail" aria-label="First run">
        <StepRing steps={steps()} current={step()} done={done} closing={closing()} ref={(el) => (ring = el)} />
        <ol class="wizard-steps">
          <For each={steps()}>
            {(s, i) => (
              <li
                classList={{ "wizard-step": true, "is-current": s === step(), "is-done": done(s) }}
                aria-current={s === step() ? "step" : undefined}
              >
                <Show when={s !== step() && been().includes(s)} fallback={<StepName step={s} n={i() + 1} done={false} />}>
                  <button
                    type="button"
                    class="wizard-go"
                    aria-label={done(s) ? `${STEP_TITLES[s]}, done` : undefined}
                    aria-disabled={!free() || undefined}
                    onClick={() => void revisit(s)}
                  >
                    <StepName step={s} n={i() + 1} done={done(s)} />
                  </button>
                </Show>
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
                <Brain {...props.brain} host={null} unsaved={(save) => (unsaved = save)} />
              </Show>
            </Match>
            <Match when={step() === "models"}>
              <Models setup={props.setup} />
            </Match>
            <Match when={step() === "discord"}>
              <Discord setup={props.setup} brain={props.brain} />
            </Match>
            <Match when={step() === "you"}>
              <div class="panel">
                <You setup={props.setup} keyGoes="The next step takes it." />
              </div>
              <div class="panel">
                {/* Started again with each, he may say here that he can't. */}
                <HowHeStands {...props.brain} />
              </div>
            </Match>
            <Match when={step() === "gw2"}>
              <Gw2Step {...props.gw2} openPage={() => props.setup.open("gw2Keys")} />
            </Match>
            <Match when={step() === "look"}>
              <div class="panel" data-part="figure">
                <HisFigure {...props.look} brief />
              </div>
              <div class="panel" data-part="colours">
                <Colours {...props.colours} />
              </div>
              <div class="panel" data-part="model">
                <ModelRows {...props.model} brief />
              </div>
              <div class="panel" data-part="study">
                <Row
                  title={props.study.on === null ? STUDY_ABOUT : props.study.on ? STUDY_ON : STUDY_OFF}
                  desc={props.study.on === false ? STUDY_OFF_DESC : STUDY_DESC}
                  act="wallpaper.on"
                  live
                >
                  {/* Nothing chosen until the settings say which is. */}
                  <Segmented<"study" | "wallpaper" | "unread">
                    ariaLabel={STUDY_CHOICE}
                    options={[
                      { value: "study", label: STUDY_KEEP },
                      { value: "wallpaper", label: STUDY_MINE },
                    ]}
                    value={props.study.on === null ? "unread" : props.study.on ? "study" : "wallpaper"}
                    disabled={props.study.on === null}
                    onChange={(to) => {
                      // The one already chosen, pressed again, is no change.
                      const on = to === "study";
                      if (on !== props.study.on) props.study.set(on);
                    }}
                  />
                </Row>
              </div>
            </Match>
            <Match when={step() === "keys"}>
              <Hotkeys {...props.hotkeys} />
            </Match>
            <Match when={step() === "ready"}>
              <div class="panel page" data-part="page">
                <h3>What is ready</h3>
                {/* By their place: said anew, a line's button keeps the focus. */}
                <Index each={lines()}>
                  {(line) => (
                    <Row title={line().text} desc={line().desc}>
                      <div class="row-line">
                        <Show when={line().step}>
                          {(s) => {
                            let way: HTMLButtonElement | undefined;
                            // Ready after all, its button goes: not the focus.
                            onCleanup(() => document.activeElement === way && heading?.focus());
                            return (
                              <Act ref={way} class="btn btn-secondary btn-sm" can={free()} onClick={() => go(s())}>
                                {STEP_TITLES[s()]}
                              </Act>
                            );
                          }}
                        </Show>
                        <span classList={{ dot: true, [`tone-${line().tone}`]: true }} />
                      </div>
                    </Row>
                  )}
                </Index>
                <h3>What he promises</h3>
                <ul class="promises">
                  <Index each={promises(thinksHere(here(), props.setup.status(), props.setup.ollama()), props.quiet)}>
                    {(p) => (
                      <li>
                        <Sigil name={p().sigil} size={18} />
                        <strong>{p().title}</strong>
                        <span>{p().text}</span>
                      </li>
                    )}
                  </Index>
                </ul>
                <WhatLeaves />
              </div>
              <div class="panel">
                <StartWithWindows {...props.autostart} />
                <FetchHisVoice {...props.voice} quiet />
                <Show when={props.hearing}>{(hearing) => <LetHimHear {...hearing()} quiet />}</Show>
                <Row title={GOOGLE_LATER} desc={GOOGLE_LATER_DESC} />
              </div>
              <Show when={offer}>
                <div class="panel" data-part="tour-offer">
                  <Row title={later() ? TOUR_LATER : TOUR_ASK} desc={later() ? undefined : TOUR_ASK_DESC} live>
                    <Show when={!later()}>
                      <Act class="btn btn-secondary" can={!busy() && !leaving()} onClick={() => void showMe()}>
                        Show me
                      </Act>
                      <Act class="btn btn-ghost" can={!leaving()} onClick={notNow}>
                        Not now
                      </Act>
                    </Show>
                  </Row>
                  <Row title={SPOKEN_LABEL} desc={SPOKEN_DESC} act="tour.spoken">
                    <input type="checkbox" class="check" aria-label={SPOKEN_LABEL} checked={props.tour.spoken} onChange={tick} />
                  </Row>
                </div>
              </Show>
            </Match>
          </Switch>
        </div>

        <div class="wizard-footer">
          <button
            type="button"
            class="btn btn-ghost btn-sm"
            aria-disabled={leaving() || undefined}
            onClick={() => leaving() || void leave(finishLater)}
          >
            {props.keeps && !over(step()) ? "Finish later" : "Go to Settings"}
          </button>
          <span class="wizard-spacer" />
          <Show when={at() > 0}>
            <button type="button" class="btn btn-secondary" aria-disabled={leaving() || undefined} onClick={() => leaving() || go(stepBefore(step(), steps()))}>
              Back
            </button>
          </Show>
          <button type="button" class="btn btn-primary" aria-disabled={busy() || leaving() || undefined} onClick={() => void next()} ref={primary}>
            {nextLabel()}
          </button>
        </div>
      </div>
    </div>
  );
}
