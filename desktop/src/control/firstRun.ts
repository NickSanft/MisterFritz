/**
 * The first run's steps and what its last one says: pure, so it is tested
 * without a window (Wizard.tsx draws them).
 */
import type { LinkStatus } from "../shared/companion";
import type { HotkeysBound, ModelInfo } from "./api";
import type { SetupModels, SetupStatus } from "./setup";
import { winNamed } from "../shared/keys";

/** The steps when Fritz runs his brain, in order: it has to have models,
 * may be on Discord, and is told a little of its owner. `gw2` is there for
 * one who plays. */
export const HERE_STEPS = ["brain", "models", "discord", "you", "gw2", "look", "keys", "ready"] as const;
export type WizardStep = (typeof HERE_STEPS)[number];
/** The steps for a brain the owner runs, who has seen to those. */
export const WIZARD_STEPS: readonly WizardStep[] = ["brain", "look", "keys", "ready"];

/** Each step's heading. */
export const STEP_TITLES: Record<WizardStep, string> = {
  brain: "Connect his brain",
  models: "Fetch his models",
  discord: "Put him on Discord",
  you: "Tell him about you",
  gw2: "Let him see Guild Wars 2",
  look: "Choose his look",
  keys: "Learn his keys",
  ready: "Summon him",
};

/** The step of `steps` after `s`, or null after the last. */
export function stepAfter(s: WizardStep, steps: readonly WizardStep[] = WIZARD_STEPS): WizardStep | null {
  return steps[steps.indexOf(s) + 1] ?? null;
}

/** The step before `s`, or null before the first. */
export function stepBefore(s: WizardStep, steps: readonly WizardStep[] = WIZARD_STEPS): WizardStep | null {
  return steps[steps.indexOf(s) - 1] ?? null;
}

/** The step to show for `s`: the nearest before it, when `steps` hasn't it
 * (any more, or yet, as the first run is taken up again before his brain
 * has been heard of). */
export function stepIn(s: WizardStep, steps: readonly WizardStep[]): WizardStep {
  const until = HERE_STEPS.slice(0, HERE_STEPS.indexOf(s) + 1);
  return until.filter((x) => steps.includes(x)).at(-1) ?? "brain";
}

/** The step a first run was left at, when it was and there is such a one. */
export const leftAt = (at: string | null | undefined): WizardStep | null => HERE_STEPS.find((s) => s === at) ?? null;

/** Where the first run stands, as the live line says it. */
export function stepLine(s: WizardStep, steps: readonly WizardStep[] = WIZARD_STEPS): string {
  return `Step ${steps.indexOf(s) + 1} of ${steps.length}: ${STEP_TITLES[s]}`;
}

export interface ReadyLine {
  text: string;
  /** `warn` for what keeps him from working until it's seen to. */
  tone: "ok" | "warn" | "quiet";
}

/** What he wears: nothing claimed before his page has loaded a model. */
function lookLine(m: ModelInfo | null): ReadyLine {
  if (m?.wearing === "export") {
    return m.found && !m.changed
      ? { text: "He wears your model.", tone: "ok" }
      : { text: "He wears the model he loaded last, until it's loaded again in Settings › Model.", tone: "quiet" };
  }
  if (m?.wearing === "placeholder") {
    return { text: "His own body didn't load, so he wears the placeholder: Settings › Model says more.", tone: "warn" };
  }
  if (m?.wearing === "fritz") {
    if (m.found) return { text: "He wears his own body until yours is loaded: Settings › Model says more.", tone: "quiet" };
    if (m.from === "setting") {
      return { text: "He wears his own body, for there's no model where his settings say: Settings › Model says more.", tone: "warn" };
    }
    return { text: "He wears his own body.", tone: "ok" };
  }
  return { text: "What he wears is in Settings › Model.", tone: "quiet" };
}

/** The last step's lines: whether he can reach his brain, what he wears,
 * and the key that asks him something. */
export function readyLines(
  link: LinkStatus | null,
  model: ModelInfo | null,
  bound: HotkeysBound | null,
  tokenPresent: boolean | null,
): ReadyLine[] {
  const brain: ReadyLine =
    link?.link === "online"
      ? { text: "He's connected to his brain.", tone: "ok" }
      : tokenPresent === false
        ? { text: "He has no access code yet, so he can't reach his brain: paste it in Settings › Brain.", tone: "warn" }
        : { text: "He isn't connected to his brain yet: Settings › Brain says why.", tone: "warn" };
  const look = lookLine(model);
  const keys: ReadyLine =
    bound === null
      ? { text: "His keys are in Settings › Hotkeys.", tone: "quiet" }
      : bound.prompt
        ? { text: winNamed(`Press ${bound.prompt} in any app to ask him something.`), tone: "ok" }
        : { text: "His prompt key isn't working: pick another in Settings › Hotkeys.", tone: "warn" };
  return [brain, look, keys];
}

/** What the last step says besides of a brain Fritz runs: whether he has
 * anything to think with, and whether he is on Discord. */
export function hereLines(status: SetupStatus | null, models: SetupModels | null): ReadyLine[] {
  if (!status) return [];
  const mind: ReadyLine = status.mind
    ? { text: models?.running ? "He has his models, and more are coming." : "He has his models.", tone: "ok" }
    : models?.running
      ? { text: "His models are still coming: he can answer once they're here.", tone: "warn" }
      : { text: "No models were fetched for him here: step 2 does that. Without any, he can't answer.", tone: "warn" };
  const discord: ReadyLine =
    status.token === "yes"
      ? status.bot && !status.bot.messageContent
        ? { text: "His bot can't connect: its Message Content Intent is off. Step 3 says where it is.", tone: "warn" }
        : { text: status.bot ? `His bot on Discord is ${status.bot.bot}.` : "He has a bot on Discord.", tone: "ok" }
      : status.token === "unreadable"
        ? { text: "His bot's token can't be read any more: paste it again in step 3.", tone: "warn" }
        : { text: "He isn't on Discord. Step 3 is there if you want him to be.", tone: "quiet" };
  return [mind, discord];
}
