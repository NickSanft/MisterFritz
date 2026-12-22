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
  return beenTo(s).filter((x) => steps.includes(x)).at(-1) ?? "brain";
}

/** The step a first run was left at, when it was and there is such a one. */
export const leftAt = (at: string | null | undefined): WizardStep | null => HERE_STEPS.find((s) => s === at) ?? null;

/** The steps there are, with a brain Fritz runs here or the owner's own. */
export const stepsWith = (here: boolean, plays: boolean): readonly WizardStep[] =>
  here ? HERE_STEPS.filter((s) => s !== "gw2" || plays) : WIZARD_STEPS;

/** The steps a first run taken up at `at` has been to: that one, and those
 * before it. */
export const beenTo = (at: WizardStep): readonly WizardStep[] => HERE_STEPS.slice(0, HERE_STEPS.indexOf(at) + 1);

/** Where the first run stands, as the live line says it. */
export function stepLine(s: WizardStep, steps: readonly WizardStep[] = WIZARD_STEPS): string {
  return `Step ${steps.indexOf(s) + 1} of ${steps.length}: ${STEP_TITLES[s]}`;
}

export interface ReadyLine {
  text: string;
  /** Said under it. */
  desc?: string;
  /** `warn` for what keeps him from working until it's seen to. */
  tone: "ok" | "warn" | "quiet";
  /** The step that sees to it, with a button to go there (plan 22, R22). */
  step?: WizardStep;
}

/** What he wears: nothing claimed before his page has loaded a model. */
function lookLine(m: ModelInfo | null): ReadyLine {
  if (m?.wearing === "export") {
    return m.found && !m.changed
      ? { text: "He wears your model.", tone: "ok" }
      : { text: "He wears the model he loaded last, until it's loaded again.", tone: "quiet", step: "look" };
  }
  if (m?.wearing === "placeholder") {
    return { text: "His own body didn't load, so he wears the placeholder.", tone: "warn", step: "look" };
  }
  if (m?.wearing === "fritz") {
    if (m.found) return { text: "He wears his own body until yours is loaded.", tone: "quiet", step: "look" };
    if (m.from === "setting") {
      return { text: "He wears his own body, for your model isn't where you chose it.", tone: "warn", step: "look" };
    }
    return { text: "He wears his own body.", tone: "ok" };
  }
  return { text: "What he wears is in Settings › Model.", tone: "quiet" };
}

/** The last step's lines: whether he can reach his brain, what he wears,
 * and the ways to reach him (plan 22, R7): his key, a double-click, and his
 * menu, on him and on his icon. `clicks`: those on him are his. */
export function readyLines(
  link: LinkStatus | null,
  model: ModelInfo | null,
  bound: HotkeysBound | null,
  tokenPresent: boolean | null,
  clicks: boolean,
): ReadyLine[] {
  const brain: ReadyLine =
    link?.link === "online"
      ? { text: "He's connected to his brain.", tone: "ok" }
      : tokenPresent === false
        ? { text: "He has no access code yet, so he can't reach his brain.", tone: "warn", step: "brain" }
        : { text: "He isn't connected to his brain yet.", tone: "warn", step: "brain" };
  const look = lookLine(model);
  const keys: ReadyLine =
    bound === null
      ? { text: "His keys are in Settings › Hotkeys.", tone: "quiet" }
      : bound.prompt
        ? { text: winNamed(`Press ${bound.prompt} in any app${clicks ? ", or double-click him," : ""} to ask him something.`), tone: "ok" }
        : { text: "His prompt key isn't working: pick another.", tone: "warn", step: "keys" };
  // Windows keeps a new icon out of sight until it is dragged out.
  const menu: ReadyLine = {
    text: `Right-click ${clicks ? "him, or " : ""}his icon by the clock${clicks ? "," : ""} for his menu.`,
    desc: "If his icon isn't there, it is behind the ^ beside the clock: drag it out to keep it in sight.",
    tone: "ok",
  };
  return [brain, look, keys, menu];
}

/** What the last step says besides of a brain Fritz runs: whether he has
 * anything to think with, and whether he is on Discord. */
export function hereLines(status: SetupStatus | null, models: SetupModels | null): ReadyLine[] {
  if (!status) return [];
  const mind: ReadyLine = status.mind
    ? { text: models?.running ? "He has his models, and more are coming." : "He has his models.", tone: "ok" }
    : models?.running
      ? { text: "His models are still coming: he can answer once they're here.", tone: "warn", step: "models" }
      : { text: "No models were fetched for him here. Without any, he can't answer.", tone: "warn", step: "models" };
  const discord: ReadyLine =
    status.token === "yes"
      ? status.bot && !status.bot.messageContent
        ? { text: "His bot can't connect: its Message Content Intent is off.", tone: "warn", step: "discord" }
        : { text: status.bot ? `His bot on Discord is ${status.bot.bot}.` : "He has a bot on Discord.", tone: "ok" }
      : status.token === "unreadable"
        ? { text: "His bot's token can't be read any more: it has to be pasted again.", tone: "warn", step: "discord" }
        : { text: "He isn't on Discord. He can be, if you want him to.", tone: "quiet", step: "discord" };
  return [mind, discord];
}
