/**
 * What Fritz is doing, in one word (plan 28, F5): his page tells the shell as
 * it changes, and the shell the study scenes, where the light round him goes
 * by it (wallpaper/doing.ts). Never what he was asked, nor what he says.
 */
export type Doing = "nothing" | "listening" | "thinking" | "speaking";
/** The shell's `DOINGS`. */
export const DOINGS: readonly Doing[] = ["nothing", "listening", "thinking", "speaking"];

/** To the shell, from his page. */
export const TELL_DOING_CMD = "avatar_doing";
export const doingArgs = (doing: Doing) => ({ doing });
/** The shell's word to each study scene, and what one asks as it starts. */
export const DOING_EVENT = "wallpaper:doing";
export const DOING_CMD = "wallpaper_doing";

export const parseDoing = (v: unknown): Doing | undefined => (DOINGS.includes(v as Doing) ? (v as Doing) : undefined);

/** What he is doing while `turn` is the one shown, and he is saying something
 * `aloud` or isn't: a voice goes on after its turn is over. */
export function doingOf(turn: { phase: string; ended: boolean }, aloud: boolean): Doing {
  const phase = turn.ended ? "idle" : turn.phase;
  if (phase === "listening") return "listening";
  if (aloud || phase === "speaking") return "speaking";
  return phase === "idle" ? "nothing" : "thinking";
}
