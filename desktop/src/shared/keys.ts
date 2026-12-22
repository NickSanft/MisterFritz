/**
 * Fritz's keys as more than one page names them: the shell's answer on
 * which it holds (`hotkeys_bound`), and the Windows key by its keycap.
 */

/** Text naming keys, with the Windows key called Win, as its keycap says
 * (the settings and the shell's words call it Super). */
export function winNamed(text: string): string {
  return text.replace(/\b(?:Super|Cmd|Command)(?=\+)/gi, "Win");
}

/** Each action's key as the shell holds it now. */
export const HOTKEYS_BOUND_CMD = "hotkeys_bound";
/** To the study scene, after a key is changed: the same. */
export const HOTKEYS_BOUND_EVENT = "hotkeys:bound";

/** The prompt's key as the shell holds it bound (`hotkeys_bound`), or null
 * when none is, or the answer isn't one. */
export function promptKeyOf(bound: unknown): string | null {
  const b = bound as { prompt?: unknown } | null;
  const key = typeof b === "object" && b !== null ? b.prompt : null;
  return typeof key === "string" && key !== "" ? key : null;
}
