/**
 * Why the prompt was refused, from the shell (prompt.rs's `REFUSED_*`), as a
 * note in his voice in his bubble (plan 22, R17). The shell sends it only
 * for an open the owner asked for where they would see it, while he is on
 * the desk; never over the lock screen or a fullscreen app.
 */

/** The shell's event: its payload is one of `REFUSAL_WORDS`' names. */
export const REFUSED_EVENT = "avatar:refused";

/** His words for each refusal, by the shell's name for it. */
export const REFUSAL_WORDS: Readonly<Record<string, string>> = {
  arranging: "I'm being arranged, sir. Lock me in place from the tray; then do ask.",
  not_given: "Windows kept the keyboard where it was, sir. Do try again.",
  not_ready: "One moment, sir: I'm not quite ready to be asked.",
};

/** His words for the shell's `payload`, or null for anything else. */
export function refusalWords(payload: unknown): string | null {
  return typeof payload === "string" && Object.hasOwn(REFUSAL_WORDS, payload) ? REFUSAL_WORDS[payload] : null;
}
