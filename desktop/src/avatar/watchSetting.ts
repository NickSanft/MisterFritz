/**
 * One setting followed on his page: from every settings event, and from
 * the settings asked for once listening, unless an event came first (as
 * the theme is, divora/theme.ts).
 */
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { afterAsking } from "../shared/asking";
import { GET_SETTINGS_CMD, SETTINGS_EVENT } from "../shared/settings";

export interface SettingWatchDeps {
  listen(cb: (settings: unknown) => void): Promise<() => void>;
  ask(): Promise<unknown>;
}

const tauriDeps = (): SettingWatchDeps => ({
  listen: (cb) => listen<unknown>(SETTINGS_EVENT, (e) => cb(e.payload)),
  ask: () => invoke<unknown>(GET_SETTINGS_CMD),
});

/** Tell `onChange` what `pick` finds in the settings, at every event (null:
 * they don't say). Resolves once listening, without waiting for the answer
 * to the question. */
export async function watchSetting<T extends string | number | boolean>(
  pick: (settings: unknown) => T | null,
  onChange: (value: T) => void,
  deps: SettingWatchDeps = tauriDeps(),
): Promise<() => void> {
  let current: T | null = null;
  let events = 0;
  const unlisten = await deps.listen((settings) => {
    const v = pick(settings);
    if (v === null) return;
    events += 1;
    current = v;
    onChange(v);
  });
  const before = events;
  void deps
    .ask()
    .then((settings) => {
      const v = pick(settings);
      if (v === null) return;
      const next = afterAsking<T | null>(v, before, events, current);
      if (next !== null && next !== current) {
        current = next;
        onChange(next);
      }
    })
    .catch(() => {
      // No answer: the next settings event says.
    });
  return unlisten;
}

/** One of `settings.audio`'s yes or noes from the wire, or null when it
 * isn't one. */
function audioFlag(settings: unknown, name: string): boolean | null {
  const s = settings as { audio?: Record<string, unknown> | null } | null;
  const flag = typeof s === "object" && s !== null && typeof s.audio === "object" && s.audio !== null ? s.audio[name] : undefined;
  return typeof flag === "boolean" ? flag : null;
}

/** Whether push-to-talk is muted (Microphone off), for the sign over his
 * head. */
export const mutedOf = (settings: unknown): boolean | null => audioFlag(settings, "muted");

/** Whether what is typed to him is answered aloud too (Settings › Voice). */
export const readTypedOf = (settings: unknown): boolean | null => audioFlag(settings, "readTyped");
