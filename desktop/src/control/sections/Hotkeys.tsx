/**
 * Settings › Hotkeys: his four keys (plan 14 build § 4.8, DivoraVoice's
 * Hotkeys rows; push-to-talk's came with PR 8). A key is captured with
 * DivoraVoice's HotkeyCapture and handed to the shell's `set_hotkey`, which
 * checks it, takes it from Windows, saves it, and only then lets the old
 * one go. A refusal is said on its row, the old key still showing and
 * still working; the settings that come back are what every row shows.
 *
 * A key that would type a character on one of the owner's keyboards (plan
 * 22, R26: AltGr is Ctrl and Alt together) says which on its row, and has
 * one beside it that types nothing. It is never refused.
 */
import { batch, createEffect, createMemo, createSignal, For, on, Show, type JSX } from "solid-js";
import { HotkeyCapture } from "../../divora/components/HotkeyCapture";
import { acceleratorToKeys, keysToAccelerator } from "../../divora/hotkeys";
import { winNamed } from "../../shared/keys";
import { HOTKEY_ACTIONS, HOTKEY_DEFAULTS, type HotkeyAction, type HotkeysBound, type HotkeysTyped } from "../api";
import { Act, Row, Section } from "../layout";
import { elsewhere, keyName, notHere } from "../pressed";
import { hotkeyLine, typedLine } from "../view";

/** Each row's name. */
export const HOTKEY_TITLES: Record<HotkeyAction, string> = {
  prompt: "Ask Fritz",
  arrange: "Arrange him",
  park: "Hide or show him",
  ptt: "Talk to him",
};

export interface HotkeysProps {
  /** The keys as set; null until the settings have loaded. */
  keys: Record<HotkeyAction, string> | null;
  /** The keys the shell holds now; null until it has said. */
  bound: HotkeysBound | null;
  /** What those would type; null until the shell has said. */
  typed: HotkeysTyped | null;
  /** Push-to-talk muted (Microphone off): its row says so, and a key tried
   * on it is refused by the shell until it is unmuted. */
  muted: boolean;
  /** Bind a key and save it: null once done, else the shell's refusal.
   * It settles only once what the shell holds has been asked again. */
  set: (action: HotkeyAction, accelerator: string) => Promise<string | null>;
}

type ByAction<T> = Partial<Record<HotkeyAction, T>>;

export function Hotkeys(props: HotkeysProps): JSX.Element {
  const [refusals, setRefusals] = createSignal<ByAction<string>>({});
  /** Rows with a key being tried: their line waits for the answer, since
   * the new setting arrives (settings:changed) before what is held. */
  const [trying, setTrying] = createSignal<ByAction<boolean>>({});
  // What the shell holds was read again (the window came forward, or a key
  // was tried): a refusal from before may no longer be true. By the answer
  // itself, not whatever else the props were rebuilt for (a setting).
  const held = createMemo(() => props.bound);
  createEffect(on(held, () => setRefusals({}), { defer: true }));
  /** Each row's tries, numbered: only the latest one's answer is said. */
  const tries: ByAction<number> = {};
  /** A key the shell couldn't be told of as the one it is: refused here. */
  const refuse = (action: HotkeyAction, why: string): void => {
    tries[action] = (tries[action] ?? 0) + 1;
    // Cleared first, as a try's is.
    setRefusals((r) => ({ ...r, [action]: undefined }));
    batch(() => {
      setRefusals((r) => ({ ...r, [action]: why }));
      setTrying((t) => ({ ...t, [action]: false }));
    });
  };
  const tryKey = async (action: HotkeyAction, accelerator: string): Promise<void> => {
    if (!accelerator) return;
    const n = (tries[action] = (tries[action] ?? 0) + 1);
    // Cleared as it starts, so the same refusal again is a new alert.
    batch(() => {
      setRefusals((r) => ({ ...r, [action]: undefined }));
      setTrying((t) => ({ ...t, [action]: true }));
    });
    const why = await props.set(action, accelerator);
    if (tries[action] !== n) return;
    batch(() => {
      setRefusals((r) => ({ ...r, [action]: why ?? undefined }));
      setTrying((t) => ({ ...t, [action]: false }));
    });
  };

  return (
    <Section
      id="hotkeys"
      line="His keys"
      desc="They work in every app and change at once. A key Fritz or another app already uses does its job rather than being captured. Default brings back the key he came with, where it was changed."
    >
      <For each={HOTKEY_ACTIONS}>
        {(action) => {
          const setting = () => props.keys?.[action] ?? null;
          const busy = () => trying()[action] === true;
          /** What its key keeps from being typed: of the one held now, as
           * the two are read apart. */
          const typed = () => {
            const t = busy() ? null : props.typed?.[action];
            return t && t.key === props.bound?.[action] ? t : null;
          };
          const line = () => {
            const s = setting();
            if (s === null) return null;
            const active = busy() ? undefined : props.bound?.[action];
            const said = hotkeyLine(action, s, active, refusals()[action] ?? null, props.muted);
            const t = typed();
            return t && !said.alert ? { text: `${said.text} ${typedLine(t)}`, alert: false } : said;
          };
          const name = HOTKEY_TITLES[action];
          /** The mark last pressed, if it is on another key here. */
          let mark: string | null = null;
          return (
            <Row
              title={name}
              desc={line()?.alert ? undefined : line()?.text}
              alert={line()?.alert ? line()!.text : null}
            >
              <div
                class="row-line"
                // A held Enter repeats, and each repeat clicks the focused
                // button: the capture would arm and take Enter, again and
                // again. Only the first press acts; an armed capture still
                // hears every key (on the window).
                onKeyDown={(e) => {
                  if (e.repeat && e.key === "Enter") e.preventDefault();
                }}
              >
                <HotkeyCapture
                  value={setting() === null ? null : acceleratorToKeys(setting()!)}
                  keyName={(e) => {
                    mark = elsewhere(e);
                    return keyName(e);
                  }}
                  onChange={(chips) => (mark === null ? void tryKey(action, keysToAccelerator(chips)) : refuse(action, notHere(mark)))}
                  ariaLabel={(state) =>
                    state === "capturing"
                      ? `${name} hotkey: press a key, Esc to cancel`
                      : state === "set"
                        ? `${name} hotkey: ${acceleratorToKeys(setting()!).join(" ")}`
                        : `${name} hotkey: not set`}
                />
                <Show when={typed()?.instead}>
                  {(instead) => (
                    <Act
                      class="btn btn-ghost btn-sm"
                      aria-label={`${name}: Use ${winNamed(instead())}`}
                      title={typed() ? typedLine(typed()!) : undefined}
                      onClick={(e) => {
                        // It goes as the key is tried: the focus stays on the row.
                        e.currentTarget.parentElement?.querySelector<HTMLElement>(".hotkey-capture")?.focus();
                        void tryKey(action, instead());
                      }}
                    >
                      Use {winNamed(instead())}
                    </Act>
                  )}
                </Show>
                <Act
                  class="btn btn-ghost btn-sm"
                  aria-label={`${name}: Default (${HOTKEY_DEFAULTS[action]})`}
                  title={setting() === HOTKEY_DEFAULTS[action] ? "It has its default already" : undefined}
                  can={setting() !== null && setting() !== HOTKEY_DEFAULTS[action] && !busy()}
                  onClick={() => void tryKey(action, HOTKEY_DEFAULTS[action])}
                >
                  Default
                </Act>
              </div>
            </Row>
          );
        }}
      </For>
    </Section>
  );
}
