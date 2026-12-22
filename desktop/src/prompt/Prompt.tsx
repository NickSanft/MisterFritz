/**
 * The prompt (Ask Fritz): one field to ask him something, and a line on
 * whether he can be asked now. Enter asks; the shell closes the prompt once
 * the question is taken, and a refusal leaves the draft with the shell's
 * words. While nothing is typed and he can be asked, the line names the
 * field's keys (plan 22, R7). Esc closes it and keeps the draft; with none, it is Never mind too
 * (plan 22, R15). *Earlier ›* on the line opens What he said in its place,
 * the draft kept (plan 22, R3). What keys do is keys.ts's; what the line
 * says is view.ts's.
 *
 * Every time the window gets the keyboard, the field takes it, with the
 * caret at the end, and any refusal and armed key are forgotten; a question
 * still out from the open before is let go, its answer kept from this one
 * (but a question taken leaves the field, if it is still what's there).
 * A click anywhere but the field leaves the keyboard in it, so Enter and Esc
 * always work.
 *
 * Shown by a gesture on him that Windows wouldn't give the keyboard to, it
 * waits for a click: until the window has the keyboard, the field says
 * "Click here to type…" and the line asks for a click, or the prompt's key
 * (unless he can't be asked anyway); any draft stays. Told it waits, it is a new open, as when
 * the window gets the keyboard: a refusal or question from the open before
 * is no part of it. The owner's click into it activates the window, and it
 * is the ordinary prompt again.
 */
import { createEffect, createMemo, createSignal, on, onCleanup, onMount, Show, type JSX } from "solid-js";
import { Sigil } from "../divora/sigils/Sigil";
import { localMark } from "../shared/link";
import { promptKey, type Armed } from "./keys";
import { ASKING, WAITING_PLACEHOLDER, face as faceOf, keysLine, lineFor, namesKeys, type PromptStatus } from "./view";

export { ASKING };

export interface PromptProps {
  status: () => PromptStatus;
  /** Ask him: null once taken, else why not. */
  say: (text: string) => Promise<string | null>;
  close: () => Promise<void>;
  /** Never mind: he leaves off what he is doing. */
  neverMind?: () => Promise<void>;
  /** Earlier ›: What he said opens, and the prompt closes. */
  earlier?: () => Promise<void>;
  /** Hear the window getting, and losing, the keyboard; each returns the
   * unsubscribe. */
  onWindowFocus: (cb: () => void) => () => void;
  onWindowBlur: (cb: () => void) => () => void;
  /** Whether the shell says the prompt waits for a click. */
  waiting?: () => boolean;
  /** The prompt's key, as bound, for the waiting line. */
  promptKey?: () => string | null;
}

export function Prompt(props: PromptProps): JSX.Element {
  let field!: HTMLTextAreaElement;
  const [draft, setDraft] = createSignal("");
  const [refusal, setRefusal] = createSignal<string | null>(null);
  const [asking, setAsking] = createSignal(false);
  /** The window has the keyboard. */
  const [focused, setFocused] = createSignal(document.hasFocus());
  const face = () => faceOf(props.waiting?.() ?? false, focused());
  const line = () => lineFor(props.status(), refusal(), asking(), face(), props.promptKey?.() ?? null);
  /** The last question taken, for ↑ (this page's memory only). */
  const [last, setLast] = createSignal<string | null>(null);
  /** The line names the keys. */
  const keys = () => namesKeys(props.status(), refusal(), asking(), face(), draft() === "");
  let armed: Armed = null;
  /** Bumped at each open (the window getting the keyboard, or told it waits
   * without it): a question's answer counts only in the open it was asked in. */
  let opened = 0;

  const put = (text: string) => {
    setDraft(text);
    field.value = text;
    field.setSelectionRange(text.length, text.length);
  };
  /** A new open: the open before's question, refusal and armed key are let go. */
  const fresh = () => {
    opened += 1;
    armed = null;
    setAsking(false);
    setRefusal(null);
  };
  const shown = () => {
    setFocused(true);
    fresh();
    field.focus();
    field.setSelectionRange(field.value.length, field.value.length);
  };
  const send = async () => {
    if (asking()) return;
    const at = opened;
    const text = field.value;
    setAsking(true);
    setRefusal(null);
    try {
      const why = await props.say(text);
      if (why === null) {
        setLast(text);
        // Asked: not a draft any more, whichever open it was asked in,
        // unless the owner has typed something else since.
        if (field.value === text) put("");
      }
      if (opened !== at) return;
      if (why !== null) setRefusal(why);
    } finally {
      if (opened === at) setAsking(false);
    }
  };
  const onKey = (type: "keydown" | "keyup") => (e: KeyboardEvent) => {
    const out = promptKey(type, e, { armed, empty: field.value === "" });
    armed = out.armed;
    if (out.prevent) e.preventDefault();
    if (out.action === "send") void send();
    else if (out.action === "close") void props.close().catch(() => {});
    else if (out.action === "hush") {
      void props.neverMind?.().catch(() => {});
      void props.close().catch(() => {});
    }
    else if (out.action === "recall") {
      const question = last();
      if (question !== null) put(question);
    }
  };
  // The keyboard stays in the field: a press anywhere else in the window
  // (the line, the border, the corners) would leave it with the page.
  const keepKeyboard = (e: MouseEvent) => {
    if (e.target !== field) e.preventDefault();
  };
  // A refusal is of the moment it was given: once what the line would say
  // changes (the link, or his window), it says how things stand now. A
  // memo, so a report that changes nothing the line says changes nothing.
  const said = createMemo(() => props.status().text);
  createEffect(on(said, () => setRefusal(null), { defer: true }));
  // Told it waits, without the keyboard: a new open, which Windows wouldn't
  // give the keyboard to. (With it, the window's focus has begun the open.)
  createEffect(
    on(
      () => props.waiting?.() ?? false,
      (w) => {
        if (w && !focused()) fresh();
      },
      { defer: true },
    ),
  );

  onMount(() => {
    const offFocus = props.onWindowFocus(shown);
    const offBlur = props.onWindowBlur(() => {
      armed = null;
      setFocused(false);
    });
    document.addEventListener("mousedown", keepKeyboard);
    onCleanup(() => {
      offFocus();
      offBlur();
      document.removeEventListener("mousedown", keepKeyboard);
    });
    // The field takes the caret now, but the window has the keyboard only
    // if Windows gave it: a page loaded hidden hasn't.
    const had = document.hasFocus();
    shown();
    setFocused(had);
  });

  return (
    <div class="prompt">
      <textarea
        ref={field}
        class="prompt-field"
        rows={2}
        aria-label="Ask Fritz"
        aria-describedby="prompt-keys"
        placeholder={face() === "waiting" ? WAITING_PLACEHOLDER : "Ask Fritz…"}
        autocomplete="off"
        spellcheck={true}
        value={draft()}
        onInput={(e) => {
          setDraft(e.currentTarget.value);
          setRefusal(null);
        }}
        onKeyDown={onKey("keydown")}
        onKeyUp={onKey("keyup")}
      />
      <div class="prompt-meta">
        <span class={`prompt-dot ${props.status().tone}`} aria-hidden="true" />
        <Show
          when={refusal()}
          fallback={
            <>
              {/* Read out as it changes, so not as the keys come and go:
                  they are the field's description. */}
              <span classList={{ "prompt-line": true, "prompt-waiting": line().waiting, "prompt-unseen": keys() }} role="status">
                {line().text}
              </span>
              <span id="prompt-keys" class="prompt-line" hidden={!keys()}>
                {keysLine(last() !== null)}
              </span>
            </>
          }
        >
          {(why) => <span class="prompt-line prompt-refusal" role="alert">{why()}</span>}
        </Show>
        <Show when={props.earlier}>
          {/* Never focused: a press on it leaves the keyboard in the field
              (keepKeyboard), and Tab never leaves it. */}
          <button
            type="button"
            class="prompt-earlier"
            tabindex={-1}
            aria-label="Earlier: What he said"
            onClick={() => void props.earlier?.().catch(() => {})}
          >
            Earlier ›
          </button>
        </Show>
        <span class="prompt-local">
          <Sigil name="lock" size={12} />
          {localMark(props.status().local)}
        </span>
      </div>
      <div class="prompt-rule" style={{ visibility: props.status().rule ? "visible" : "hidden" }} />
    </div>
  );
}
