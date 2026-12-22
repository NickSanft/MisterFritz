/**
 * Guild Wars 2, in Settings › About you (plan 15 G8; plan 22, R29): the API
 * key he reads the owner's account with. Each request goes to his brain
 * through his window (the shell's `gw2_ask`); a key goes only over a private
 * link, a brain on this PC or wss://, so the form never offers to send one
 * elsewhere (and his page refuses it there too). The field is cleared once
 * a key is sent, whatever the answer: nothing of it is kept here. What he
 * holds is asked once he's connected, each time he connects again, and is
 * what each answer says. The first run has the same rows as a step (plan 19,
 * I5), with how a key is made.
 */
import { createEffect, createMemo, createSignal, on, Show, type JSX } from "solid-js";
import { privateUrl, type LinkStatus } from "../../shared/companion";
import { GW2_KEY_MAX, type Gw2Action } from "../../shared/protocol";
import type { Gw2Answer } from "../api";
import { Act, Confirm, createRefusals, Row } from "../layout";
import { GW2_PERMISSIONS } from "../setup";

/** A Guild Wars 2 API key, its white space aside: 8-4-4-4-20-4-4-4-12 hex
 * digits (the brain's fritz_utils.GW2_KEY_WHOLE). */
export const GW2_KEY_SHAPE =
  /^[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{20}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$/;

/** Whether what was typed is a key, once a paste's white space is out. */
export const looksLikeAKey = (typed: string): boolean =>
  typed.length <= GW2_KEY_MAX && GW2_KEY_SHAPE.test(typed.replace(/\s+/g, ""));

/** What came of a request: the brain's answer, or the shell's refusal. */
export type Gw2Result = { ok: Gw2Answer } | { why: string };

export interface Gw2Props {
  /** `brain.url` in the settings; null before they are read. */
  url: string | null;
  link: LinkStatus | null;
  /** His brain is the one Fritz runs, so *You play Guild Wars 2* turns it
   * on: off meanwhile, he is starting again, and will take a key. */
  hosted?: boolean;
  ask(action: Gw2Action, key?: string): Promise<Gw2Result>;
}

/** The first run's step: how a key is made, then the rows that take it. */
export function Gw2Step(props: Gw2Props & { openPage(): Promise<string | null> }): JSX.Element {
  const refused = createRefusals<"open">();
  const most = GW2_PERMISSIONS.slice(0, -1).join(", ");
  return (
    <>
      <div class="panel">
        <Row title="ArenaNet's page for keys" desc="It opens in your browser, where you sign in to your Guild Wars 2 account." failed={refused.said("open")}>
          <Act class="btn btn-secondary" onClick={() => void props.openPage().then((why) => refused.say("open", why))}>
            Open
          </Act>
        </Row>
        <ol class="to-do" aria-label="What to do there">
          <li>Press New Key, and give it any name.</li>
          <li>
            Tick {most} and {GW2_PERMISSIONS.at(-1)}. A key can only read: nothing in your account can be changed with one.
          </li>
          <li>Press Create API Key, and copy all of it.</li>
        </ol>
      </div>
      <div class="panel gw2-rows">
        <Gw2Rows {...props} />
      </div>
    </>
  );
}

export function Gw2Rows(props: Gw2Props): JSX.Element {
  const [key, setKey] = createSignal("");
  const [busy, setBusy] = createSignal(false);
  const [answer, setAnswer] = createSignal<Gw2Answer | null>(null);
  const refused = createRefusals<Gw2Action>();
  /** Asking whether to forget the key he holds (plan 22, R8). */
  const [forgetting, setForgetting] = createSignal(false);
  let keyField: HTMLInputElement | undefined;
  let forgetButton: HTMLButtonElement | undefined;

  // A memo: Settings hands over a new link object on each focus and each
  // report, and only his connecting again should ask what he holds.
  const online = createMemo(() => props.link?.link === "online");
  const privateLink = () => props.url !== null && privateUrl(props.url);
  /** Off on his brain, once it has said so. */
  const off = () => answer()?.enabled === false;
  /** Off on a brain of the owner's, there is nothing to do here about it:
   * what it said is all there is. */
  const takesKeys = createMemo(() => !off() || props.hosted === true);
  /** No key goes from here: off on his brain, or a link that isn't private. */
  const fieldDisabled = createMemo(() => off() || (props.url !== null && !privateLink()));
  const registrable = () => online() && privateLink() && !off() && looksLikeAKey(key()) && !busy();
  const forgettable = () => online() && !off() && answer()?.held !== false && !busy();

  /** `unasked`, it wasn't the owner's press: if it fails as he goes (to
   * start again with what was just chosen, say), he is asked again once he
   * is back, and the row says so meanwhile. */
  const run = async (action: Gw2Action, k?: string, unasked = false): Promise<void> => {
    if (busy()) return;
    setBusy(true);
    refused.say(action, null);
    try {
      const got = await props.ask(action, k);
      if ("ok" in got) {
        setAnswer(got.ok);
        // Each answer says what he holds.
        refused.say("status", null);
      } else if (!unasked || online()) refused.say(action, got.why);
    } finally {
      setBusy(false);
    }
  };

  const register = async (): Promise<void> => {
    if (!registrable()) return;
    const k = key();
    // Cleared before it is sent: whatever comes back, it isn't kept here.
    setKey("");
    await run("register", k);
  };

  // What he holds, once he's connected, and each time he connects again.
  createEffect(
    on(online, (now) => {
      if (now) void run("status", undefined, true);
    }),
  );

  // A key typed before the field was disabled isn't kept there: a disabled
  // field can't be cleared by hand, and Enter would send it once enabled.
  createEffect(
    on(fieldDisabled, (disabled) => {
      if (disabled) setKey("");
    }),
  );

  // The question went with its row: it isn't there when that comes back.
  createEffect(() => void (off() && setForgetting(false)));

  const heldDesc = () => {
    const said = answer();
    if (off() && props.hosted) return "Once he has started again with Guild Wars 2 on, he'll say.";
    if (said) return online() ? said.text : `${said.text}\nOnce he's connected, he can say again.`;
    if (busy()) return "Asking him…";
    return online() ? "Press Check to ask him." : "Once he's connected, he'll say.";
  };
  const keyDesc = () => {
    if (off()) return "He takes one once he has started again with Guild Wars 2 on.";
    if (props.url !== null && !privateLink()) {
      return "His brain is on another machine and the link isn't encrypted (wss://), so a key isn't sent from here. Register it on Discord with /gw2 register instead.";
    }
    if (key().trim() !== "" && !looksLikeAKey(key())) {
      return "That isn't a whole key: copy all of it, from account.arena.net/applications.";
    }
    const then = online() ? "" : "Once he's connected, he takes one. ";
    return `${then}Make one at account.arena.net/applications and paste it whole. It goes to his brain and is cleared from here at once.`;
  };
  const forgetDesc = () => {
    if (off()) return "Once he has started again with Guild Wars 2 on.";
    if (!online()) return "Once he's connected, he can delete the key he holds.";
    if (answer()?.held === false) return "He holds none.";
    return "He deletes the key he holds. Only deleting it at account.arena.net/applications revokes it.";
  };

  return (
    <>
      <Row title="What he holds" desc={heldDesc()} failed={refused.said("status")}>
        <Act
          class="btn btn-secondary"
          can={online() && !busy()}
          aria-busy={busy() || undefined}
          onClick={() => void run("status")}
        >
          Check
        </Act>
      </Row>
      <Show when={takesKeys()}>
        <Row title="Give him a key" desc={keyDesc()} failed={refused.said("register")}>
          <div class="row-line">
            <input
              ref={keyField}
              type="password"
              class="field mono gw2-key"
              value={key()}
              placeholder="Paste your API key"
              aria-label="Your Guild Wars 2 API key"
              maxLength={GW2_KEY_MAX}
              spellcheck={false}
              autocomplete="off"
              disabled={fieldDisabled()}
              onInput={(e) => setKey(e.currentTarget.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  void register();
                }
              }}
            />
            <Act class="btn btn-secondary" can={registrable()} onClick={() => void register()}>
              Register
            </Act>
          </div>
        </Row>
        <Show
          when={forgetting()}
          fallback={
            <Row
              title="Forget it"
              desc={forgetDesc()}
              failed={refused.said("forget")}
            >
              <Act
                ref={forgetButton}
                class="btn btn-danger"
                can={forgettable()}
                onClick={() => setForgetting(true)}
              >
                Forget
              </Act>
            </Row>
          }
        >
          <Confirm
            title="Forget your key?"
            desc="He deletes the key he holds, and can't look at your account until you give him one again. Only deleting it at account.arena.net/applications revokes it."
            keep="Keep it"
            act="Forget"
            danger
            onKeep={() => {
              setForgetting(false);
              forgetButton?.focus();
            }}
            onAct={() => {
              setForgetting(false);
              // Where a key goes next, while he forgets this one.
              keyField?.focus();
              if (forgettable()) void run("forget");
            }}
          />
        </Show>
      </Show>
    </>
  );
}
