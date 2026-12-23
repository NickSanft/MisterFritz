/**
 * Settings › Brain: where his brain is, the token he connects with, whether
 * he is connected, and a question to try him with. The avatar's page holds
 * the connection; this window only hears of it (`companion:status`) and is
 * never given the token: what is typed is sent to the shell once, then
 * cleared. An Ask goes the same way, through the shell to his page, and the
 * reply shows in his bubble, not here.
 *
 * A Fritz who came with a brain offers to run it (*Where his brain runs*):
 * then there is no address to give nor token to paste, and the row says how
 * that brain stands and, once it has failed, the last it printed.
 *
 * What it says comes from view.ts (`connectionLines`, `hostLines`,
 * `identityLine`).
 */
import { createEffect, createSignal, createUniqueId, on, onCleanup, Show, useContext, type JSX, type Signal } from "solid-js";
import type { AvatarStatus } from "../../avatar/status";
import type { LinkStatus } from "../../shared/companion";
import { Segmented, type SegmentedOption } from "../../divora/components/Segmented";
import { Sigil } from "../../divora/sigils/Sigil";
import type { BrainHost } from "../api";
import { Act, Advanced, Confirm, Failing, Row, Section } from "../layout";
import { Secret } from "../Secret";
import { winNamed } from "../../shared/keys";
import { connectionLines, hostLines, identityLine, onThisPc } from "../view";

export type Runs = "fritz" | "mine";
const RUNS: SegmentedOption<Runs>[] = [
  { value: "fritz", label: "Here, run by Fritz" },
  { value: "mine", label: "One I run myself" },
];
export const RUNS_HERE = "On this PC. It starts with Fritz and stops when he quits.";
/** What leaving his brain to the owner does, asked before it is done in
 * Settings (plan 22, R8): an arrow key on the radio group would do it. */
export const LEAVE_IT = {
  title: "Leave his brain to you?",
  desc: "The brain Fritz runs here stops, and his Discord bot with it, and any download of his models. What it knows stays here, for when you switch back.",
};

export interface BrainProps {
  /** Where his brain answers: `brain.url` in the settings, or that of the
   * one Fritz runs; null before they are read. */
  url: string | null;
  /** The brain Fritz runs, or could; null before the shell has said. */
  host?: BrainHost | null;
  /** Have Fritz run his brain, or leave it to the owner; whether the
   * shell took it (if not, it says why). */
  setHosted?(on: boolean): Promise<boolean>;
  /** Stop the brain Fritz runs and start it anew, for the row named `row`,
   * which says why if it can't be. */
  restart?(row: string): void;
  /** Open the folder of what that brain printed, for that row too. */
  openLog?(row: string): void;
  link: LinkStatus | null;
  avatar: AvatarStatus | null;
  /** null until the shell has said. */
  tokenPresent: boolean | null;
  /** The prompt's key as Windows holds it, or null when it holds none (or
   * hasn't said): Ask's line names it, for anywhere else. */
  promptKey?: string | null;
  /** Set `brain.url`; whether the shell took it (if not, it says why). */
  setUrl(url: string): Promise<boolean>;
  /** Save a pasted token; whether the shell took it. */
  saveToken(token: string): Promise<boolean>;
  /** What is pasted as the token and not saved yet, kept by whoever shows
   * this: the first run and Settings take turns with the field. */
  draft?: Signal<string>;
  /** Told how to save a token pasted here and not saved yet, and null once
   * there is none: the first run's, whose steps take the field away. */
  unsaved?(save: (() => Promise<boolean>) | null): void;
  /** Connect again with the saved token. */
  reconnect(): void;
  /** Ask him something; whether the shell took it (if not, it says why). */
  ask(text: string): Promise<boolean>;
  /** What the one Fritz runs thinks with (HisSetup.tsx), under the rest. */
  more?: JSX.Element;
}

/** Whether Fritz runs his brain. */
export function WhereHeRuns(props: { value: Runs; desc: string; pick(v: Runs): void }): JSX.Element {
  return (
    <Row title="Where his brain runs" desc={props.desc} act="brain.hosted">
      <Segmented ariaLabel="Where his brain runs" options={RUNS} value={props.value} onChange={props.pick} />
    </Row>
  );
}

/** How his brain stands: the one Fritz runs, with its log and a fresh
 * start, or the link to the owner's. */
export function HowHeStands(
  props: Pick<BrainProps, "url" | "host" | "link" | "avatar" | "tokenPresent" | "restart" | "openLog">,
): JSX.Element {
  const hosted = () => props.host?.hosted === true;
  const lines = () =>
    hostLines(props.host ?? null) ?? connectionLines(props.link, props.avatar, props.tokenPresent, props.url ?? "", hosted());
  // Neither while it is starting nor while it stops, which a restart is
  // both of.
  const restartable = () => ["running", "waiting", "failed"].includes(props.host?.state ?? "");
  const printed = () => (hosted() ? (props.host?.lines ?? []) : []);
  // Brain and Discord each have this row: what goes wrong is said on the
  // one that was pressed.
  const row = `brain.stands.${createUniqueId()}`;
  return (
    <>
      <Row title={lines().title} desc={lines().detail || undefined} act={row}>
        <div class="row-line">
          <Show when={hosted()}>
            <Act class="btn btn-secondary" onClick={() => props.openLog?.(row)}>
              Open his log
            </Act>
            <Act
              class="btn btn-secondary"
              can={restartable()}
              onClick={() => props.restart?.(row)}
            >
              Restart
            </Act>
          </Show>
          <span classList={{ dot: true, [`tone-${lines().tone}`]: true }} />
        </div>
      </Row>
      <Show when={printed().length > 0}>
        <pre class="printed" aria-label="The last his brain printed" tabindex="0">
          {printed().join("\n")}
        </pre>
      </Show>
    </>
  );
}

export function Brain(props: BrainProps): JSX.Element {
  const [urlDraft, setUrlDraft] = createSignal<string | null>(null);
  const [token, setToken] = props.draft ?? createSignal("");
  const [saving, setSaving] = createSignal(false);
  const [question, setQuestion] = createSignal("");
  const [asking, setAsking] = createSignal(false);
  const [asked, setAsked] = createSignal(false);
  /** Asking whether to stop the brain Fritz runs. */
  const [leaving, setLeaving] = createSignal(false);
  let runs: HTMLDivElement | undefined;
  /** The focus back on the radio group, where it was when it was asked. */
  const backToRuns = () => runs?.querySelector<HTMLElement>("[aria-checked=true]")?.focus();

  const url = () => props.url ?? "";
  const hosted = () => props.host?.hosted === true;
  // Asked while Fritz ran it: run by the owner since, or again, it isn't.
  createEffect(on(hosted, () => setLeaving(false), { defer: true }));
  const who = () => identityLine(props.link);
  const here = () => onThisPc(url());

  const failures = useContext(Failing);
  /** The address as it is kept, after all: one refused isn't tried now. */
  const keepUrl = (): void => {
    setUrlDraft(null);
    failures?.clear("brain.url");
  };
  const commitUrl = async () => {
    const draft = urlDraft();
    if (draft === null) return;
    if (draft === url()) {
      keepUrl();
      return;
    }
    // Refused, the draft stays, so it can be mended; the shell says why.
    if (await props.setUrl(draft)) setUrlDraft(null);
  };

  const pasted = () => token().trim() !== "";
  let tokenField: HTMLInputElement | undefined;
  let connectButton: HTMLButtonElement | undefined;
  const saveIt = async (): Promise<boolean> => {
    setSaving(true);
    try {
      return await props.saveToken(token());
    } finally {
      // Taken or not, the field is cleared: the token isn't kept here.
      setToken("");
      setSaving(false);
    }
  };
  let under: Promise<boolean> | null = null;
  /** Save what is pasted, once: asked for again meanwhile, the same save. */
  const save = (): Promise<boolean> => (under ??= saveIt().finally(() => (under = null)));
  createEffect(() => props.unsaved?.(pasted() ? save : null));
  onCleanup(() => props.unsaved?.(null));
  const connect = async () => {
    if (saving()) return;
    if (!pasted()) {
      if (props.tokenPresent) props.reconnect();
      return;
    }
    const pressed = document.activeElement === connectButton;
    const took = await save();
    // Refused with no token saved, Connect has nothing to send now: the
    // focus it had goes to the emptied field, for the next try.
    if (pressed && !took && props.tokenPresent !== true) tokenField?.focus();
  };

  const online = () => props.link?.link === "online";
  const askable = () => online() && question().trim() !== "" && !asking();
  const ask = async () => {
    if (!askable()) return;
    setAsking(true);
    try {
      // Taken, the field clears and says where the answer is; refused, it
      // stays, and the shell says why.
      if (await props.ask(question())) {
        setQuestion("");
        setAsked(true);
      }
    } finally {
      setAsking(false);
    }
  };
  const askDesc = () => {
    const said = asked()
      ? "He's answering on your desktop."
      : online()
        ? "Type something to ask him: his answer shows over his head."
        : "Once he's connected, you can try him from here.";
    return props.promptKey ? `${said} ${winNamed(`Anywhere else, press ${props.promptKey}.`)}` : said;
  };

  return (
    <Section
      id="brain"
      line="Where his mind is"
      desc="His brain does the thinking, on this PC or another; this desk connects to it."
      more={props.more}
    >
      <Show when={props.host?.available}>
        <Show
          when={leaving() && hosted()}
          fallback={
            <div ref={runs} class="runs">
              <WhereHeRuns
                value={hosted() ? "fritz" : "mine"}
                desc={hosted() ? RUNS_HERE : "Wherever you run it. The one Fritz can run here has a memory of its own."}
                // Stopping his brain is asked first; starting it isn't.
                pick={(v) => (v === "mine" && hosted() ? setLeaving(true) : void props.setHosted?.(v === "fritz"))}
              />
            </div>
          }
        >
          <Confirm
            {...LEAVE_IT}
            keep="Keep it"
            act="Switch"
            onKeep={() => {
              setLeaving(false);
              backToRuns();
            }}
            onAct={() => {
              setLeaving(false);
              backToRuns();
              void props.setHosted?.(false);
            }}
          />
        </Show>
      </Show>
      <Show when={!hosted()}>
        <Row
          title="Where his brain is"
          desc={props.url === null ? undefined : here() ? "On this PC." : "On another machine."}
          act="brain.url"
        >
          <div class="row-line">
            <Show when={props.url !== null && here()}>
              <span class="place" title="His brain is on this PC">
                <Sigil name="shield" size={13} /> On-device
              </span>
            </Show>
            <input
              type="text"
              class="field mono brain-url"
              value={urlDraft() ?? url()}
              aria-label="His brain's address"
              spellcheck={false}
              autocomplete="off"
              disabled={props.url === null}
              onInput={(e) => setUrlDraft(e.currentTarget.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  void commitUrl();
                } else if (e.key === "Escape") {
                  keepUrl();
                }
              }}
              onBlur={() => void commitUrl()}
            />
          </div>
        </Row>
        <Row
          title="His brain's access code"
          desc={
            pasted()
              ? "Not saved yet: press Connect, or Enter. It is kept beside his settings, never shown again."
              : props.tokenPresent
              ? "Saved. Paste a new one to replace it, or reconnect with this one."
              : "It lets this desk in. Copy it from that brain's .env, where it is COMPANION_TOKEN. It is kept beside his settings, never shown again."
          }
          act="brain.code"
        >
          <div class="row-line">
            <Secret
              ref={(el) => (tokenField = el)}
              class="access-code"
              label="His brain's access code"
              value={token()}
              set={setToken}
              enter={() => void connect()}
              placeholder={props.tokenPresent ? "Saved" : "Paste the code"}
            />
            <Act
              ref={connectButton}
              class="btn btn-secondary"
              // While it saves it is busy: `connect` ignores a second press.
              can={pasted() || props.tokenPresent === true}
              // That it isn't saved yet.
              reads={pasted()}
              aria-busy={saving() || undefined}
              onClick={() => void connect()}
            >
              {!pasted() && props.tokenPresent ? "Reconnect" : "Connect"}
            </Act>
          </div>
        </Row>
      </Show>
      <HowHeStands {...props} />
      <Row title="Ask him something" desc={askDesc()} act="brain.ask">
        <div class="row-line">
          <input
            type="text"
            class="field brain-ask"
            value={question()}
            placeholder="Good evening"
            aria-label="Ask him something"
            spellcheck={true}
            autocomplete="off"
            // Unavailable rather than disabled while he isn't connected: a
            // reconnect (a token just saved) would drop the focus from a
            // field being typed in. `ask` asks nothing until he's online.
            aria-disabled={!online() || undefined}
            onInput={(e) => {
              setQuestion(e.currentTarget.value);
              setAsked(false);
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                void ask();
              }
            }}
          />
          <Act class="btn btn-secondary" can={askable()} onClick={() => void ask()}>
            Ask
          </Act>
        </div>
      </Row>
      <Advanced id="brain">
        <Row title="Who he is to it" desc={who() ?? "Once he's connected, it's said here."} />
        <Show when={!hosted()}>
          <Row
            title="What its .env calls these"
            desc="COMPANION_TOKEN is the access code, COMPANION_ENABLED lets desks in, and COMPANION_MAX_CLIENTS is how many it takes at once."
          />
        </Show>
      </Advanced>
    </Section>
  );
}
