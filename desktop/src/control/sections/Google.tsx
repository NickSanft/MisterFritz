/**
 * Settings › Google (plan 25, W4): what the owner gives the brain Fritz runs
 * to read their Gmail, Drive and Google Calendar with, a row at a time,
 * each greyed until the one before is done: what he'd read; his Google
 * parts (google_parts.rs), fetched, stopped and gone on with, or removed;
 * then the client the owner makes in Google Cloud, by Google's own pages,
 * taken from the file Google offers or pasted, and kept in his settings
 * with their address (google.rs); the sign-in, whose page opens in the
 * owner's browser; the switch that lets him read, with his brain's restart,
 * which these settings wait for; and Forget (google_account.rs). A brain the
 * owner runs is set up on its own computer, as the README says.
 */
import { createEffect, createSignal, For, Match, on, Show, Switch, type JSX } from "solid-js";
import type { GoogleAccount, GoogleClient, GooglePartsStatus } from "../api";
import { Toggle } from "../../divora/components/Toggle";
import { CLIENT_FILE_MOST, clientFromFile, ID_END, isAddress, isClientId, isClientSecret, NOT_A_CLIENTS_FILE } from "../google";
import { Act, Confirm, createRefusals, Row, Section } from "../layout";
import { Secret } from "../Secret";
import type { Page } from "../setup";
import { googlePartsLine } from "../view";
import type { FetchProps } from "./Voice";

export interface GoogleProps {
  /** The brain is the one Fritz runs, or a fetch for it is under way; null
   * until that is known. */
  hosted: boolean | null;
  parts: FetchProps<GooglePartsStatus> & { stop(): Promise<boolean>; remove(): void };
  client: GoogleClient | null;
  /** Why the client couldn't be read. */
  clientUnread: string | null;
  /** Keep a client and address (`secret` null keeps the one there): null
   * once they are, else why not. */
  saveClient(id: string, secret: string | null, address: string): Promise<string | null>;
  /** Open one of the pages: null once it is, else why not. */
  open(which: Page): Promise<string | null>;
  /** How his sign-in stands; null until that is known. */
  account: GoogleAccount | null;
  /** Why it couldn't be told. */
  accountUnread: string | null;
  signIn(): void;
  openAgain(): void;
  stopSignIn(): void;
  setEnabled(on: boolean): void;
  forget(clientToo: boolean): Promise<unknown>;
  /** Restart the brain Fritz runs, for him to read these settings. */
  restart(): void;
}

export const WHAT_HE_READS =
  "Your Gmail, Drive and Google Calendar: read-only, and only for you. He reads them when you ask, and for your agenda and inbox cards. What he reads stays with his brain and its models, and goes to Discord if you ask him there.";
export const OWN_BRAIN =
  "Google is set up on the computer that runs his brain: there, python scripts/setup.py --google walks you through it, as the README says.";
export const SIGN_IN_STARTING = "Getting Google's page ready…";
export const SIGN_IN_WAITING =
  "A browser opened on Google's page. Choose your account, and tick every box it shows: what isn't ticked, he can't read. This waits five minutes.";
export const IF_GOOGLE_REFUSES =
  "If Google warns that the app isn't verified, it's your own client: choose Advanced, then go on. client_user_mismatch means another account than the one that made the client: sign in as that one. invalid_client means the client is gone, as Google deletes one unused for six months: make another. Cancel there leaves this waiting: press Stop, then sign in again.";
export const LET_HIM_READ =
  "He reads these settings, your client and his parts as he starts: restart his brain for a change to count.";
export const FORGET_DESC =
  "Google is asked to take back his access, and his tokens here are deleted. Your client stays, so signing in again is one click.";
/** With no sign-in in use. */
export const FORGET_EARLIER =
  "Tokens of a sign-in not in use are still here: one from before you changed the client or the address, or one you stopped. Google is asked to take them back, and they are deleted.";
/** Google can have ended a sign-in, which only a read then finds. */
export const SIGN_IN_ENDED = "If he says that Google wants you to sign in again, do it here.";
export const leftOut = (them: readonly string[]): string =>
  `He wasn't allowed ${listed(them)}: to change that, sign in again and tick every box on Google's page.`;

export function Google(props: GoogleProps): JSX.Element {
  return (
    <Section
      id="google"
      line="Your Gmail, Drive and Calendar"
      desc="Read-only and only for you, through a Google client you make yourself: a quarter of an hour, once."
    >
      <Opens title="What he'd read" desc={WHAT_HE_READS} label="How it's guarded" page="googleGuards" open={props.open} />
      <Switch>
        <Match when={props.hosted === null}>
          <Row title="His brain" desc="Not known yet." />
        </Match>
        <Match when={props.hosted === false}>
          <Opens title="Set up where his brain runs" desc={OWN_BRAIN} label="Open the README" page="googleOwnBrain" open={props.open} />
        </Match>
        <Match when={props.hosted === true}>
          <Parts {...props.parts} />
          <Client
            ready={props.parts.status?.here === true}
            client={props.client}
            unread={props.clientUnread}
            save={props.saveClient}
            open={props.open}
          />
          <SignIn
            ready={props.parts.status?.here === true && kept(props.client)}
            address={props.client?.address ?? null}
            account={props.account}
            unread={props.accountUnread}
            signIn={props.signIn}
            openAgain={props.openAgain}
            stop={props.stopSignIn}
          />
          <LetHimRead account={props.account} setEnabled={props.setEnabled} restart={props.restart} />
          <Forget account={props.account} forget={props.forget} />
        </Match>
      </Switch>
    </Section>
  );
}

/** A row whose button opens a page, saying why if it couldn't. */
function Opens(props: { title: string; desc: string; label: string; page: Page; open: GoogleProps["open"]; name?: string }): JSX.Element {
  const refused = createRefusals<"open">();
  return (
    <Row title={props.title} desc={props.desc} failed={refused.said("open")}>
      <Act class="btn btn-secondary" aria-label={props.name} onClick={() => void props.open(props.page).then((why) => refused.say("open", why))}>
        {props.label}
      </Act>
    </Row>
  );
}

/** His Google parts: fetched, stopped, gone on with, or removed. */
function Parts(props: GoogleProps["parts"]): JSX.Element {
  /** Asking whether to remove them. */
  const [removing, setRemoving] = createSignal(false);
  /** Stop was pressed: a stalled connection may take a minute to end. */
  const [stopping, setStopping] = createSignal(false);
  createEffect(on(() => props.status?.fetching == null, (ended) => ended && setStopping(false)));
  let removeButton: HTMLButtonElement | undefined;
  const failed = () => props.status?.failed ?? null;
  const alert = () => props.unread ?? (failed() ? `The last fetch stopped: ${failed()}` : null);
  return (
    <Show
      when={removing()}
      fallback={
        <Row title="His Google parts" desc={googlePartsLine(props.status)} alert={alert()} act={props.act}>
          <Switch>
            <Match when={props.status?.fetching}>
              <Act
                class="btn btn-secondary"
                can={!stopping()}
                onClick={() => {
                  setStopping(true);
                  void props.stop().then((stopped) => stopped || setStopping(false));
                }}
              >
                {stopping() ? "Stopping…" : "Stop"}
              </Act>
            </Match>
            <Match when={props.status}>
              {(s) => (
                <div class="row-line">
                  <Show when={s().anything}>
                    <Act ref={removeButton} class="btn btn-secondary" onClick={() => setRemoving(true)}>
                      Remove
                    </Act>
                  </Show>
                  <Show when={!s().here}>
                    <Act class="btn btn-primary" onClick={() => props.fetch()}>
                      {failed() ? "Fetch again" : "Fetch them"}
                    </Act>
                  </Show>
                </div>
              )}
            </Match>
          </Switch>
        </Row>
      }
    >
      <Confirm
        title="Remove his Google parts?"
        desc={
          props.status?.here
            ? "He can't read Google without them until they are fetched again. Your client and address stay as they are."
            : "What fetches left is deleted, and the next fetch starts from nothing. Your client and address stay as they are."
        }
        keep="Keep them"
        act="Remove"
        danger
        onKeep={() => {
          setRemoving(false);
          removeButton?.focus();
        }}
        onAct={() => {
          setRemoving(false);
          props.remove();
        }}
      />
    </Show>
  );
}

/** A file's text, by a FileReader, which every webview has. */
const readText = (f: Blob): Promise<string> =>
  new Promise((done, failed) => {
    const reader = new FileReader();
    reader.onload = () => done(String(reader.result));
    reader.onerror = () => failed(reader.error);
    reader.readAsText(f);
  });

const kept = (c: GoogleClient | null): c is GoogleClient & { id: string; secretEnds: string; address: string } =>
  c !== null && c.id !== null && c.secretEnds !== null && c.address !== null;

/** The client and address: waiting for his parts, then made and kept, or
 * as they are kept, to be replaced. */
function Client(props: {
  ready: boolean;
  client: GoogleClient | null;
  unread: string | null;
  save: GoogleProps["saveClient"];
  open: GoogleProps["open"];
}): JSX.Element {
  /** Changing what is kept. */
  const [editing, setEditing] = createSignal(false);
  const asKept = () => (props.ready && !editing() && kept(props.client) ? props.client : null);
  return (
    <Switch
      fallback={
        <>
          <ClientSteps open={props.open} />
          <ClientForm
            client={props.client}
            unread={props.unread}
            save={props.save}
            done={() => setEditing(false)}
            cancel={kept(props.client) ? () => setEditing(false) : undefined}
          />
        </>
      }
    >
      <Match when={!props.ready}>
        <Row waiting title="Your Google client" desc="Once his Google parts are here." />
      </Match>
      <Match when={asKept()}>
        {(c) => (
          <>
            <Row
              title="Your Google client"
              desc={`${c().id}. ${c().secretEnds ? `Its secret ends ${c().secretEnds}.` : "Its secret is kept."}`}
              alert={props.unread}
            >
              <Act class="btn btn-secondary" onClick={() => setEditing(true)}>
                Replace
              </Act>
            </Row>
            <Row title="Your Google address" desc={c().address}>
              <Act class="btn btn-secondary" onClick={() => setEditing(true)}>
                Change
              </Act>
            </Row>
          </>
        )}
      </Match>
    </Switch>
  );
}

/** The sign-in: waiting for the client, begun, under way on Google's page
 * (opened again, or stopped), failed, or done. */
function SignIn(props: {
  ready: boolean;
  address: string | null;
  account: GoogleAccount | null;
  unread: string | null;
  signIn(): void;
  openAgain(): void;
  stop(): void;
}): JSX.Element {
  const a = () => props.account;
  const alert = () => props.unread ?? a()?.failed?.say ?? a()?.said ?? null;
  return (
    <Switch fallback={<Row waiting title="Sign in" desc="Once your client is kept." alert={alert()} act="google.signIn" />}>
      <Match when={a()?.signingIn}>
        <Row title="Signing in" desc={a()?.linked ? SIGN_IN_WAITING : SIGN_IN_STARTING} alert={alert()} act="google.signIn" live>
          <div class="row-line">
            <Show when={a()?.linked}>
              <Act class="btn btn-secondary" onClick={() => props.openAgain()}>
                Open it again
              </Act>
            </Show>
            <Act class="btn btn-secondary" onClick={() => props.stop()}>
              Stop
            </Act>
          </div>
        </Row>
        <Show when={a()?.linked}>
          <Row title="If Google refuses" desc={IF_GOOGLE_REFUSES} />
        </Show>
      </Match>
      <Match when={a()?.signedIn === true}>
        <Row
          title="Signed in"
          desc={`As ${props.address ?? "your Google address"}. ${a()!.notAllowed.length > 0 ? leftOut(a()!.notAllowed) : SIGN_IN_ENDED}`}
          alert={alert()}
          act="google.signIn"
        >
          <Show when={props.ready}>
            <Act class="btn btn-secondary" onClick={() => props.signIn()}>
              Sign in again
            </Act>
          </Show>
        </Row>
      </Match>
      <Match when={props.ready && a() === null && props.unread === null}>
        <Row title="Sign in" desc="Not known yet." />
      </Match>
      <Match when={props.ready}>
        <Row title="Sign in" desc={`Google's page opens in your browser, for you to let him read as ${props.address}, read-only.`} alert={alert()} act="google.signIn">
          {/* Named, so its row's title, the same words, isn't read out again. */}
          <Act class="btn btn-primary" aria-label="Sign in" onClick={() => props.signIn()}>
            Sign in
          </Act>
        </Row>
      </Match>
    </Switch>
  );
}

/** The switch, and the restart his settings wait for. */
function LetHimRead(props: { account: GoogleAccount | null; setEnabled(on: boolean): void; restart(): void }): JSX.Element {
  return (
    <Show
      when={props.account?.signedIn === true || props.account?.enabled === true}
      fallback={<Row waiting title="Let him read it" desc="Once he is signed in." act="google.read" />}
    >
      <Row title="Let him read it" desc={LET_HIM_READ} act="google.read">
        <div class="row-line">
          <Act class="btn btn-secondary" onClick={() => props.restart()}>
            Restart his brain
          </Act>
          <Toggle on={props.account?.enabled ?? false} ariaLabel="Let him read it" onChange={(on: boolean) => props.setEnabled(on)} />
        </div>
      </Row>
    </Show>
  );
}

/** Forget his sign-in, once asked, and the client with it if the owner
 * says: greyed until there is one, and while he signs in again. */
function Forget(props: { account: GoogleAccount | null; forget: GoogleProps["forget"] }): JSX.Element {
  const [asking, setAsking] = createSignal(false);
  const [forgetting, setForgetting] = createSignal(false);
  let button: HTMLButtonElement | undefined;
  const done = (clientToo: boolean) => {
    setAsking(false);
    setForgetting(true);
    void Promise.resolve(props.forget(clientToo)).finally(() => setForgetting(false));
  };
  return (
    <Show
      when={(props.account?.signedIn === true || props.account?.toForget === true) && !props.account.signingIn}
      fallback={<Row waiting title="Forget" desc={props.account?.signingIn ? "Once the sign-in ends." : "Once he is signed in."} act="google.forget" />}
    >
      <Show
        when={asking()}
        fallback={
          <Row title="Forget" desc={props.account?.signedIn === false ? FORGET_EARLIER : FORGET_DESC} act="google.forget">
            <Act ref={button} class="btn btn-secondary" can={!forgetting()} onClick={() => setAsking(true)}>
              {forgetting() ? "Forgetting…" : "Forget"}
            </Act>
          </Row>
        }
      >
        <Confirm
          title="Forget his Google sign-in?"
          desc="He stops reading Google once his brain restarts. Your client can stay, for signing in again, or go too."
          keep="Keep it"
          act="Forget"
          also="Forget the client too"
          danger
          onKeep={() => {
            setAsking(false);
            button?.focus();
          }}
          onAct={() => done(false)}
          onAlso={() => done(true)}
        />
      </Show>
    </Show>
  );
}

/** How a client is made: in Personal mode, with the other way folded away. */
function ClientSteps(props: { open: GoogleProps["open"] }): JSX.Element {
  const refused = createRefusals<"open">();
  const apis = [
    ["gmailApi", "Gmail", "Gmail"],
    ["calendarApi", "Calendar", "Google Calendar"],
    ["driveApi", "Drive", "Google Drive"],
  ] as const;
  return (
    <>
      <Opens
        title="Make your Google client"
        desc="Signed in to Google as the account he'll read, open Google's page for a personal app. Choose Desktop app, name it as you like, and download the file it offers: Google shows the secret only then."
        label="Open"
        name="Open Google's page for a personal app"
        page="googlePersonal"
        open={props.open}
      />
      <Row
        title="Turn on its APIs"
        desc="In the project that page made, turn on the Gmail, Google Calendar and Google Drive APIs: each page has an Enable button."
        failed={refused.said("open")}
      >
        <div class="row-line">
          <For each={apis}>
            {([page, label, name]) => (
              <Act class="btn btn-secondary" aria-label={`Turn on the ${name} API`} onClick={() => void props.open(page).then((why) => refused.say("open", why))}>
                {label}
              </Act>
            )}
          </For>
        </div>
      </Row>
      <details class="fold">
        <summary>If Google says your account can't make a personal app</summary>
        <Opens
          title="Begin an app"
          desc="Google Auth Platform › Get started: any app name, your address, and the audience External."
          label="Open"
          name="Open Google Auth Platform"
          page="googleStart"
          open={props.open}
        />
        <Opens
          title="Publish it"
          desc="Audience › Publish app: left in Testing, his sign-in ends after seven days. Then, under Data Access, add the scopes gmail.readonly, calendar.readonly and drive.readonly."
          label="Open"
          name="Open its audience"
          page="googleAudience"
          open={props.open}
        />
        <Opens
          title="Its client"
          desc="Clients › Create client › Desktop app, and download the file it offers; then the three APIs, as above. Signing in, Google will warn that the app isn't verified: it's your own, so go on."
          label="Open"
          name="Open its clients"
          page="googleClients"
          open={props.open}
        />
      </details>
    </>
  );
}

/** "a", "a and b", or "a, b and c". */
const listed = (them: readonly string[]): string => [them.slice(0, -1).join(", "), them.at(-1)].filter(Boolean).join(" and ");

/** What is taken of a client: from Google's file, or pasted; and the
 * address. */
function ClientForm(props: {
  client: GoogleClient | null;
  unread: string | null;
  save: GoogleProps["saveClient"];
  done(): void;
  /** Back to what is kept, when there is a client kept. */
  cancel?: () => void;
}): JSX.Element {
  const [id, setId] = createSignal("");
  const [secret, setSecret] = createSignal("");
  const [address, setAddress] = createSignal("");
  const refused = createRefusals<"file" | "save">();
  const [busy, setBusy] = createSignal(false);
  let file: HTMLInputElement | undefined;
  /** Typed in, or loaded: what is read later doesn't replace it. */
  let touched = false;
  createEffect(
    on(
      () => props.client,
      (c) => {
        if (touched) return;
        setId(c?.id ?? "");
        setAddress(c?.address ?? "");
      },
    ),
  );

  /** With no secret given, the one kept stays, for the same client alone. */
  const keeps = () => props.client?.secretEnds != null && props.client.id === id().trim();
  /** What Save waits for, in the order it is asked for. */
  const wanted = (): string[] => {
    const [i, s, a] = [id().trim(), secret().trim(), address().trim()];
    return [
      isClientId(i) ? "" : i === "" ? "the client's ID" : `an ID that ends ${ID_END}`,
      (s === "" ? keeps() : isClientSecret(s)) ? "" : s === "" ? "its secret" : "the secret as Google gives it",
      isAddress(a) ? "" : a === "" ? "your Google address" : "a whole address",
    ].filter(Boolean);
  };
  const ready = () => !busy() && wanted().length === 0;

  const load = async (f: File | undefined): Promise<void> => {
    refused.say("file", null);
    if (!f) return;
    if (f.size > CLIENT_FILE_MOST) {
      refused.say("file", NOT_A_CLIENTS_FILE);
      return;
    }
    let text: string;
    try {
      text = await readText(f);
    } catch (e) {
      refused.say("file", `It couldn't be read: ${String(e)}`);
      return;
    }
    const got = clientFromFile(text);
    if ("why" in got) {
      refused.say("file", got.why);
      return;
    }
    touched = true;
    setId(got.id);
    setSecret(got.secret);
  };

  const save = async (): Promise<void> => {
    if (!ready()) return;
    setBusy(true);
    refused.say("save", null);
    try {
      const said = await props.save(id().trim(), secret().trim() || null, address().trim());
      if (said) {
        refused.say("save", said);
        return;
      }
      setSecret("");
      props.done();
    } finally {
      setBusy(false);
    }
  };
  const onEnter = (e: KeyboardEvent): void => {
    if (e.key === "Enter") {
      e.preventDefault();
      void save();
    }
  };
  /** `set`, by hand: what is saved already doesn't replace it. */
  const typed = (set: (v: string) => void) => (v: string) => {
    touched = true;
    set(v);
  };
  /** A field's handlers: its value is set beside them, where it is
   * followed. */
  const field = (set: (v: string) => void) => ({
    onInput: (e: InputEvent & { currentTarget: HTMLInputElement }) => typed(set)(e.currentTarget.value),
    onKeyDown: onEnter,
    spellcheck: false,
    autocomplete: "off",
  });

  return (
    <>
      <Row title="Load the file you downloaded" desc="Google's client_secret_….json: only the client's ID and secret are read from it." failed={refused.said("file")}>
        <input
          ref={file}
          type="file"
          accept=".json,application/json"
          hidden
          onChange={(e) => {
            const f = e.currentTarget.files?.[0];
            // The same file can be chosen again.
            e.currentTarget.value = "";
            void load(f);
          }}
        />
        <Act class="btn btn-secondary" onClick={() => file?.click()}>
          Load…
        </Act>
      </Row>
      <Row title="Or paste its ID" desc={`It ends ${ID_END}.`}>
        <input
          type="text"
          class="field mono google-field"
          placeholder={`…${ID_END}`}
          aria-label="Your Google client's ID"
          maxLength={254}
          value={id()}
          {...field(setId)}
        />
      </Row>
      <Row
        title="And its secret"
        desc={
          keeps()
            ? `He has its secret, ending ${props.client?.secretEnds || "…"}: leave this empty to keep it.`
            : "Afterwards it is shown by its last four characters, as Google shows it."
        }
      >
        <Secret
          class="google-field"
          label="Your Google client's secret"
          value={secret()}
          set={typed(setSecret)}
          enter={() => void save()}
          placeholder={keeps() ? "Kept" : "GOCSPX-…"}
          maxLength={254}
        />
      </Row>
      <Row title="Your Google address" desc="The account that made the client: the one he reads.">
        <input
          type="email"
          class="field google-field"
          placeholder="you@gmail.com"
          aria-label="Your Google address"
          maxLength={254}
          value={address()}
          {...field(setAddress)}
        />
      </Row>
      <Row
        title="Keep them"
        desc={wanted().length > 0 ? `Still to give: ${listed(wanted())}.` : "They go into his settings, which he reads as he starts."}
        failed={refused.said("save") ?? props.unread}
      >
        <div class="row-line">
          <Show when={props.cancel}>
            {(cancel) => (
              <Act class="btn btn-secondary" onClick={() => cancel()()}>
                Cancel
              </Act>
            )}
          </Show>
          <Act class="btn btn-primary" can={ready()} aria-busy={busy() || undefined} onClick={() => void save()}>
            Save
          </Act>
        </div>
      </Row>
    </>
  );
}
