/**
 * Settings › Google (plan 25, W4): what the owner gives the brain Fritz runs
 * to read their Gmail, Drive and Google Calendar with, a row at a time,
 * each greyed until the one before is done: what he'd read; his Google
 * parts (google_parts.rs), fetched, stopped and gone on with, or removed;
 * then the client the owner makes in Google Cloud, by Google's own pages,
 * taken from the file Google offers or pasted, and kept in his settings
 * with their address (google.rs). Signing in, the switch that lets him read
 * and Forget are W4's second half. A brain the owner runs is set up on its
 * own computer, as the README says.
 */
import { createEffect, createSignal, For, Match, on, Show, Switch, type JSX } from "solid-js";
import type { GoogleClient, GooglePartsStatus } from "../api";
import { CLIENT_FILE_MOST, clientFromFile, ID_END, isAddress, isClientId, isClientSecret, NOT_A_CLIENTS_FILE } from "../google";
import { Confirm, Row, Section } from "../layout";
import type { Page } from "../setup";
import { googlePartsLine } from "../view";
import type { FetchProps } from "./Voice";

export interface GoogleProps {
  /** The brain is the one Fritz runs, or a fetch for it is under way; null
   * until that is known. */
  hosted: boolean | null;
  parts: FetchProps<GooglePartsStatus> & { stop(): void; remove(): void };
  client: GoogleClient | null;
  /** Why the client couldn't be read. */
  clientUnread: string | null;
  /** Keep a client and address (`secret` null keeps the one there): null
   * once they are, else why not. */
  saveClient(id: string, secret: string | null, address: string): Promise<string | null>;
  /** Open one of the pages: null once it is, else why not. */
  open(which: Page): Promise<string | null>;
}

export const WHAT_HE_READS =
  "Your Gmail, Drive and Google Calendar: read-only, and only for you. He reads them when you ask, and for your agenda and inbox cards. Nothing goes anywhere but Google.";
export const OWN_BRAIN =
  "Google is set up on the computer that runs his brain: there, python scripts/setup.py --google walks you through it, as the README says.";

export function Google(props: GoogleProps): JSX.Element {
  return (
    <Section
      id="google"
      sigil="inbox"
      eyebrow="Google"
      title="Your Gmail, Drive and Calendar"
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
        </Match>
      </Switch>
    </Section>
  );
}

/** A row whose button opens a page, saying why if it couldn't. */
function Opens(props: { title: string; desc: string; label: string; page: Page; open: GoogleProps["open"]; name?: string }): JSX.Element {
  const [why, setWhy] = createSignal<string | null>(null);
  return (
    <Row title={props.title} desc={props.desc} alert={why()}>
      <button type="button" class="btn btn-secondary" aria-label={props.name} onClick={() => void props.open(props.page).then(setWhy)}>
        {props.label}
      </button>
    </Row>
  );
}

/** His Google parts: fetched, stopped, gone on with, or removed. */
function Parts(props: GoogleProps["parts"]): JSX.Element {
  /** Asking whether to remove them. */
  const [removing, setRemoving] = createSignal(false);
  /** Stop was pressed: a stalled connection may take a minute to end. */
  const [stopping, setStopping] = createSignal(false);
  createEffect(
    on([() => props.status?.fetching == null, () => props.unread], ([ended, refused]) => {
      if (ended || refused) setStopping(false);
    }),
  );
  let removeButton: HTMLButtonElement | undefined;
  const failed = () => props.status?.failed ?? null;
  const alert = () => props.unread ?? (failed() ? `The last fetch stopped: ${failed()}` : null);
  return (
    <Show
      when={removing()}
      fallback={
        <Row title="His Google parts" desc={googlePartsLine(props.status)} alert={alert()}>
          <Switch>
            <Match when={props.status?.fetching}>
              <button
                type="button"
                class="btn btn-secondary"
                disabled={stopping()}
                onClick={() => {
                  setStopping(true);
                  props.stop();
                }}
              >
                {stopping() ? "Stopping…" : "Stop"}
              </button>
            </Match>
            <Match when={props.status}>
              {(s) => (
                <div class="row-line">
                  <Show when={s().anything}>
                    <button ref={removeButton} type="button" class="btn btn-secondary" onClick={() => setRemoving(true)}>
                      Remove
                    </button>
                  </Show>
                  <Show when={!s().here}>
                    <button type="button" class="btn btn-primary" onClick={() => props.fetch()}>
                      {failed() ? "Fetch again" : "Fetch them"}
                    </button>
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
              <button type="button" class="btn btn-secondary" onClick={() => setEditing(true)}>
                Replace
              </button>
            </Row>
            <Row title="Your Google address" desc={c().address}>
              <button type="button" class="btn btn-secondary" onClick={() => setEditing(true)}>
                Change
              </button>
            </Row>
          </>
        )}
      </Match>
    </Switch>
  );
}

/** How a client is made: in Personal mode, with the other way folded away. */
function ClientSteps(props: { open: GoogleProps["open"] }): JSX.Element {
  const [why, setWhy] = createSignal<string | null>(null);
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
        alert={why()}
      >
        <div class="row-line">
          <For each={apis}>
            {([page, label, name]) => (
              <button type="button" class="btn btn-secondary" aria-label={`Turn on the ${name} API`} onClick={() => void props.open(page).then(setWhy)}>
                {label}
              </button>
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
  const [fileWhy, setFileWhy] = createSignal<string | null>(null);
  const [why, setWhy] = createSignal<string | null>(null);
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
  const ready = () =>
    !busy() &&
    isClientId(id().trim()) &&
    (secret().trim() === "" ? keeps() : isClientSecret(secret().trim())) &&
    isAddress(address().trim());

  const load = async (f: File | undefined): Promise<void> => {
    setFileWhy(null);
    if (!f) return;
    if (f.size > CLIENT_FILE_MOST) {
      setFileWhy(NOT_A_CLIENTS_FILE);
      return;
    }
    let text: string;
    try {
      text = await readText(f);
    } catch (e) {
      setFileWhy(`It couldn't be read: ${String(e)}`);
      return;
    }
    const got = clientFromFile(text);
    if ("why" in got) {
      setFileWhy(got.why);
      return;
    }
    touched = true;
    setId(got.id);
    setSecret(got.secret);
  };

  const save = async (): Promise<void> => {
    if (!ready()) return;
    setBusy(true);
    setWhy(null);
    try {
      const said = await props.save(id().trim(), secret().trim() || null, address().trim());
      if (said) {
        setWhy(said);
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
  /** A field's handlers: its value is set beside them, where it is
   * followed. */
  const field = (set: (v: string) => void) => ({
    onInput: (e: InputEvent & { currentTarget: HTMLInputElement }) => {
      touched = true;
      set(e.currentTarget.value);
    },
    onKeyDown: onEnter,
    spellcheck: false,
    autocomplete: "off",
  });

  return (
    <>
      <Row title="Load the file you downloaded" desc="Google's client_secret_….json: only the client's ID and secret are read from it." alert={fileWhy()}>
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
        <button type="button" class="btn btn-secondary" onClick={() => file?.click()}>
          Load…
        </button>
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
        <input
          type="password"
          class="field mono google-field"
          placeholder={keeps() ? "Kept" : "GOCSPX-…"}
          aria-label="Your Google client's secret"
          maxLength={254}
          value={secret()}
          {...field(setSecret)}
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
      <Row title="Keep them" desc="They go into his settings, which he reads as he starts." alert={why() ?? props.unread}>
        <div class="row-line">
          <Show when={props.cancel}>
            {(cancel) => (
              <button type="button" class="btn btn-secondary" onClick={() => cancel()()}>
                Cancel
              </button>
            )}
          </Show>
          <button type="button" class="btn btn-primary" disabled={!ready()} aria-busy={busy() || undefined} onClick={() => void save()}>
            Save
          </button>
        </div>
      </Row>
    </>
  );
}
