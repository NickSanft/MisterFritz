/**
 * Settings › Plex (plan 29, C3): the owner's Plex server and what he may do
 * with it. His brain looks at it and does what is asked here (plex_desk.py),
 * through his window (the shell's `plex_ask`), whoever runs it; each answer
 * says how things stand after it, and that is what this shows. So: the switch,
 * for a brain Fritz runs; the server; letting him in, on Plex's own page in
 * the browser; then the libraries, each with what Plex couldn't match in it
 * and whether he may show it; and the servers on Discord, each with who may
 * ask him there.
 *
 * The server itself is the PC's matter, so the shell's (plex_server.rs): where
 * it would be on this PC, it is fetched from Plex, put in, started and
 * updated from its row, which says first what comes with it. How that goes is
 * the shell's word; whether it answers, and has an owner, stays his brain's.
 *
 * It is asked as he connects and as this window is looked at again. By itself
 * it asks only while something is on its way (a sign-in, a library being looked
 * through, a server nobody has claimed) and a little after; for up to a minute
 * when he couldn't say all of it, as while he is still logging in to Discord;
 * and not once the window is closed. One question is asked at a time: his
 * brain takes no more from a desk.
 */
import { createComputed, createEffect, createMemo, createSignal, For, Match, on, onCleanup, Show, Switch, useContext, type JSX } from "solid-js";
import { Segmented, type SegmentedOption } from "../../divora/components/Segmented";
import { Toggle } from "../../divora/components/Toggle";
import type { LinkStatus, PlexAsked } from "../../shared/companion";
import type { PlexAction, PlexKind, PlexLibrary, PlexPerson, PlexPlace, PlexState, PlexWho } from "../../shared/protocol";
import type { BrainHost, ConverterStatus, PlexAnswer, PlexOffer, PlexServer, WebServerStatus } from "../api";
import { createChoosing } from "../choosing";
import { Act, Confirm, createRefusals, Failing, Row, Section } from "../layout";
import type { SetupStore } from "../setupStore";
import { converterLine } from "../view";
import { Door, type DoorProps } from "./Door";
import { Parts, type PartsProps } from "./Parts";

/** Plex Media Server on this PC, as the shell sees to it. */
export interface PlexHere {
  /** Null before the shell has said; and why it couldn't, if it couldn't. */
  status: PlexServer | null;
  unread: string | null;
  /** Which version Plex has; it throws why there is none to put in. */
  look(): Promise<PlexOffer>;
  /** Fetch that one and put it in; stop the fetch; start it, or start it anew
   * while it has no owner. Why one didn't begin is said on the row. */
  install(): void;
  stop(): void;
  start(): void;
}
/** What is said on the server's row of what the shell didn't do. */
export const SERVER_ACT = "plex.server";

export interface PlexProps {
  link: LinkStatus | null;
  /** His brain is on this PC, so a folder chosen here is one of its. */
  here: boolean;
  setup: SetupStore;
  /** The brain Fritz runs, or could; null before the shell has said. */
  host: BrainHost | null;
  /** What came of it; it throws why there is no answer. */
  ask(asked: PlexAsked): Promise<PlexAnswer>;
  /** Open the page of Plex's he gave to be let in on; it throws why it couldn't. */
  approve(url: string): Promise<void>;
  /** A folder the owner chose, or null for none. */
  chooseFolder(): Promise<string | null>;
  /** The window came forward: a count of the times. */
  looks: number;
  pc: PlexHere;
  /** What cuts a film for the cinema; its row is there while that is on. */
  converter: PartsProps<ConverterStatus>;
  /** By which friends come to it (Door.tsx), and what reads what comes. */
  door: DoorProps & { server: PartsProps<WebServerStatus> };
}

/** How often it is asked while something is on its way, and how many times
 * more after: Plex goes on matching what it found for a moment. */
export const AGAIN_MS = 3000;
export const AFTER = 4;
/** And while he couldn't say all of it: a minute. */
export const LACKING = 20;
/** What is answered with his servers on Discord. */
const OF_DISCORD: readonly PlexAction[] = ["places", "place", "allow", "remove"];

const KIND: Record<PlexKind, string> = { films: "Films", shows: "Shows" };
/** How Plex tells what a file is (its own guides' example names). */
export const HOW_NAMED =
  "Plex tells a film by its folder and its file: Sintel (2010)\\Sintel (2010).mkv. An episode, by the show, the season and its number: The Expanse (2015)\\Season 01\\The Expanse (2015) - s01e01.mkv.";
export const LET_HIM_IN =
  "Plex's page opens in your browser, and there you allow Mister Fritz. Your password stays between you and Plex. What he may do is find what you have, look through your folders again and add a library.";

const mb = (bytes: number): string => `${Math.round(bytes / 1e6)} MB`;
/** What the owner says yes to, before anything is fetched. */
export const comes = (size: number): string =>
  `${size ? `${mb(size)}, fetched` : "Fetched"} from Plex. Windows asks you once. With it come a start with Windows, a service that updates it, and firewall rules that let the other devices of any network you are on reach it. Fritz switches its remote access off, so that nobody reaches it from outside, unless you had Plex on this PC before: then that stays as you had it. Removing Fritz leaves Plex, and Windows' list of installed apps takes it away.`;
const BREAKS_OFF = (watching: number | null): string =>
  watching === null ? " Plex didn't say whether somebody is watching: that would break off." : watching > 0 ? " Somebody is watching something just now: that breaks off." : "";
export const replaces = (size: number, watching: number | null): string =>
  `${size ? `${mb(size)}, fetched` : "Fetched"} from Plex. Windows asks you once. Plex stops for a minute or two while it goes in.${BREAKS_OFF(watching)}`;
/** What the shell is doing about it. */
export function doingLine(now: PlexServer, unclaimed: boolean): string {
  if (now.stage === "fetching") return `Fetching it from Plex: ${mb(now.got)}${now.size ? ` of ${mb(now.size)}` : ""}.`;
  if (now.stage === "installing") return "Windows asks whether it may change this PC: say yes there. If you don't see it ask, its shield waits on the taskbar. Then it goes in.";
  return `It is starting, which can take a minute.${unclaimed ? " Its page opens in your browser." : ""}`;
}

const WHO: SegmentedOption<PlexWho>[] = [
  { value: "off", label: "Nobody" },
  { value: "named", label: "Those I name" },
  { value: "everyone", label: "Everyone" },
];
const WHO_LINE: Record<PlexWho, string> = {
  off: "You can ask him anywhere. Nobody else can here.",
  named: "Besides you, those named below.",
  everyone: "Whoever is in this server.",
};

const words = (e: unknown): string => (typeof e === "string" ? e : String(e));

/** What a library comes to: its titles, and what Plex couldn't match. */
export function libraryLine(one: PlexLibrary): string {
  const counted = one.titles === null ? "Plex didn't say how much is in it" : one.titles === 1 ? "1 title" : `${one.titles.toLocaleString("en")} titles`;
  const said = [`${one.name === KIND[one.kind] ? "" : `${KIND[one.kind]}: `}${counted}.`];
  if (one.scanning) said.push("Plex is looking through it.");
  if (one.unmatched > 0) {
    const more = one.unmatched - one.called.length;
    const names = [...one.called, ...(more > 0 ? [`${more.toLocaleString("en")} more`] : [])];
    said.push(`Plex couldn't tell what ${one.unmatched === 1 ? "this is" : "these are"}: ${names.join(", ")}.`);
  }
  return said.join(" ");
}

/** What somebody is called; their account's last digits when he can't find them. */
export const called = (one: PlexPerson): string => one.name || `Account ending in ${one.person.slice(-4)}`;

export function Plex(props: PlexProps): JSX.Element {
  const [state, setState] = createSignal<PlexState | null>(null);
  const [places, setPlaces] = createSignal<PlexPlace[] | null>(null);
  /** Why there are none. */
  const [noPlaces, setNoPlaces] = createSignal("");
  /** What is being done, by its row: a switch pressed meanwhile is next. */
  const [doing, setDoing] = createSignal<readonly string[]>([]);
  /** What came of what was done last, by its row. */
  const [came, setCame] = createSignal<{ row: string; text: string } | null>(null);
  const refused = createRefusals<string>();
  const failures = useContext(Failing);
  const online = createMemo(() => props.link?.link === "online");
  /** The server is on this PC, or would be: the shell sees to it. */
  const near = createMemo(() => state()?.enabled === true && state()!.beside && props.here);
  const mine = createMemo((): PlexServer | null => (near() ? props.pc.status : null));
  const his = createMemo(() => props.host?.available === true && props.host.hosted);
  const { choose, refused: unkept, Restarting } = createChoosing(props);

  // ── Asking ──
  let last: Promise<unknown> = Promise.resolve();
  /** The next question, once the one before it is answered. */
  const ask = (asked: PlexAsked): Promise<PlexAnswer> => {
    const mine = last.then(() => props.ask(asked));
    last = mine.catch(() => {});
    return mine;
  };
  const [left, setLeft] = createSignal(0);
  const more = (times: number) => setLeft((n) => Math.max(n, times));
  /** He couldn't say all of it, so all of it is asked again: for so long from
   * when it was asked for here, not from each time he couldn't. */
  let lacks = false;
  let anew = false;
  const lacking = (): void => {
    lacks = true;
    if (anew) more(LACKING);
    anew = false;
  };
  /** The row he is let in on, and the server's: what is pressed there goes
   * as he is, or as it is put in. The focus stays on the row then. */
  let way: HTMLDivElement | undefined;
  let its: HTMLDivElement | undefined;
  const holds = (): HTMLDivElement | undefined => [way, its].find((row) => row?.contains(document.activeElement));
  const keep = (row: HTMLDivElement | undefined): void => {
    if (row && !row.contains(document.activeElement)) (row.querySelector("button") ?? row).focus();
  };
  const took = (asked: PlexAsked, said: PlexAnswer): void => {
    if (said.state) {
      const held = holds();
      setState(said.state);
      keep(held);
    }
    if (said.places) setPlaces(said.places);
    else if (OF_DISCORD.includes(asked.action)) {
      setNoPlaces(said.text);
      lacking();
    }
  };
  /** How it all stands: his servers on Discord too when `whole`, once he is
   * let in. Asked for while it is looked at, they are asked about after. */
  let looking = false;
  let wide = false;
  const look = async (whole: boolean): Promise<void> => {
    wide ||= whole || lacks;
    anew ||= whole;
    lacks = false;
    if (looking) return;
    looking = true;
    const status: PlexAsked = { action: "status" };
    const servers: PlexAsked = { action: "places" };
    try {
      do {
        const now = await ask(status);
        took(status, now);
        // Not for this desk, or not just now: in his words.
        refused.say("server", now.done ? null : now.text);
        const whose = wide && now.done && state()?.sign_in === "in";
        wide = false;
        if (whose) took(servers, await ask(servers));
        else if (!now.done) lacking();
      } while (wide);
    } catch (e) {
      wide = false;
      refused.say("server", words(e));
    } finally {
      looking = false;
    }
  };
  /** Have him do something for `row`. True once it is done. */
  const run = async (row: string, asked: PlexAsked): Promise<PlexAnswer | null> => {
    setDoing((rows) => [...rows, row]);
    setCame(null);
    refused.say(row, null);
    anew = true;
    try {
      const said = await ask(asked);
      took(asked, said);
      if (said.done) setCame(said.text ? { row, text: said.text } : null);
      else refused.say(row, said.text);
      return said.done ? said : null;
    } catch (e) {
      refused.say(row, words(e));
      return null;
    } finally {
      setDoing((rows) => rows.filter((_, i) => i !== rows.indexOf(row)));
    }
  };
  /** For a button. A switch or a choice isn't held back by what is being done:
   * it would lose the focus, and is done after it. */
  const can = () => online() && doing().length === 0;
  const outcome = (row: string) => (came()?.row === row ? came()!.text : null);

  createEffect(on([online, () => props.looks], ([up]) => up && void look(true)));
  // While something is on its way, and a few times after.
  const [shut, setShut] = createSignal(false);
  const [leaving, setLeaving] = createSignal(false);
  createEffect(
    on(
      () => failures?.closed(),
      () => {
        setShut(true);
        setLeaving(false);
        setOffer(null);
      },
      { defer: true },
    ),
  );
  createEffect(on(() => props.looks, () => setShut(false), { defer: true }));
  const under = createMemo(() => state()?.sign_in === "waiting" || state()?.libraries.some((l) => l.scanning) === true || (state()?.server === "unclaimed" && mine() !== null));
  createEffect(() => under() && more(AFTER));
  const asks = createMemo(() => online() && !shut() && (under() || left() > 0));
  createEffect(() => {
    if (!asks()) return;
    const timer = setInterval(() => {
      if (!under()) setLeft((n) => n - 1);
      void look(false);
    }, AGAIN_MS);
    onCleanup(() => clearInterval(timer));
  });
  // Let in since: who may ask him is worth asking now.
  createEffect(on(() => state()?.sign_in === "in", (inside, was) => void (inside && was === false && look(true)), { defer: true }));

  // ── The server ──
  const s = (): PlexState | null => (online() ? state() : null);
  const on_ = () => s()?.enabled === true;
  const stage = createMemo(() => mine()?.stage ?? "rest");
  const busy = createMemo(() => stage() !== "rest");
  /** What failed before the server came to stand as it does: it is over. */
  const [past, setPast] = createSignal<string | null>(null);
  createEffect(
    on(
      busy,
      (now, was) => {
        if (now) setPast(null);
        // Put in, started, or neither: how it stands now is his brain's to say.
        else if (was) more(AFTER), void look(true);
      },
      { defer: true },
    ),
  );
  createEffect(on(createMemo(() => state()?.server), (now) => void (now && now !== "away" && setPast(mine()?.failed ?? null)), { defer: true }));
  const failed = () => (mine()?.failed === past() ? null : (mine()?.failed ?? null));
  /** Why the shell can't see to it, or what it didn't get done. */
  const trouble = () => (s()!.server === "up" && !s()!.newer ? null : ((near() ? props.pc.unread : null) ?? failed()));
  // What was pressed goes as the shell gets on with it: noted before the page
  // is drawn anew, and seen to after.
  let held: HTMLDivElement | undefined;
  createComputed(on(stage, () => (held = holds()), { defer: true }));
  createEffect(on(stage, () => keep(held), { defer: true }));
  /** What Plex has, for the owner to say yes to: null while nothing is asked. */
  const [offer, setOffer] = createSignal<PlexOffer | null>(null);
  const [looksThere, setLooksThere] = createSignal(false);
  const toServer = (): void => its?.querySelector("button")?.focus();
  const seek = async (): Promise<void> => {
    setLooksThere(true);
    refused.say("page", null);
    try {
      // Who is watching now, and not when the window came forward.
      const [found] = await Promise.all([props.pc.look(), mine()?.installed && look(false)]);
      setOffer(found);
    } catch (e) {
      refused.say("page", words(e));
    } finally {
      setLooksThere(false);
    }
  };
  /** That it can't be fetched here, or didn't go in: Plex's own page has it. */
  const byHand = () => s()!.server === "away" && (mine() === null || (!mine()!.installed && (refused.said("page") !== null || failed() !== null)));
  const serverLine = (now: PlexState): string => {
    if (busy()) return doingLine(mine()!, now.server === "unclaimed");
    if (now.server === "away") {
      if (mine()?.installed) return now.why;
      return `${now.why} It is a program of Plex's own, free, for the PC your films are on.${mine() ? " Fritz can fetch it from Plex and put it in." : ""}`;
    }
    if (now.server === "unclaimed") return `It belongs to nobody yet. You claim it for your Plex account on its own page${mine() ? ", which it opens in your browser as it starts. This sees it a few seconds after." : "."}`;
    const said = [`Version ${now.version} answers him.`];
    if (now.newer) said.push(`Plex has a newer one, ${now.newer}${mine() ? "." : ": it is installed from Plex's own page or its tray icon."}`);
    if (now.open_outside) said.push("It can be reached from outside your network. He doesn't need that: Remote Access, in Plex's settings, turns it off.");
    return said.join(" ");
  };
  const server = () => (
    <Show
      when={offer()}
      fallback={
        <Row
          title="Plex Media Server"
          live
          act={SERVER_ACT}
          desc={serverLine(s()!)}
          failed={refused.said("server") ?? refused.said("page") ?? trouble()}
        >
          <Show
            when={!busy()}
            fallback={
              <Show when={mine()!.stage === "fetching"}>
                <Act class="btn btn-secondary" onClick={() => props.pc.stop()}>
                  Stop
                </Act>
              </Show>
            }
          >
            <div class="row-line">
              <Show when={s()!.server === "away" && mine() && !mine()!.installed}>
                <Act class="btn btn-primary" can={!looksThere()} aria-busy={looksThere() || undefined} onClick={() => void seek()}>
                  Install it…
                </Act>
              </Show>
              <Show when={byHand()}>
                <Act class="btn btn-secondary" onClick={() => void openPage()}>
                  Plex's download page
                </Act>
              </Show>
              <Show when={s()!.server === "away" && mine()?.installed}>
                <Act class="btn btn-primary" onClick={() => props.pc.start()}>
                  Start it
                </Act>
              </Show>
              <Show when={s()!.server === "unclaimed" && mine()?.installed}>
                <Act class="btn btn-secondary" onClick={() => props.pc.start()}>
                  Open the page again
                </Act>
              </Show>
              <Show when={s()!.server === "up" && s()!.newer && mine()?.installed}>
                <Act class="btn btn-secondary" can={!looksThere()} aria-busy={looksThere() || undefined} onClick={() => void seek()}>
                  Update Plex…
                </Act>
              </Show>
              <Show when={s()!.server !== "up"}>
                <Act class="btn btn-secondary" can={can()} onClick={() => void run("server", { action: "status" })}>
                  Look again
                </Act>
              </Show>
            </div>
          </Show>
        </Row>
      }
    >
      {(it) => (
        <Confirm
          title={mine()?.installed ? `Update Plex to ${it().version}?` : `Install Plex Media Server ${it().version}?`}
          desc={mine()?.installed ? replaces(it().size, s()!.watching) : comes(it().size)}
          keep="Not now"
          act={mine()?.installed ? "Update it" : "Install it"}
          onKeep={() => {
            setOffer(null);
            toServer();
          }}
          onAct={() => {
            setOffer(null);
            toServer();
            props.pc.install();
          }}
        />
      )}
    </Show>
  );
  const openPage = async (): Promise<void> => {
    refused.say("page", null);
    refused.say("page", await props.setup.open("plexDownload"));
  };

  // ── Letting him in ──
  /** Whether to sign him out is answered: back to where it was asked. */
  const answered = (): void => {
    setLeaving(false);
    way?.querySelector("button")?.focus();
  };
  const approve = async (): Promise<void> => {
    const page = state()?.page;
    if (!page) return;
    refused.say("in", null);
    try {
      await props.approve(page);
    } catch (e) {
      refused.say("in", words(e));
    }
  };
  const signIn = async (): Promise<void> => {
    if (await run("in", { action: "sign_in" })) await approve();
  };
  const inLine = (now: PlexState): string => {
    if (now.sign_in === "waiting") return "Allow Mister Fritz on Plex's page, in your browser. This sees it a few seconds after.";
    if (now.sign_in === "in") {
      const who = now.account ? `On ${now.account}'s Plex account${now.plex_pass ? ", which has a Plex Pass" : ""}, with a key of his own.` : "";
      return [who, now.server === "up" ? now.why : ""].filter(Boolean).join(" ") || "He has a key of his own to it.";
    }
    return now.server === "up" ? [now.why, LET_HIM_IN].filter(Boolean).join(" ") : "Once the server answers, you let him in.";
  };
  const letIn = () => (
    <Show
      when={leaving()}
      fallback={
        <Row
          title={{ out: "Let him in", waiting: "Waiting for you, at Plex", in: "He is let in" }[s()!.sign_in]}
          live
          desc={inLine(s()!)}
          waiting={s()!.server !== "up" && s()!.sign_in === "out"}
          outcome={outcome("in")}
          failed={refused.said("in")}
        >
          <Switch>
            <Match when={s()!.sign_in === "out"}>
              <Act class="btn btn-primary" can={can() && s()!.server === "up"} aria-busy={doing().includes("in") || undefined} onClick={() => void signIn()}>
                Sign him in
              </Act>
            </Match>
            <Match when={s()!.sign_in === "waiting"}>
              <div class="row-line">
                <Act class="btn btn-secondary" onClick={() => void approve()}>
                  Open it again
                </Act>
                <Act class="btn btn-secondary" can={can()} onClick={() => void run("in", { action: "stop_sign_in" })}>
                  Stop
                </Act>
              </div>
            </Match>
            <Match when={s()!.sign_in === "in"}>
              <Act class="btn btn-secondary" can={can()} onClick={() => setLeaving(true)}>
                Sign him out
              </Act>
            </Match>
          </Switch>
        </Row>
      }
    >
      <Confirm
        title="Sign him out of Plex?"
        desc="He forgets his key to it and finds nothing there any more. Your films, your libraries and those you named stay as they are."
        keep="Keep him in"
        act="Sign him out"
        danger
        onKeep={answered}
        onAct={() => {
          answered();
          void run("in", { action: "sign_out" });
        }}
      />
    </Show>
  );

  // ── The library ──
  const add = async (kind: PlexKind): Promise<void> => {
    refused.say("add", null);
    let folder: string | null = null;
    try {
      folder = await props.chooseFolder();
    } catch (e) {
      refused.say("add", words(e));
    }
    if (folder !== null) await run("add", { action: "add_library", kind, folder });
  };
  const addLine = () => (s()!.beside ? (props.here ? HOW_NAMED : "A folder is added from the PC his brain and your films are on.") : "The server is on another PC than his brain: you add a library in Plex itself.");
  const library = (key: string) => {
    const one = createMemo(() => s()!.libraries.find((l) => l.key === key)!);
    const row = `library ${key}`;
    return (
      <Row title={one().name} desc={libraryLine(one())} failed={refused.said(row)}>
        <div class="row-line">
          <Act class="btn btn-secondary" can={can() && !one().scanning} title="Have Plex look through its folders for what is new" onClick={() => void run(row, { action: "scan", library: key }).then((ok) => ok && more(AFTER))}>
            Look again
          </Act>
          <Toggle ariaLabel={`He may show ${one().name}`} on={one().shown} onChange={(shown) => void run(row, { action: shown ? "show" : "hide", library: key })} />
        </div>
      </Row>
    );
  };

  return (
    <Section
      id="plex"
      line="Your films and shows"
      desc="With a Plex server of yours he finds a film or a show when you ask, and puts up its card on Discord, for you and for those you name. Your files stay where they are."
      more={
        <>
          <Show when={s()?.sign_in === "in"}>
            <h3 class="part">Your libraries</h3>
            <p class="part-desc">What the switch is on for, he may show to those who may ask him.</p>
            <div class="panel">
              <For each={s()!.libraries.map((l) => l.key)}>{library}</For>
              <Row title="Add a folder" desc={addLine()} outcome={outcome("add")} failed={refused.said("add")}>
                <Show when={s()!.beside && props.here}>
                  <div class="row-line">
                    <Act class="btn btn-secondary" can={can()} aria-label="Add a folder of films" onClick={() => void add("films")}>
                      Films…
                    </Act>
                    <Act class="btn btn-secondary" can={can()} aria-label="Add a folder of shows" onClick={() => void add("shows")}>
                      Shows…
                    </Act>
                  </div>
                </Show>
              </Row>
            </div>
            <h3 class="part">Who may ask him, on Discord</h3>
            <p class="part-desc">Server by server. They see what he finds: titles, posters and what a film is about, never your files.</p>
            <div class="panel">
              <Show when={places()?.length} fallback={<Row title="His servers" desc={places() ? "He is in none." : noPlaces() || "Looking…"} />}>
                <For each={places()!.map((p) => p.place)}>
                  {(id) => (
                    <Place
                      place={places()!.find((p) => p.place === id)!}
                      can={can()}
                      failed={refused.said(`place ${id}`)}
                      run={(asked) => run(`place ${id}`, asked)}
                      unsaid={() => refused.say(`place ${id}`, null)}
                    />
                  )}
                </For>
              </Show>
            </div>
            <h3 class="part">A film night</h3>
            <p class="part-desc">On Discord, press Watch together beneath a film's card. For you alone there is then I'll show it: you share your screen in a voice channel, and he calls the others.</p>
            <div class="panel">
              <details class="fold">
                <summary>Showing a film well</summary>
                <For each={SHOWN_WELL}>{([title, desc]) => <Row title={title} desc={desc} />}</For>
              </details>
            </div>
          </Show>
          <Show when={props.converter.status?.wanted}>
            <h3 class="part">The cinema</h3>
            <p class="part-desc">It shows a film to those you name, in their own browsers.</p>
            <div class="panel">
              <Parts
                {...props.converter}
                title="What cuts a film for it"
                desc={converterLine(props.converter.status)}
                label="Fetch it"
                asks={{
                  title: "Remove what cuts a film?",
                  desc: props.converter.status?.here
                    ? "The cinema can cut no film until it is fetched again. Your films stay as they are."
                    : "What fetches left is deleted, and the next fetch starts from nothing. Your films stay as they are.",
                  keep: "Keep it",
                }}
              />
            </div>
          </Show>
          <Door {...props.door} open={props.setup.open} />
        </>
      }
    >
      <Show when={his() && props.setup.status()}>
        {(status) => (
          <>
            <Row title="He looks at Plex" desc="He starts again with it, which takes a few seconds." failed={unkept.said("plex")}>
              <Toggle ariaLabel="He looks at Plex" on={status().choices.plex} onChange={(plex) => void choose("plex", { plex })} />
            </Row>
            <Restarting />
          </>
        )}
      </Show>
      <Show
        when={s()}
        fallback={<Row title="Plex Media Server" desc={!online() ? "Once he's connected, he can say how it stands." : refused.said("server") ? undefined : "Looking…"} failed={refused.said("server")} />}
      >
        <Show when={on_()} fallback={<Show when={!his()}><Row title="He doesn't look at Plex" desc="Put PLEX_ENABLED=true in his .env file, and start him again." /></Show>}>
          <div ref={its} class="way-in" tabindex={-1}>
            {server()}
          </div>
          <div ref={way} class="way-in">
            {letIn()}
          </div>
        </Show>
      </Show>
    </Section>
  );
}

/** What helps when a film is shown on Discord: the matter, and what to do. */
export const SHOWN_WELL = [
  ["Its sound alone", "Share the player's window, and not your whole screen: only its sound goes out then, and what else you have open stays yours."],
  ["If the picture is black", "Switch hardware acceleration the other way, in the player's settings or in Discord's."],
  ["If the colours look washed out", "Switch HDR off in Windows for the evening. The others see it so while your own screen looks right."],
  ["How sharp it is", "Discord sends 720p at 30 pictures a second. With Nitro, or in a server that people have boosted, you can choose more."],
  ["Sound and subtitles", "Everybody has the ones you choose in your player."],
] as const;

/** One of his servers on Discord: who may ask him there, and those named. */
function Place(props: {
  place: PlexPlace;
  can: boolean;
  failed: string | null;
  run(asked: PlexAsked): Promise<PlexAnswer | null>;
  /** What was refused no longer counts: something else is typed. */
  unsaid(): void;
}): JSX.Element {
  const id = () => props.place.place;
  const [name, setName] = createSignal("");
  const [found, setFound] = createSignal<PlexPerson[] | null>(null);
  let field: HTMLInputElement | undefined;
  let those: HTMLDivElement | undefined;
  /** Each letter typed: what was found before it is old. */
  let typed = 0;
  const findable = () => props.can && name().trim() !== "";
  const find = async (): Promise<void> => {
    if (!findable()) return;
    const mine = typed;
    const said = await props.run({ action: "find", place: id(), words: name().trim() });
    if (mine !== typed || !said?.people) return;
    const known = new Set(props.place.people.map((p) => p.person));
    const others = said.people.filter((p) => !known.has(p.person));
    setFound(others);
    if (others.length) those?.focus();
  };
  const allow = async (person: string): Promise<void> => {
    if (!(await props.run({ action: "allow", place: id(), person }))) return;
    setFound(null);
    setName("");
    field?.focus();
  };
  const remove = async (person: string): Promise<void> => {
    await props.run({ action: "remove", place: id(), person });
    if (document.activeElement === document.body) field?.focus();
  };
  return (
    <>
      <Row title={props.place.name} desc={WHO_LINE[props.place.who]} failed={props.failed}>
        <Segmented
          ariaLabel={`Who may ask him in ${props.place.name}`}
          options={WHO}
          value={props.place.who}
          onChange={(who) => void props.run({ action: "place", place: id(), who })}
        />
      </Row>
      <Show when={props.place.who === "named"}>
        <div class="towns" role="group" aria-label={`Those who may ask him in ${props.place.name}`}>
          <For each={props.place.people.map((p) => p.person)}>
            {(person) => {
              const one = createMemo(() => props.place.people.find((p) => p.person === person)!);
              return (
                <Row title={called(one())} desc={one().name ? `@${one().handle}` : "He can't find them in this server just now."}>
                  <Act class="btn btn-secondary" can={props.can} aria-label={`Remove ${called(one())}`} onClick={() => void remove(person)}>
                    Remove
                  </Act>
                </Row>
              );
            }}
          </For>
          <Row
            title="Name somebody"
            desc={found()?.length ? "Which of them?" : "Type how their name begins."}
            outcome={found()?.length === 0 ? "Nobody else there is called that. Try the beginning of their name." : null}
          >
            <div class="row-line">
              <input
                ref={field}
                type="text"
                class="field town"
                value={name()}
                placeholder="A name"
                aria-label={`Somebody in ${props.place.name}`}
                maxLength={100}
                spellcheck={false}
                autocomplete="off"
                onInput={(e) => {
                  typed += 1;
                  setFound(null);
                  props.unsaid();
                  setName(e.currentTarget.value);
                }}
                onKeyDown={(e) => {
                  if (e.key !== "Enter") return;
                  e.preventDefault();
                  void find();
                }}
              />
              <Act class="btn btn-secondary" can={findable()} onClick={() => void find()}>
                Find
              </Act>
            </div>
          </Row>
          <div ref={those} class="towns" role="group" tabIndex={-1} aria-label={found()?.length ? "Which of them?" : undefined}>
            <For each={found() ?? []}>
              {(one) => (
                <Row title={called(one)} desc={`@${one.handle}`}>
                  <Act class="btn btn-secondary" can={props.can} aria-label={`This one: ${called(one)}, @${one.handle}`} onClick={() => void allow(one.person)}>
                    This one
                  </Act>
                </Row>
              )}
            </For>
          </div>
        </div>
      </Show>
    </>
  );
}
