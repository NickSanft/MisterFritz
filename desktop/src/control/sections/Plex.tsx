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
 * It is asked as he connects and as this window is looked at again. By itself
 * it asks only while something is on its way (a sign-in, a library being looked
 * through) and a little after; for up to a minute when he couldn't say all of
 * it, as while he is still logging in to Discord; and not once the window is
 * closed. One question is asked at a time: his brain takes no more from a desk.
 */
import { createEffect, createMemo, createSignal, For, Match, on, onCleanup, Show, Switch, useContext, type JSX } from "solid-js";
import { Segmented, type SegmentedOption } from "../../divora/components/Segmented";
import { Toggle } from "../../divora/components/Toggle";
import type { LinkStatus, PlexAsked } from "../../shared/companion";
import type { PlexAction, PlexKind, PlexLibrary, PlexPerson, PlexPlace, PlexState, PlexWho } from "../../shared/protocol";
import type { BrainHost, PlexAnswer } from "../api";
import { createChoosing } from "../choosing";
import { Act, Confirm, createRefusals, Failing, Row, Section } from "../layout";
import type { SetupStore } from "../setupStore";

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
  /** The row he is let in on: what is pressed there goes as he is. */
  let way: HTMLDivElement | undefined;
  const took = (asked: PlexAsked, said: PlexAnswer): void => {
    if (said.state) {
      const held = way?.contains(document.activeElement);
      setState(said.state);
      if (held && !way?.contains(document.activeElement)) way?.querySelector("button")?.focus();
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
      },
      { defer: true },
    ),
  );
  createEffect(on(() => props.looks, () => setShut(false), { defer: true }));
  const under = createMemo(() => state()?.sign_in === "waiting" || state()?.libraries.some((l) => l.scanning) === true);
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
  const serverLine = (now: PlexState): string => {
    if (now.server === "away") return `${now.why} It is a program of Plex's own, free, for the PC your films are on.`;
    if (now.server === "unclaimed") return "It belongs to nobody yet. You claim it for your Plex account on its own page.";
    const said = [`Version ${now.version} answers him.`];
    if (now.newer) said.push(`Plex has a newer one, ${now.newer}: it is installed from Plex's own page or its tray icon.`);
    if (now.open_outside) said.push("It can be reached from outside your network. He doesn't need that: Remote Access, in Plex's settings, turns it off.");
    return said.join(" ");
  };
  const server = () => (
    <Row title="Plex Media Server" desc={serverLine(s()!)} failed={refused.said("server") ?? refused.said("page")}>
      <div class="row-line">
        <Show when={s()!.server === "away"}>
          <Act class="btn btn-secondary" onClick={() => void openPage("plexDownload")}>
            Plex's download page
          </Act>
        </Show>
        <Show when={s()!.server === "unclaimed" && s()!.beside && props.here}>
          <Act class="btn btn-secondary" onClick={() => void openPage("plexHere")}>
            Open its page
          </Act>
        </Show>
        <Show when={s()!.server !== "up"}>
          <Act class="btn btn-secondary" can={can()} onClick={() => void run("server", { action: "status" })}>
            Look again
          </Act>
        </Show>
      </div>
    </Row>
  );
  const openPage = async (which: "plexDownload" | "plexHere"): Promise<void> => {
    refused.say("page", null);
    refused.say("page", await props.setup.open(which));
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
        </Show>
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
          {server()}
          <div ref={way} class="way-in">
            {letIn()}
          </div>
        </Show>
      </Show>
    </Section>
  );
}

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
