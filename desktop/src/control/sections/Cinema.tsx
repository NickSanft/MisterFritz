/**
 * Settings › Plex › The cinema (plan 29, C24): a film shown to those the owner
 * names, in their own browsers. Its switch, and what runs, are the shell's
 * (cinema_host.rs). What goes on there is his brain's to say, which opens the
 * evenings from Discord: the evening that is on, the films that are cut, and
 * how many came the last time. An evening can be ended here, and a film
 * deleted. Then what only the owner can say: what their line sends, and how
 * much of the disk it may take. And its door (Door.tsx).
 *
 * His brain is asked as this window is looked at, as the cinema starts, and
 * while something goes on there. It takes one question at a time from a desk,
 * so `ask` is the one of the whole section, which sees to that.
 */
import { createEffect, createMemo, createSignal, For, on, onCleanup, Show, type JSX } from "solid-js";
import { Toggle } from "../../divora/components/Toggle";
import type { PlexAsked } from "../../shared/companion";
import type { PlexCinema } from "../../shared/protocol";
import type { CinemaStatus, ConverterStatus, PlexAnswer, WebServerStatus } from "../api";
import { Act, Confirm, createRefusals, Row } from "../layout";
import type { SetupStore } from "../setupStore";
import { converterLine, eveningLine, filmLine, lastEveningLine } from "../view";
import { Door, type DoorProps } from "./Door";
import { Parts, type PartsProps } from "./Parts";

/** The shell's part of it, and what the owner says of their line and disk. */
export interface CinemaProps {
  status: CinemaStatus | null;
  /** It throws why it wasn't switched. */
  turn(on: boolean): Promise<void>;
  /** In Mbps, and in GB: null where they haven't said. */
  line: number | null;
  disk: number | null;
  keep(what: "line" | "disk", value: number | null): Promise<boolean>;
  /** What cuts a film for it. */
  converter: PartsProps<ConverterStatus>;
  /** By which friends come to it, and what reads what comes. */
  door: DoorProps & { server: PartsProps<WebServerStatus> };
}

/** How often he is asked while something goes on there, and how many times
 * more after. */
export const CINEMA_MS = 5000;
export const CINEMA_AFTER = 4;
/** The most either number may be, as the shell has it. */
const MOST = 100_000;

const words = (e: unknown): string => (typeof e === "string" ? e : String(e));

export function Cinema(
  props: CinemaProps & {
    /** He is connected, looks at Plex, and his brain is on this PC. */
    online: boolean;
    enabled: boolean;
    here: boolean;
    ask(asked: PlexAsked): Promise<PlexAnswer>;
    /** The window came forward: a count of the times; and it is closed. */
    looks: number;
    shut: boolean;
    open: SetupStore["open"];
  },
): JSX.Element {
  const [said, setSaid] = createSignal<PlexCinema | null>(null);
  /** Why he couldn't say how it stands. */
  const [unsaid, setUnsaid] = createSignal<string | null>(null);
  const [left, setLeft] = createSignal(0);
  const [doing, setDoing] = createSignal(false);
  const [came, setCame] = createSignal<string | null>(null);
  /** What is asked about before it is done: the switch, or an evening or a film
   * by its number. */
  const [asks, setAsks] = createSignal<string | null>(null);
  const refused = createRefusals<string>();
  let panel: HTMLDivElement | undefined;

  const on_ = () => props.status?.on === true;
  /** He can say how it stands. */
  const up = createMemo(() => props.status?.there === true && on_() && props.online && props.enabled && props.here);
  const took = (answer: PlexAnswer): void => {
    if (answer.cinema) setSaid(answer.cinema);
    setUnsaid(answer.cinema ? null : answer.text || null);
  };
  let asking = false;
  const look = async (): Promise<void> => {
    if (asking || !up()) return;
    asking = true;
    try {
      took(await props.ask({ action: "cinema" }));
    } catch (e) {
      setUnsaid(words(e));
    } finally {
      asking = false;
    }
  };
  createEffect(
    on([up, () => props.looks, () => props.status?.state, () => props.door.status?.name], ([now]) => {
      if (!now) {
        setSaid(null);
        setUnsaid(null);
        return;
      }
      setLeft(CINEMA_AFTER);
      void look();
    }),
  );
  const under = createMemo(() => {
    const now = said();
    return now !== null && (!now.there || now.evenings.length > 0 || now.films.some((film) => film.done < 1 && !film.broken));
  });
  const watched = createMemo(() => up() && !props.shut && (under() || left() > 0));
  createEffect(() => {
    if (!watched()) return;
    const timer = setInterval(() => {
      if (!under()) setLeft((n) => n - 1);
      void look();
    }, CINEMA_MS);
    onCleanup(() => clearInterval(timer));
  });
  createEffect(on(() => props.shut, (shut) => shut && setAsks(null), { defer: true }));

  /** Back to the part, once what was asked about is answered: its row may go. */
  const answered = (): void => {
    setAsks(null);
    panel?.focus();
  };
  const turn = async (to: boolean): Promise<void> => {
    refused.say("on", null);
    try {
      await props.turn(to);
    } catch (e) {
      refused.say("on", words(e));
    }
  };
  const run = async (what: "end" | "drop", id: string): Promise<void> => {
    answered();
    setDoing(true);
    setCame(null);
    refused.say(what, null);
    try {
      const answer = await props.ask({ action: what === "end" ? "end_evening" : "drop_film", evening: id });
      took(answer);
      if (answer.done) setCame(answer.text);
      else refused.say(what, answer.text);
      setLeft(CINEMA_AFTER);
    } catch (e) {
      refused.say(what, words(e));
    } finally {
      setDoing(false);
    }
  };

  /** The door is open for an evening, and he can't be asked which. */
  const alone = () => props.door.status?.evening === true && !up();
  const line = (): string => {
    const now = props.status!;
    if (now.state === "stopping") return "It is being switched off.";
    if (!now.on) return "It is off, and nothing of it runs.";
    if (now.state !== "running") return "It is starting.";
    if (alone()) return "An evening is still on there, and he isn't: so it can't be seen to from here. Switch the cinema off to end it.";
    if (!props.online) return "It runs on this PC. He isn't connected, so nothing can be opened there.";
    if (!props.here) return "It runs on this PC, but his brain is on another, which can't reach it.";
    if (!props.enabled) return "It runs on this PC. He doesn't look at Plex, so he has no film to show.";
    if (said()?.there === false) return "It runs on this PC, and he hasn't found it yet.";
    return "It runs on this PC. On Discord, press Watch together beneath a film's card: there you make a film ready, and open the cinema.";
  };
  /** There is something to lose by switching it off. */
  const busy = () => alone() || (said()?.evenings.length ?? 0) > 0 || (said()?.films.length ?? 0) > 0;

  const evening = (id: string) => {
    const one = createMemo((was?: PlexCinema["evenings"][number]) => said()?.evenings.find((e) => e.evening === id) ?? was!);
    return (
      <Show
        when={asks() === id}
        fallback={
          <Row title={one().name} desc={eveningLine(one())}>
            <Act class="btn btn-secondary" can={!doing()} aria-label={`End the evening with ${one().name}`} onClick={() => setAsks(id)}>
              End it…
            </Act>
          </Row>
        }
      >
        <Confirm
          title={`End the evening with ${one().name}?`}
          desc="The film stops for everybody there, and its link leads nowhere any more. What is cut of it is deleted, and Plex's own file stays as it is."
          keep="Let it go on"
          act="End it"
          danger
          onKeep={answered}
          onAct={() => void run("end", id)}
        />
      </Show>
    );
  };
  const film = (id: string) => {
    const one = createMemo((was?: PlexCinema["films"][number]) => said()?.films.find((f) => f.evening === id) ?? was!);
    return (
      <Show
        when={asks() === id}
        fallback={
          <Row title={one().name} desc={filmLine(one())}>
            <Act class="btn btn-secondary" can={!doing()} aria-label={`Delete what is cut of ${one().name}`} onClick={() => setAsks(id)}>
              Delete…
            </Act>
          </Row>
        }
      >
        <Confirm
          title={`Delete what is cut of ${one().name}?`}
          desc="Plex's own file stays as it is. To show it, it is made ready anew."
          keep="Keep it"
          act="Delete it"
          danger
          onKeep={answered}
          onAct={() => void run("drop", id)}
        />
      </Show>
    );
  };

  return (
    <Show when={props.status?.there && (on_() || props.enabled)}>
      <h3 class="part">The cinema</h3>
      <p class="part-desc">It shows a film to those you name, in their own browsers, with the picture and the sound that Plex has.</p>
      <div class="panel" ref={panel} tabindex={-1}>
        <Show
          when={asks() === "off"}
          fallback={
            <Row title="The cinema" desc={line()} alert={on_() ? props.status!.why : null} failed={refused.said("on")}>
              <Toggle ariaLabel="The cinema" on={on_()} onChange={(to) => void (!to && busy() ? setAsks("off") : turn(to))} />
            </Row>
          }
        >
          <Confirm
            title="Switch the cinema off?"
            desc="An evening that is on ends for everybody there, and what is cut of films is deleted. Plex's own files stay as they are."
            keep="Leave it on"
            act="Switch it off"
            danger
            onKeep={answered}
            onAct={() => {
              answered();
              void turn(false);
            }}
          />
        </Show>
        <Show when={on_()}>
          <Show when={up()}>
            <Show when={unsaid()}>{(why) => <Row title="How it goes there" alert={why()} />}</Show>
            <For each={said()?.evenings.map((e) => e.evening)}>{evening}</For>
            <For each={said()?.films.filter((f) => !f.shown).map((f) => f.evening)}>{film}</For>
            <Show when={said()?.last || came() || refused.said("end") || refused.said("drop")}>
              <Row
                title="The last evening"
                desc={said()?.last ? lastEveningLine(said()!.last!) : "There has been none yet."}
                outcome={came()}
                failed={refused.said("end") ?? refused.said("drop")}
              />
            </Show>
          </Show>
          <Amount
            title="What your line sends"
            desc={`In Mbps, as a speed test says of its upload. By it he tells for how many the film goes out as it is. He asks nobody for it himself${props.line === null ? ", so until you say, he doesn't know" : ""}.`}
            unit="Mbps"
            act="cinema.line"
            value={props.line}
            keep={(n) => props.keep("line", n)}
          />
          <Amount
            title="What it may take of the disk"
            desc={`In GB, for the films that are cut. ${props.disk === null ? "You haven't said, so a film is cut wherever 10 GB stay free." : "10 GB stay free, whatever is cut."}`}
            unit="GB"
            act="cinema.disk"
            value={props.disk}
            keep={(n) => props.keep("disk", n)}
          />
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
        </Show>
      </div>
      <Door {...props.door} back={said()?.back ? { address: said()!.back, known: said()!.known } : null} open={props.open} />
    </Show>
  );
}

/** A number the owner says, or none. */
function Amount(props: { title: string; desc: string; unit: string; act: string; value: number | null; keep(value: number | null): Promise<boolean> }): JSX.Element {
  /** What is being typed: null once it is kept. */
  const [typed, setTyped] = createSignal<string | null>(null);
  const kept = () => (props.value === null ? "" : String(props.value));
  const meant = (): number | null | undefined => {
    const now = (typed() ?? kept()).trim();
    if (now === "") return null;
    const n = /^\d{1,6}$/.test(now) ? Number(now) : 0;
    return n >= 1 && n <= MOST ? n : undefined;
  };
  const changed = () => typed() !== null && typed()!.trim() !== kept();
  let field: HTMLInputElement | undefined;
  const save = async (): Promise<void> => {
    const n = meant();
    if (!changed() || n === undefined || !(await props.keep(n))) return;
    setTyped(null);
    field?.focus();
  };
  return (
    <Row title={props.title} desc={props.desc} act={props.act}>
      <div class="row-line">
        <input
          ref={field}
          type="text"
          inputmode="numeric"
          class="field mono amount"
          value={typed() ?? kept()}
          placeholder={props.unit}
          aria-label={`${props.title}, in ${props.unit}`}
          aria-invalid={meant() === undefined || undefined}
          maxLength={6}
          spellcheck={false}
          autocomplete="off"
          onInput={(e) => setTyped(e.currentTarget.value)}
          onKeyDown={(e) => {
            if (e.key !== "Enter") return;
            e.preventDefault();
            void save();
          }}
        />
        <Show when={changed()}>
          <Act class="btn btn-primary" can={meant() !== undefined} onClick={() => void save()}>
            Save
          </Act>
        </Show>
      </div>
    </Row>
  );
}
