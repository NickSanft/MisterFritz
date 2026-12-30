/**
 * The cinema's page (plan 29, C23), for somebody whom the door has let in:
 * the evening's film and nothing else. It joins inStep.ts, which keeps the
 * player with the others, and projector.ts, which has the film come.
 *
 * Whoever holds the film presses play for everybody. Anybody else's button
 * stops it for themselves, and has them back where the others are.
 */
import { For, Show, createEffect, createSignal, onCleanup, onMount, type JSX } from "solid-js";
import { PlateMarks } from "../shared/Plate";
import { Icon } from "./Icon";
import { type Bye, type Film, InStep, RoomClock, type Hears as LineHears, type Line } from "./inStep";
import type { Hears as FilmHears, Projector, Showing } from "./projector";
import { BYES, called, clock as time, lobby, state, unplayable, who } from "./words";

/** What it is joined to; the tests have others. */
export interface Kit {
  line(clock: RoomClock, hears: LineHears): Pick<Line, "say" | "look" | "close">;
  film(video: HTMLVideoElement, where: () => number, hears: FilmHears): Pick<Projector, "choose" | "hear" | "read" | "close">;
  /** Whether the cinema still knows them: null where it doesn't answer. */
  known(): Promise<boolean | null>;
  /** The evening's address again: this page, or its door. */
  anew(): void;
}

const NOTHING: Showing = { pictures: [], picture: "", chosen: "", sounds: [], sound: "", words: [], written: "", trouble: "" };
const TICK_MS = 250;
/** The buttons go once nobody has moved for so long. */
const IDLE_MS = 3000;
/** Every jump is everybody's: of many in a row, as from a key that is held
 * down, the first is said at once and then the last, once no other follows for
 * so long. */
const SEEKS_MS = 400;
/** What they aimed at is shown until the film is there, or for so long. */
const AIM_MS = 2500;
const STEP = 10;
const LOUDNESS = "cinema.loudness";
/** So many pixels the buttons take, and a line of subtitles of a player's
 * smaller side: a twentieth, and some air. */
const ROW = 84;
const LINE = 0.06;

function kept(): number {
  try {
    const said = Number(localStorage.getItem(LOUDNESS) ?? 1);
    return said >= 0 && said <= 1 ? said : 1;
  } catch {
    return 1;
  }
}

export function Page(props: { title: string; poster?: string; kit: Kit }): JSX.Element {
  const [pictured, setPictured] = createSignal(true);
  const [film, setFilm] = createSignal<Film | null>(null);
  const [bye, setBye] = createSignal<Bye | null>(null);
  const [lost, setLost] = createSignal(0);
  const [joined, setJoined] = createSignal(false);
  const [showing, setShowing] = createSignal(NOTHING);
  const [enough, setEnough] = createSignal(false);
  const [now, setNow] = createSignal({ where: 0, out: false, waits: false, early: false });
  const [aim, setAim] = createSignal<number | null>(null);
  const [loudness, setLoudness] = createSignal(kept());
  const [muted, setMuted] = createSignal(false);
  const [deaf, setDeaf] = createSignal(false);
  const [choosing, setChoosing] = createSignal(false);
  const [large, setLarge] = createSignal(false);
  const [idle, setIdle] = createSignal(false);
  let house!: HTMLDivElement;
  let video!: HTMLVideoElement;
  let main: HTMLButtonElement | undefined;
  let slider: HTMLInputElement | undefined;
  let step: InStep | null = null;
  let projector: ReturnType<Kit["film"]> | null = null;
  let waited = 0;
  let sought = -Infinity;
  let saying: ReturnType<typeof setTimeout> | undefined;
  let aiming: ReturnType<typeof setTimeout> | undefined;
  let asleep = false;

  const room = new RoomClock();
  const line = props.kit.line(room, {
    film(is) {
      if (is.place !== film()?.place && saying === undefined) setAim(null);
      setLost(0);
      setFilm(is);
      step?.film(is);
      look();
    },
    open() {
      setLost(0);
      step?.open();
    },
    lost(tries) {
      setLost(tries);
      if (tries >= 3) void ask(() => {});
    },
    bye(why) {
      leave();
      setBye(why);
    },
  });

  /** Where the film is for everybody. */
  const where = (): number => {
    const [is, at] = [film(), room.now()];
    if (!is) return 0;
    const ran = is.since === null || at === null ? 0 : Math.max(0, at - is.since);
    return Math.min(is.lasts, is.at + ran);
  };
  const runs = () => film()?.since != null && !now().out;
  const says = () => state({
    film: film(), lost: lost(), trouble: enough() ? "enough" : showing().trouble, ...now(),
  });

  /** Somebody the cinema doesn't know any more is shown its door. */
  async function ask(stillKnown: () => void): Promise<void> {
    const known = await props.kit.known();
    if (known === false) props.kit.anew();
    else if (known) stillKnown();
  }

  function look(): void {
    // A jump has it fetch for a moment, which nobody has to be told.
    waited = film()?.since != null && (video.seeking || video.readyState < 3) ? waited + 1 : 0;
    setNow({ where: where(), out: !!step?.out, waits: waited > 2, early: !!step?.early });
  }

  // ── What they press ──────────────────────────────────────────────────────

  function join(): void {
    // Safari has a player make a sound only once a click has begun it.
    video.play()?.catch(() => {});
    video.pause();
    setJoined(true);
    main?.focus();
  }

  function leave(): void {
    clearTimeout(saying);
    clearTimeout(aiming);
    step?.close();
    projector?.close();
    step = projector = null;
    line.close();
    if (document.fullscreenElement) void document.exitFullscreen();
  }

  function press(): void {
    const is = film();
    if (!is || !step) return;
    if (step.out) step.back();
    else if (is.holds) line.say({ do: is.plays ? "pause" : "play" });
    else if (runs()) step.stop();
    look();
  }

  function seek(at: number): void {
    const is = film();
    if (!is?.holds || !is.lasts) return;
    const to = Math.min(is.lasts, Math.max(0, at));
    const say = () => {
      saying = undefined;
      // Where nobody hears of it, nobody jumps.
      if (!line.say({ do: "seek", at: to })) setAim(null);
    };
    takeAim(to);
    const last = sought;
    sought = performance.now();
    clearTimeout(saying);
    saying = undefined;
    if (sought - last > SEEKS_MS) say();
    else saying = setTimeout(say, SEEKS_MS);
  }

  /** Shown as where the film is, for the while. A slider that is held is
   * waited for. */
  function takeAim(at: number): void {
    setAim(at);
    clearTimeout(aiming);
    const over = () => {
      if (slider?.matches(":active")) aiming = setTimeout(over, AIM_MS);
      else setAim(null);
    };
    aiming = setTimeout(over, AIM_MS);
  }

  function loud(to: number): void {
    setLoudness(to);
    setMuted(false);
    try {
      localStorage.setItem(LOUDNESS, String(to));
    } catch {
      // It is asked for again next time.
    }
  }

  function enlarge(): void {
    const phones = video as HTMLVideoElement & { webkitEnterFullscreen?(): void };
    if (document.fullscreenElement) void document.exitFullscreen();
    else if (house.requestFullscreen) void house.requestFullscreen().catch(() => {});
    else phones.webkitEnterFullscreen?.();
  }

  function key(event: KeyboardEvent): void {
    if (!joined() || event.ctrlKey || event.metaKey || event.altKey) return;
    const on = event.target as Element;
    const arrow = event.key.startsWith("Arrow");
    // A list, a slider and a button have their own use for these.
    if (on.closest?.(`select${arrow ? ", input[type=range]" : ""}${event.key === " " ? ", button, a, input[type=checkbox]" : ""}`)) return;
    const does: Record<string, () => void> = {
      " ": press, k: press, f: enlarge, m: () => setMuted(!muted()),
      ArrowLeft: () => seek((aim() ?? where()) - STEP), ArrowRight: () => seek((aim() ?? where()) + STEP),
      ArrowUp: () => loud(Math.min(1, loudness() + 0.1)), ArrowDown: () => loud(Math.max(0, loudness() - 0.1)),
      Escape: () => setChoosing(false),
    };
    const act = does[event.key];
    if (!act) return;
    event.preventDefault();
    stir();
    if (arrow || !event.repeat) act();
  }

  /** A finger that only has the buttons come back presses none of them. */
  function touched(event: PointerEvent): void {
    asleep = event.pointerType === "touch" && joined() && !buttons();
    stir();
  }
  function clicked(event: MouseEvent): void {
    if (!asleep) return;
    asleep = false;
    event.stopPropagation();
    event.preventDefault();
  }

  let still: ReturnType<typeof setTimeout> | undefined;
  function stir(): void {
    setIdle(false);
    clearTimeout(still);
    still = setTimeout(() => setIdle(true), IDLE_MS);
  }

  // ── The player ───────────────────────────────────────────────────────────

  onMount(() => {
    video.volume = 0.5;
    setDeaf(video.volume !== 0.5);              // an iPhone's own buttons say how loud
    createEffect(() => (video.volume = loudness()));
    createEffect(() => (video.muted = muted()));
    // Its own buttons in full screen on an iPhone, or on a locked phone.
    video.addEventListener("play", () => {
      if (step?.out) step.back();
    });
    const ticking = setInterval(look, TICK_MS);
    const larger = () => setLarge(!!document.fullscreenElement);
    const woken = () => {
      if (document.visibilityState !== "visible") return;
      line.look();
      step?.look();
    };
    house.addEventListener("click", clicked, true);
    video.textTracks?.addEventListener("addtrack", ({ track }) => track?.addEventListener("cuechange", lift));
    createEffect(lift);
    document.addEventListener("fullscreenchange", larger);
    document.addEventListener("visibilitychange", woken);
    window.addEventListener("online", woken);
    window.addEventListener("keydown", key);
    for (const act of ["play", "pause"] as const) {
      navigator.mediaSession?.setActionHandler(act, () => {
        if ((act === "pause") === runs()) press();
      });
    }
    onCleanup(() => {
      clearInterval(ticking);
      clearTimeout(still);
      document.removeEventListener("fullscreenchange", larger);
      document.removeEventListener("visibilitychange", woken);
      window.removeEventListener("online", woken);
      window.removeEventListener("keydown", key);
      leave();
    });
  });

  createEffect(() => {
    const is = film();
    if (!joined() || !is?.lasts || projector || enough() || bye()) return;
    if (navigator.mediaSession && "MediaMetadata" in window) navigator.mediaSession.metadata = new MediaMetadata({ title: props.title });
    projector = props.kit.film(video, where, {
      changed: setShowing,
      refused: () => void ask(() => {
        // Nobody waits for them any more.
        step?.close();
        projector?.close();
        step = null;
        line.say({ is: "out" });
        setEnough(true);
      }),
    });
    step = new InStep(video, room, (what) => line.say(what));
    step.film(is);
    stir();
  });

  // ── What it looks like ───────────────────────────────────────────────────

  const buttons = () => !idle() || !runs() || choosing() || says() !== "";
  /** What is read stands above the buttons, unless the film has a place for it. */
  const lifted = new WeakSet<TextTrackCue>();
  function lift(): void {
    const below = buttons() ? Math.ceil(ROW / (LINE * Math.min(video.clientWidth, video.clientHeight) || ROW)) : 0;
    for (const track of video.textTracks ?? []) {
      for (const cue of (track.activeCues ?? []) as Iterable<VTTCue>) {
        if (cue.line !== "auto" && !lifted.has(cue)) continue;
        lifted.add(cue);
        const to = below ? -below - cue.text.split("\n").length : "auto";
        if (cue.line !== to) cue.line = to;
      }
    }
  }
  const at = () => aim() ?? now().where;
  const mainly = () => (now().out ? "Back to the film" : film()?.holds ? (film()?.plays ? "Stop for everybody" : "Play for everybody") : "Stop for me");
  const unplayed = () => showing().pictures.find((one) => one.name === "original" && !one.plays);

  return (
    <div ref={house} class="house" classList={{ still: joined() && !buttons() }} onPointerMove={stir} onPointerDown={touched}>
      <video ref={video} playsinline preload="auto" onClick={() => setChoosing(false)} />

      <Show when={bye()}>
        {(why) => (
          <main class="card plate">
            <PlateMarks />
            <p class="over">{BYES[why()].said}</p>
            <Show when={BYES[why()].do}>
              {(does) => <button class="join" onClick={() => props.kit.anew()}>{does()}</button>}
            </Show>
          </main>
        )}
      </Show>

      <Show when={!joined() && !bye()}>
        <main class="card plate">
          <PlateMarks />
          <Show when={pictured() && props.poster}>
            <img class="poster" src={props.poster} alt="" onError={() => setPictured(false)} />
          </Show>
          <h1>{props.title}</h1>
          <p role="status">{lost() >= 3 ? says() : lobby(film(), now().where)}</p>
          <Show when={film()}>{(is) => <p class="who">{who(is())}</p>}</Show>
          <button class="join" disabled={!film()} onClick={join}>Join the film</button>
        </main>
      </Show>

      <Show when={joined() && !bye()}>
        <header>
          <h1>{props.title}</h1>
          <Show when={film()}>{(is) => <p class="who">{who(is())}</p>}</Show>
        </header>
        <p class="state" classList={{ aside: runs() && !now().waits }} role="status"><Show when={says()}><span>{says()}</span></Show></p>
        <Show when={now().out}>
          <button class="join back" onClick={press}>Back to the film</button>
        </Show>

        <Show when={choosing()}>
          <section class="choices" aria-label="Picture and sound">
            <Show when={showing().pictures.length}>
              <label>
                Picture
                <select value={showing().chosen} onChange={(e) => projector?.choose(e.currentTarget.value)}>
                  <option value="">The best that goes</option>
                  <For each={showing().pictures}>
                    {(one) => <option value={one.name} disabled={!one.plays} selected={one.name === showing().chosen}>{called(one)}</option>}
                  </For>
                </select>
              </label>
              <Show when={showing().pictures.find((one) => one.name === showing().picture)}>
                {(one) => <p class="now">On now: {called(one())}</p>}
              </Show>
              <Show when={unplayed()}>
                <p class="now">{unplayable(navigator.userAgent)}</p>
              </Show>
            </Show>
            <Show when={showing().sounds.length > 1}>
              <label>
                Sound
                <select onChange={(e) => projector?.hear(e.currentTarget.value)}>
                  <For each={showing().sounds}>{(one) => <option selected={one === showing().sound}>{one}</option>}</For>
                </select>
              </label>
            </Show>
            <Show when={showing().words.length}>
              <label>
                Subtitles
                <select onChange={(e) => projector?.read(e.currentTarget.value)}>
                  <option value="">None</option>
                  <For each={showing().words}>{(one) => <option value={one} selected={one === showing().written}>{one}</option>}</For>
                </select>
              </label>
            </Show>
            <Show when={film()?.host}>
              <label class="tick">
                <input type="checkbox" checked={film()!.anyone} onChange={(e) => line.say({ do: "anyone", on: e.currentTarget.checked })} />
                Everybody may play, stop and jump
              </label>
              <label class="tick">
                <input type="checkbox" checked={film()!.wait} onChange={(e) => line.say({ do: "wait", on: e.currentTarget.checked })} />
                Wait for whoever falls behind
              </label>
            </Show>
          </section>
        </Show>

        <footer>
          <input
            ref={slider} class="line" type="range" min="0" max={film()?.lasts || 1} step="1" value={at()} disabled={!film()?.holds || !film()?.lasts}
            aria-label="Where the film is" aria-valuetext={`${time(at())} of ${time(film()?.lasts ?? 0)}`}
            style={{ "--seen": `${(100 * at()) / (film()?.lasts || 1)}%` }}
            onInput={(e) => takeAim(e.currentTarget.valueAsNumber)} onChange={(e) => seek(e.currentTarget.valueAsNumber)}
          />
          <div class="row">
            <button ref={main} title={mainly()} aria-label={mainly()} disabled={!film()?.lasts || enough() || (!film()?.holds && !runs() && !now().out)} onClick={press}>
              <Icon is={runs() || (film()?.plays && !now().out) ? "pause" : "play"} />
            </button>
            <Show when={film()?.holds}>
              <button title="Back 10 seconds" aria-label="Back 10 seconds" onClick={() => seek(at() - STEP)}><Icon is="back" /></button>
              <button title="On 10 seconds" aria-label="On 10 seconds" onClick={() => seek(at() + STEP)}><Icon is="on" /></button>
            </Show>
            <span class="time">{time(at())} <i>/ {time(film()?.lasts ?? 0)}</i></span>
            <span class="gap" />
            <button title={muted() ? "Sound on" : "Sound off"} aria-label="Sound off" aria-pressed={muted()} onClick={() => setMuted(!muted())}>
              <Icon is={muted() || !loudness() ? "quiet" : "loud"} />
            </button>
            <Show when={!deaf()}>
              <input
                class="loud" type="range" min="0" max="1" step="0.05" value={muted() ? 0 : loudness()} aria-label="How loud"
                style={{ "--seen": `${100 * (muted() ? 0 : loudness())}%` }} onInput={(e) => loud(e.currentTarget.valueAsNumber)}
              />
            </Show>
            <button title="Picture and sound" aria-label="Picture and sound" aria-expanded={choosing()} onClick={() => setChoosing(!choosing())}>
              <Icon is="choose" />
            </button>
            <button title={large() ? "Leave full screen" : "Full screen"} aria-label={large() ? "Leave full screen" : "Full screen"} onClick={enlarge}>
              <Icon is={large() ? "small" : "large"} />
            </button>
          </div>
        </footer>
      </Show>
    </div>
  );
}
