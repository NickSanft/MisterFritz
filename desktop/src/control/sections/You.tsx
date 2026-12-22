/**
 * A few of his settings, for a brain Fritz runs (plan 19, I5): the time zone
 * he keeps, where his weather is for, the units, and whether the owner plays
 * Guild Wars 2. The first run has them as a step, and Settings › Brain as
 * rows. Each is kept as it is chosen, and he starts anew to read it; given
 * his brain, a row under them says so, and when he is back (plan 22, R9).
 * A time zone arrowed to on the closed list is kept once the keys rest, on
 * Enter or on leaving it, so he isn't started again for each zone passed.
 *
 * A town is found by its name, with Open-Meteo, whom his brain has the
 * weather from: the shell asks, on a press, and which of the towns it is is
 * the owner's to say.
 */
import { createEffect, createMemo, createSignal, For, on, onCleanup, Show, type JSX } from "solid-js";
import { Segmented, type SegmentedOption } from "../../divora/components/Segmented";
import { Toggle } from "../../divora/components/Toggle";
import type { BrainHost } from "../api";
import { Row } from "../layout";
import type { Choice, Choices, Place, Unit } from "../setup";
import type { SetupStore } from "../setupStore";
import { placeName, zonesByRegion } from "../setupView";
import { hostLines } from "../view";

/** How long the keys rest on the time zone list before the zone is kept. */
export const ZONE_REST_MS = 1500;
/** How long "He's back" stays under the rows. */
export const BACK_MS = 10_000;
/** The keys that move a closed list's choice, a change for each. A zone
 * picked from the opened list (Alt+Down, F4, Space) is none of them: its
 * keys and clicks go to the list, not here, and it is kept at once. */
const MOVES = new Set(["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Home", "End", "PageUp", "PageDown"]);
const moves = (e: KeyboardEvent): boolean =>
  !e.altKey && !e.ctrlKey && !e.metaKey && (MOVES.has(e.key) || (e.key.length === 1 && e.key !== " "));

const UNIT_OPTIONS: SegmentedOption<Unit>[] = [
  { value: "fahrenheit", label: "°F, mph" },
  { value: "celsius", label: "°C, km/h" },
];

export function You(props: {
  setup: SetupStore;
  /** Where a Guild Wars 2 key is given, once they say they play. */
  keyGoes: string;
  /** The brain Fritz runs, for the row saying he is started again with
   * what was chosen; none where something else says how he stands (the
   * first run). */
  host?: BrainHost | null;
}): JSX.Element {
  const { setup } = props;
  /** Why what was chosen on a row isn't so. */
  const [refused, setRefused] = createSignal<{ row: keyof Choices; why: string } | null>(null);
  const why = (row: keyof Choices) => (refused()?.row === row ? refused()!.why : null);
  /** Where his restart for what was chosen here is: sent (not yet
   * answered, so a refusal shows nothing of it), kept (he is to go),
   * under way, or done (he is back). Null before anything is chosen, a
   * while after he is back, and once something else stops him then: it is
   * no restart of this row's. */
  const [restart, setRestart] = createSignal<"sent" | "kept" | "under way" | "done" | null>(null);
  /** Each choice counted: only the newest one's answer moves the row. */
  let chosen = 0;
  let back: ReturnType<typeof setTimeout> | undefined;
  const choose = async (row: keyof Choices, choice: Choice): Promise<boolean> => {
    setRefused(null);
    clearTimeout(back);
    const mine = (chosen += 1);
    const before = restart() === "done" ? null : restart();
    setRestart("sent");
    const no = await setup.choose(choice);
    if (no) setRefused({ row, why: no });
    if (mine === chosen && restart() === "sent") {
      // Refused, nothing was kept, and he isn't started again for it. Kept,
      // he is to go; gone already, or going, the next he is up is the end.
      setRestart(no ? before : props.host?.state === "running" ? "kept" : "under way");
    }
    return no === null;
  };
  createEffect(
    on(
      () => props.host?.state,
      (state) => {
        const now = restart();
        if (now === null || state === undefined) return;
        if (now === "done") {
          if (state !== "running") setRestart(null);
          return;
        }
        if (state !== "running") setRestart("under way");
        else if (now === "under way") {
          setRestart("done");
          back = setTimeout(() => setRestart(null), BACK_MS);
        }
      },
      { defer: true },
    ),
  );
  onCleanup(() => clearTimeout(back));
  const restartLine = (): { title: string; desc: string } | null => {
    const [now, host] = [restart(), props.host];
    if (now === null || now === "sent" || !host?.hosted || host.state === "off") return null;
    if (now === "done") return { title: "He's back", desc: "With what you chose." };
    // Stopped or failed, his own words say so.
    const said = hostLines(host);
    if (said && (host.state === "waiting" || host.state === "failed")) return { title: said.title, desc: said.detail };
    return { title: "Starting his brain again…", desc: "With what you chose. It takes a few seconds." };
  };
  const choices = () => setup.status()?.choices ?? null;

  // ── The time zone ──
  const heres = Intl.DateTimeFormat().resolvedOptions().timeZone;
  const regions = zonesByRegion(Intl.supportedValuesOf("timeZone"));
  /** The one picked, until it is his: a list shows what it was set to. */
  const [zone, setZone] = createSignal<string | null>(null);
  const saved = createMemo(() => choices()?.timeZone ?? "");
  const known = () => saved() === "" || regions.some((r) => r.zones.some((z) => z.name === saved()));
  /** A key on the list may move its choice, a change for each zone passed. */
  let keyed = false;
  let resting: ReturnType<typeof setTimeout> | undefined;
  /** The zone being kept, so it isn't sent twice. */
  let sending: string | null = null;
  const keepZone = async (): Promise<void> => {
    clearTimeout(resting);
    resting = undefined;
    const name = zone();
    if (name === null || name === sending) return;
    // Back to the one he keeps, with none on its way that would change it.
    if (name === saved() && sending === null) {
      setZone(null);
      return;
    }
    sending = name;
    await choose("timeZone", { timeZone: name || null });
    if (sending === name) sending = null;
    if (zone() === name) setZone(null);
  };
  /** A pick with the mouse is kept at once; one by the keys once they rest. */
  const pickZone = (name: string): void => {
    setZone(name);
    clearTimeout(resting);
    if (!keyed) void keepZone();
    else resting = setTimeout(() => void keepZone(), ZONE_REST_MS);
    keyed = false;
  };
  // The rows gone while the keys rested (his brain left to the owner, say):
  // what was arrowed to is kept. Closing Settings only hides it, and the
  // list's blur keeps it then.
  onCleanup(() => void (resting !== undefined && keepZone()));

  // ── The weather ──
  const place = createMemo(() => choices()?.place ?? null);
  const [changing, setChanging] = createSignal(false);
  const [town, setTown] = createSignal("");
  const [finding, setFinding] = createSignal(false);
  const [found, setFound] = createSignal<Place[] | null>(null);
  let field: HTMLInputElement | undefined;
  let change: HTMLButtonElement | undefined;
  let asker: HTMLDivElement | undefined;
  let towns: HTMLDivElement | undefined;
  /** Each look for a town, and each letter typed since, counted: an answer
   * from before either is old. */
  let looks = 0;
  const forget = (): void => {
    looks += 1;
    setFinding(false);
    setFound(null);
    if (why("place")) setRefused(null);
  };
  const findable = () => town().trim().length >= 2;
  const find = async (): Promise<void> => {
    if (!findable() || finding()) return;
    forget();
    const mine = looks;
    setFinding(true);
    const said = await setup.findPlace(town().trim());
    if (mine !== looks) return;
    setFinding(false);
    if ("failed" in said) setRefused({ row: "place", why: said.failed.say });
    else if (said.places.length === 0) {
      setRefused({ row: "place", why: "No town by that name was found. Try its name by itself, or its postcode." });
    } else {
      setFound(said.places);
      // To the towns, for whoever is waiting for them, and not to a button:
      // an Enter too many would press it.
      if (asker?.contains(document.activeElement)) towns?.focus();
    }
  };
  const settle = (next: boolean, focus = true): void => {
    forget();
    setTown("");
    setChanging(next);
    if (focus) (next || !place() ? field : change)?.focus();
  };
  const pick = async (p: Place | null): Promise<void> => {
    const from = document.activeElement;
    // Its button goes, and the focus with it, unless that has moved on.
    if (await choose("place", { place: p } as Choice)) settle(false, [from, document.body].includes(document.activeElement));
  };
  const weatherLine = () => {
    if (finding()) return "Asking Open-Meteo where that is…";
    if (found()) return "Which of these is it? If it is none of them, add its state or country after a comma.";
    if (place() && !changing()) return `For ${placeName(place()!)}.`;
    const now = place() ? "" : "He shows none yet. ";
    return `${now}Type the town it is for. Open-Meteo, a free weather service, is asked where that is, and for the weather there.`;
  };

  return (
    <div class="panel">
      <Show when={choices()} fallback={<Row title="His settings" desc="Reading them…" alert={setup.unread()} />}>
        {(his) => (
          <>
            <Row title="Time zone" desc="What his clock shows, and what new schedules are made in." alert={why("timeZone")}>
              <select
                class="field zone"
                aria-label="Time zone"
                value={zone() ?? saved()}
                onPointerDown={() => (keyed = false)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void keepZone();
                  else if (e.key === "Escape" && resting !== undefined) {
                    // Back to the one he keeps, before it was kept.
                    e.preventDefault();
                    clearTimeout(resting);
                    resting = undefined;
                    setZone(null);
                  } else keyed = moves(e);
                }}
                onBlur={() => void keepZone()}
                onChange={(e) => pickZone(e.currentTarget.value)}
              >
                <option value="">This PC's ({heres})</option>
                <Show when={!known()}>
                  <option value={saved()}>{saved()}</option>
                </Show>
                <For each={regions}>
                  {(r) => (
                    <optgroup label={r.region}>
                      <For each={r.zones}>{(z) => <option value={z.name}>{z.label}</option>}</For>
                    </optgroup>
                  )}
                </For>
              </select>
            </Row>
            <Row title="His weather" desc={weatherLine()} alert={why("place")}>
              <Show
                when={place() && !changing()}
                fallback={
                  <div ref={asker} class="row-line">
                    <input
                      ref={field}
                      type="text"
                      class="field town"
                      value={town()}
                      placeholder="A town"
                      aria-label="The town his weather is for"
                      maxLength={100}
                      spellcheck={false}
                      autocomplete="off"
                      onInput={(e) => {
                        forget();
                        setTown(e.currentTarget.value);
                      }}
                      onKeyDown={(e) => {
                        if (e.key !== "Enter") return;
                        e.preventDefault();
                        void find();
                      }}
                    />
                    <button
                      type="button"
                      class="btn btn-secondary"
                      disabled={!findable()}
                      aria-busy={finding() || undefined}
                      onClick={() => void find()}
                    >
                      Find
                    </button>
                    <Show when={place()}>
                      <button type="button" class="btn btn-ghost" onClick={() => settle(false)}>
                        Keep it
                      </button>
                    </Show>
                  </div>
                }
              >
                <div class="row-line">
                  <button ref={change} type="button" class="btn btn-secondary" onClick={() => settle(true)}>
                    Change
                  </button>
                  <button type="button" class="btn btn-secondary" onClick={() => void pick(null)}>
                    No weather
                  </button>
                </div>
              </Show>
            </Row>
            <div ref={towns} class="towns" role="group" tabIndex={-1} aria-label={found() ? "Which town is it?" : undefined}>
              <For each={found() ?? []}>
                {(p) => (
                  <Row title={p.name}>
                    <button type="button" class="btn btn-secondary" aria-label={`This one: ${p.name}`} onClick={() => void pick(p)}>
                      This one
                    </button>
                  </Row>
                )}
              </For>
            </div>
            <Row title="Units" desc="For his weather, and its wind." alert={why("unit")}>
              <Segmented
                ariaLabel="Units"
                options={UNIT_OPTIONS}
                value={his().unit ?? ("" as Unit)}
                onChange={(unit) => void choose("unit", { unit })}
              />
            </Row>
            <Row
              id="brain-gw2"
              title="You play Guild Wars 2"
              desc={`He can look at your account when you ask about it, with a key you make. ${props.keyGoes}`}
              alert={why("gw2")}
            >
              <Toggle ariaLabel="You play Guild Wars 2" on={his().gw2} onChange={(gw2) => void choose("gw2", { gw2 })} />
            </Row>
            {/* Always there, so its first words are read out too. */}
            <div class="row-said" aria-live="polite">
              <Show when={restartLine()}>{(line) => <Row title={line().title} desc={line().desc} />}</Show>
            </div>
          </>
        )}
      </Show>
    </div>
  );
}
