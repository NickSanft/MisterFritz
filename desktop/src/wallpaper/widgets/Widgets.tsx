/**
 * The widgets on the primary monitor's study scene (plan 14, PR 13): the
 * brain's clock, weather and his desk, and (PR 17) the owner's agenda and
 * inbox, which the brain feeds only to the owner's desks with Google on;
 * each a card like an engraved plate (plan 28, F8; the owner's call): a panel
 * in the mood's surface with a double edge in his gold, its corners cut back
 * and a mark in each, a title in the display face (used nowhere else), times
 * and figures in the data monospace. Each is drawn large where it has the
 * room, else small, with the same facts (measure.ts's `largeOnes`). Still: nothing here animates or takes
 * input (the icons above it get every click); a card's words change when
 * the brain's do, and once a minute with the time: the clock's, the
 * agenda's (an event left off once it has ended), and how old the others
 * are (his note a new one for an hour). A card is drawn once its widget has said
 * something, and explains itself in words, never by fading (plan 22, R25):
 * the agenda and the inbox say when they were last heard while they aren't
 * fresh ("as of 10:20 PM"; the weather and his desk always say when theirs
 * is from, and the clock keeps time by itself), and while he is without his
 * brain one card, his desk's, says so. The owner may hide any of them, and
 * have the three that hold their own words say less (plan 28, F9).
 */
import { For, Show, createMemo, mergeProps, onCleanup, type JSX } from "solid-js";
import { isWidgetPayload, type WeatherPayload, type WidgetPayloads } from "../../shared/protocol";
import { Sigil } from "../../divora/sigils/Sigil";
import { skyOf } from "../../shared/weather";
import type { Cards } from "../../shared/settings";
import type { Screen } from "../screen";
import { WIDGETS, cssPlace, firstPlaces, placeOf, type Place, type WidgetName } from "./layout";
import { ARC, RULER, arcOf, rulerOf, type Arc, type Ruler } from "./day";
import { CURVE, curveOf, outlookText, type Curve, type Label } from "./forecast";
import { EXCHANGE, NOTE, WEATHER, eventKey, mailKeys, type Ink } from "./ink";
import { AWAY_PX, LARGE_PX, USUAL_PX, held, largeOnes } from "./measure";
import {
  agendaText, asOfText, awayText, clockText, deskEmptyText, deskNoteText, deskText, inboxText, weatherText, type ClockFormat,
} from "./text";
import "./widgets.css";

/** A widget's newest payload, and when it came by the page's clock (ms). */
export interface Heard {
  payload: unknown;
  at: number;
}

export interface WidgetsProps {
  screen: Screen | null;
  saved: Partial<Record<WidgetName, Place>>;
  /** Which are drawn, and how much some of them say (Settings › Layout). */
  cards: Cards;
  heard: Partial<Record<WidgetName, Heard>>;
  /** Which hold still: heard within their time, and he isn't without his
   * brain (`away`). */
  lit: Partial<Record<WidgetName, boolean>>;
  /** He has been without his brain for a while (adrift.ts). */
  away: boolean;
  /** The key that opens Ask Fritz, as the shell holds it; null for none. */
  askKey: string | null;
  /** The page's clock when the clock card (and the agenda's) was last
   * brought up to date. */
  tick: number;
  dpr: number;
  /** How much larger the cards are (Text size). */
  text: number;
  height: number;
  /** How the owner writes the time. */
  format: ClockFormat;
  /** The places the cards' sizes go by, large or small, where those aren't
   * `saved`: Settings' copy, with a card on its way. */
  settled?: Partial<Record<WidgetName, Place>>;
  /** What is new on them, and how dry its mark is (mount.tsx keeps the
   * time); none in Settings' copy. */
  ink?: Ink;
  /** Told of each card as it is drawn, and with null as it goes, so its
   * size can be measured for Settings › Layout. */
  cardAt?: (name: WidgetName, card: HTMLElement | null) => void;
}

/** What a card goes by: the page's, and whether it is drawn large. */
interface CardProps extends WidgetsProps {
  large: ReadonlySet<WidgetName>;
}

/** `name`'s payload, when it has one the protocol says is its. */
function payloadOf<K extends WidgetName>(props: WidgetsProps, name: K): WidgetPayloads[K] | null {
  const h = props.heard[name];
  return h && isWidgetPayload(name, h.payload) ? h.payload : null;
}

/** Now by the brain's clock, kept since its last word (as the clock card
 * keeps it), in milliseconds; null before it has spoken. */
function brainNow(w: WidgetsProps): number | null {
  const p = payloadOf(w, "clock");
  const h = w.heard.clock;
  if (!p || !h) return null;
  const at = Date.parse(p.now);
  return Number.isFinite(at) ? at + Math.max(0, w.tick - h.at) : null;
}

/** When `at` by the page's clock was by the brain's, in milliseconds;
 * null before the clock has spoken. */
function brainAt(w: WidgetsProps, at: number): number | null {
  const p = payloadOf(w, "clock");
  const h = w.heard.clock;
  if (!p || !h) return null;
  const now = Date.parse(p.now);
  return Number.isFinite(now) ? now + (at - h.at) : null;
}

const zoneOf = (w: WidgetsProps): string | undefined => payloadOf(w, "clock")?.zone;

/** "as of 10:20 PM", when `name` was read from Google, while it isn't
 * fresh; null while it is. The brain says when, since one it kept through
 * a look that failed comes again as new; by an older brain, which doesn't,
 * when it was last heard, once the clock has spoken. */
function asOf(w: WidgetsProps, name: "agenda" | "inbox"): string | null {
  const h = w.heard[name];
  if (!h || w.lit[name] === true) return null;
  const read = Date.parse(payloadOf(w, name)?.read_at ?? "");
  const at = Number.isFinite(read) ? read : brainAt(w, h.at);
  return at === null ? null : asOfText(at, brainNow(w), w.format, zoneOf(w));
}

/** The cards in the order one is chosen to say he is without his brain:
 * his desk, else the first drawn. */
const AWAY_ON: readonly WidgetName[] = ["desk", ...WIDGETS.filter((n) => n !== "desk")];

/** What `name`'s card says of his being without his brain: words on one
 * card, null on the rest and while he has it. Since the last word of any
 * widget, which the clock's makes a minute old at most as the link goes. */
function awayOn(w: WidgetsProps, name: WidgetName): string | null {
  if (!w.away || AWAY_ON.find((n) => w.cards[n] && payloadOf(w, n) !== null) !== name) return null;
  const last = Math.max(...WIDGETS.map((n) => w.heard[n]?.at ?? Number.NEGATIVE_INFINITY));
  return awayText(brainAt(w, last), brainNow(w), w.format, zoneOf(w));
}

/** Where each card sits on the screen, those of `saved` where they were
 * put. */
function placesOf(w: WidgetsProps, saved: WidgetsProps["saved"]): Record<WidgetName, Place> {
  const { work, icons } = w.screen!;
  const first = firstPlaces(work, icons, w.dpr, w.height, w.text, w.cards.spread);
  return Object.fromEntries(WIDGETS.map((n) => [n, placeOf(n, saved, first)])) as Record<WidgetName, Place>;
}

const same = <T,>(a: ReadonlySet<T>, b: ReadonlySet<T>): boolean => a.size === b.size && [...a].every((x) => b.has(x));
const NONE: ReadonlySet<WidgetName> = new Set();

/** The marks in a card's corners: a small lozenge in each. */
const CORNERS = [["0", "0"], ["100%", "0"], ["0", "100%"], ["100%", "100%"]] as const;
const Marks = (): JSX.Element => (
  <svg class="plate-marks" aria-hidden="true">
    <For each={CORNERS}>
      {([x, y]) => (
        <svg x={x} y={y} overflow="visible">
          <path d="M0 -3 L3 0 L0 3 L-3 0 Z" />
        </svg>
      )}
    </For>
  </svg>
);

/** The mark beside a fact that is new, in the card's margin: whole, then an
 * outline, then gone. It takes no room in the line it is put before. */
const New = (props: { widgets: WidgetsProps; fact: string }): JSX.Element => (
  <Show when={props.widgets.ink?.get(props.fact)}>{(dry) => <i class="ink" classList={{ drying: dry() === "drying" }} aria-hidden="true" />}</Show>
);

/** How much taller than it is kept on the screen by `name`'s card is while it
 * says he is without his brain. His desk's sizes have the line in them, and a
 * large card with a drawing gives that up for it. */
function moreOf(w: CardProps, name: WidgetName): number {
  if (name === "desk" || awayOn(w, name) === null) return 0;
  if (!w.large.has(name)) return AWAY_PX;
  return name === "inbox" ? LARGE_PX.inbox.height - USUAL_PX.inbox.height + AWAY_PX : 0;
}

/** Where `name`'s card is drawn: CSS pixels from the page's corner, and its
 * whole scale. */
function drawnAt(w: CardProps, name: WidgetName) {
  const { work } = w.screen!;
  return cssPlace(held(name, placesOf(w, w.saved)[name], work, w.dpr, w.height, w.text, moreOf(w, name)), work, w.dpr, w.height, w.text);
}

function Card(props: { name: WidgetName; widgets: CardProps; children: JSX.Element }): JSX.Element {
  const at = () => drawnAt(props.widgets, props.name);
  onCleanup(() => props.widgets.cardAt?.(props.name, null));
  return (
    <div
      ref={(card) => props.widgets.cardAt?.(props.name, card)}
      class="widget"
      classList={{ large: props.widgets.large.has(props.name) }}
      data-widget={props.name}
      style={{ left: `${at().left}px`, top: `${at().top}px`, transform: `scale(${at().scale})` }}
    >
      <Marks />
      {props.children}
      <Show when={awayOn(props.widgets, props.name)}>{(away) => <div class="widget-small widget-away">{away()}</div>}</Show>
    </div>
  );
}

/** A drawing's words, each at its place on it. */
const Labels = (props: { of: readonly Label[]; class: string }): JSX.Element => (
  <For each={props.of}>
    {(l) => (
      <text class={props.class} x={l.x} y={l.y} text-anchor={l.anchor}>
        {l.text}
      </text>
    )}
  </For>
);

/** The day: how long the sun is up, where it is, and the moon. */
const Day = (props: { arc: Arc }): JSX.Element => (
  <svg class="drawing clock-day" width={ARC.width} height={ARC.height} aria-hidden="true">
    <path class="drawing-rule" d={`M0 ${ARC.horizon}H${ARC.width}`} />
    <path class="day-arc" d={props.arc.path} />
    <For each={props.arc.marks}>{(x) => <path class="day-arc" d={`M${x} ${ARC.horizon - 4}V${ARC.horizon + 4}`} />}</For>
    <circle class="day-sun" classList={{ up: props.arc.sun.up }} cx={props.arc.sun.x} cy={props.arc.sun.y} r={props.arc.sun.up ? 4.5 : 3.5} />
    <Labels of={props.arc.times} class="drawing-hour" />
    <g transform={`translate(${ARC.moon.x} ${ARC.moon.y})${props.arc.moon.south ? " rotate(180)" : ""}`}>
      <circle class="day-moon" r={ARC.moon.r} />
      <path class="day-moonlight" d={props.arc.moon.path} />
    </g>
  </svg>
);

function Clock(props: { widgets: CardProps }): JSX.Element {
  const large = () => props.widgets.large.has("clock");
  const text = () => {
    const p = payloadOf(props.widgets, "clock");
    const h = props.widgets.heard.clock;
    return p && h ? clockText(p, props.widgets.tick - h.at, props.widgets.format, large()) : null;
  };
  const arc = () => {
    const [p, now] = [payloadOf(props.widgets, "clock"), brainNow(props.widgets)];
    return large() && p && now !== null ? arcOf(p, payloadOf(props.widgets, "weather"), now, props.widgets.format) : null;
  };
  return (
    <Show when={text()}>
      {(t) => (
        <Card name="clock" widgets={props.widgets}>
          <div class="clock-time mono">
            <For each={t().face}>
              {(f, i) => (
                <>
                  {i() > 0 && " "}
                  <span classList={{ "clock-half": f.small }}>{f.text}</span>
                </>
              )}
            </For>
          </div>
          <div class="clock-date">
            <Sigil name="clock" size={16} />
            {t().date}
          </div>
          <Show when={awayOn(props.widgets, "clock") === null && arc()}>{(a) => <Day arc={a()} />}</Show>
        </Card>
      )}
    </Show>
  );
}

/** The next twelve hours: how warm, and the chance of rain where there is
 * some. */
const Hours = (props: { curve: Curve }): JSX.Element => (
  <svg class="drawing weather-hours" width={CURVE.width} height={CURVE.height} aria-hidden="true">
    <For each={props.curve.bars}>{(b) => <rect class="weather-bar" x={b.x} y={b.y} width={b.width} height={b.height} rx="1.5" />}</For>
    <path class="weather-line" d={props.curve.path} />
    <circle class="weather-dot" cx={props.curve.now.x} cy={props.curve.now.y} r="3.2" />
    <Labels of={props.curve.marks} class="drawing-figure" />
    <Labels of={props.curve.hours} class="drawing-hour" />
  </svg>
);

function Weather(props: { widgets: CardProps }): JSX.Element {
  const large = () => props.widgets.large.has("weather");
  const payload = () => payloadOf(props.widgets, "weather");
  const said = <T,>(how: (p: WeatherPayload, now: number | null, fmt: ClockFormat, zone?: string) => T): T | null => {
    const p = payload();
    return p ? how(p, brainNow(props.widgets), props.widgets.format, zoneOf(props.widgets)) : null;
  };
  const text = () => said((p, now, fmt, zone) => weatherText(p, fmt, zone, now));
  return (
    <Show when={text()}>
      {(t) => (
        <Card name="weather" widgets={props.widgets}>
          <div class="widget-head">
            <Sigil name={skyOf(payload())} size={16} />
            <span class="widget-title weather-title">
              {/* The time takes the room beside a large one's town. */}
              <Show when={large() && t().town} fallback={<>Weather<Show when={t().town}>{(town) => <span class="weather-town"> · {town()}</span>}</Show></>}>
                {(town) => town()}
              </Show>
            </span>
            <Show when={large() && t().at}>{(at) => <span class="widget-small mono weather-at">{at()}</span>}</Show>
          </div>
          <Show
            when={large()}
            fallback={
              <>
                <div class="weather-row">
                  <span class="weather-now mono">{t().now}</span>
                  <Show when={t().asOf}>{(asOf) => <span class="widget-small mono weather-at">{asOf()}</span>}</Show>
                </div>
                <New widgets={props.widgets} fact={WEATHER} />
                <div class="weather-summary">{t().summary}</div>
              </>
            }
          >
            <div class="weather-row">
              <New widgets={props.widgets} fact={WEATHER} />
              <span class="weather-now mono">
                {t().degrees}
                <span class="weather-unit">{t().unit}</span>
              </span>
              <span class="weather-summary">{t().summary}</span>
            </div>
          </Show>
          <div class="widget-small mono">
            <span>{t().feels}</span> · <span>{t().range}</span> · <span>{t().wind}</span>
          </div>
          <Show when={large()}>
            <Show when={said(outlookText)}>{(outlook) => <div class="weather-outlook">{outlook()}</div>}</Show>
            <Show when={awayOn(props.widgets, "weather") === null && said(curveOf)}>{(curve) => <Hours curve={curve()} />}</Show>
          </Show>
        </Card>
      )}
    </Show>
  );
}

function Desk(props: { widgets: CardProps }): JSX.Element {
  const desk = () => payloadOf(props.widgets, "desk");
  const words = () => props.widgets.cards.deskWords;
  const text = () => {
    const p = desk();
    return p && words() ? deskText(p, props.widgets.format, zoneOf(props.widgets), brainNow(props.widgets)) : null;
  };
  const note = () => {
    const p = desk();
    return p ? deskNoteText(p, props.widgets.format, zoneOf(props.widgets), brainNow(props.widgets)) : null;
  };
  return (
    <Show when={desk()}>
      <Card name="desk" widgets={props.widgets}>
        <div class="widget-head">
          <Sigil name="desk" size={16} />
          <span class="widget-title">His desk</span>
          <Show when={text()?.at}>{(at) => <span class="widget-small mono desk-at">{at()}</span>}</Show>
        </div>
        {/* What he meant to be seen, before what was said (plan 22, R28). */}
        <Show when={note()}>
          {(n) => (
            <div class="desk-note">
              <New widgets={props.widgets} fact={NOTE} />
              <div class="widget-small mono">{n().label}</div>
              <div class="desk-note-text">{n().text}</div>
            </div>
          )}
        </Show>
        <Show when={text()} fallback={<Show when={words() || !note()}><div class="desk-empty">{words() ? deskEmptyText(props.widgets.askKey) : "No note on it just now."}</div></Show>}>
          {(t) => (
            <>
              <New widgets={props.widgets} fact={EXCHANGE} />
              <div class="desk-asked">“{t().asked}”</div>
              <div class="desk-answered">{t().answered}</div>
            </>
          )}
        </Show>
      </Card>
    </Show>
  );
}

/** What is left of today, each event at its length. */
const Today = (props: { ruler: Ruler }): JSX.Element => (
  <svg class="drawing agenda-ruler" width={RULER.width} height={RULER.height} aria-hidden="true">
    <path class="drawing-rule" d={`M0 9H${RULER.width}${props.ruler.hours.map((x) => `M${x} 5V13`).join("")}`} />
    <For each={props.ruler.events}>{(e) => <rect class="agenda-event" x={e.x} y={RULER.event.y} width={e.width} height={RULER.event.height} rx="2" />}</For>
    <path class="agenda-now" d={`M${props.ruler.now} 0V${RULER.height}`} />
  </svg>
);

function Agenda(props: { widgets: CardProps }): JSX.Element {
  const ruler = () => {
    const p = payloadOf(props.widgets, "agenda");
    return p && props.widgets.large.has("agenda") ? rulerOf(p, brainNow(props.widgets), props.widgets.format, zoneOf(props.widgets)) : null;
  };
  const text = () => {
    const p = payloadOf(props.widgets, "agenda");
    return p ? agendaText(p, brainNow(props.widgets), props.widgets.format, zoneOf(props.widgets), props.widgets.cards.agendaTitles) : null;
  };
  return (
    <Show when={text()}>
      {(t) => (
        <Card name="agenda" widgets={props.widgets}>
          <div class="widget-head">
            <Sigil name="calendar" size={16} />
            <span class="widget-title">Agenda</span>
            <Show when={!t().another && asOf(props.widgets, "agenda")}>{(at) => <span class="widget-small mono widget-as-of">{at()}</span>}</Show>
          </div>
          <Show when={!t().another && awayOn(props.widgets, "agenda") === null && ruler()}>
            {(r) => (
              <>
                <Today ruler={r()} />
                <div class="agenda-soon mono">
                  {r().soon}
                  <span class="widget-small">{r().left}</span>
                </div>
              </>
            )}
          </Show>
          <Show when={t().empty}>{(e) => <div class="agenda-empty">{e()}</div>}</Show>
          <Show when={t().rows.length > 0}>
            <div class="agenda-list">
              <For each={t().rows}>
                {(row) => (
                  <>
                    <span class="agenda-when mono">
                      <Show when={row.event}>{(e) => <New widgets={props.widgets} fact={eventKey(e())} />}</Show>
                      {row.when}
                    </span>
                    <span class="agenda-title">{row.title}</span>
                  </>
                )}
              </For>
            </div>
            <Show when={t().more}>
              <div class="agenda-more widget-small">and more today</div>
            </Show>
          </Show>
        </Card>
      )}
    </Show>
  );
}

/** How far the seal stands over its card's edge: widgets.css's `.seal`. */
const SEAL_OVER_PX = 10;

/** How many are unread, pressed into wax over the card's edge, or, `low`,
 * under it, with the screen's edge there. The words by the title say it
 * too. */
const Seal = (props: { figure: string; low: boolean }): JSX.Element => (
  <svg class="seal" classList={{ low: props.low }} viewBox="0 0 42 42" aria-hidden="true">
    <path
      class="seal-wax"
      d="M21 2.5c4 0 5 2.2 8.4 3.1s5 3.5 6.5 7 3.6 4.7 3.1 8.6-2.5 5-3.7 8.5-3.8 4.6-7 6.3-4.4 3.4-8.1 3-5.2-2.2-8.6-3.7-4.7-3.3-6.2-6.7S2.3 24 2.6 20.3s2.7-4.8 4.3-8 3.3-4.9 6.6-6.4S17.2 2.5 21 2.5Z"
    />
    <circle class="seal-face" cx="21" cy="21" r="12.5" />
    <text class="seal-figure" classList={{ long: props.figure.length > 2 }} x="21" y="21" text-anchor="middle" dominant-baseline="central">
      {props.figure}
    </text>
  </svg>
);

function Inbox(props: { widgets: CardProps }): JSX.Element {
  const low = () => {
    const w = props.widgets;
    const at = drawnAt(w, "inbox");
    // From the work area's top: a taskbar may be up there.
    return at.top - w.screen!.work.y / w.dpr < SEAL_OVER_PX * at.scale;
  };
  const text = () => {
    const p = payloadOf(props.widgets, "inbox");
    return p ? inboxText(p, props.widgets.cards.inboxSubjects) : null;
  };
  return (
    <Show when={text()}>
      {(t) => (
        <Card name="inbox" widgets={props.widgets}>
          {/* On a large card, and by a count that holds: wax is not taken back. */}
          <Show when={props.widgets.large.has("inbox") && asOf(props.widgets, "inbox") === null && t().figure}>{(figure) => <Seal figure={figure()} low={low()} />}</Show>
          <div class="widget-head">
            <Sigil name="inbox" size={16} />
            <span class="widget-title">Inbox</span>
            <Show when={t().count}>{(c) => <span class="mono inbox-count">{c()}</span>}</Show>
            <Show when={asOf(props.widgets, "inbox")}>{(at) => <span class="widget-small mono widget-as-of">{at()}</span>}</Show>
          </div>
          <Show when={t().empty}>{(e) => <div class="inbox-empty">{e()}</div>}</Show>
          <For each={t().subjects}>
            {(s, i) => (
              <>
                <New widgets={props.widgets} fact={mailKeys(t().subjects)[i()]!} />
                <div class="inbox-subject">{s}</div>
              </>
            )}
          </For>
        </Card>
      )}
    </Show>
  );
}

const CARDS: Record<WidgetName, (props: { widgets: CardProps }) => JSX.Element> = {
  clock: Clock,
  weather: Weather,
  desk: Desk,
  agenda: Agenda,
  inbox: Inbox,
};

/** Every widget's card the owner has, on the primary monitor only. */
export function Widgets(props: WidgetsProps): JSX.Element {
  const drawn = createMemo((): ReadonlySet<WidgetName> => new Set(WIDGETS.filter((n) => props.cards[n] && payloadOf(props, n) !== null)), NONE, { equals: same });
  const large = createMemo((): ReadonlySet<WidgetName> => {
    if (!props.screen?.primary || !props.cards.drawings) return NONE;
    return largeOnes([...drawn()], placesOf(props, props.settled ?? props.saved), props.screen.work, props.dpr, props.height, props.text);
  }, NONE, { equals: same });
  const widgets = mergeProps(props, { get large() { return large(); } });
  return (
    <Show when={props.screen?.primary}>
      <For each={WIDGETS.filter((n) => props.cards[n])}>{(name) => CARDS[name]({ widgets })}</For>
    </Show>
  );
}
