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
 * have those that hold their own words say less (plan 28, F9). Three more
 * are off until they are asked for (F14): his bells, the reminders to come
 * and the last that did; the day's omen, the card /oracle deals them on
 * Discord; and how far their day in Guild Wars 2 is.
 *
 * All but the bells and the omen open, at a click the shell sees (hook.rs)
 * or in Settings, while they have more to say than they do shut: the clock
 * the month, the sun and the moon, the weather its week, his desk the whole
 * of his last answer and the few exchanges before it, the agenda the days to
 * come, the inbox who each mail is from, and Tyria the day's objectives and
 * the week's. An open one is over the others, the last opened over the rest,
 * and stays as it was left.
 */
import { For, Show, createMemo, mergeProps, onCleanup, type JSX } from "solid-js";
import { isWidgetPayload, type OmenPayload, type WeatherPayload, type WidgetPayloads } from "../../shared/protocol";
import { Sigil } from "../../divora/sigils/Sigil";
import { skyOf } from "../../shared/weather";
import type { Cards } from "../../shared/settings";
import type { Screen } from "../screen";
import { WIDGETS, cssPlace, firstPlaces, placeOf, type Place, type WidgetName } from "./layout";
import { ARC, RULER, arcOf, monthOf, rulerOf, skyLines, type Arc, type Month, type Ruler } from "./day";
import { CURVE, curveOf, outlookText, weekOf, type Curve, type DayAhead, type Label } from "./forecast";
import { EXCHANGE, NOTE, RANG, WEATHER, eventKey, mailKeys, type Ink } from "./ink";
import { AWAY_PX, LARGE_PX, USUAL_PX, held, largeOnes } from "./measure";
import {
  agendaMoreText, agendaText, asOfText, awayText, bellsText, clockText, deskEmptyText, deskMoreText, deskNoteText, deskText, inboxMoreText,
  inboxText, omenText, tyriaText, weatherText, type AgendaRow, type ClockFormat, type TaskText, type VaultText,
} from "./text";
import { PlateMarks } from "../../shared/Plate";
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

/** "as of 10:20 PM", when `name` was read from Google, or from the game,
 * while it isn't fresh; null while it is. The brain says when, since one it kept through
 * a look that failed comes again as new; by an older brain, which doesn't,
 * when it was last heard, once the clock has spoken. */
function asOf(w: WidgetsProps, name: "agenda" | "inbox" | "tyria"): string | null {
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

/** The mark beside a fact that is new, in the card's margin: whole, then an
 * outline, then gone. It takes no room in the line it is put before. */
const New = (props: { widgets: WidgetsProps; fact: string }): JSX.Element => (
  <Show when={props.widgets.ink?.get(props.fact)}>{(dry) => <i class="ink" classList={{ drying: dry() === "drying" }} aria-hidden="true" />}</Show>
);

/** The large cards that leave their drawing out for that line. */
const GIVES_UP: readonly WidgetName[] = ["clock", "weather", "agenda"];

/** How much taller than it is kept on the screen by `name`'s card is while it
 * says he is without his brain. His desk's sizes have the line in them, and a
 * large card with a drawing gives that up for it. */
function moreOf(w: CardProps, name: WidgetName): number {
  if (name === "desk" || awayOn(w, name) === null) return 0;
  if (!w.large.has(name)) return AWAY_PX;
  return GIVES_UP.includes(name) ? 0 : LARGE_PX[name].height - USUAL_PX[name].height + AWAY_PX;
}

/** Where `name`'s card is drawn: CSS pixels from the page's corner, and its
 * whole scale. */
function drawnAt(w: CardProps, name: WidgetName) {
  const { work } = w.screen!;
  return cssPlace(held(name, placesOf(w, w.saved)[name], work, w.dpr, w.height, w.text, moreOf(w, name)), work, w.dpr, w.height, w.text);
}

/** How far an open card is drawn in, to be wholly on the screen: it is as
 * tall as its words, so by its own size (100%), which nothing here knows. One
 * too big for the screen has its top and its left on it. */
function drawnIn(w: CardProps, at: { left: number; top: number; scale: number }): string {
  const { work } = w.screen!;
  const d = Number.isFinite(w.dpr) && w.dpr > 0 ? w.dpr : 1;
  const by = (from: number, size: number, place: number) =>
    `max(${(from / d - place).toFixed(2)}px, min(0px, calc(${((from + size) / d - place).toFixed(2)}px - ${(100 * at.scale).toFixed(3)}%)))`;
  return `translate(${by(work.x, work.width, at.left)}, ${by(work.y, work.height, at.top)}) `;
}

/** What `name`'s card has once opened, `more` (null where that is no more
 * than it says shut), while it is open; else null. */
const whileOpen = <T,>(w: WidgetsProps, name: WidgetName, more: T | null): T | null => (w.cards.open.includes(name) ? more : null);

/** That a click opens a card, or shuts it: a mark at its right, for one with
 * `more` to say. */
const Fold = (props: { more: boolean; open: boolean }): JSX.Element => (
  <Show when={props.more}>
    <svg class="card-fold" viewBox="0 0 12 12" aria-hidden="true">
      <path d={props.open ? "M2 8 L6 4 L10 8" : "M2 4 L6 8 L10 4"} />
    </svg>
  </Show>
);

/** A widget's card. One with `more` to say opens at a click; `open`, it is
 * over the others, the last opened over the rest, and drawn in from an edge
 * it would reach past. */
function Card(props: { name: WidgetName; widgets: CardProps; more?: boolean; open?: boolean; children: JSX.Element }): JSX.Element {
  const at = () => drawnAt(props.widgets, props.name);
  const over = () => (props.open ? props.widgets.cards.open.indexOf(props.name) + 1 : undefined);
  onCleanup(() => props.widgets.cardAt?.(props.name, null));
  return (
    <div
      ref={(card) => props.widgets.cardAt?.(props.name, card)}
      class="widget plate"
      classList={{ large: props.widgets.large.has(props.name), opens: props.more === true, open: props.open === true }}
      data-widget={props.name}
      style={{
        left: `${at().left}px`,
        top: `${at().top}px`,
        transform: `${props.open ? drawnIn(props.widgets, at()) : ""}scale(${at().scale})`,
        "z-index": over(),
      }}
    >
      <PlateMarks />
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

/** The month, its days under the days of the week, today's marked. */
const Days = (props: { of: Month }): JSX.Element => (
  <div class="month">
    <div class="month-title">{props.of.title}</div>
    <div class="month-days mono">
      <For each={props.of.week}>{(d) => <span class="month-week">{d}</span>}</For>
      <For each={props.of.days}>{(d) => <span classList={{ "month-today": d === props.of.today }}>{d}</span>}</For>
    </div>
  </div>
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
  /** The month, and today's sky in words. */
  const more = () => {
    const [p, now] = [payloadOf(props.widgets, "clock"), brainNow(props.widgets)];
    const month = p && now !== null ? monthOf(now, p.zone, props.widgets.format) : null;
    return month && { month, sky: skyLines(p!, payloadOf(props.widgets, "weather"), now!, props.widgets.format) };
  };
  const open = () => whileOpen(props.widgets, "clock", more());
  return (
    <Show when={text()}>
      {(t) => (
        <Card name="clock" widgets={props.widgets} more={more() !== null} open={open() !== null}>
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
            <Fold more={more() !== null} open={open() !== null} />
          </div>
          <Show when={awayOn(props.widgets, "clock") === null && arc()}>{(a) => <Day arc={a()} />}</Show>
          <Show when={open()}>
            {(m) => (
              <>
                <Days of={m().month} />
                <div class="sky-lines">
                  <For each={m().sky}>
                    {(l) => (
                      <>
                        <span class="widget-small">{l.what}</span>
                        <span>{l.says}</span>
                      </>
                    )}
                  </For>
                </div>
              </>
            )}
          </Show>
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

/** The week: each day's sky, its chance of rain, and how warm it gets, of
 * the warmth of the whole. */
const Week = (props: { of: readonly DayAhead[] }): JSX.Element => (
  <div class="week">
    <For each={props.of}>
      {(d) => (
        <>
          <span>{d.day}</span>
          <Sigil name={d.sky} size={16} />
          <span class="week-chance mono">{d.chance}</span>
          <span class="week-low mono">{d.low}</span>
          <svg class="week-span" viewBox="0 0 100 6" preserveAspectRatio="none" aria-hidden="true">
            <rect class="week-all" width="100" height="6" rx="1" />
            <rect class="week-warm" x={d.from} width={Math.max(d.wide, 3)} height="6" rx="1" />
          </svg>
          <span class="mono">{d.high}</span>
        </>
      )}
    </For>
  </div>
);

function Weather(props: { widgets: CardProps }): JSX.Element {
  const large = () => props.widgets.large.has("weather");
  const payload = () => payloadOf(props.widgets, "weather");
  const said = <T,>(how: (p: WeatherPayload, now: number | null, fmt: ClockFormat, zone?: string) => T): T | null => {
    const p = payload();
    return p ? how(p, brainNow(props.widgets), props.widgets.format, zoneOf(props.widgets)) : null;
  };
  const text = () => said((p, now, fmt, zone) => weatherText(p, fmt, zone, now));
  const more = () => said(weekOf);
  const open = () => whileOpen(props.widgets, "weather", more());
  /** Open, a small card has the room for its next hours too. */
  const hours = () => large() || (open() !== null && props.widgets.cards.drawings);
  return (
    <Show when={text()}>
      {(t) => (
        <Card name="weather" widgets={props.widgets} more={more() !== null} open={open() !== null}>
          <div class="widget-head">
            <Sigil name={skyOf(payload())} size={16} />
            <span class="widget-title weather-title">
              {/* The time takes the room beside a large one's town. */}
              <Show when={large() && t().town} fallback={<>Weather<Show when={t().town}>{(town) => <span class="weather-town"> · {town()}</span>}</Show></>}>
                {(town) => town()}
              </Show>
            </span>
            <Show when={large() && t().at}>{(at) => <span class="widget-small mono weather-at">{at()}</span>}</Show>
            <Fold more={more() !== null} open={open() !== null} />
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
          <Show when={hours()}>
            <Show when={said(outlookText)}>{(outlook) => <div class="weather-outlook">{outlook()}</div>}</Show>
            <Show when={awayOn(props.widgets, "weather") === null && said(curveOf)}>{(curve) => <Hours curve={curve()} />}</Show>
          </Show>
          <Show when={open()}>{(week) => <Week of={week()} />}</Show>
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
  /** Nothing more where it says his note alone. */
  const more = () => {
    const p = desk();
    return p && words() ? deskMoreText(p, props.widgets.format, zoneOf(props.widgets), brainNow(props.widgets)) : null;
  };
  const open = () => whileOpen(props.widgets, "desk", more());
  return (
    <Show when={desk()}>
      <Card name="desk" widgets={props.widgets} more={more() !== null} open={open() !== null}>
        <div class="widget-head">
          <Sigil name="desk" size={16} />
          <span class="widget-title">His desk</span>
          <Show when={text()?.at}>{(at) => <span class="widget-small mono desk-at">{at()}</span>}</Show>
          <Fold more={more() !== null} open={open() !== null} />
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
              <div class="desk-answered">{open()?.answered ?? t().answered}</div>
            </>
          )}
        </Show>
        <Show when={open()?.earlier.length}>
          <div class="card-part">
            <span class="card-part-title">Before that</span>
          </div>
          <For each={open()!.earlier}>
            {(e) => (
              <div class="desk-earlier">
                <div class="desk-asked">
                  “{e.asked}”<Show when={e.at}>{(at) => <span class="widget-small mono"> · {at()}</span>}</Show>
                </div>
                <div class="desk-answered">{e.answered}</div>
              </div>
            )}
          </For>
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

/** A line an event: when, what, and, on the card opened, how long. */
const Events = (props: { of: readonly AgendaRow[]; widgets: WidgetsProps; long: boolean }): JSX.Element => (
  <div class="agenda-list" classList={{ long: props.long }}>
    <For each={props.of}>
      {(row) => (
        <>
          <span class="agenda-when mono">
            <Show when={row.event}>{(e) => <New widgets={props.widgets} fact={eventKey(e())} />}</Show>
            {row.when}
          </span>
          <span class="agenda-title">{row.title}</span>
          <Show when={props.long}>
            <span class="agenda-long widget-small">{row.long}</span>
          </Show>
        </>
      )}
    </For>
  </div>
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
  const more = () => {
    const p = payloadOf(props.widgets, "agenda");
    return p ? agendaMoreText(p, brainNow(props.widgets), props.widgets.format, zoneOf(props.widgets), props.widgets.cards.agendaTitles) : null;
  };
  const open = () => whileOpen(props.widgets, "agenda", more());
  const rows = () => open()?.today ?? text()!.rows;
  return (
    <Show when={text()}>
      {(t) => (
        <Card name="agenda" widgets={props.widgets} more={more() !== null} open={open() !== null}>
          <div class="widget-head">
            <Sigil name="calendar" size={16} />
            <span class="widget-title">Agenda</span>
            <Show when={!t().another && asOf(props.widgets, "agenda")}>{(at) => <span class="widget-small mono widget-as-of">{at()}</span>}</Show>
            <Fold more={more() !== null} open={open() !== null} />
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
          <Show when={rows().length > 0}>
            <Events of={rows()} widgets={props.widgets} long={open() !== null} />
            <Show when={t().more && open() === null}>
              <div class="agenda-more widget-small">and more today</div>
            </Show>
          </Show>
          <Show when={open()}>
            {(m) => (
              <>
                <For each={m().days} fallback={m().rest === null && <div class="card-part agenda-empty">Nothing in the six days after.</div>}>
                  {(d) => (
                    <>
                      <div class="card-part">
                        <span class="card-part-title">{d.day}</span>
                      </div>
                      <Events of={d.rows} widgets={props.widgets} long />
                    </>
                  )}
                </For>
                <Show when={m().rest}>{(rest) => <div class="agenda-more widget-small">{rest()}</div>}</Show>
              </>
            )}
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
  const more = () => {
    const p = payloadOf(props.widgets, "inbox");
    return p ? inboxMoreText(p, brainNow(props.widgets), props.widgets.format, zoneOf(props.widgets), props.widgets.cards.inboxSubjects) : null;
  };
  const open = () => whileOpen(props.widgets, "inbox", more());
  /** The mark of the `i`th mail's news, of those that can have one. */
  const news = (i: number) => mailKeys(text()!.subjects)[i];
  return (
    <Show when={text()}>
      {(t) => (
        <Card name="inbox" widgets={props.widgets} more={more() !== null} open={open() !== null}>
          {/* On a large card, and by a count that holds: wax is not taken back. */}
          <Show when={props.widgets.large.has("inbox") && asOf(props.widgets, "inbox") === null && t().figure}>{(figure) => <Seal figure={figure()} low={low()} />}</Show>
          <div class="widget-head">
            <Sigil name="inbox" size={16} />
            <span class="widget-title">Inbox</span>
            <Show when={t().count}>{(c) => <span class="mono inbox-count">{c()}</span>}</Show>
            <Show when={asOf(props.widgets, "inbox")}>{(at) => <span class="widget-small mono widget-as-of">{at()}</span>}</Show>
            <Fold more={more() !== null} open={open() !== null} />
          </div>
          <Show when={t().empty}>{(e) => <div class="inbox-empty">{e()}</div>}</Show>
          <Show
            when={open()}
            fallback={
              <For each={t().subjects}>
                {(s, i) => (
                  <>
                    <New widgets={props.widgets} fact={news(i())!} />
                    <div class="inbox-subject">{s}</div>
                  </>
                )}
              </For>
            }
          >
            {(m) => (
              <>
                <For each={m().mail}>
                  {(mail, i) => (
                    <div class="inbox-mail">
                      <Show when={news(i())}>{(fact) => <New widgets={props.widgets} fact={fact()} />}</Show>
                      <span class="inbox-sender">{mail.sender}</span>
                      <Show when={mail.at}>{(at) => <span class="widget-small mono">{at()}</span>}</Show>
                      <div class="inbox-subject">{mail.subject}</div>
                    </div>
                  )}
                </For>
                <Show when={m().rest}>{(rest) => <div class="agenda-more widget-small">{rest()}</div>}</Show>
              </>
            )}
          </Show>
        </Card>
      )}
    </Show>
  );
}

/** What he will remind the owner of next, and the last that came. */
function Bells(props: { widgets: CardProps }): JSX.Element {
  const text = () => {
    const p = payloadOf(props.widgets, "bells");
    return p ? bellsText(p, brainNow(props.widgets), props.widgets.format, zoneOf(props.widgets), props.widgets.cards.bellWords) : null;
  };
  return (
    <Show when={text()}>
      {(t) => (
        <Card name="bells" widgets={props.widgets}>
          <div class="widget-head">
            <Sigil name="bell" size={16} />
            <span class="widget-title">Bells</span>
          </div>
          <Show when={t().empty}>{(e) => <div class="bells-empty">{e()}</div>}</Show>
          <Show when={t().next}>
            {(b) => (
              <div class="bell">
                <span class="bell-when mono">{b().when}</span>
                <span class="bell-words">{b().words}</span>
              </div>
            )}
          </Show>
          <Show when={t().last}>
            {(b) => (
              <div class="bell came">
                <New widgets={props.widgets} fact={RANG} />
                <span class="mono">{b().when}</span>
                <span class="bell-words">{b().words}</span>
              </div>
            )}
          </Show>
        </Card>
      )}
    </Show>
  );
}

/** The picture is the brain's own, but only what is base64 goes in a page. */
const pictureOf = (p: OmenPayload): string | null => (/^[A-Za-z0-9+/]+={0,2}$/.test(p.picture) ? `data:image/webp;base64,${p.picture}` : null);

/** The owner's card of the day, out of his old deck. */
function Omen(props: { widgets: CardProps }): JSX.Element {
  const payload = () => payloadOf(props.widgets, "omen");
  const large = () => props.widgets.large.has("omen");
  const text = () => {
    const p = payload();
    return p ? omenText(p, brainNow(props.widgets), zoneOf(props.widgets)) : null;
  };
  const picture = createMemo(() => {
    const p = payload();
    return p && text() ? pictureOf(p) : null;
  });
  return (
    <Show when={payload()}>
      {(p) => (
        <Card name="omen" widgets={props.widgets}>
          <Show when={large() && picture()}>
            {(src) => <img class="omen-picture" classList={{ reversed: p().reversed }} src={src()} width="56" height="96" alt="" />}
          </Show>
          <div class="widget-head">
            {/* Its picture says what it is, and a long name has the room. */}
            <Show when={!(large() && picture())}>
              <Sigil name="deck" size={16} />
            </Show>
            <span class="widget-title">{(large() && text()?.name) || "Today's omen"}</span>
            <Show when={large() && text()?.reversed}>
              <span class="widget-small">reversed</span>
            </Show>
          </div>
          <Show when={text()} fallback={<div class="omen-says omen-empty">Today's isn't drawn yet.</div>}>
            {(t) => (
              <div class="omen-says">
                <Show when={large()} fallback={<><span class="omen-name">{t().name}{t().reversed && ", reversed"}.</span> {t().short}</>}>
                  {t().says}
                </Show>
              </div>
            )}
          </Show>
        </Card>
      )}
    </Show>
  );
}

/** Each of the objectives a vault wants there, done or not. */
const Pips = (props: { done: number; of: number }): JSX.Element => (
  <svg class="pips" viewBox={`0 0 ${props.of * 16} 14`} aria-hidden="true">
    <For each={Array.from({ length: props.of }, (_, i) => i)}>
      {(i) => <path class="pip" classList={{ done: i < props.done }} d={`M${i * 16 + 7} 1.5 L${i * 16 + 12.5} 7 L${i * 16 + 7} 12.5 L${i * 16 + 1.5} 7 Z`} />}
    </For>
  </svg>
);
/** As many as stand in a row on a card; the game asks four a day and six a
 * week. */
const PIPS_MOST = 8;

/** How far a vault is: its pips, where they stand in a row, and in words. */
const Vault = (props: { of: VaultText }): JSX.Element => {
  const pips = () => {
    const p = props.of.pips;
    return p && p.of > 0 && p.of <= PIPS_MOST ? p : null;
  };
  return (
    <div class="tyria-vault">
      <Show when={pips()}>{(p) => <Pips done={p().done} of={p().of} />}</Show>
      <span classList={{ "tyria-none": !props.of.pips }}>{props.of.says}</span>
    </div>
  );
};

/** A vault's objectives, one to a line, or why there are none to show. */
const Tasks = (props: { of: readonly TaskText[]; none: string | null }): JSX.Element => (
  <>
    <Show when={props.none}>{(none) => <div class="tyria-none">{none()}</div>}</Show>
    <For each={props.of}>
      {(t) => (
        <div class={`tyria-task ${t.state}`}>
          <svg class="tyria-mark" viewBox="0 0 14 14" aria-hidden="true">
            <path d="M7 1.5 L12.5 7 L7 12.5 L1.5 7 Z" />
          </svg>
          <span class="tyria-title">
            {t.title}
            <Show when={t.track}>{(track) => <span class="tyria-track"> · {track()}</span>}</Show>
          </span>
          <Show when={t.count}>{(count) => <span class="tyria-count mono">{count()}</span>}</Show>
        </div>
      )}
    </For>
  </>
);

/** How far the owner's day in Guild Wars 2 is; opened, what is in it, and
 * their week. */
function Tyria(props: { widgets: CardProps }): JSX.Element {
  const text = () => {
    const p = payloadOf(props.widgets, "tyria");
    return p ? tyriaText(p, brainNow(props.widgets)) : null;
  };
  const more = () => text()?.more ?? null;
  /** What it has once opened, while it is. */
  const open = () => whileOpen(props.widgets, "tyria", more());
  return (
    <Show when={text()}>
      {(t) => (
        <Card name="tyria" widgets={props.widgets} more={more() !== null} open={open() !== null}>
          <div class="widget-head">
            <Sigil name="laurel" size={16} />
            <span class="widget-title">Tyria</span>
            <Show when={(t().resets && asOf(props.widgets, "tyria")) ?? t().resets}>{(at) => <span class="widget-small mono widget-as-of">{at()}</span>}</Show>
            <Fold more={more() !== null} open={open() !== null} />
          </div>
          <Vault of={t()} />
          <Show when={open()}>
            {(m) => (
              <>
                <Tasks of={m().tasks} none={m().none} />
                <div class="card-part">
                  <span class="card-part-title">This week</span>
                  <Show when={m().week.resets}>{(at) => <span class="widget-small mono widget-as-of">{at()}</span>}</Show>
                </div>
                <Vault of={m().week} />
                <Tasks of={m().week.tasks} none={m().week.none} />
              </>
            )}
          </Show>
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
  bells: Bells,
  omen: Omen,
  tyria: Tyria,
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
