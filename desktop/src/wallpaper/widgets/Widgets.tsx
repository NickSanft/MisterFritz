/**
 * The widgets on the primary monitor's study scene (plan 14, PR 13): the
 * brain's clock, weather and his desk, each a quiet card (the owner's
 * call): a faint panel in the mood's surface, a title in the display face
 * (used nowhere else), times and figures in the data monospace. Still:
 * nothing here animates or takes input (the icons above it get every
 * click); a card's words change when the brain's do, and the clock's once
 * a minute. A card is drawn once its widget has said something, and dims
 * while what it says isn't fresh (the study circle's thread for it is
 * dark then too).
 */
import { For, Show, onCleanup, type JSX } from "solid-js";
import { isWidgetPayload, type WidgetPayloads } from "../../shared/protocol";
import { Sigil } from "../../divora/sigils/Sigil";
import type { Screen } from "../screen";
import { WIDGETS, cssPlace, placeOf, type Place, type WidgetName } from "./layout";
import { clockText, deskNoteText, deskText, weatherText, type ClockFormat } from "./text";
import "./widgets.css";

/** A widget's newest payload, and when it came by the page's clock (ms). */
export interface Heard {
  payload: unknown;
  at: number;
}

export interface WidgetsProps {
  screen: Screen | null;
  saved: Partial<Record<WidgetName, Place>>;
  heard: Partial<Record<WidgetName, Heard>>;
  lit: Partial<Record<WidgetName, boolean>>;
  /** The page's clock when the clock card was last brought up to date. */
  tick: number;
  dpr: number;
  height: number;
  /** How the owner writes the time. */
  format: ClockFormat;
  /** Told of each card as it is drawn, and with null as it goes, so its
   * size can be measured for Settings › Layout. */
  cardAt?: (name: WidgetName, card: HTMLElement | null) => void;
}

/** `name`'s payload, when it has one the protocol says is its. */
function payloadOf<K extends WidgetName>(props: WidgetsProps, name: K): WidgetPayloads[K] | null {
  const h = props.heard[name];
  return h && isWidgetPayload(name, h.payload) ? h.payload : null;
}

function Card(props: { name: WidgetName; widgets: WidgetsProps; children: JSX.Element }): JSX.Element {
  const at = () => {
    const w = props.widgets;
    return cssPlace(placeOf(props.name, w.saved), w.screen!.work, w.dpr, w.height);
  };
  onCleanup(() => props.widgets.cardAt?.(props.name, null));
  return (
    <div
      ref={(card) => props.widgets.cardAt?.(props.name, card)}
      class="widget"
      classList={{ stale: props.widgets.lit[props.name] !== true }}
      data-widget={props.name}
      style={{ left: `${at().left}px`, top: `${at().top}px`, transform: `scale(${at().scale})` }}
    >
      {props.children}
    </div>
  );
}

function Clock(props: { widgets: WidgetsProps }): JSX.Element {
  const text = () => {
    const p = payloadOf(props.widgets, "clock");
    const h = props.widgets.heard.clock;
    return p && h ? clockText(p, props.widgets.tick - h.at, props.widgets.format) : null;
  };
  return (
    <Show when={text()}>
      {(t) => (
        <Card name="clock" widgets={props.widgets}>
          <div class="clock-time mono">{t().time}</div>
          <div class="clock-date">{t().date}</div>
        </Card>
      )}
    </Show>
  );
}

function Weather(props: { widgets: WidgetsProps }): JSX.Element {
  const text = () => {
    const p = payloadOf(props.widgets, "weather");
    return p ? weatherText(p) : null;
  };
  return (
    <Show when={text()}>
      {(t) => (
        <Card name="weather" widgets={props.widgets}>
          <div class="widget-head">
            <Sigil name="weather" size={16} />
            <span class="widget-title">Weather</span>
          </div>
          <div class="weather-now mono">{t().now}</div>
          <div class="weather-summary">{t().summary}</div>
          <div class="widget-small mono">
            <span>{t().feels}</span> · <span>{t().range}</span> · <span>{t().wind}</span>
          </div>
        </Card>
      )}
    </Show>
  );
}

function Desk(props: { widgets: WidgetsProps }): JSX.Element {
  const desk = () => payloadOf(props.widgets, "desk");
  const zone = () => payloadOf(props.widgets, "clock")?.zone;
  const text = () => {
    const p = desk();
    return p ? deskText(p, props.widgets.format, zone()) : null;
  };
  const note = () => {
    const p = desk();
    return p ? deskNoteText(p, props.widgets.format, zone()) : null;
  };
  return (
    <Show when={desk()}>
      <Card name="desk" widgets={props.widgets}>
        <div class="widget-head">
          <Sigil name="desk" size={16} />
          <span class="widget-title">His desk</span>
          <Show when={text()?.at}>{(at) => <span class="widget-small mono desk-at">{at()}</span>}</Show>
        </div>
        <Show when={text()} fallback={<div class="desk-empty">Nothing asked at a desk yet.</div>}>
          {(t) => (
            <>
              <div class="desk-asked">{t().asked}</div>
              <div class="desk-answered">{t().answered}</div>
            </>
          )}
        </Show>
        <Show when={note()}>
          {(n) => (
            <div class="desk-note">
              <span class="mono">{n().label}</span> {n().text}
            </div>
          )}
        </Show>
      </Card>
    </Show>
  );
}

const CARDS: Record<WidgetName, (props: { widgets: WidgetsProps }) => JSX.Element> = {
  clock: Clock,
  weather: Weather,
  desk: Desk,
};

/** Every widget's card, on the primary monitor only. */
export function Widgets(props: WidgetsProps): JSX.Element {
  return (
    <Show when={props.screen?.primary}>
      <For each={WIDGETS}>{(name) => CARDS[name]({ widgets: props })}</For>
    </Show>
  );
}
