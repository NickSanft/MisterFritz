/**
 * The widgets' state on the page, and their cards mounted over the scene.
 * main.ts feeds the state from the shell's events; the cards follow it.
 */
import { createSignal } from "solid-js";
import { render } from "solid-js/web";
import type { Screen } from "../screen";
import type { Place, WidgetName } from "./layout";
import type { ClockFormat } from "./text";
import { Widgets, type Heard } from "./Widgets";

export interface WidgetState {
  setScreen(s: Screen | null): void;
  setSaved(s: Partial<Record<WidgetName, Place>>): void;
  hear(name: WidgetName, payload: unknown, at: number): void;
  setLit(l: Partial<Record<WidgetName, boolean>>): void;
  setTick(t: number): void;
  setView(dpr: number, height: number): void;
  setFormat(f: ClockFormat): void;
  /** When the clock was last heard, by the page's clock; null before. */
  clockAt(): number | null;
  clockPayload(): unknown;
}

/** Mount the cards in `el`; their state's setters. */
export function mountWidgets(el: HTMLElement): WidgetState {
  const [screen, setScreen] = createSignal<Screen | null>(null);
  const [saved, setSaved] = createSignal<Partial<Record<WidgetName, Place>>>({});
  const [heard, setHeard] = createSignal<Partial<Record<WidgetName, Heard>>>({});
  const [lit, setLit] = createSignal<Partial<Record<WidgetName, boolean>>>({});
  const [tick, setTick] = createSignal(0);
  const [view, setView] = createSignal({ dpr: 1, height: 0 });
  const [format, setFormat] = createSignal<ClockFormat>({});
  render(
    () => (
      <Widgets
        screen={screen()}
        saved={saved()}
        heard={heard()}
        lit={lit()}
        tick={tick()}
        dpr={view().dpr}
        height={view().height}
        format={format()}
      />
    ),
    el,
  );
  return {
    setScreen,
    setSaved,
    // The newer kept: a late answer never undoes an event.
    hear: (name, payload, at) => setHeard((h) => (h[name] && h[name]!.at > at ? h : { ...h, [name]: { payload, at } })),
    setLit,
    setTick,
    setView: (dpr, height) => setView({ dpr, height }),
    setFormat,
    clockAt: () => heard().clock?.at ?? null,
    clockPayload: () => heard().clock?.payload,
  };
}
