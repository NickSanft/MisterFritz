/**
 * The brain's widgets, for the study scene behind the icons (plan 14 build
 * § 4.7): this page holds the device's one session with the brain, so it
 * asks for them, on every welcome whose brain offers `widgets`, and hands
 * each `widget` frame to the shell (`companion_widget`), which passes it on
 * to the scene's windows and keeps the newest of each. One connection per
 * device, as the plan chose, not one per window.
 *
 * The clock, the weather and his desk (the owner's call), and the owner's
 * agenda and inbox (PR 17): asking for weather has the brain fetch it from
 * Open-Meteo about every quarter hour while this desk is connected, and
 * asking for the agenda and the inbox has it look at the owner's Google
 * every five minutes and every two (one look however many of the owner's
 * desks ask; the brain feeds them to no other desk, nor with Google off).
 * It asks for what the scene draws, and no more: a widget asked for costs
 * the brain its fetch whether it is drawn or not. So it asks for none while
 * the scene is off (`settings.wallpaper.on`, Settings › Appearance): the
 * brain then reads neither the owner's Google nor the weather for this
 * desk. Turned on again, it asks again, and each comes at once (Google's
 * from the brain's last look while that is fresh). The brain answers each
 * ask with the widgets it feeds this desk (`fed`), handed to the shell
 * too (`companion_widgets_fed`), which lets go of any other it kept: the
 * owner's agenda and inbox go from a desk once Google is off or the desk
 * is someone else's.
 */
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { afterAsking } from "../shared/asking";
import type { CompanionClient } from "../shared/companion";
import { GET_SETTINGS_CMD, SETTINGS_EVENT } from "../shared/settings";
import { WIDGETS } from "../wallpaper/widgets/layout";

export const WIDGET_CMD = "companion_widget";
export const FED_CMD = "companion_widgets_fed";
/** What this desk asks for: the widgets its scene draws (each one the
 * brain feeds: layout.test.ts). */
export const WANTED: readonly string[] = WIDGETS;
/** What it asks for while the scene is off. */
const NONE: readonly string[] = [];

/** `settings.wallpaper.on` from the wire (whether the study scene is on),
 * or null when it isn't one. */
export function sceneOnOf(settings: unknown): boolean | null {
  const s = settings as { wallpaper?: { on?: unknown } } | null;
  const on = typeof s === "object" && s !== null && typeof s.wallpaper === "object" && s.wallpaper !== null
    ? s.wallpaper.on : undefined;
  return typeof on === "boolean" ? on : null;
}

/** A widget as the shell takes it. */
export interface Handed {
  name: string;
  ttlS: number;
  payload: Record<string, unknown>;
}

export interface WidgetDeps {
  hand(w: Handed): Promise<void>;
  /** The widgets the brain feeds this desk now. */
  fed(names: string[]): Promise<void>;
  /** Hear the settings at every change. Resolves to the unlisten. */
  listen(cb: (settings: unknown) => void): Promise<() => void>;
  /** The settings now. */
  ask(): Promise<unknown>;
}

const tauriDeps = (): WidgetDeps => ({
  hand: async (w) => {
    try {
      await invoke(WIDGET_CMD, { name: w.name, ttlS: w.ttlS, payload: w.payload });
    } catch (e) {
      console.warn(`avatar: ${WIDGET_CMD} failed`, e);
    }
  },
  fed: async (names) => {
    try {
      await invoke(FED_CMD, { names });
    } catch (e) {
      console.warn(`avatar: ${FED_CMD} failed`, e);
    }
  },
  listen: (cb) => listen<unknown>(SETTINGS_EVENT, (e) => cb(e.payload)),
  ask: () => invoke<unknown>(GET_SETTINGS_CMD),
});

/** Ask `client`'s brain for the widgets on each welcome, while the scene
 * is on, and hand on each that comes; ask anew as the scene is turned on or
 * off. Returns the unsubscribe. */
export function linkWidgets(client: CompanionClient, deps: WidgetDeps = tauriDeps()): () => void {
  // Unknown until the settings say, and asked for meanwhile as the scene is
  // by default: on. Settings the shell can't give leave it so.
  let sceneOn: boolean | null = null;
  let events = 0;
  let closed = false;
  let unlisten: (() => void) | null = null;
  const wanted = (): readonly string[] => (sceneOn === false ? NONE : WANTED);
  const heard = (on: boolean) => {
    const before = wanted();
    sceneOn = on;
    // Asked anew when that changes what is wanted. Offline, or of a brain
    // that doesn't offer widgets, it isn't sent: the next welcome asks.
    if (wanted() !== before) client.subscribe(wanted());
  };
  const offWelcome = client.on("welcome", (w) => {
    if (w.server_caps.includes("widgets")) client.subscribe(wanted());
  });
  const offWidget = client.on("widget", (f) => {
    void deps.hand({ name: f.name, ttlS: f.ttl_s, payload: f.payload });
  });
  const offFed = client.on("fed", (f) => {
    void deps.fed(f.widgets);
  });
  void deps
    .listen((settings) => {
      const on = sceneOnOf(settings);
      if (on === null || closed) return;
      events += 1;
      heard(on);
    })
    .then((off) => {
      if (closed) {
        off();
        return;
      }
      unlisten = off;
      const before = events;
      return deps.ask().then((settings) => {
        const on = sceneOnOf(settings);
        if (on === null || closed) return;
        // An event heard while the question was out is newer.
        const next = afterAsking<boolean | null>(on, before, events, sceneOn);
        if (next !== null && next !== sceneOn) heard(next);
      });
    })
    .catch(() => {
      // No settings: asked for as the scene is by default, until an event says.
    });
  return () => {
    closed = true;
    unlisten?.();
    offWelcome();
    offWidget();
    offFed();
  };
}
