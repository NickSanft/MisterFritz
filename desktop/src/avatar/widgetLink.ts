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
 * desk; nor for a card the owner has hidden (`settings.cards`, Settings ›
 * Layout), but for the clock, whose time and zone the others go by, and the
 * weather while his study's window or the orrery's sun goes by it. So he looks at the owner's
 * Guild Wars 2 account by himself only while its card is on. Turned on again, it asks
 * again, and each comes at once (Google's from the brain's last look while
 * that is fresh). The brain answers each
 * ask with the widgets it feeds this desk (`fed`), handed to the shell
 * too (`companion_widgets_fed`), which lets go of any other it kept: the
 * owner's agenda and inbox go from a desk once Google is off or the desk
 * is someone else's.
 */
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { afterAsking } from "../shared/asking";
import type { CompanionClient } from "../shared/companion";
import { CARDS_AT_FIRST, GET_SETTINGS_CMD, SETTINGS_EVENT, cardsOf, sceneOf } from "../shared/settings";
import { WIDGETS } from "../wallpaper/widgets/layout";

export const WIDGET_CMD = "companion_widget";
export const FED_CMD = "companion_widgets_fed";
/** What this desk asks for until its settings say: the cards there are at
 * first (each one the brain feeds: layout.test.ts). */
export const WANTED: readonly string[] = WIDGETS.filter((n) => CARDS_AT_FIRST[n]);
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

/** What the settings have this desk ask for, or null when they aren't
 * settings. */
export function wantedOf(settings: unknown): readonly string[] | null {
  const on = sceneOnOf(settings);
  if (on === null) return null;
  if (!on) return NONE;
  const cards = cardsOf(settings);
  const sky = sceneOf(settings) !== "quiet";
  return WIDGETS.filter((n) => cards[n] || n === "clock" || (n === "weather" && sky));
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
 * off, or a card shown or hidden. Returns the unsubscribe. */
export function linkWidgets(client: CompanionClient, deps: WidgetDeps = tauriDeps()): () => void {
  // Unknown until the settings say, and asked for meanwhile as the scene is
  // by default: on. Settings the shell can't give leave it so.
  let said: readonly string[] | null = null;
  let events = 0;
  let closed = false;
  let unlisten: (() => void) | null = null;
  const wanted = (): readonly string[] => said ?? WANTED;
  const heard = (now: readonly string[]) => {
    const before = wanted();
    said = now;
    // Asked anew when that changes what is wanted. Offline, or of a brain
    // that doesn't offer widgets, it isn't sent: the next welcome asks.
    if (now.join() !== before.join()) client.subscribe(now);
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
      const now = wantedOf(settings);
      if (now === null || closed) return;
      events += 1;
      heard(now);
    })
    .then((off) => {
      if (closed) {
        off();
        return;
      }
      unlisten = off;
      const before = events;
      return deps.ask().then((settings) => {
        const now = wantedOf(settings);
        if (now === null || closed) return;
        // An event heard while the question was out is newer.
        const next = afterAsking<readonly string[] | null>(now, before, events, said);
        if (next !== null) heard(next);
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
