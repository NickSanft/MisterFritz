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
 * the brain its fetch whether it is drawn or not. The brain answers each
 * ask with the widgets it feeds this desk (`fed`), handed to the shell
 * too (`companion_widgets_fed`), which lets go of any other it kept: the
 * owner's agenda and inbox go from a desk once Google is off or the desk
 * is someone else's.
 */
import { invoke } from "@tauri-apps/api/core";
import type { CompanionClient } from "../shared/companion";
import { WIDGETS } from "../wallpaper/widgets/layout";

export const WIDGET_CMD = "companion_widget";
export const FED_CMD = "companion_widgets_fed";
/** What this desk asks for: the widgets its scene draws (each one the
 * brain feeds: layout.test.ts). */
export const WANTED: readonly string[] = WIDGETS;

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
});

/** Ask `client`'s brain for the widgets on each welcome, and hand on each
 * that comes. Returns the unsubscribe. */
export function linkWidgets(client: CompanionClient, deps: WidgetDeps = tauriDeps()): () => void {
  const offWelcome = client.on("welcome", (w) => {
    if (w.server_caps.includes("widgets")) client.subscribe(WANTED);
  });
  const offWidget = client.on("widget", (f) => {
    void deps.hand({ name: f.name, ttlS: f.ttl_s, payload: f.payload });
  });
  const offFed = client.on("fed", (f) => {
    void deps.fed(f.widgets);
  });
  return () => {
    offWelcome();
    offWidget();
    offFed();
  };
}
