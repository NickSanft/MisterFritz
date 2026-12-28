/**
 * The tour panel's page: see Panel.tsx. It wears the owner's theme and
 * Settings' own buttons (components.css and fritz.css, which hold nothing that
 * moves; never the control window's grain or layout), as his figure does for Up
 * close, and hears where the tour stands: listening first, then asking, and
 * again each time it gets the keyboard, keeping the newest it has heard
 * (`newer`).
 */
import { render } from "solid-js/web";
import { createSignal } from "solid-js";
import { listen } from "@tauri-apps/api/event";
import "../divora/tokens.css";
import "../shared/inks.css";
import "../divora/fonts.css";
import "../divora/components.css";
import "../shared/fritz.css";
import "./panel.css";
import { watchTheme } from "../divora/theme";
import { PANEL_EVENT, newer, parsePanelStatus, press, sound, status, type PanelStatus } from "./api";
import { Panel } from "./Panel";
import type { Look } from "./UpClose";

const [now, setNow] = createSignal<PanelStatus | null>(null);
/** Every change to any setting brings a theme of its own, mostly the same:
 * no reason for his figure to be dressed again. */
const [look, setLook] = createSignal<Look | null>(null, { equals: (a, b) => JSON.stringify(a) === JSON.stringify(b) });

const take = (s: PanelStatus | null) => setNow((have) => newer(have, s));

async function ask(): Promise<void> {
  try {
    take(await status());
  } catch {
    // No answer: the next event brings it.
  }
}

async function main(): Promise<void> {
  // The browser's own menu (Print, Save as) has no place here.
  document.addEventListener("contextmenu", (e) => e.preventDefault());
  void watchTheme(document.documentElement, (theme, motion) => setLook({ theme, motion: motion.factor }));
  await listen<unknown>(PANEL_EVENT, (e) => take(parsePanelStatus(e.payload)));
  window.addEventListener("focus", () => void ask());
  void ask();
  const root = document.getElementById("root");
  if (root) render(() => <Panel status={now} press={press} sound={sound} look={look} />, root);
}

void main();
