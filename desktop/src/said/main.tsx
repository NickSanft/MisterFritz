/**
 * What he said's page: see Said.tsx. It wears the owner's theme (never the
 * control window's grain or stylesheets), and hears each entry the shell
 * keeps: listening first, then asking for them all, and again each time
 * it gets the keyboard.
 */
import { render } from "solid-js/web";
import { createSignal } from "solid-js";
import { listen } from "@tauri-apps/api/event";
import "../divora/tokens.css";
import "../shared/inks.css";
import "../divora/fonts.css";
import "./said.css";
import { watchTheme } from "../divora/theme";
import { KEPT_EVENT, close, merged, now, openLink, parseEntry, type Entry } from "./api";
import { Said } from "./Said";

const [entries, setEntries] = createSignal<readonly Entry[]>([]);

const take = (more: readonly Entry[]) => setEntries((have) => merged(have, more));

async function ask(): Promise<void> {
  try {
    take(await now());
  } catch {
    // No answer: the next entry brings itself.
  }
}

const copy = (text: string) => navigator.clipboard.writeText(text);

async function main(): Promise<void> {
  // The browser's own menu (Print, Save as) has no place here.
  document.addEventListener("contextmenu", (e) => e.preventDefault());
  // Nor does going anywhere: a link's click asks the shell (Said.tsx), and
  // no click, middle or otherwise, takes the window to it.
  for (const type of ["click", "auxclick"]) {
    document.addEventListener(type, (e) => {
      if (e.target instanceof Element && e.target.closest("a")) e.preventDefault();
    });
  }
  void watchTheme(document.documentElement, () => undefined);
  await listen<unknown>(KEPT_EVENT, (e) => {
    const one = parseEntry(e.payload);
    if (one) take([one]);
  });
  window.addEventListener("focus", () => void ask());
  void ask();
  const root = document.getElementById("root");
  if (root) render(() => <Said entries={entries} close={() => void close().catch(() => undefined)} copy={copy} open={(url) => void openLink(url).catch(() => undefined)} />, root);
}

void main();
