/**
 * The whole control window over a shell mocked at Tauri's IPC: what it asks
 * for, and where the answers go. The sections' own tests cover each
 * section; this covers the window's wiring of them.
 */
import { readFileSync } from "node:fs";
import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi } from "vitest";
import { fireEvent, render, waitFor, within } from "@solidjs/testing-library";
import fixture from "../avatar/wire.fixture.json";
import whatsNew from "../shared/whats-new.json";
import { App, CHANGING_MS, KEPT_LOOK_MS, NOT_KEPT, TOUR_LATE, TOUR_WAIT_MS } from "./App";
import { STATUS_EVENT } from "../avatar/status";
import { openFigure } from "../figure/figure";
import { LET_GO_MS } from "./sections/HisFigure";
import { Turntable } from "../figure/turntable";
import { AUTOSTART_DOES, CHANGES, HOTKEY_DOES, PTT_MUTED_LINE, QUIET_DESC, SHARING_DESC, SHARING_REFUSED, STUDY_KEEP, STUDY_MINE, STUDY_OFF, STUDY_ON, TOUR_DESC, type Change } from "./view";
import { OWN_BRAIN } from "./sections/Google";
import { OFFER_TITLE } from "./sections/Offered";
import { SKIP_REST, SKIP_REST_NO_BRAIN } from "./sections/Unfinished";
import { WITHIN } from "./places";
import { waits } from "./waits";

/** Settings › Model's turntable draws with WebGL, which a test hasn't. */
vi.mock("../figure/figure", () => ({ openFigure: vi.fn() }));

type Args = Record<string, unknown>;

const SETTINGS = {
  version: 1,
  brain: { url: "ws://127.0.0.1:8001/companion", clientId: "nick-pc", clientName: "NICK-PC" },
  avatar: { rect: null, scale: 1, parked: false, vrmPath: null, lookatCursor: true, clicks: true, hiddenFromCapture: false },
  hotkeys: { prompt: "Ctrl+Alt+F", ptt: "Ctrl+Alt+V", arrange: "Ctrl+Alt+A", park: "Ctrl+Alt+H" },
  audio: { inputDevice: null, outputDevice: null, muted: false, ttsVoice: "bm_george", readTyped: false },
  firstRun: { at: null as string | null, later: false },
  diagnostics: { foregroundLog: false },
  updates: { look: true, onQuit: true },
  wallpaper: { on: true, scene: "study", offer: false, moments: "all", visitor: true },
  quiet: { asked: false, until: null, withWindows: true },
  tour: { spoken: true, offered: false },
  cinema: { on: false, name: "", line: null, disk: null },
  widgetLayout: {},
  cards: fixture.cardsDefaults,
  theme: fixture.themeDefaults,
};
/** On his desktop, locked: free for a tour. */
const ON_SCREEN = { ...fixture.statusSamples.parked, parked: false };
/** The mouse hook out while he is hidden, and in. */
const HOOK_OUT = {
  on: true, installed: false, why: fixture.hookOff.hidden, events: 0, presses: 0, onShape: 0, covered: 0, taken: 0,
  gestures: 0, slowestMicros: 0, putBack: 0, panicked: false,
};
const HOOK_IN = { ...HOOK_OUT, installed: true, why: null, events: 812, presses: 9, slowestMicros: 41 };
const AUTOSTART_OFF = { state: "off", target: null };
const EXE = "C:\\Users\\owner\\AppData\\Local\\Mister Fritz\\mister-fritz-desktop.exe";
const AUTOSTART_ON = { state: "on", target: EXE };
/** His voice not here, and here. */
const VOICE_NONE = { installed: false, missing: ["onnxruntime.dll"], fetching: null, failed: null, size: 121_758_895 };
const VOICE_THERE = { ...VOICE_NONE, installed: true, missing: [] };
const MODEL = {
  from: "folder", path: "C:\\data\\avatar\\fritz.vrm", found: false, bytes: null, tooBig: false,
  wearing: "placeholder", loadError: null, changed: false,
};

const PLEX_OFF = {
  enabled: false, beside: false, server: "away", version: "", why: "", sign_in: "out", page: "", account: "", plex_pass: false, open_outside: false,
  newer: "", watching: 0, libraries: [],
};

let calls: { cmd: string; args: Args }[];
let answers: Record<string, (args: Args) => unknown>;
/** The page's listeners, by event, as Tauri's event plugin keeps them. */
let callbacks: Map<number, (data: unknown) => void>;
let listeners: Map<string, number[]>;

/** The shell sends an event, as Tauri delivers one. */
const emit = (event: string, payload: unknown) => {
  for (const id of listeners.get(event) ?? []) callbacks.get(id)?.({ event, id, payload });
};

beforeEach(() => {
  calls = [];
  answers = {
    get_settings: () => SETTINGS,
    avatar_status: () => fixture.statusSamples.arranging,
    avatar_model: () => MODEL,
    get_token_present: () => true,
    companion_status: () => fixture.companionStatusSamples.online,
    hotkeys_bound: () => ({ prompt: "Ctrl+Alt+F", arrange: "Ctrl+Alt+A", park: "Ctrl+Alt+H", ptt: "Ctrl+Alt+V" }),
    hotkeys_typed: () => ({ prompt: null, arrange: null, park: null, ptt: null }),
    control_opening: () => null,
    mouse_hook_status: () => HOOK_OUT,
    sharing_refused: () => false,
    settings_kept: () => "yes",
    first_day: () => null,
    autostart_status: () => AUTOSTART_OFF,
    voice_status: () => VOICE_NONE,
    microphones: () => fixture.microphonesSample,
    hearing_status: () => fixture.hearingStatusSamples.deaf,
    google_parts_status: () => fixture.googlePartsSamples.none,
    google_client: () => fixture.googleClientSamples.none,
    google_account: () => fixture.googleAccountSamples.out,
    update_status: () => fixture.updateSamples.none,
    brain_host_status: () => fixture.brainHostSamples.none,
    widget_layout_view: () => fixture.layoutViewSample,
    widget_states: () => fixture.widgetStatesSample,
    // Settings › About you asks what he holds once he's online.
    gw2_ask: () => ({ text: "I hold no Guild Wars 2 key of yours.", enabled: true, held: false }),
    begin_afresh: () => "A new conversation, then.",
    banner_ask: () => ({ text: "Tonight it would show the full moon.", up: false, picture: "iVBORw0KGgo=" }),
    // Settings › Plex asks how it stands once he's online, too.
    plex_ask: () => ({ text: "", done: true, state: PLEX_OFF, places: null, people: null, cinema: null }),
    plex_server_status: () => fixture.plexServerSamples.none,
    converter_status: () => fixture.converterSamples.unwanted,
    web_server_status: () => fixture.webServerSamples.unwanted,
    door_status: () => fixture.doorSamples.unwanted,
    cinema_status: () => fixture.cinemaSamples.off,
    "plugin:event|listen": (a) => {
      const event = a.event as string;
      listeners.set(event, [...(listeners.get(event) ?? []), a.handler as number]);
      return a.handler;
    },
    "plugin:event|unlisten": () => null,
    "plugin:app|version": () => "0.1.0",
  };
  let next = 1;
  callbacks = new Map();
  listeners = new Map();
  Object.assign(window, {
    matchMedia: (media: string) => ({ matches: false, media, addEventListener() {}, removeEventListener() {} }),
    __TAURI_INTERNALS__: {
      metadata: { currentWindow: { label: "control" }, currentWebview: { windowLabel: "control", label: "control" } },
      async invoke(cmd: string, args: Args = {}) {
        calls.push({ cmd, args });
        const answer = answers[cmd];
        if (!answer) throw new Error(`the mock has no answer for ${cmd}`);
        return answer(args);
      },
      transformCallback: (cb: (data: unknown) => void) => {
        const id = next++;
        callbacks.set(id, cb);
        return id;
      },
      unregisterCallback() {},
    },
    __TAURI_EVENT_PLUGIN_INTERNALS__: { unregisterListener() {} },
  });
});

const UNSCROLLED = Element.prototype.scrollIntoView;
afterEach(() => {
  Element.prototype.scrollIntoView = UNSCROLLED;
  document.documentElement.removeAttribute("data-theme");
});

const asked = (cmd: string) => calls.filter((c) => c.cmd === cmd);

type View = ReturnType<typeof render>;
/** The row with this title, and what it says went wrong, if anything. */
const rowOf = (view: View, title: string): HTMLElement =>
  [...view.container.querySelectorAll(".row-title")].find((t) => t.textContent === title)?.closest<HTMLElement>(".row") as HTMLElement;
const saidOn = (view: View, title: string): string | null => rowOf(view, title).querySelector("[role=alert]")?.textContent ?? null;

/** The first run, left for Settings: once where it was left is kept. */
const leaves = async (view: View): Promise<void> => {
  fireEvent.click(view.getByRole("button", { name: /^(Finish later|Go to Settings)$/ }));
  await waitFor(() => expect(view.container.querySelector("[data-view=wizard]")).toBeNull());
};

/** What the page scrolls to, by its id, while a test runs. */
const scrolls = (): string[] => {
  const shown: string[] = [];
  Element.prototype.scrollIntoView = function (this: Element) {
    shown.push(this.id);
  };
  return shown;
};

/** A key pressed anywhere in the window, as the capture listens for it. */
const press = (key: string, more: KeyboardEventInit = {}) =>
  window.dispatchEvent(new KeyboardEvent("keydown", { key, cancelable: true, bubbles: true, ...more }));

describe("the control window", () => {
  it("says LOCAL in its title bar only while the shell says his brain is on this PC (plan 22, R4)", async () => {
    answers.companion_status = () => ({ ...fixture.companionStatusSamples.online, local: true });
    const view = render(() => <App />);
    const mark = () => view.container.querySelector(".titlebar-local")?.textContent?.trim();
    await waitFor(() => expect(mark()).toBe("LOCAL · NO ACCOUNT"));
    emit("companion:status", { ...fixture.companionStatusSamples.online, local: false });
    await waitFor(() => expect(mark()).toBe("NO ACCOUNT"));
  });

  /** Plan 28, F18. */
  it("says on his name bar how he stands, and does the one thing that fits", async () => {
    answers.companion_status = () => ({ ...fixture.companionStatusSamples.online, local: true });
    for (const cmd of ["ask_him", "companion_connect", "restart_brain"]) answers[cmd] = () => null;
    answers.set_parked = (a) => ({ ...fixture.statusSamples.arranging, mode: "locked", parked: a.on });
    const shown = scrolls();
    const view = render(() => <App />);
    const line = () => view.container.querySelector(".namebar-line")?.textContent;
    const act = (name: string) => fireEvent.click(within(view.container.querySelector<HTMLElement>(".namebar")!).getByRole("button", { name }));
    await waitFor(() => expect(line()).toBe("On duty, on this PC"));
    act("Ask him…");
    expect(asked("ask_him")).toHaveLength(1);
    emit("avatar:status", { ...fixture.statusSamples.parked });
    await waitFor(() => expect(line()).toBe("On duty, out of sight"));
    act("Show him");
    await waitFor(() => expect(line()).toBe("On duty, on this PC"));
    expect(asked("set_parked").map((c) => c.args)).toEqual([{ on: false }]);
    const lost = { ...fixture.companionStatusSamples.offline, local: true };
    emit("companion:status", lost);
    await waitFor(() => expect(line()).toBe("Can't reach his brain"));
    act("Try now");
    expect(asked("companion_connect")).toHaveLength(1);
    emit("companion:status", { ...lost, host: "failed" });
    await waitFor(() => expect(line()).toBe("His brain isn't running"));
    // Refused, it is said at the window's foot, and is old news once he
    // stands another way.
    answers.restart_brain = () => {
      throw "there is no brain to start";
    };
    act("Start it now");
    await waitFor(() => expect(view.container.querySelector(".problem")).toHaveTextContent("Couldn't start his brain: there is no brain to start"));
    emit("companion:status", { ...fixture.companionStatusSamples.refused, reason: "token", local: true });
    await waitFor(() => expect(line()).toBe("His brain refused the access code"));
    expect(view.container.querySelector(".problem")).toBeNull();
    act("Enter it");
    expect(shown).toContain("brain");
    emit("settings:changed", { ...SETTINGS, audio: { ...SETTINGS.audio, muted: true } });
    await waitFor(() => expect(view.container.querySelector(".namebar .fmark-muted")).not.toBeNull());
  });

  it("says on his name bar when the brain he runs has no models, and goes to where they are fetched", async () => {
    answers.companion_status = () => ({ ...fixture.companionStatusSamples.online, local: true });
    answers.brain_host_status = () => fixture.brainHostSamples.running;
    let know!: (s: unknown) => void;
    answers.setup_status = () => new Promise((r) => (know = r));
    const shown = scrolls();
    const view = render(() => <App />);
    const line = () => view.container.querySelector(".namebar-line")?.textContent;
    await waitFor(() => expect(asked("setup_status").length).toBeGreaterThan(0));
    await waitFor(() => expect(line(), "nothing claimed before it is known").toBe("On duty, on this PC"));
    know(fixture.setupSamples.fresh);
    await waitFor(() => expect(line()).toBe("He has no models yet"));
    fireEvent.click(view.getByRole("button", { name: "See to it" }));
    expect(shown).toContain("brain");
    expect(view.container.querySelector("#brain")).toHaveTextContent("His models");
  });

  it("knows whether a key or the pointer was last used, for what may move (plan 28, F16)", () => {
    const keys = () => document.documentElement.hasAttribute("data-keys");
    const view = render(() => <App />);
    fireEvent.keyDown(document.body, { key: "Tab" });
    expect(keys()).toBe(true);
    fireEvent.pointerDown(document.body);
    expect(keys()).toBe(false);
    fireEvent.keyDown(document.body, { key: "Tab" });
    view.unmount();
    expect(keys(), "gone with the page").toBe(false);
  });

  it("turns clicks on him off and on, and never his eyes", async () => {
    answers.set_setting = (a) => ({ ...SETTINGS, avatar: { ...SETTINGS.avatar, clicks: a.value } });
    const view = render(() => <App />);
    const toggle = await waitFor(() => view.getByRole("switch", { name: "Clicks on him" }));
    expect(toggle).toHaveAttribute("aria-checked", "true");
    fireEvent.click(toggle);
    await waitFor(() => expect(view.getByRole("switch", { name: "Clicks on him" })).toHaveAttribute("aria-checked", "false"));
    fireEvent.click(view.getByRole("switch", { name: "Clicks on him" }));
    await waitFor(() => expect(asked("set_setting")).toHaveLength(2));
    expect(asked("set_setting").map((c) => c.args)).toEqual([
      { path: "avatar.clicks", value: false },
      { path: "avatar.clicks", value: true },
    ]);
    expect(view.getByRole("switch", { name: "His eyes follow the cursor" })).toHaveAttribute("aria-checked", "true");
  });

  it("keeps him from heeding Windows, and never asks for his quiet itself", async () => {
    answers.set_setting = (a) => ({ ...SETTINGS, quiet: { ...SETTINGS.quiet, withWindows: a.value } });
    const view = render(() => <App />);
    const toggle = await waitFor(() => view.getByRole("switch", { name: "Quiet when you're busy" }));
    expect(toggle).toHaveAttribute("aria-checked", "true");
    expect(view.getByText(QUIET_DESC)).toBeInTheDocument();
    fireEvent.click(toggle);
    await waitFor(() => expect(view.getByRole("switch", { name: "Quiet when you're busy" })).toHaveAttribute("aria-checked", "false"));
    expect(asked("set_setting").map((c) => c.args)).toEqual([{ path: "quiet.withWindows", value: false }]);
  });

  it("keeps him out of screen shares, says what still shows, and says so when Windows won't", async () => {
    const name = "Keep him out of screen shares and recordings";
    answers.set_setting = (a) => ({ ...SETTINGS, avatar: { ...SETTINGS.avatar, hiddenFromCapture: a.value } });
    const view = render(() => <App />);
    const toggle = await waitFor(() => view.getByRole("switch", { name }));
    expect(toggle, "off until the owner says").toHaveAttribute("aria-checked", "false");
    expect(toggle.closest(".row")!.querySelector(".row-desc")).toHaveTextContent(SHARING_DESC);
    fireEvent.click(toggle);
    await waitFor(() => expect(view.getByRole("switch", { name })).toHaveAttribute("aria-checked", "true"));
    expect(asked("set_setting").map((c) => c.args)).toEqual([{ path: "avatar.hiddenFromCapture", value: true }]);
    answers.set_setting = () => {
      throw "Windows wouldn't let screen shares show him (No.)";
    };
    fireEvent.click(view.getByRole("switch", { name }));
    await waitFor(() => expect(saidOn(view, name)).toBe("Couldn't change whether screen shares show him: Windows wouldn't let screen shares show him (No.)"));
    expect(view.getByRole("switch", { name }), "as it still is").toHaveAttribute("aria-checked", "true");
  });

  /** Plan 27, no. 140: every switch showed as changed, and was back at the
   * next start. */
  it("says it where what is changed isn't kept, for as long as it isn't", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      const alerts = () => view.queryAllByRole("alert").map((a) => a.textContent);
      const view = render(() => <App />);
      const name = "His eyes follow the cursor";
      await waitFor(() => expect(view.getByRole("switch", { name })).toBeEnabled());
      await waitFor(() => expect(asked("settings_kept").length).toBeGreaterThan(0));
      expect(alerts()).toEqual([]);
      answers.set_setting = (a) => ({ ...SETTINGS, avatar: { ...SETTINGS.avatar, lookatCursor: a.value } });
      answers.settings_kept = () => "unsaved";
      fireEvent.click(view.getByRole("switch", { name }));
      await waitFor(() => expect(alerts()).toEqual([NOT_KEPT.unsaved]));
      expect(view.queryByRole("button", { name: "Dismiss" }), "nothing puts it away").toBeNull();
      // Another answer than those it knows changes nothing.
      answers.settings_kept = () => "perhaps";
      const before = asked("settings_kept").length;
      await vi.advanceTimersByTimeAsync(KEPT_LOOK_MS + 100);
      expect(asked("settings_kept").length).toBe(before + 1);
      expect(alerts()).toEqual([NOT_KEPT.unsaved]);
      // Saved by his next look, with nothing changed again.
      answers.settings_kept = () => "yes";
      await vi.advanceTimersByTimeAsync(KEPT_LOOK_MS + 100);
      await waitFor(() => expect(alerts()).toEqual([]));
      const once = asked("settings_kept").length;
      await vi.advanceTimersByTimeAsync(3 * KEPT_LOOK_MS);
      expect(asked("settings_kept").length, "and it is asked no more").toBe(once);
    } finally {
      vi.useRealTimers();
    }
  });

  it("says it at once where his settings couldn't be read, in the first run too", async () => {
    answers.settings_kept = () => "unread";
    answers.control_opening = () => "wizard";
    const view = render(() => <App />);
    await waitFor(() => expect(view.getByRole("alert")).toHaveTextContent("quit him and start him again"));
    expect(view.container.querySelector(".wizard-title")).not.toBeNull();
  });

  it("says when Windows lets screen shares show him all the same, until a change holds", async () => {
    const name = "Keep him out of screen shares and recordings";
    const kept = (on: boolean) => ({ ...SETTINGS, avatar: { ...SETTINGS.avatar, hiddenFromCapture: on } });
    answers.get_settings = () => kept(true);
    answers.sharing_refused = () => true;
    const view = render(() => <App />);
    const refused = () => view.container.textContent!.includes(SHARING_REFUSED);
    await waitFor(() => expect(refused()).toBe(true));
    const settled = () => new Promise((r) => setTimeout(r, 20));
    const count = () => asked("sharing_refused").length;
    // An answer that isn't one changes nothing, either way.
    const again = async (answer: unknown) => {
      const before = count();
      answers.sharing_refused = () => answer;
      window.dispatchEvent(new Event("focus"));
      await waitFor(() => expect(count()).toBeGreaterThan(before));
      await settled();
    };
    await again("yes");
    expect(refused()).toBe(true);
    answers.set_setting = (a) => kept(a.value as boolean);
    let late!: (r: boolean) => void;
    answers.sharing_refused = () => new Promise<boolean>((r) => (late = r));
    const off = count();
    fireEvent.click(view.getByRole("switch", { name }));
    await waitFor(() => expect(view.getByRole("switch", { name })).toHaveAttribute("aria-checked", "false"));
    await waitFor(() => expect(count(), "asked again after the change").toBe(off + 1));
    expect(refused(), "off, there is nothing to refuse").toBe(false);
    answers.sharing_refused = () => false;
    fireEvent.click(view.getByRole("switch", { name }));
    await waitFor(() => expect(view.getByRole("switch", { name })).toHaveAttribute("aria-checked", "true"));
    await waitFor(() => expect(count()).toBe(off + 2));
    await waitFor(() => expect(refused()).toBe(false));
    late(true);
    await settled();
    expect(refused(), "an older answer than the newest").toBe(false);
    await again("yes");
    expect(refused()).toBe(false);
  });

  it("says where the mouse hook stands, as the shell says it, and asks again after the switch and on focus", async () => {
    answers.set_setting = (a) => ({ ...SETTINGS, avatar: { ...SETTINGS.avatar, clicks: a.value } });
    const view = render(() => <App />);
    await waitFor(() => expect(view.getByText("Out: he's hidden.")).toBeInTheDocument());
    // The shell's word that it went in.
    emit("hook:status", HOOK_IN);
    await waitFor(() => expect(view.getByText("In while he or a card that opens is there to click; the slowest answer took 0.04 ms.")).toBeInTheDocument());
    // Something that isn't a status is no word at all.
    emit("hook:status", { installed: "yes" });
    await new Promise((r) => setTimeout(r, 0));
    expect(view.getByText("In while he or a card that opens is there to click; the slowest answer took 0.04 ms.")).toBeInTheDocument();
    // Asked again after the switch.
    const before = asked("mouse_hook_status").length;
    answers.mouse_hook_status = () => ({ ...HOOK_OUT, on: false, why: fixture.hookOff.switch });
    fireEvent.click(view.getByRole("switch", { name: "Clicks on him" }));
    await waitFor(() => expect(view.getByText("Out: clicks on him are off in Settings.")).toBeInTheDocument());
    expect(asked("mouse_hook_status").length).toBe(before + 1);
    // And when the window comes forward.
    answers.mouse_hook_status = () => HOOK_IN;
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(view.getByText("In while he or a card that opens is there to click; the slowest answer took 0.04 ms.")).toBeInTheDocument());
    expect(asked("mouse_hook_status").length).toBe(before + 2);
  });

  it("says on Clicks on him that it doesn't work, not under Advanced alone (plan 22, R21)", async () => {
    const view = render(() => <App />);
    await waitFor(() => expect(view.getByText("Out: he's hidden.").closest("details")).not.toBeNull());
    expect(view.getByRole("switch", { name: "Record which app has the keyboard" }).closest("details")).not.toBeNull();
    const row = () => view.getByRole("switch", { name: "Clicks on him" }).closest(".row")!;
    expect(row().querySelector("[role=alert]")).toBeNull();
    emit("hook:status", { ...HOOK_IN, panicked: true });
    await waitFor(() => expect(row().querySelector("[role=alert]")).toHaveTextContent("This stopped working"));
    emit("hook:status", HOOK_IN);
    await waitFor(() => expect(row().querySelector("[role=alert]")).toBeNull());
  });

  /** Whoever installed him never has to know what his parts are called. */
  it("says nothing in a developer's words outside Advanced, for a brain Fritz runs (plan 22, R21)", async () => {
    answers.brain_host_status = () => fixture.brainHostSamples.running;
    answers.setup_status = () => fixture.setupSamples.fresh;
    const view = render(() => <App />);
    await waitFor(() => expect(view.container.querySelector("section#data details")).not.toBeNull());
    const page = view.container.cloneNode(true) as HTMLElement;
    for (const fold of page.querySelectorAll("details")) fold.remove();
    const words = /[A-Z]{3,}_[A-Z]+|\.env\b|settings\.json|vrmPath|Spike|hook|espeak|ONNX|workspace-mcp|foreground\.log|README|\btoken/;
    for (const row of page.querySelectorAll(".row, .section-desc, .section-line, .figure")) expect(row.textContent).not.toMatch(words);
    expect([...view.container.querySelectorAll("details > summary[aria-label]")].map((s) => s.getAttribute("aria-label"))).toEqual([
      "Advanced, Model", "Advanced, Brain", "Advanced, Documents & data", "Advanced, Diagnostics",
    ]);
  });

  it("an answer read before the shell's word can't undo it", async () => {
    let answer: (v: unknown) => void = () => {};
    answers.mouse_hook_status = () => new Promise((r) => (answer = r));
    const view = render(() => <App />);
    await waitFor(() => expect(asked("mouse_hook_status")).toHaveLength(1));
    emit("hook:status", HOOK_IN);
    await waitFor(() => expect(view.getByText("In while he or a card that opens is there to click; the slowest answer took 0.04 ms.")).toBeInTheDocument());
    answer(HOOK_OUT);
    await new Promise((r) => setTimeout(r, 0));
    expect(view.queryByText("Out: he's hidden.")).toBeNull();
  });

  it("starts him with Windows and stops, through the shell, the switch following its word", async () => {
    answers.set_autostart = (a) => (a.on ? AUTOSTART_ON : AUTOSTART_OFF);
    const view = render(() => <App />);
    const toggle = () => view.getByRole("switch", { name: "Start with Windows" });
    await waitFor(() => expect(toggle()).toBeEnabled());
    expect(view.container.querySelector("section#fritz")).toContainElement(toggle());
    expect(toggle()).toHaveAttribute("aria-checked", "false");
    expect(view.getByText(AUTOSTART_DOES)).toBeInTheDocument();
    fireEvent.click(toggle());
    await waitFor(() => expect(toggle()).toHaveAttribute("aria-checked", "true"));
    expect(view.getByText(`${AUTOSTART_DOES} It starts ${EXE}.`)).toBeInTheDocument();
    fireEvent.click(toggle());
    await waitFor(() => expect(toggle()).toHaveAttribute("aria-checked", "false"));
    expect(asked("set_autostart").map((c) => c.args)).toEqual([{ on: true }, { on: false }]);
  });

  it("leaves Start with Windows to Task Manager while it has him off there", async () => {
    answers.autostart_status = () => ({ state: "offInTaskManager", target: EXE });
    const view = render(() => <App />);
    await waitFor(() => expect(view.getByText("Turned off in Task Manager's Startup apps: turn it back on there.")).toBeInTheDocument());
    const toggle = view.getByRole("switch", { name: "Start with Windows" });
    expect(toggle).toHaveAttribute("aria-checked", "false");
    expect(toggle).toBeDisabled();
  });

  it("gives a tour from Fritz's section in any build, and says why one is refused", async () => {
    vi.stubEnv("DEV", false);
    answers.tour_start = () => null;
    answers.avatar_status = () => ON_SCREEN;
    const view = render(() => <App />);
    vi.unstubAllEnvs();
    const button = () => view.getByRole("button", { name: "Give a tour" });
    await waitFor(() => expect(waits(button())).toBe(false));
    fireEvent.click(button());
    await waitFor(() => expect(asked("tour_start")).toHaveLength(1));
    expect(asked("tour_start")[0].args).toEqual({ carryOn: false });
    answers.tour_start = () => {
      throw "Fritz is being arranged: lock him in place first.";
    };
    fireEvent.click(button());
    await waitFor(() => expect(saidOn(view, "Give a tour")).toBe("Couldn't give a tour: Fritz is being arranged: lock him in place first."));
    // Unavailable while he is arranged or his window closes, and its row
    // says so; hidden, he is shown for it.
    for (const [s, on] of [["arranging", false], ["watchdog", false], ["closed", false], ["parked", true]] as const) {
      emit(STATUS_EVENT, fixture.statusSamples[s]);
      await waitFor(() => expect(waits(button()), s).toBe(!on));
      expect(rowOf(view, "Give a tour").querySelector(".row-desc"), s).toHaveTextContent(on ? TOUR_DESC : /^(Press Esc|Show him) first/);
    }
  });

  /** Plan 22, R30: a tour that stopped. */
  describe("offering to carry on with a tour that stopped", () => {
    const { seq, left: at } = fixture.tourLeftSample;
    const OFFER = "Carry on from The study";
    const desc = (view: ReturnType<typeof render>) => rowOf(view, "Give a tour").querySelector(".row-desc")!;
    beforeEach(() => {
      answers.tour_start = () => null;
      answers.avatar_status = () => ON_SCREEN;
    });

    it("says why, and goes on from there with the button the focus is on", async () => {
      const view = render(() => <App />);
      const button = await waitFor(() => {
        const b = view.getByRole("button", { name: "Give a tour" });
        expect(waits(b)).toBe(false);
        return b;
      });
      expect(view.queryByRole("button", { name: /^Start again/ })).toBeNull();
      button.focus();
      fireEvent.click(button);
      emit("tour:left", { seq, left: { ...at, why: "reminder" } });
      expect(desc(view)).toHaveTextContent("The tour stopped for a reminder. Carry on from The study?");
      // The same button, still with the focus, says it all as it is come to.
      const on = view.getByRole("button", { name: OFFER });
      expect(on).toBe(button);
      expect(on).toHaveTextContent("Carry on");
      expect(document.activeElement).toBe(on);
      expect(on).toHaveAccessibleDescription("The tour stopped for a reminder. Carry on from The study?");
      fireEvent.click(on);
      await waitFor(() => expect(asked("tour_start").map((c) => c.args)).toEqual([{ carryOn: false }, { carryOn: true }]));
      // Given again: nothing is left of it.
      emit("tour:left", { seq: seq + 1, left: null });
      expect(view.getByRole("button", { name: "Give a tour" })).toBe(button);
      expect(button).not.toHaveAttribute("aria-describedby");
      expect(desc(view)).toHaveTextContent(TOUR_DESC);
      expect(view.queryByRole("button", { name: /^Start again/ })).toBeNull();
    });

    it("starts again too, the focus left on the button that stays", async () => {
      answers.tour_left = () => ({ seq, left: at });
      const view = render(() => <App />);
      const again = await waitFor(() => view.getByRole("button", { name: "Start again" }));
      await waitFor(() => expect(waits(again)).toBe(false));
      expect(again).toHaveAccessibleDescription("Give a tour");
      again.focus();
      fireEvent.click(again);
      await waitFor(() => expect(asked("tour_start").map((c) => c.args)).toEqual([{ carryOn: false }]));
      const stays = view.getByRole("button", { name: OFFER });
      expect(document.activeElement).toBe(stays);
      // Given, and the button that was pressed goes with the offer.
      await new Promise((r) => setTimeout(r, 0));
      emit("tour:left", { seq: seq + 1, left: null });
      expect(view.queryByRole("button", { name: "Start again" })).toBeNull();
      expect(document.activeElement).toBe(stays);
      expect(stays).toHaveTextContent("Give a tour");
    });

    it("has the focus back on Start again when it is refused, so pressing it again starts again", async () => {
      answers.tour_left = () => ({ seq, left: at });
      answers.tour_start = () => {
        throw "Fritz is at a card just now.";
      };
      const view = render(() => <App />);
      const again = await waitFor(() => view.getByRole("button", { name: "Start again" }));
      await waitFor(() => expect(waits(again)).toBe(false));
      again.focus();
      fireEvent.click(again);
      await waitFor(() => expect(saidOn(view, "Give a tour")).toBe("Couldn't give a tour: Fritz is at a card just now."));
      expect(document.activeElement).toBe(again);
      // Gone elsewhere meanwhile, it is left there.
      fireEvent.click(again);
      const hide = view.getByRole("button", { name: "Hide" });
      hide.focus();
      await waitFor(() => expect(asked("tour_start")).toHaveLength(2));
      await new Promise((r) => setTimeout(r, 0));
      expect(document.activeElement).toBe(hide);
      expect(asked("tour_start").map((c) => c.args)).toEqual([{ carryOn: false }, { carryOn: false }]);
    });

    it("no longer says why one was refused, once the tour that was on has stopped", async () => {
      answers.tour_start = () => {
        throw "A tour is on already.";
      };
      const view = render(() => <App />);
      const give = await waitFor(() => view.getByRole("button", { name: "Give a tour" }));
      await waitFor(() => expect(waits(give)).toBe(false));
      fireEvent.click(give);
      await waitFor(() => expect(saidOn(view, "Give a tour")).toBe("Couldn't give a tour: A tour is on already."));
      emit("tour:left", "nonsense");
      expect(saidOn(view, "Give a tour")).not.toBeNull();
      emit("tour:left", { seq, left: at });
      expect(saidOn(view, "Give a tour")).toBeNull();
      // One that ended by itself leaves nothing to carry on, but is over.
      emit("tour:left", { seq: seq + 1, left: null });
      fireEvent.click(view.getByRole("button", { name: "Give a tour" }));
      await waitFor(() => expect(saidOn(view, "Give a tour")).not.toBeNull());
      emit("tour:left", { seq: seq + 2, left: null });
      expect(saidOn(view, "Give a tour")).toBeNull();
    });

    it("keeps the newest it has heard, whichever came last", async () => {
      let answer!: (v: unknown) => void;
      answers.tour_left = () => new Promise((r) => (answer = r));
      const view = render(() => <App />);
      await waitFor(() => expect(asked("tour_left").length).toBeGreaterThan(0));
      emit("tour:left", { seq: 12, left: { why: "hide", step: 4 } });
      answer({ seq: 11, left: null });
      await new Promise((r) => setTimeout(r, 0));
      expect(desc(view)).toHaveTextContent("The tour stopped as you hid him.");
      emit("tour:left", { seq: 10, left: null });
      emit("tour:left", { seq: 13, left: { why: "bored", step: 4 } });
      expect(desc(view)).toHaveTextContent("The tour stopped as you hid him.");
      emit("tour:left", { seq: 13, left: null });
      expect(desc(view)).not.toHaveTextContent("The tour stopped");
    });

    it("waits while he is arranged, both buttons, saying why it stopped too", async () => {
      answers.avatar_status = () => fixture.statusSamples.arranging;
      answers.tour_left = () => ({ seq, left: { why: "arrange", step: 7 } });
      const view = render(() => <App />);
      await waitFor(() => expect(desc(view)).toHaveTextContent("The tour stopped so you could arrange him. Press Esc first: you're arranging him."));
      for (const name of [OFFER, "Start again"]) {
        const b = view.getByRole("button", { name });
        expect(waits(b), name).toBe(true);
        fireEvent.click(b);
      }
      expect(asked("tour_start")).toEqual([]);
    });

    it("gives it from its start when it stopped on its first step, and says what was refused", async () => {
      answers.tour_left = () => ({ seq, left: { why: "fullscreen", step: 0 } });
      const view = render(() => <App />);
      await waitFor(() => expect(desc(view)).toHaveTextContent(`The tour stopped for a fullscreen app or the lock screen. ${TOUR_DESC}`));
      expect(view.queryByRole("button", { name: "Start again" })).toBeNull();
      const give = view.getByRole("button", { name: "Give a tour" });
      await waitFor(() => expect(waits(give)).toBe(false));
      fireEvent.click(give);
      await waitFor(() => expect(asked("tour_start").map((c) => c.args)).toEqual([{ carryOn: false }]));
      answers.tour_start = () => {
        throw "Fritz has stepped aside for a fullscreen app.";
      };
      emit("tour:left", { seq: seq + 2, left: at });
      fireEvent.click(view.getByRole("button", { name: OFFER }));
      await waitFor(() => expect(saidOn(view, "Give a tour")).toBe("Couldn't carry on the tour: Fritz has stepped aside for a fullscreen app."));
    });
  });

  it("says a refused Start with Windows on its row, the switch as it was", async () => {
    answers.set_autostart = () => {
      throw "couldn't save the shortcut: Access is denied.";
    };
    const view = render(() => <App />);
    const toggle = () => view.getByRole("switch", { name: "Start with Windows" });
    await waitFor(() => expect(toggle()).toBeEnabled());
    fireEvent.click(toggle());
    await waitFor(() => expect(saidOn(view, "Start with Windows")).toBe("Couldn't start him with Windows: couldn't save the shortcut: Access is denied."));
    expect(toggle()).toHaveAttribute("aria-checked", "false");
  });

  it("says on its row when the shell can't tell, until it can", async () => {
    answers.autostart_status = () => {
      throw "couldn't find the Startup folder: The system cannot find the file specified.";
    };
    const view = render(() => <App />);
    const row = () => view.getByRole("switch", { name: "Start with Windows" }).closest(".row")!;
    await waitFor(() => expect(row().querySelector("[role=alert]")).toHaveTextContent(
      "Couldn't tell whether he starts with Windows: couldn't find the Startup folder: The system cannot find the file specified.",
    ));
    expect(view.getByRole("switch", { name: "Start with Windows" })).toBeDisabled();
    answers.autostart_status = () => AUTOSTART_ON;
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(view.getByRole("switch", { name: "Start with Windows" })).toHaveAttribute("aria-checked", "true"));
    expect(row().querySelector("[role=alert]")).toBeNull();
  });

  it("asks again on focus, and a read sent before a change can't undo it", async () => {
    let answer: (v: unknown) => void = () => {};
    answers.set_autostart = () => AUTOSTART_ON;
    const view = render(() => <App />);
    const toggle = () => view.getByRole("switch", { name: "Start with Windows" });
    await waitFor(() => expect(toggle()).toBeEnabled());
    answers.autostart_status = () => new Promise((r) => (answer = r));
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(asked("autostart_status")).toHaveLength(2));
    fireEvent.click(toggle());
    await waitFor(() => expect(toggle()).toHaveAttribute("aria-checked", "true"));
    answer(AUTOSTART_OFF);
    await new Promise((r) => setTimeout(r, 0));
    expect(toggle()).toHaveAttribute("aria-checked", "true");
    // Something that isn't a status is no word at all.
    answers.autostart_status = () => ({ state: "maybe", target: null });
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(asked("autostart_status")).toHaveLength(3));
    await new Promise((r) => setTimeout(r, 0));
    expect(toggle()).toHaveAttribute("aria-checked", "true");
  });

  it("names the key Windows holds, not the one set, and none when it holds none", async () => {
    answers.get_settings = () => ({ ...SETTINGS, hotkeys: { ...SETTINGS.hotkeys, arrange: "Ctrl+Alt+Nope" } });
    answers.avatar_status = () => ({ ...ON_SCREEN, canArrange: true });
    answers.hotkeys_bound = () => ({ prompt: "Ctrl+Alt+F", arrange: "Ctrl+Alt+A", park: null, ptt: "Ctrl+Alt+V" });
    const view = render(() => <App />);
    await waitFor(() => expect(view.getByText(/Esc locks him there\. Or press Ctrl\+Alt\+A\.$/)).toBeInTheDocument());
    expect(view.queryByText(/Or press Ctrl\+Alt\+Nope/)).toBeNull();
    expect(view.queryByText(/Or press Ctrl\+Alt\+H/)).toBeNull();
    expect(view.getByText(/^Not working: he couldn't have Ctrl\+Alt\+H/)).toBeInTheDocument();
    expect(view.getByText(/^Working on Ctrl\+Alt\+A: Ctrl\+Alt\+Nope couldn't be used/)).toBeInTheDocument();
  });

  it("binds a key through set_hotkey, shows what comes back, and asks again what is held", async () => {
    const after = { ...SETTINGS, hotkeys: { ...SETTINGS.hotkeys, prompt: "Ctrl+Alt+K" } };
    answers.set_hotkey = () => after;
    const view = render(() => <App />);
    const capture = await waitFor(() => view.getByRole("button", { name: "Ask Fritz hotkey: Ctrl Alt F" }));
    const boundBefore = asked("hotkeys_bound").length;
    answers.hotkeys_bound = () => ({ prompt: "Ctrl+Alt+K", arrange: "Ctrl+Alt+A", park: "Ctrl+Alt+H", ptt: "Ctrl+Alt+V" });
    fireEvent.click(capture, { detail: 1 });
    press("k", { ctrlKey: true, altKey: true });
    await waitFor(() => expect(view.getByRole("button", { name: "Ask Fritz hotkey: Ctrl Alt K" })).toBeInTheDocument());
    expect(asked("set_hotkey").map((c) => c.args)).toEqual([{ action: "prompt", accelerator: "Ctrl+Alt+K" }]);
    expect(asked("set_setting")).toEqual([]);
    await waitFor(() => expect(asked("hotkeys_bound").length).toBe(boundBefore + 1));
    // What is held, asked again, is what the row goes by: the new key works.
    await waitFor(() => expect(view.getByText(HOTKEY_DOES.prompt)).toBeInTheDocument());
    expect(view.queryByText(/^Working on /)).toBeNull();
  });

  it("says what a key would type, asked again with the keys and as the window comes forward", async () => {
    const none = { prompt: null, arrange: null, park: null, ptt: null };
    answers.hotkeys_typed = () => fixture.hotkeysTypedSample;
    const view = render(() => <App />);
    const use = await waitFor(() => view.getByRole("button", { name: "Arrange him: Use Win+Alt+A" }));
    expect(view.getByText(/AltGr\+A no longer types “ą” on your Polish keyboard/)).toBeInTheDocument();
    // Taken: what is held and what it types are both asked again.
    const count = () => asked("hotkeys_typed").length;
    const before = count();
    answers.set_hotkey = () => ({ ...SETTINGS, hotkeys: { ...SETTINGS.hotkeys, arrange: "Super+Alt+A" } });
    answers.hotkeys_bound = () => ({ prompt: "Ctrl+Alt+F", arrange: "Super+Alt+A", park: "Ctrl+Alt+H", ptt: "Ctrl+Alt+V" });
    answers.hotkeys_typed = () => none;
    fireEvent.click(use);
    await waitFor(() => expect(view.getByRole("button", { name: "Arrange him hotkey: Win Alt A" })).toBeInTheDocument());
    await waitFor(() => expect(count()).toBe(before + 1));
    expect(asked("set_hotkey").map((c) => c.args)).toEqual([{ action: "arrange", accelerator: "Super+Alt+A" }]);
    await waitFor(() => expect(view.getByText(HOTKEY_DOES.arrange)).toBeInTheDocument());
    // A keyboard added since: seen as the window comes forward. Of two
    // asks, the newest answer is kept.
    let late: (v: unknown) => void = () => {};
    answers.hotkeys_typed = () => new Promise((r) => (late = r));
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(count()).toBe(before + 2));
    answers.hotkeys_typed = () => ({ ...none, ptt: { key: "Ctrl+Alt+V", types: "@", keyboard: "Czech", instead: "Super+Alt+V" } });
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(view.getByText(/AltGr\+V no longer types “@” on your Czech keyboard/)).toBeInTheDocument());
    late(none);
    await new Promise((r) => setTimeout(r, 0));
    expect(view.getByText(/AltGr\+V no longer types “@”/)).toBeInTheDocument();
    // Not told, it keeps what it had.
    answers.hotkeys_typed = () => { throw new Error("no"); };
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(count()).toBe(before + 4));
    await new Promise((r) => setTimeout(r, 0));
    expect(view.getByText(/AltGr\+V no longer types “@”/)).toBeInTheDocument();
    expect(view.queryByText(/Couldn't ask Fritz how he is/)).toBeNull();
  });

  it("has him to turn round in Settings › Model, in the theme, and in what he loads next", async () => {
    const figure = {
      turntable: new Turntable(), load: vi.fn(async () => {}), wear: vi.fn(), strike: vi.fn(), resize: vi.fn(), see: vi.fn(), attend: vi.fn(), stir: vi.fn(), close: vi.fn(),
    };
    vi.mocked(openFigure).mockReturnValue(figure as never);
    // His figure's, and the pictures' in Appearance.
    const watching: ((e: { isIntersecting: boolean }[]) => void)[] = [];
    const seen = () => watching.forEach((cb) => cb([{ isIntersecting: true }]));
    vi.stubGlobal("IntersectionObserver", class {
      constructor(cb: (e: { isIntersecting: boolean }[]) => void) {
        watching.push(cb);
      }
      observe() {}
      disconnect() {}
    });
    vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
    // Windows asks for less motion, and the file isn't the one he loaded.
    Object.assign(window, { matchMedia: (media: string) => ({ matches: true, media, addEventListener() {}, removeEventListener() {} }) });
    answers.avatar_model = () => ({ ...MODEL, found: true, bytes: 5, changed: true });
    try {
      const { findByRole, findByText, getByRole, unmount } = render(() => <App />);
      const stage = await findByRole("slider", { name: "Turn him round" });
      expect(stage.closest("section")?.id).toBe("model");
      seen();
      await waitFor(() => expect(figure.load).toHaveBeenCalledOnce());
      await waitFor(() => expect(figure.wear).toHaveBeenCalledWith(SETTINGS.theme, 0));
      expect(await findByText(/load it again and he wears it/)).toBeInTheDocument();
      emit(fixture.events.loaded, null);
      await waitFor(() => expect(figure.load).toHaveBeenCalledTimes(2));
      answers["plugin:window|hide"] = () => null;
      // Closed, by its × or by Windows, he is let go of in a minute; and he
      // is back however it is shown.
      const opened = () => vi.mocked(openFigure).mock.calls.length;
      const before = opened();
      vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
      const settle = async () => {
        for (let i = 0; i < 20; i++) await Promise.resolve();
      };
      let n = 0;
      for (const [closes, shows] of [
        [() => fireEvent.click(getByRole("button", { name: "Close" })), () => emit(fixture.events.controlShown, null)],
        [() => emit(fixture.events.controlClosed, false), () => window.dispatchEvent(new Event("focus"))],
        [() => emit(fixture.events.controlClosed, true), () => emit(fixture.events.controlShown, null)],
      ] as const) {
        closes();
        vi.advanceTimersByTime(LET_GO_MS);
        expect(figure.close).toHaveBeenCalledTimes((n += 1));
        shows();
        await settle();
        expect(opened()).toBe(before + n);
      }
      vi.useRealTimers();
      unmount();
      expect(figure.close).toHaveBeenCalledTimes(n + 1);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  /** Plan 22, R35: *Same as Windows*. */
  it("wears what Windows has for a theme left to it, he too, and changes as Windows does", async () => {
    const asks = new Map<string, { matches: boolean; cbs: Set<() => void> }>();
    Object.assign(window, {
      matchMedia: (media: string) => {
        const m = { media, matches: false, cbs: new Set<() => void>(), addEventListener: (_: string, cb: () => void) => void m.cbs.add(cb), removeEventListener: (_: string, cb: () => void) => void m.cbs.delete(cb) };
        asks.set(media, m);
        return m;
      },
    });
    const light = (on: boolean) => {
      const m = asks.get("(prefers-color-scheme: light)")!;
      m.matches = on;
      m.cbs.forEach((cb) => cb());
    };
    answers.get_settings = () => ({ ...SETTINGS, theme: { ...SETTINGS.theme, theme: "system" } });
    const view = render(() => <App />);
    const line = () => view.getByRole("radiogroup", { name: "Theme" }).closest(".row")!.querySelector(".row-desc")!.textContent;
    await waitFor(() => expect(line()).toBe("As Windows has its apps: dark, just now."));
    expect(document.documentElement.dataset.theme).toBeUndefined();
    light(true);
    expect(document.documentElement.dataset.theme).toBe("light");
    expect(line()).toBe("As Windows has its apps: light, just now.");
    // One picked is worn whatever Windows has.
    emit("settings:changed", { ...SETTINGS, theme: { ...SETTINGS.theme, theme: "dark" } });
    await waitFor(() => expect(document.documentElement.dataset.theme).toBeUndefined());
    light(false);
    light(true);
    expect(document.documentElement.dataset.theme).toBeUndefined();
    view.unmount();
    expect([...asks.values()].map((m) => m.cbs.size)).toEqual([0, 0]);
  });

  /** Plan 28, F17: the colours go out from the picture picked, and come at
   * once however else they change. */
  it("spreads the colours picked here from their picture, and puts on what is chosen by then", async () => {
    let theme = SETTINGS.theme;
    answers.set_setting = (a) => {
      theme = { ...theme, [(a.path as string).slice(6)]: a.value };
      return { ...SETTINGS, theme };
    };
    const begun: (() => void)[] = [];
    Object.assign(document, {
      startViewTransition(change: () => void) {
        begun.push(change);
        return { ready: Promise.resolve(), finished: new Promise(() => {}) };
      },
    });
    const root = document.documentElement;
    try {
      const view = render(() => <App />);
      await waitFor(() => expect(view.getByRole("radio", { name: "Ember" })).toBeEnabled());
      fireEvent.click(view.getByRole("radio", { name: "Ember" }));
      await waitFor(() => expect(begun).toHaveLength(1));
      expect(root.dataset.accent, "not before the old colours are taken").toBeUndefined();
      // The tray's Appearance has Abyssal before this one's turn comes.
      emit("settings:changed", { ...SETTINGS, theme: { ...theme, accent: "abyssal" } });
      expect(begun).toHaveLength(1);
      expect(root.dataset.accent, "nor before then by another word of it").toBeUndefined();
      begun[0]!();
      expect(root.dataset.accent, "the newest").toBe("abyssal");
      // Light or dark is picked by words, and spreads as well.
      fireEvent.click(view.getByRole("radio", { name: "Light" }));
      await waitFor(() => expect(begun).toHaveLength(2));
      // A key's pick comes at once.
      fireEvent.keyDown(document.body, { key: "ArrowRight" });
      fireEvent.click(view.getByRole("radio", { name: "Midnight" }));
      await waitFor(() => expect(root.dataset.mood).toBe("midnight"));
      expect(begun).toHaveLength(2);
      begun[1]!();
    } finally {
      Reflect.deleteProperty(document, "startViewTransition");
      root.className = "";
      for (const name of ["data-accent", "data-mood", "style"]) root.removeAttribute(name);
    }
  });

  it("hides a secret it was showing as it is closed", async () => {
    answers.get_token_present = () => false;
    const view = render(() => <App />);
    const token = (await waitFor(() => view.getByLabelText("His brain's access code"))) as HTMLInputElement;
    for (const how of [true, false]) {
      fireEvent.input(token, { target: { value: "t0k-pasted" } });
      fireEvent.click(token.closest(".secret")!.querySelector("button")!);
      expect(token.type).toBe("text");
      emit(fixture.events.controlClosed, how);
      expect([token.type, token.value]).toEqual(["password", "t0k-pasted"]);
    }
  });

  it("a hotkey's refusal outlives a change to another setting", async () => {
    const why = "Another app already uses Ctrl+Alt+K: pick another.";
    answers.set_hotkey = () => {
      throw why;
    };
    const view = render(() => <App />);
    const capture = await waitFor(() => view.getByRole("button", { name: "Ask Fritz hotkey: Ctrl Alt F" }));
    fireEvent.click(capture, { detail: 1 });
    press("k", { ctrlKey: true, altKey: true });
    await waitFor(() => expect(view.getByRole("alert")).toHaveTextContent(why));
    emit("settings:changed", { ...SETTINGS, theme: { ...SETTINGS.theme, mood: "midnight" } });
    await new Promise((r) => setTimeout(r, 0));
    expect(document.documentElement.dataset.mood).toBe("midnight");
    expect(view.getByRole("alert")).toHaveTextContent(why);
  });

  it("asks again what is held when push-to-talk is muted or unmuted, and only then", async () => {
    const view = render(() => <App />);
    await waitFor(() => view.getByRole("button", { name: "Talk to him hotkey: Ctrl Alt V" }));
    const before = asked("hotkeys_bound").length;
    answers.hotkeys_bound = () => ({ prompt: "Ctrl+Alt+F", arrange: "Ctrl+Alt+A", park: "Ctrl+Alt+H", ptt: null });
    emit("settings:changed", { ...SETTINGS, audio: { ...SETTINGS.audio, muted: true } });
    await waitFor(() => expect(asked("hotkeys_bound").length).toBe(before + 1));
    await waitFor(() => expect(rowOf(view, "Talk to him").querySelector(".row-desc")).toHaveTextContent(PTT_MUTED_LINE));
    expect(view.queryByText(/^Not working/)).toBeNull();
    emit("settings:changed", { ...SETTINGS, audio: { ...SETTINGS.audio, muted: true }, theme: { ...SETTINGS.theme, mood: "midnight" } });
    await new Promise((r) => setTimeout(r, 0));
    expect(asked("hotkeys_bound").length, "still muted: nothing to ask").toBe(before + 1);
    answers.hotkeys_bound = () => ({ prompt: "Ctrl+Alt+F", arrange: "Ctrl+Alt+A", park: "Ctrl+Alt+H", ptt: "Ctrl+Alt+V" });
    emit("settings:changed", SETTINGS);
    await waitFor(() => expect(asked("hotkeys_bound").length).toBe(before + 2));
    await waitFor(() => expect(view.getByText(HOTKEY_DOES.ptt)).toBeInTheDocument());
  });

  it("names the prompt's key in Brain's Ask line, as Windows holds it", async () => {
    answers.hotkeys_bound = () => ({ prompt: "Ctrl+Super+F", arrange: "Ctrl+Alt+A", park: "Ctrl+Alt+H", ptt: "Ctrl+Alt+V" });
    const view = render(() => <App />);
    await waitFor(() => expect(view.getByText(/Anywhere else, press Ctrl\+Win\+F\.$/)).toBeInTheDocument());
  });

  it("says a refused key on its row, never in the window's banner", async () => {
    const why = "Another app already uses Ctrl+Alt+K: pick another.";
    answers.set_hotkey = () => {
      throw why;
    };
    const view = render(() => <App />);
    const capture = await waitFor(() => view.getByRole("button", { name: "Hide or show him hotkey: Ctrl Alt H" }));
    const boundBefore = asked("hotkeys_bound").length;
    fireEvent.click(capture, { detail: 1 });
    press("k", { ctrlKey: true, altKey: true });
    const alert = await waitFor(() => view.getByRole("alert"));
    expect(alert).toHaveTextContent(why);
    expect(alert.closest(".row")).toHaveTextContent("Hide or show him");
    expect(view.container.querySelector(".problem")).toBeNull();
    expect(view.getByRole("button", { name: "Hide or show him hotkey: Ctrl Alt H" })).toBeInTheDocument();
    await waitFor(() => expect(asked("hotkeys_bound").length).toBe(boundBefore + 1));
  });
});

describe("the first run in the control window", () => {
  const wizard = (view: ReturnType<typeof render>) => view.container.querySelector("[data-view=wizard]");
  const sections = (view: ReturnType<typeof render>) => view.container.querySelector("main.sections");
  const heading = (view: ReturnType<typeof render>) => view.container.querySelector("h2.wizard-title")?.textContent;

  it("opens in place of the sections when the shell says so, and not otherwise", async () => {
    answers.control_opening = () => "wizard";
    const view = render(() => <App />);
    await waitFor(() => expect(wizard(view)).not.toBeNull());
    expect(sections(view)).toBeNull();
    expect(view.container.querySelectorAll("section#brain")).toHaveLength(1);
    // The window goes by it too, and his name bar leaves the steps to it.
    expect(view.getByRole("heading", { level: 1 })).toHaveTextContent("First run");
    expect(within(view.container.querySelector<HTMLElement>(".titlebar")!).getAllByRole("button").map((b) => b.getAttribute("aria-label"))).toEqual(["Minimise", "Close"]);
    view.unmount();
    answers.control_opening = () => null;
    const plain = render(() => <App />);
    await waitFor(() => expect(asked("control_opening").length).toBe(2));
    await waitFor(() => expect(sections(plain)).not.toBeNull());
    // Let the opening's answer land before saying it changed nothing.
    await new Promise((r) => setTimeout(r, 0));
    expect(wizard(plain)).toBeNull();
  });

  it("shows neither view until the shell has said where to open", async () => {
    let answer: (at: string | null) => void = () => {};
    answers.control_opening = () => new Promise((r) => { answer = r; });
    const view = render(() => <App />);
    await waitFor(() => expect(asked("get_settings")).toHaveLength(1));
    await new Promise((r) => setTimeout(r, 0));
    expect(sections(view)).toBeNull();
    expect(wizard(view)).toBeNull();
    answer("wizard");
    await waitFor(() => expect(wizard(view)).not.toBeNull());
    expect(sections(view)).toBeNull();
  });

  it("reads what only the sections show once they do", async () => {
    answers.control_opening = () => "wizard";
    answers.brain_host_status = () => fixture.brainHostSamples.running;
    answers.setup_status = () => fixture.setupSamples.fresh;
    answers.bring_status = () => fixture.bringSamples.none;
    const view = render(() => <App />);
    await waitFor(() => expect(wizard(view)).not.toBeNull());
    await new Promise((r) => setTimeout(r, 0));
    expect(asked("bring_status")).toEqual([]);
    await leaves(view);
    await waitFor(() => expect(asked("bring_status")).toHaveLength(1));
  });

  it("shows the sections again once it is left, though where it was left can't be kept", async () => {
    answers.control_opening = () => "wizard";
    const view = render(() => <App />);
    await waitFor(() => expect(wizard(view)).not.toBeNull());
    answers.set_setting = () => {
      throw "The disk is full.";
    };
    await leaves(view);
    expect(sections(view)).not.toBeNull();
    // With no row for it here, the window's foot says so.
    expect(view.container.querySelector(".problem")).toHaveTextContent("Couldn't keep where you left setup: The disk is full.");
    expect(document.activeElement).toBe(view.container.querySelector("#fritz h2"));
  });

  it("Summon brings him out, then puts the first run and the window away, in that order", async () => {
    answers.control_opening = () => "wizard";
    answers.set_parked = () => fixture.statusSamples.arranging;
    answers["plugin:window|hide"] = () => null;
    const view = render(() => <App />);
    await waitFor(() => expect(wizard(view)).not.toBeNull());
    for (let i = 0; i < 3; i += 1) fireEvent.click(view.getByRole("button", { name: "Continue" }));
    fireEvent.click(view.getByRole("button", { name: "Summon Fritz" }));
    await waitFor(() => expect(asked("plugin:window|hide")).toHaveLength(1));
    const order = calls.map((c) => c.cmd).filter((c) => c === "set_parked" || c === "plugin:window|hide");
    expect(order).toEqual(["set_parked", "plugin:window|hide"]);
    expect(asked("set_parked")[0].args).toEqual({ on: false });
    expect(asked("plugin:window|hide")[0].args).toEqual({ label: "control" });
    // Both ways it puts itself away know that it is.
    const page = readFileSync("src/control/App.tsx", "utf8");
    expect(page.match(/getCurrentWindow\(\)\.hide\(\)/g)).toHaveLength(1);
    expect(page.match(/shut\(\)/g)).toHaveLength(2);
    // And that it isn't, where it shows itself again to say why not.
    expect(page.match(/getCurrentWindow\(\)\.show\(\)/g)).toHaveLength(1);
    expect(page.match(/reveal\(\)/g)).toHaveLength(2);
    expect(page).toContain("const reveal = (): void => {\n    setAway(false);\n    void getCurrentWindow().show();\n");
    expect(wizard(view)).toBeNull();
  });

  it("a summon refused leaves the first run and the window as they were, saying why", async () => {
    answers.control_opening = () => "wizard";
    answers.set_parked = () => {
      throw "His window couldn't open.";
    };
    answers["plugin:window|hide"] = () => null;
    const view = render(() => <App />);
    await waitFor(() => expect(wizard(view)).not.toBeNull());
    for (let i = 0; i < 3; i += 1) fireEvent.click(view.getByRole("button", { name: "Continue" }));
    fireEvent.click(view.getByRole("button", { name: "Summon Fritz" }));
    await waitFor(() => expect(view.container.querySelector(".problem")).toHaveTextContent("Couldn't summon him: His window couldn't open."));
    expect(asked("plugin:window|hide")).toEqual([]);
    expect(wizard(view)).not.toBeNull();
  });

  /** Plan 20, T5: the tour offered on its last step. */
  describe("offering the tour", () => {
    let kept: typeof SETTINGS;
    const set = () => asked("set_setting").map((c) => [c.args.path, c.args.value]).filter(([path]) => String(path).startsWith("tour."));
    const last = async (view: ReturnType<typeof render>) => {
      await waitFor(() => expect(wizard(view)).not.toBeNull());
      for (let i = 0; i < 3; i += 1) fireEvent.click(view.getByRole("button", { name: "Continue" }));
      await waitFor(() => expect(heading(view)).toBe("Summon him"));
    };
    beforeEach(() => {
      kept = structuredClone(SETTINGS);
      answers.control_opening = () => "wizard";
      answers.get_settings = () => kept;
      answers.set_setting = (a) => {
        const [group, key] = (a.path as string).split(".") as [keyof typeof SETTINGS, string];
        kept = { ...kept, [group]: { ...(kept[group] as object), [key]: a.value } };
        return kept;
      };
      answers["plugin:window|hide"] = () => null;
      answers["plugin:window|show"] = () => null;
      answers.tour_start = () => null;
    });

    it("Show me summons him, keeps the answer, and gives the tour once he is on screen", async () => {
      answers.set_parked = () => ON_SCREEN;
      const view = render(() => <App />);
      await last(view);
      fireEvent.click(view.getByRole("button", { name: "Show me" }));
      await waitFor(() => expect(asked("tour_start")).toHaveLength(1));
      const order = calls.map((c) => c.cmd).filter((c) => ["set_parked", "plugin:window|hide", "tour_start"].includes(c));
      expect(order).toEqual(["set_parked", "plugin:window|hide", "tour_start"]);
      expect(set()).toContainEqual(["tour.offered", true]);
      expect(kept.tour).toEqual({ spoken: true, offered: true });
      expect(wizard(view)).toBeNull();
      // Once: what he is told later starts no other.
      emit(STATUS_EVENT, ON_SCREEN);
      await new Promise((r) => setTimeout(r, 0));
      expect(asked("tour_start")).toHaveLength(1);
      expect(asked("plugin:window|show")).toEqual([]);
    });

    /** The wait's own timer, held to be run by hand; every other timer as
     * it is. */
    const holdWait = () => {
      const real = globalThis.setTimeout;
      const held: (() => void)[] = [];
      const spy = vi.spyOn(globalThis, "setTimeout").mockImplementation(((fn: () => void, ms?: number, ...rest: unknown[]) => {
        if (ms === TOUR_WAIT_MS) {
          held.push(fn);
          return 0 as unknown as ReturnType<typeof setTimeout>;
        }
        return real(fn, ms, ...rest);
      }) as typeof setTimeout);
      return { held, spy };
    };

    it("waits for his window to open again", async () => {
      answers.set_parked = () => ({ ...fixture.statusSamples.closed, phase: "starting", open: true });
      const wait = holdWait();
      const view = render(() => <App />);
      await last(view);
      fireEvent.click(view.getByRole("button", { name: "Show me" }));
      await waitFor(() => expect(wait.held).toHaveLength(1));
      expect(asked("tour_start")).toEqual([]);
      // Arranged meanwhile, or hidden: not yet.
      emit(STATUS_EVENT, fixture.statusSamples.arranging);
      emit(STATUS_EVENT, fixture.statusSamples.parked);
      await new Promise((r) => setTimeout(r, 0));
      expect(asked("tour_start")).toEqual([]);
      emit(STATUS_EVENT, ON_SCREEN);
      await waitFor(() => expect(asked("tour_start")).toHaveLength(1));
      // Its wait over: nothing more said.
      wait.held[0]!();
      await new Promise((r) => setTimeout(r, 0));
      expect(asked("plugin:window|show")).toEqual([]);
      expect(view.container.querySelector(".problem")).toBeNull();
      wait.spy.mockRestore();
    });

    it("says so, and gives none, once he has taken too long to be on screen", async () => {
      answers.set_parked = () => fixture.statusSamples.closed;
      const wait = holdWait();
      const view = render(() => <App />);
      await last(view);
      fireEvent.click(view.getByRole("button", { name: "Show me" }));
      await waitFor(() => expect(wait.held).toHaveLength(1));
      wait.spy.mockRestore();
      wait.held[0]!();
      await waitFor(() => expect(asked("plugin:window|show")).toHaveLength(1));
      expect(view.container.querySelector(".problem")).toHaveTextContent(TOUR_LATE);
      // Worth knowing, but nothing broke (plan 22, R23).
      expect(view.container.querySelector(".problem")).toHaveClass("info");
      expect(view.container.querySelector(".problem-sigil")).toBeNull();
      // Nor later.
      emit(STATUS_EVENT, ON_SCREEN);
      await new Promise((r) => setTimeout(r, 0));
      expect(asked("tour_start")).toEqual([]);
      // Given one from his section, it has no more to say.
      answers.tour_start = () => null;
      fireEvent.click(view.getByRole("button", { name: "Give a tour" }));
      await waitFor(() => expect(view.container.querySelector(".problem")).toBeNull());
    });

    it("brings this window back to say why a tour was refused, at its row", async () => {
      const shown = scrolls();
      answers.set_parked = () => ON_SCREEN;
      answers.tour_start = () => {
        throw "Fritz has stepped aside for a fullscreen app.";
      };
      const view = render(() => <App />);
      await last(view);
      fireEvent.click(view.getByRole("button", { name: "Show me" }));
      await waitFor(() => expect(asked("plugin:window|show")).toHaveLength(1));
      expect(saidOn(view, "Give a tour")).toBe("Couldn't give a tour: Fritz has stepped aside for a fullscreen app.");
      expect(view.container.querySelector(".problem")).toBeNull();
      expect(shown).toEqual(["fritz-tour"]);
      expect(document.activeElement).toBe(rowOf(view, "Give a tour").querySelector(".row-title"));
    });

    it("leaves the first run as it was when the summon is refused, and gives no tour", async () => {
      answers.set_parked = () => {
        throw "His window couldn't open.";
      };
      const view = render(() => <App />);
      await last(view);
      fireEvent.click(view.getByRole("button", { name: "Show me" }));
      await waitFor(() => expect(view.container.querySelector(".problem")).toHaveTextContent("Couldn't summon him: His window couldn't open."));
      emit(STATUS_EVENT, ON_SCREEN);
      await new Promise((r) => setTimeout(r, 0));
      expect([asked("tour_start"), asked("plugin:window|hide")]).toEqual([[], []]);
      expect(wizard(view)).not.toBeNull();
    });

    it("keeps He speaks his lines as it is ticked", async () => {
      const view = render(() => <App />);
      await last(view);
      const box = view.getByRole("checkbox", { name: "He speaks his lines" }) as HTMLInputElement;
      expect(box.checked).toBe(true);
      fireEvent.click(box);
      await waitFor(() => expect(kept.tour.spoken).toBe(false));
      await waitFor(() => expect(box.checked).toBe(false));
      expect(set()).toEqual([["tour.spoken", false]]);
      // Refused, its row says so (plan 22, R23).
      answers.set_setting = () => {
        throw "No.";
      };
      fireEvent.click(box);
      await waitFor(() => expect(saidOn(view, "He speaks his lines")).toBe("Couldn't change whether he speaks his lines: No."));
      expect(view.container.querySelector(".problem")).toBeNull();
    });

    it("isn't asked at a first run once answered, but is on a replay", async () => {
      kept.tour.offered = true;
      answers.set_parked = () => ON_SCREEN;
      const view = render(() => <App />);
      await last(view);
      expect(view.queryByRole("button", { name: "Show me" })).toBeNull();
      await leaves(view);
      fireEvent.click(view.getByRole("button", { name: "Replay" }));
      for (let i = 0; i < 3; i += 1) fireEvent.click(view.getByRole("button", { name: "Continue" }));
      await waitFor(() => expect(heading(view)).toBe("Summon him"));
      expect(view.getByRole("button", { name: "Show me" })).toBeInTheDocument();
    });
  });

  it("shows on its last step how far his hearing has come", async () => {
    answers.control_opening = () => "wizard";
    answers.hearing_status = () => fixture.hearingStatusSamples.fetching;
    const view = render(() => <App />);
    await waitFor(() => expect(wizard(view)).not.toBeNull());
    for (let i = 0; i < 3; i += 1) fireEvent.click(view.getByRole("button", { name: "Continue" }));
    await waitFor(() => expect(view.getByText("Fetching model.bin: 51.5 MB of 535.1 MB.")).toBeInTheDocument());
  });

  it("a token pasted on its first step is saved when the owner moves on by Continue", async () => {
    answers.control_opening = () => "wizard";
    answers.get_token_present = () => false;
    answers.companion_status = () => fixture.companionStatusSamples.unconfigured;
    answers.set_token = () => null;
    const view = render(() => <App />);
    await waitFor(() => expect(wizard(view)).not.toBeNull());
    const token = view.getByLabelText("His brain's access code") as HTMLInputElement;
    token.focus();
    fireEvent.input(token, { target: { value: "t0k-pasted" } });
    // Pressing Continue takes the focus from the field first.
    const next = view.getByRole("button", { name: "Continue" });
    next.focus();
    expect(asked("set_token")).toEqual([]);
    fireEvent.click(next);
    await waitFor(() => expect(asked("set_token").map((c) => c.args)).toEqual([{ token: "t0k-pasted" }]));
    await waitFor(() => expect(view.container.querySelector("h2.wizard-title")?.textContent).toBe("Choose his look"));
  });

  it("a token refused as the owner moves on keeps its step, and says why", async () => {
    answers.control_opening = () => "wizard";
    answers.get_token_present = () => false;
    answers.set_token = () => {
      throw "The access code has a space in it.";
    };
    const view = render(() => <App />);
    await waitFor(() => expect(wizard(view)).not.toBeNull());
    const token = view.getByLabelText("His brain's access code") as HTMLInputElement;
    fireEvent.input(token, { target: { value: "abc 123" } });
    fireEvent.click(view.getByRole("button", { name: "Continue" }));
    await waitFor(() => expect(saidOn(view, "His brain's access code")).toContain("The access code has a space in it."));
    expect(view.container.querySelector("h2.wizard-title")?.textContent).toBe("Connect his brain");
    // Emptied, there is nothing to save: the next press goes on.
    await waitFor(() => expect(token.value).toBe(""));
    await waitFor(() => expect(view.getByRole("button", { name: "Continue" })).not.toHaveAttribute("aria-disabled"));
    fireEvent.click(view.getByRole("button", { name: "Continue" }));
    await waitFor(() => expect(view.container.querySelector("h2.wizard-title")?.textContent).toBe("Choose his look"));
    expect(asked("set_token")).toHaveLength(1);
  });

  it("a token refused while the window was away is still said when it comes back", async () => {
    answers.control_opening = () => "wizard";
    answers.get_token_present = () => false;
    answers.set_token = () => {
      throw "The access code has a space in it.";
    };
    const view = render(() => <App />);
    await waitFor(() => expect(wizard(view)).not.toBeNull());
    const token = view.getByLabelText("His brain's access code") as HTMLInputElement;
    token.focus();
    fireEvent.input(token, { target: { value: "abc 123" } });
    fireEvent.keyDown(token, { key: "Enter" });
    await waitFor(() => expect(saidOn(view, "His brain's access code")).toContain("The access code has a space in it."));
    const before = asked("get_settings").length;
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(asked("get_settings").length).toBe(before + 1));
    await new Promise((r) => setTimeout(r, 0));
    expect(saidOn(view, "His brain's access code")).toBe("Couldn't save the access code: The access code has a space in it.");
  });

  /** Plan 22, R11: his model, chosen in Windows' own window. */
  describe("dressing him in a model of the owner's", () => {
    let kept: typeof SETTINGS;
    let model: typeof MODEL;
    const mine = "D:\\models\\mine.vrm";
    const chosen = () => (kept = { ...kept, avatar: { ...kept.avatar, vrmPath: mine as unknown as null } });
    /** What the first of the rows says he wears. */
    const title = (view: View) => rowOf(view, "A model of yours")?.previousElementSibling?.querySelector(".row-title")?.textContent;
    const worn = { ...MODEL, from: "setting", path: mine, found: true, bytes: 5 };
    const press = (view: View, name: string) => fireEvent.click(view.getByRole("button", { name }));
    beforeEach(() => {
      kept = SETTINGS;
      model = { ...MODEL, found: false, bytes: null, wearing: "fritz" } as unknown as typeof MODEL;
      answers.get_settings = () => kept;
      answers.avatar_model = () => model;
      answers.reload_model = () => null;
      answers.open_folder = () => null;
      answers.set_setting = (a) => (kept = a.path === "avatar.vrmPath" ? { ...kept, avatar: { ...kept.avatar, vrmPath: a.value as null } } : kept);
      answers.choose_model = () => chosen();
    });

    it("in the first run: he is changing until his page says what he wears", async () => {
      answers.control_opening = () => "wizard";
      const view = render(() => <App />);
      await waitFor(() => expect(wizard(view)).not.toBeNull());
      press(view, "Continue");
      expect(title(view)).toBe("His own body");
      press(view, "Choose…");
      await waitFor(() => expect(title(view)).toBe("He's getting changed…"));
      expect(asked("choose_model").map((c) => c.args)).toEqual([{}]);
      expect(asked("reload_model")).toHaveLength(1);
      model = { ...worn, wearing: "export" } as unknown as typeof MODEL;
      emit("avatar:loaded", null);
      await waitFor(() => expect(title(view)).toBe("Your model"));
      press(view, "Take it off");
      await waitFor(() => expect(asked("reload_model")).toHaveLength(2));
      expect(asked("set_setting").map((c) => c.args).filter((a) => a.path !== "firstRun")).toEqual([{ path: "avatar.vrmPath", value: null }]);
      await waitFor(() => expect(title(view)).toBe("He's getting changed…"));
    });

    it("changes nothing when none is chosen, and says why one can't be worn", async () => {
      const view = render(() => <App />);
      await waitFor(() => expect(title(view)).toBe("His own body"));
      answers.choose_model = () => null;
      press(view, "Choose…");
      await waitFor(() => expect(waits(view.getByRole("button", { name: "Choose…" }))).toBe(false));
      expect(title(view)).toBe("His own body");
      answers.choose_model = () => {
        throw "picture.vrm isn't a VRM model.";
      };
      press(view, "Choose…");
      await waitFor(() => expect(saidOn(view, "A model of yours")).toBe("Couldn't dress him in that: picture.vrm isn't a VRM model."));
      expect(title(view)).toBe("His own body");
    });

    it("says what he will wear with his window closed, when no page says so", async () => {
      answers.avatar_status = () => ({ ...fixture.statusSamples.arranging, open: false });
      const view = render(() => <App />);
      await waitFor(() => expect(title(view)).toBe("His own body"));
      model = { ...worn, wearing: null } as unknown as typeof MODEL;
      press(view, "Choose…");
      await waitFor(() => expect(title(view)).toBe("Your model"));
    });

    it("is no longer changing once his window is closed on it", async () => {
      const view = render(() => <App />);
      await waitFor(() => expect(title(view)).toBe("His own body"));
      press(view, "Load");
      await waitFor(() => expect(title(view)).toBe("He's getting changed…"));
      model = { ...worn, wearing: null } as unknown as typeof MODEL;
      emit("avatar:status", { ...fixture.statusSamples.arranging, open: false });
      await waitFor(() => expect(title(view), "as the shell has it now").toBe("Your model"));
      emit("avatar:status", fixture.statusSamples.arranging);
      await new Promise((r) => setTimeout(r, 0));
      expect(title(view), "shown again, he puts it on from the start").toBe("Your model");
    });

    it("goes on changing until the last of what was asked of him is on", async () => {
      const view = render(() => <App />);
      await waitFor(() => expect(title(view)).toBe("His own body"));
      press(view, "Choose…");
      await waitFor(() => expect(asked("reload_model")).toHaveLength(1));
      press(view, "Load");
      await waitFor(() => expect(asked("reload_model")).toHaveLength(2));
      const looks = asked("avatar_model").length;
      emit("avatar:loaded", null);
      await waitFor(() => expect(asked("avatar_model")).toHaveLength(looks + 1));
      await new Promise((r) => setTimeout(r, 0));
      expect(title(view)).toBe("He's getting changed…");
      emit("avatar:loaded", null);
      await waitFor(() => expect(title(view)).toBe("His own body"));
      // One more than was asked for, as at his start, is no debt.
      emit("avatar:loaded", null);
      await waitFor(() => expect(asked("avatar_model")).toHaveLength(looks + 3));
      await new Promise((r) => setTimeout(r, 0));
      press(view, "Load");
      await new Promise((r) => setTimeout(r, 0));
      expect(title(view)).toBe("He's getting changed…");
    });

    it("stops waiting for a page that never says, and looks again", async () => {
      const view = render(() => <App />);
      await waitFor(() => expect(title(view)).toBe("His own body"));
      vi.useFakeTimers();
      try {
        press(view, "Load");
        await vi.advanceTimersByTimeAsync(CHANGING_MS - 1);
        expect(title(view)).toBe("He's getting changed…");
        model = { ...worn, wearing: "fritz", changed: true } as unknown as typeof MODEL;
        await vi.advanceTimersByTimeAsync(1);
        expect(title(view)).toBe("A new model is here");
      } finally {
        vi.useRealTimers();
      }
    });

    it("waits for nothing when his page was quicker than the shell's answer", async () => {
      answers.reload_model = () => {
        emit("avatar:loaded", null);
        return null;
      };
      const view = render(() => <App />);
      await waitFor(() => expect(title(view)).toBe("His own body"));
      press(view, "Load");
      await waitFor(() => expect(asked("avatar_model").length).toBeGreaterThan(1));
      await new Promise((r) => setTimeout(r, 0));
      expect(title(view)).toBe("His own body");
    });

    it("opens his folder from Settings", async () => {
      const view = render(() => <App />);
      await waitFor(() => expect(title(view)).toBe("His own body"));
      fireEvent.click(within(rowOf(view, "His model's folder")).getByRole("button", { name: "Open" }));
      await waitFor(() => expect(asked("open_folder").map((c) => c.args)).toEqual([{ which: "avatar" }]));
    });
  });

  /** A colour picked is worn at once: only another model has him loaded
   * again, for that takes a moment and up to 256 MB. */
  it("loads him to turn round once, and again only for another model, in the first run and in Settings", async () => {
    let theme = SETTINGS.theme;
    answers.control_opening = () => "wizard";
    answers.get_settings = () => ({ ...SETTINGS, theme });
    answers.set_setting = (a) => {
      if (a.path === "theme.accent") theme = { ...theme, accent: a.value as string };
      return { ...SETTINGS, theme };
    };
    vi.stubGlobal("IntersectionObserver", class {
      constructor(private readonly cb: (e: { isIntersecting: boolean }[]) => void) {}
      observe() {
        this.cb([{ isIntersecting: true }]);
      }
      disconnect() {}
    });
    vi.stubGlobal("ResizeObserver", class {
      observe() {}
      disconnect() {}
    });
    const drawn = {
      turntable: new Turntable(), load: vi.fn(async () => {}), wear: vi.fn(), strike: vi.fn(), resize: vi.fn(), see: vi.fn(), attend: vi.fn(), stir: vi.fn(), close: vi.fn(),
    };
    vi.mocked(openFigure).mockReturnValue(drawn as never);
    try {
      const view = render(() => <App />);
      await waitFor(() => expect(wizard(view)).not.toBeNull());
      fireEvent.click(view.getByRole("button", { name: "Continue" }));
      const worn = (accent: string) => waitFor(() => expect(drawn.wear.mock.lastCall?.[0]).toMatchObject({ accent }));
      await waitFor(() => expect(drawn.load).toHaveBeenCalledTimes(1));
      fireEvent.click(view.getByRole("radio", { name: "Ember" }));
      await worn("ember");
      expect(drawn.load).toHaveBeenCalledTimes(1);
      emit("avatar:loaded", null);
      await waitFor(() => expect(drawn.load).toHaveBeenCalledTimes(2));
      await leaves(view);
      expect(drawn.close).toHaveBeenCalledTimes(1);
      await waitFor(() => expect(drawn.load).toHaveBeenCalledTimes(3));
      fireEvent.click(view.getByRole("radio", { name: "Abyssal" }));
      await worn("abyssal");
      expect(drawn.load).toHaveBeenCalledTimes(3);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("places the widgets through the shell, and hears how big the scene draws them", async () => {
    answers.place_widget = (a) => ({
      ...SETTINGS,
      widgetLayout: { [a.name as string]: { x: a.x, y: a.y, scale: a.scale, vertical: false } },
    });
    answers.unplace_widget = () => SETTINGS;
    const view = render(() => <App />);
    const chip = () => view.container.querySelector<HTMLButtonElement>('section#layout .layout-chip[data-widget="desk"]')!;
    await waitFor(() => expect(chip().disabled).toBe(false));
    expect(asked("widget_layout_view")).toHaveLength(1);
    await waitFor(() => expect(chip().style.width).toBe(`${fixture.layoutViewSample.sizes.desk.w}%`));
    // The scene's word: it draws his desk at another size.
    emit(fixture.events.widgetSizes, { work: { width: 1920, height: 1032 }, page: { height: 1080, dpr: 1, text: 1 }, icons: 76, sizes: { desk: { w: 20, h: 10 } }, him: null });
    await waitFor(() => expect(chip().style.width).toBe("20%"));
    // Something that isn't a view is no word at all.
    emit(fixture.events.widgetSizes, { work: "wide", page: null, icons: 0, sizes: {}, him: null });
    await new Promise((r) => setTimeout(r, 0));
    expect(chip().style.width).toBe("20%");
    // Moved from its first place, past that screen's icons, it is saved
    // through place_widget, and the settings after it are taken.
    fireEvent.keyDown(chip(), { key: "ArrowRight" });
    await waitFor(() => expect(asked("place_widget")).toHaveLength(1));
    expect(asked("place_widget")[0]!.args).toEqual({ name: "desk", x: 5.5, y: 59.6, scale: 1 });
    await waitFor(() => expect(waits(view.getByRole("button", { name: /^Put back / }))).toBe(false));
    expect(chip().style.getPropertyValue("--x")).toBe("5.5%");
    // Put back, through unplace_widget.
    fireEvent.click(view.getByRole("button", { name: /^Put back / }));
    await waitFor(() => expect(asked("unplace_widget").map((c) => c.args)).toEqual([{ name: "desk" }]));
    await waitFor(() => expect(chip().style.getPropertyValue("--x")).toBe("4.5%"));
    // The window comes forward: asked again.
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(asked("widget_layout_view")).toHaveLength(2));
    // Another Text size, which the scene says nothing of while it is off:
    // asked again, and not for the rest of the look.
    emit("settings:changed", { ...SETTINGS, theme: { ...SETTINGS.theme, textSize: "130" } });
    await waitFor(() => expect(asked("widget_layout_view")).toHaveLength(3));
    emit("settings:changed", { ...SETTINGS, theme: { ...SETTINGS.theme, textSize: "130", accent: "abyssal" } });
    await new Promise((r) => setTimeout(r, 0));
    expect(asked("widget_layout_view")).toHaveLength(3);
  });

  describe("his room, offered to an owner who had the quiet scene (plan 28, F3)", () => {
    const had = { on: true, scene: "quiet", offer: true, moments: "all", visitor: true };
    const offered = (view: View) => view.queryByRole("group", { name: OFFER_TITLE });

    it("shows both as they look, above everything else, until either is chosen", async () => {
      for (const [press, scene] of [["Use his study", "study"], ["Keep the quiet one", "quiet"]] as const) {
        calls.length = 0;
        let kept = { ...SETTINGS, wallpaper: { ...had } };
        answers.get_settings = () => kept;
        answers.set_setting = (a) => (kept = { ...kept, wallpaper: { on: true, scene: a.value as string, offer: false, moments: "all", visitor: true } });
        const view = render(() => <App />);
        await waitFor(() => expect(offered(view)).not.toBeNull());
        const panel = offered(view)!;
        expect(panel.compareDocumentPosition(view.container.querySelector("#fritz")!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
        expect(within(panel).getAllByRole("img").map((i) => i.getAttribute("alt"))).toEqual([expect.stringContaining("library"), expect.stringContaining("circle")]);
        fireEvent.click(within(panel).getByRole("button", { name: press }));
        await waitFor(() => expect(offered(view)).toBeNull());
        expect(asked("set_setting").map((c) => c.args)).toEqual([{ path: "wallpaper.scene", value: scene }]);
        await waitFor(() => expect(document.activeElement).toBe(view.container.querySelector("#fritz h2")));
        view.unmount();
      }
    });

    it("stays, and says so, while the choice can't be kept", async () => {
      answers.get_settings = () => ({ ...SETTINGS, wallpaper: { ...had } });
      answers.set_setting = () => {
        throw "No.";
      };
      const view = render(() => <App />);
      await waitFor(() => expect(offered(view)).not.toBeNull());
      fireEvent.click(within(offered(view)!).getByRole("button", { name: "Use his study" }));
      await waitFor(() => expect(offered(view)).toHaveTextContent("Couldn't change which scene is behind your icons: No."));
    });

    it("isn't there on a new desk, nor over the owner's own wallpaper", async () => {
      for (const wallpaper of [{ ...had, offer: false }, { ...had, on: false }]) {
        answers.get_settings = () => ({ ...SETTINGS, wallpaper });
        const view = render(() => <App />);
        await waitFor(() => expect(view.getByRole("switch", { name: "Parchment grain" })).toBeEnabled());
        expect(offered(view)).toBeNull();
        view.unmount();
      }
    });
  });

  it("says what the study's cards want of a brain the owner runs, without rows it hasn't here", async () => {
    // Read while Fritz ran it, before the owner took it over.
    answers.get_settings = () => ({ ...SETTINGS, wallpaper: { on: true, scene: "study", offer: false, moments: "all", visitor: true } });
    const all = ["clock", "weather", "desk", "agenda", "inbox"];
    answers.widget_states = () => ({ fed: all, heard: [] });
    answers.brain_host_status = () => fixture.brainHostSamples.running;
    const view = render(() => <App />);
    const said = (card: string) => rowOf(view, card).querySelector(".row-desc")!.textContent;
    await waitFor(() => expect(said("Agenda")).toMatch(/ Waits for you to sign in to Google\.$/));
    emit(fixture.events.brainHost, fixture.brainHostSamples.none);
    await waitFor(() => expect(said("Agenda")).toMatch(/ Nothing from Google yet\.$/));
    emit(fixture.events.widgetStates, { fed: ["clock"], heard: [] });
    await waitFor(() => expect(said("Weather")).toMatch(/ Needs a place, in his brain's own settings file\.$/));
  });

  it("asks how the study's cards stand, and hears it as that changes", async () => {
    answers.get_settings = () => ({ ...SETTINGS, wallpaper: { on: true, scene: "study", offer: false, moments: "all", visitor: true } });
    answers.brain_host_status = () => fixture.brainHostSamples.running;
    const view = render(() => <App />);
    const said = (card: string) => rowOf(view, card).querySelector(".row-desc")!.textContent;
    await waitFor(() => expect(said("Clock")).toMatch(/ Up to date\.$/));
    expect(said("His desk")).toMatch(/ Up to date\.$/);
    expect(said("Weather")).toMatch(/ Nothing from there yet\.$/);
    expect(said("Inbox")).toMatch(/ Needs Google, on your own desk\.$/);
    expect(asked("widget_states")).toHaveLength(1);
    emit(fixture.events.widgetStates, { fed: ["clock"], heard: [{ name: "clock", ttlS: 120, ageMs: 0 }] });
    await waitFor(() => expect(said("Weather")).toContain("Needs a town"));
    // Something that isn't states is no word at all.
    emit(fixture.events.widgetStates, { fed: "all", heard: [] });
    await new Promise((r) => setTimeout(r, 0));
    expect(said("Weather")).toContain("Needs a town");
    // The link goes.
    emit(fixture.events.companionStatus, fixture.companionStatusSamples.offline);
    await waitFor(() => expect(said("What they show")).toContain("He is without his brain."));
    // The window comes forward: asked again. Its answer, late, doesn't undo
    // what was heard while it was out.
    emit(fixture.events.companionStatus, fixture.companionStatusSamples.online);
    let answer = (_: unknown): void => {};
    answers.widget_states = () => new Promise((resolve) => (answer = resolve));
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(asked("widget_states")).toHaveLength(2));
    emit(fixture.events.widgetStates, { fed: ["clock", "weather"], heard: [{ name: "clock", ttlS: 120, ageMs: 0 }] });
    await waitFor(() => expect(said("Weather")).toContain("Nothing from there yet"));
    answer({ fed: ["clock"], heard: [] });
    await new Promise((r) => setTimeout(r, 0));
    expect(said("Weather")).toContain("Nothing from there yet");
  });

  it("draws the study's cards on Layout's copy with what they say now, and peeks at them", async () => {
    const observed: { el: Element; tell: () => void }[] = [];
    vi.stubGlobal("ResizeObserver", class {
      constructor(private readonly tell: () => void) {}
      observe(el: Element) { observed.push({ el, tell: this.tell }); }
      disconnect() {}
      unobserve() {}
    });
    answers.get_settings = () => ({ ...SETTINGS, wallpaper: { on: true, scene: "study", offer: false, moments: "all", visitor: true } });
    answers.wallpaper_clock = () => ({ locale: "en-US", hour12: false, hourDigits: 2 });
    const says = (now: string) => [
      { name: "clock", ttlS: 0, ageMs: 0, payload: { now, zone: "America/Chicago" } },
      { name: "desk", ttlS: 0, ageMs: 0, payload: { last: null, note: null } },
    ];
    answers.widgets_now = () => says("2026-12-07T09:00:00-06:00");
    answers.peek_study = () => null;
    const view = render(() => <App />);
    const copy = () => view.container.querySelector<HTMLElement>(".layout-copy")!;
    await waitFor(() => expect(asked("widgets_now")).toHaveLength(1));
    Object.defineProperty(copy(), "clientWidth", { value: 640 });
    observed.filter((o) => o.el === copy()).forEach((o) => o.tell());
    await waitFor(() => expect(copy().querySelector(".clock-time")?.textContent).toBe("09:00"));
    expect(asked("wallpaper_clock")).toHaveLength(1);
    // His desk's empty card names the prompt's key, as it is bound.
    expect(copy().querySelector(".desk-empty")!.textContent).toContain("Ctrl+Alt+F");
    // A word of how they stand: what they say is asked again, and an
    // answer to an earlier ask, come late, isn't kept.
    let late = (_: unknown): void => {};
    answers.widgets_now = () => new Promise((resolve) => (late = resolve));
    emit(fixture.events.widgetStates, { fed: ["clock"], heard: [] });
    await waitFor(() => expect(asked("widgets_now")).toHaveLength(2));
    answers.widgets_now = () => says("2026-12-07T09:02:00-06:00");
    emit(fixture.events.widgetStates, { fed: ["clock"], heard: [] });
    await waitFor(() => expect(copy().querySelector(".clock-time")?.textContent).toBe("09:02"));
    late(says("2026-12-07T09:01:00-06:00"));
    await new Promise((r) => setTimeout(r, 0));
    expect(copy().querySelector(".clock-time")?.textContent).toBe("09:02");
    // Written with the formatters it has: hundreds of new ones a word piled
    // up in the page, closed too (plan 26).
    const made = vi.spyOn(Intl, "DateTimeFormat");
    answers.widgets_now = () => says("2026-12-07T09:03:00-06:00");
    emit(fixture.events.widgetStates, { fed: ["clock"], heard: [] });
    await waitFor(() => expect(copy().querySelector(".clock-time")?.textContent).toBe("09:03"));
    expect(made).not.toHaveBeenCalled();
    made.mockRestore();
    // One the brain feeds no more goes.
    answers.widgets_now = () => [];
    emit(fixture.events.widgetStates, { fed: ["weather"], heard: [] });
    await waitFor(() => expect(copy().querySelector(".clock-time")).toBeNull());
    // Peek, by the shell; its refusal is said on its row.
    const peek = view.getByRole("button", { name: "Peek" });
    peek.click();
    await waitFor(() => expect(asked("peek_study")).toHaveLength(1));
    answers.peek_study = () => {
      throw "Windows wouldn't put Settings out of sight";
    };
    peek.click();
    await waitFor(() => expect(peek.closest(".row")!.querySelector('[role="alert"]')?.textContent).toBe(
      "Couldn't show you the study: Windows wouldn't put Settings out of sight",
    ));
    // Windows' clock may have changed since: asked again with the rest.
    answers.widgets_now = () => says("2026-12-07T13:05:00-06:00");
    answers.wallpaper_clock = () => ({ locale: "en-US", hour12: true, hourDigits: 1 });
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(copy().querySelector(".clock-time")?.textContent).toMatch(/^1:05\sPM$/));
    vi.unstubAllGlobals();
  });

  it("says a card the shell won't place on its row, and puts it back", async () => {
    answers.place_widget = () => {
      throw "the clock's x 100 isn't from 0 to 99";
    };
    const view = render(() => <App />);
    const chip = () => view.container.querySelector<HTMLButtonElement>('section#layout .layout-chip[data-widget="clock"]')!;
    await waitFor(() => expect(chip().disabled).toBe(false));
    fireEvent.keyDown(chip(), { key: "ArrowDown" });
    expect(chip().style.getPropertyValue("--y")).toBe("4%");
    await waitFor(() => expect(saidOn(view, "Where the clock sits")).toBe("Couldn't place the clock: the clock's x 100 isn't from 0 to 99"));
    await waitFor(() => expect(chip().style.getPropertyValue("--y")).toBe("3%"));
  });

  /** Its field goes with the sections, and comes with the first run. */
  it("keeps an access code pasted in Settings as the first run opens over it", async () => {
    answers.get_token_present = () => true;
    answers.set_token = () => null;
    const view = render(() => <App />);
    const field = () => view.getByLabelText("His brain's access code") as HTMLInputElement;
    await waitFor(() => expect(field()).toBeInTheDocument());
    fireEvent.input(field(), { target: { value: "t0k-pasted" } });
    fireEvent.click(view.getByRole("button", { name: "Replay" }));
    expect(wizard(view)).not.toBeNull();
    expect([field().value, field().type]).toEqual(["t0k-pasted", "password"]);
    expect(rowOf(view, "His brain's access code")).toHaveTextContent("Not saved yet: press Connect, or Enter.");
    expect(asked("set_token")).toEqual([]);
    fireEvent.click(view.getByRole("button", { name: "Continue" }));
    await waitFor(() => expect(heading(view)).toBe("Choose his look"));
    expect(asked("set_token").map((c) => c.args)).toEqual([{ token: "t0k-pasted" }]);
    // Saved, it is in neither place any more.
    await leaves(view);
    expect(field().value).toBe("");
  });

  it("About's Replay opens it again, at its first step", async () => {
    answers.control_opening = () => "wizard";
    const view = render(() => <App />);
    await waitFor(() => expect(wizard(view)).not.toBeNull());
    fireEvent.click(view.getByRole("button", { name: "Continue" }));
    fireEvent.click(view.getByRole("button", { name: "Continue" }));
    expect(heading(view)).toBe("Learn his keys");
    await leaves(view);
    fireEvent.click(view.getByRole("button", { name: "Replay" }));
    expect(wizard(view)).not.toBeNull();
    expect(heading(view)).toBe("Connect his brain");
  });

  it("fetches his voice through the shell, and follows the fetch by its word", async () => {
    answers.fetch_voice = () => ({ ...VOICE_NONE, fetching: { file: "", got: 0, of: 0 } });
    const view = render(() => <App />);
    const button = () => view.getByRole("button", { name: "Fetch his voice" });
    await waitFor(() => expect(waits(button())).toBe(false));
    fireEvent.click(button());
    await waitFor(() => expect(waits(button())).toBe(true));
    expect(asked("fetch_voice").map((c) => c.args)).toEqual([{}]);
    expect(view.getByText("Looking at what is here already…")).toBeInTheDocument();
    emit("voice:status", { ...VOICE_NONE, fetching: { file: "onnxruntime.dll", got: 6_500_000, of: 13_026_427 } });
    await waitFor(() => expect(view.getByText("Fetching onnxruntime.dll: 6.5 MB of 13.0 MB.")).toBeInTheDocument());
    // Something that isn't a status is no word at all.
    emit("voice:status", { installed: "maybe" });
    await new Promise((r) => setTimeout(r, 0));
    expect(view.getByText("Fetching onnxruntime.dll: 6.5 MB of 13.0 MB.")).toBeInTheDocument();
    emit("voice:status", VOICE_THERE);
    await waitFor(() => expect(view.getByText("Here. He speaks his answers to what you ask him aloud.")).toBeInTheDocument());
    expect(view.queryByRole("button", { name: /Fetch/ })).toBeNull();
  });

  /** Plan 19, I7: what he hears with, only for the brain Fritz runs. */
  it("lets the brain he runs hear, through the shell, and follows the fetch by its word", async () => {
    const { deaf, fetching, hears } = fixture.hearingStatusSamples;
    const { none, running } = fixture.brainHostSamples;
    const row = () => view.queryByText("His hearing", { selector: ".row-title" });
    answers.fetch_hearing = () => ({ ...deaf, fetching: { file: "", got: 0, of: 0 } });
    answers.brain_host_status = () => ({ ...none, available: true });
    const view = render(() => <App />);
    await waitFor(() => expect(asked("hearing_status")).toHaveLength(1));
    await waitFor(() => expect(waits(view.getByRole("button", { name: "Fetch his voice" }))).toBe(false));
    expect(row()).toBeNull();
    emit("brain:host", running);
    await waitFor(() => expect(row()).not.toBeNull());
    const button = () => view.getByRole("button", { name: "Let him hear you" });
    expect(waits(button())).toBe(false);
    fireEvent.click(button());
    await waitFor(() => expect(waits(button())).toBe(true));
    expect(asked("fetch_hearing").map((c) => c.args)).toEqual([{}]);
    expect(asked("fetch_voice")).toEqual([]);
    emit("hearing:status", fetching);
    await waitFor(() => expect(view.getByText("Fetching model.bin: 51.5 MB of 535.1 MB.")).toBeInTheDocument());
    // Changed to a brain of the owner's: what still comes is still shown.
    emit("brain:host", { ...none, available: true });
    await waitFor(() => expect(view.queryByRole("button", { name: "Restart" })).toBeNull());
    expect(row()).not.toBeNull();
    emit("brain:host", running);
    emit("hearing:status", { here: "maybe" });
    await new Promise((r) => setTimeout(r, 0));
    expect(view.getByText("Fetching model.bin: 51.5 MB of 535.1 MB.")).toBeInTheDocument();
    emit("hearing:status", hears);
    await waitFor(() => expect(view.getByText(/^Here\. He hears you/)).toBeInTheDocument());
    expect(waits(view.getByRole("button", { name: "Fetch his voice" }))).toBe(false);
    // No brain of Fritz's: no row.
    emit("brain:host", { ...none, available: true });
    await waitFor(() => expect(row()).toBeNull());
  });

  it("says on its row when the shell won't fetch what he hears with", async () => {
    answers.brain_host_status = () => fixture.brainHostSamples.running;
    answers.fetch_hearing = () => {
      throw "his hearing is already being fetched";
    };
    const view = render(() => <App />);
    await waitFor(() => expect(waits(view.getByRole("button", { name: "Let him hear you" }))).toBe(false));
    fireEvent.click(view.getByRole("button", { name: "Let him hear you" }));
    const alert = () => view.getByText("His hearing", { selector: ".row-title" }).closest(".row")!.querySelector("[role=alert]");
    const refused = "Couldn't fetch his hearing: his hearing is already being fetched";
    await waitFor(() => expect(alert()).toHaveTextContent(refused));
    // Over with the next press, and with the shell's word.
    answers.fetch_hearing = () => new Promise(() => {});
    fireEvent.click(view.getByRole("button", { name: "Let him hear you" }));
    await waitFor(() => expect(alert()).toBeNull());
    answers.fetch_hearing = () => {
      throw "his hearing is already being fetched";
    };
    fireEvent.click(view.getByRole("button", { name: "Let him hear you" }));
    await waitFor(() => expect(alert()).toHaveTextContent(refused));
    emit("hearing:status", fixture.hearingStatusSamples.fetching);
    await waitFor(() => expect(alert()).toBeNull());
  });

  /** Plan 19, I3: the brain Fritz runs, switched and followed. */
  it("has Fritz run his brain, and shows what the shell says of it", async () => {
    const { none, running, failed } = fixture.brainHostSamples;
    const mine = { ...none, available: true };
    answers.brain_host_status = () => mine;
    answers.set_brain_hosted = () => null;
    answers.restart_brain = () => null;
    answers.open_folder = () => null;
    const view = render(() => <App />);
    const choice = (name: string) => view.getByRole("radio", { name });
    await waitFor(() => expect(choice("One I run myself")).toHaveAttribute("aria-checked", "true"));
    fireEvent.click(choice("Here, run by Fritz"));
    await waitFor(() => expect(asked("set_brain_hosted").map((c) => c.args)).toEqual([{ on: true }]));
    expect(choice("One I run myself")).toHaveAttribute("aria-checked", "true");
    const tokens = asked("get_token_present").length;
    emit("brain:host", running);
    await waitFor(() => expect(choice("Here, run by Fritz")).toHaveAttribute("aria-checked", "true"));
    expect(view.getByText(`To his brain at ${running.url}.`)).toBeInTheDocument();
    expect(asked("get_token_present")).toHaveLength(tokens + 1);
    // Not a status at all: what is shown stays.
    emit("brain:host", { ...failed, state: "well" });
    emit("brain:host", failed);
    await waitFor(() => expect(view.getByText("His brain isn't running")).toBeInTheDocument());
    fireEvent.click(view.getByRole("button", { name: "Restart" }));
    fireEvent.click(view.getByRole("button", { name: "Open his log" }));
    await waitFor(() => expect(asked("restart_brain")).toHaveLength(1));
    await waitFor(() => expect(asked("open_folder").map((c) => c.args)).toEqual([{ which: "brain" }]));
    answers.set_brain_hosted = () => {
      throw "This Fritz came without a brain to run";
    };
    fireEvent.click(choice("One I run myself"));
    // Asked first (plan 22, R8).
    fireEvent.click(view.getByRole("button", { name: "Switch" }));
    await waitFor(() => expect(saidOn(view, "Where his brain runs")).toBe("Couldn't leave his brain to you: This Fritz came without a brain to run"));
  });

  /** Plan 19, I4: the first run of a Fritz with a brain of his own, and the
   * download that goes on whatever shows. */
  it("sets that brain up on the first run", async () => {
    const { none, running } = fixture.brainHostSamples;
    const { fresh, ollama, downloading, done } = fixture.setupSamples;
    answers.control_opening = () => "wizard";
    answers.get_token_present = () => false;
    answers.brain_host_status = () => ({ ...none, available: true });
    answers.brain_already_here = () => false;
    answers.setup_status = () => fresh;
    answers.setup_ollama = () => ollama;
    answers.set_brain_hosted = () => {
      emit("brain:host", running);
      return null;
    };
    const view = render(() => <App />);
    const on = (name: string) => fireEvent.click(view.getByRole("button", { name }));
    const heading = (name: string) => waitFor(() => expect(view.getByRole("heading", { name })).toBeInTheDocument());
    await heading("Connect his brain");
    await waitFor(() => expect(view.getByText(/Press Continue, and Fritz starts it/)).toBeInTheDocument());
    on("Continue");
    await heading("Fetch his models");
    expect(asked("set_brain_hosted").map((c) => c.args)).toEqual([{ on: true }]);
    emit("setup:models", downloading);
    await waitFor(() => expect(view.getByRole("progressbar")).toBeInTheDocument());
    on("Continue");
    await heading("Put him on Discord");
    answers.setup_status = () => done;
    emit("setup:models", done.models);
    await waitFor(() => expect(view.queryByLabelText("His bot's token")).toBeNull());
    on("Back");
    await heading("Fetch his models");
    expect(view.queryByRole("progressbar")).toBeNull();
  });

  /** Plan 19, I5: a first run left halfway is taken up again. */
  describe("a first run left halfway", () => {
    let kept: typeof SETTINGS;
    /** What was kept of it, in turn. */
    const steps = () => asked("set_setting").filter((c) => c.args.path === "firstRun").map((c) => c.args.value as typeof SETTINGS.firstRun);
    const at = (step: string | null, later = false) => ({ at: step, later });
    /** The row Settings has for it, by the name read out as it takes the focus. */
    const SETUP = /^Setup isn't finished: it goes on from “.+”$/;
    const setup = (view: View) => within(view.getByRole("group", { name: SETUP }));
    beforeEach(() => {
      kept = structuredClone(SETTINGS);
      answers.control_opening = () => "wizard";
      answers.get_settings = () => kept;
      answers.set_setting = (a) => {
        if (a.path === "firstRun") kept = { ...kept, firstRun: a.value as typeof SETTINGS.firstRun };
        return kept;
      };
    });

    it("is taken up at the step it was left at", async () => {
      const { running } = fixture.brainHostSamples;
      kept.firstRun.at = "you";
      answers.brain_host_status = () => running;
      answers.setup_status = () => fixture.setupSamples.fresh;
      const view = render(() => <App />);
      await waitFor(() => expect(heading(view)).toBe("Tell him about you"));
      await waitFor(() => expect(view.getByRole("combobox", { name: "Time zone" })).toBeInTheDocument());
      fireEvent.click(view.getByRole("button", { name: "Continue" }));
      await waitFor(() => expect(heading(view)).toBe("Choose his look"));
      await waitFor(() => expect(kept.firstRun.at).toBe("look"));
    });

    it("promises to be quiet by himself only while that is on", async () => {
      kept.firstRun.at = "ready";
      kept.quiet = { ...kept.quiet, withWindows: false };
      const view = render(() => <App />);
      await waitFor(() => expect(view.container.querySelector(".promises")).toHaveTextContent("He is quiet when you say so"));
      emit("settings:changed", { ...kept, quiet: { ...kept.quiet, withWindows: true } });
      await waitFor(() => expect(view.container.querySelector(".promises")).toHaveTextContent("He is quiet when you are busy"));
    });

    /** Plan 22, R1. */
    it("says on Choose his look that his study takes the wallpaper's place, and Keep my wallpaper turns it off", async () => {
      kept.firstRun.at = "look";
      answers.set_setting = (a) => {
        if (a.path === "firstRun") kept = { ...kept, firstRun: a.value as typeof SETTINGS.firstRun };
        if (a.path === "wallpaper.on") kept = { ...kept, wallpaper: { ...kept.wallpaper, on: a.value as boolean } };
        return kept;
      };
      const view = render(() => <App />);
      await waitFor(() => expect(heading(view)).toBe("Choose his look"));
      // Read from the settings, not the row's default.
      await waitFor(() => expect(view.getByText(STUDY_ON)).toBeInTheDocument());
      expect(view.getByRole("radio", { name: STUDY_KEEP })).toHaveAttribute("aria-checked", "true");
      fireEvent.click(view.getByRole("radio", { name: STUDY_MINE }));
      await waitFor(() => expect(kept.wallpaper.on).toBe(false));
      expect(asked("set_setting").map((c) => [c.args.path, c.args.value]).filter(([path]) => path === "wallpaper.on")).toEqual([["wallpaper.on", false]]);
      await waitFor(() => expect(view.getByText(STUDY_OFF)).toBeInTheDocument());
      // Refused, its row says so (plan 22, R23).
      answers.set_setting = () => {
        throw "No.";
      };
      fireEvent.click(view.getByRole("radio", { name: STUDY_KEEP }));
      await waitFor(() => expect(saidOn(view, STUDY_OFF)).toBe("Couldn't change whether his study is behind your icons: No."));
      expect(view.container.querySelector(".problem")).toBeNull();
    });

    it("starts again while there is nothing to connect to", async () => {
      kept.firstRun.at = "keys";
      answers.get_token_present = () => false;
      const view = render(() => <App />);
      await waitFor(() => expect(wizard(view)).not.toBeNull());
      expect(heading(view)).toBe("Connect his brain");
    });

    it("is done once he is summoned", async () => {
      answers.set_parked = () => fixture.statusSamples.arranging;
      answers["plugin:window|hide"] = () => null;
      const view = render(() => <App />);
      await waitFor(() => expect(wizard(view)).not.toBeNull());
      for (let i = 0; i < 3; i += 1) fireEvent.click(view.getByRole("button", { name: "Continue" }));
      // Its window closed here, there is nothing left to come back for.
      await waitFor(() => expect(steps()).toEqual([at("look"), at("keys"), at(null)]));
      fireEvent.click(view.getByRole("button", { name: "Summon Fritz" }));
      await waitFor(() => expect(wizard(view)).toBeNull());
      expect(steps()).toHaveLength(3);
      expect(kept.firstRun).toEqual(at(null));
      expect(view.queryByRole("group", { name: SETUP })).toBeNull();
    });

    /** Of the brain he runs: they go on coming with Settings put away, and
     * what comes of them was said to nobody. */
    describe("summoned while his models are still coming", () => {
      const { fresh, done, downloading, failed } = fixture.setupSamples;
      const summoned = async (): Promise<View> => {
        kept.firstRun = at("ready");
        answers.brain_host_status = () => fixture.brainHostSamples.running;
        answers.set_parked = () => fixture.statusSamples.arranging;
        answers["plugin:window|hide"] = () => null;
        const view = render(() => <App />);
        await waitFor(() => expect(view.getByText("His models are still coming: he can answer once they're here.")).toBeInTheDocument());
        fireEvent.click(view.getByRole("button", { name: "Summon Fritz" }));
        await waitFor(() => expect(wizard(view)).toBeNull());
        return view;
      };

      it("isn't done until they are here", async () => {
        answers.setup_status = () => ({ ...fresh, models: downloading });
        const view = await summoned();
        // Settings has it from then on, and doesn't open for it by itself.
        expect(kept.firstRun).toEqual(at("ready", true));
        const group = view.getByRole("group", { name: SETUP });
        expect(group).toHaveTextContent("His models are still coming: he can answer once they're here. What you've set so far is kept.");
        answers.setup_status = () => ({ ...fresh, models: failed });
        emit("setup:models", failed);
        await waitFor(() => expect(group).toHaveTextContent("No models were fetched for him here. Without any, he can't answer."));
        expect(kept.firstRun).toEqual(at("ready", true));
        answers.setup_status = () => done;
        emit("setup:models", done.models);
        await waitFor(() => expect(view.queryByRole("group", { name: SETUP })).toBeNull());
        expect(kept.firstRun).toEqual(at(null));
      });

      it("is done at the next start, if they came while nobody looked, or are the owner's own", async () => {
        for (const status of [done, { ...fresh, own: "qwen3:30b" }]) {
          answers.setup_status = () => ({ ...fresh, models: downloading });
          (await summoned()).unmount();
          answers.setup_status = () => status;
          answers.control_opening = () => null;
          const view = render(() => <App />);
          await waitFor(() => expect(kept.firstRun).toEqual(at(null)));
          await waitFor(() => expect(view.queryByRole("group", { name: SETUP })).toBeNull());
          view.unmount();
          answers.control_opening = () => "wizard";
        }
      });

      it("is done at once with what Ollama had already, and his brain takes by itself", async () => {
        kept.firstRun = at("models");
        answers.brain_host_status = () => fixture.brainHostSamples.running;
        answers.setup_status = () => fresh;
        const his = (ready: boolean) => ["mxbai-embed-large", "gemma4-fritz"].map((name) => ({ name, ready, download: 0 }));
        answers.setup_ollama = () => ({ ...fixture.setupSamples.ollama, models: his(true) });
        answers.set_parked = () => fixture.statusSamples.arranging;
        answers["plugin:window|hide"] = () => null;
        const view = render(() => <App />);
        // His models' step looks, and is passed by with nothing pressed.
        await waitFor(() => expect(asked("setup_ollama").length).toBeGreaterThan(0));
        while (!view.queryByRole("button", { name: "Summon Fritz" })) {
          fireEvent.click(await view.findByRole("button", { name: /^(Continue|Skip)/ }));
          await new Promise((r) => setTimeout(r, 0));
        }
        await waitFor(() => expect(view.getByText("He has his models.")).toBeInTheDocument());
        fireEvent.click(view.getByRole("button", { name: "Summon Fritz" }));
        await waitFor(() => expect(wizard(view)).toBeNull());
        expect(kept.firstRun).toEqual(at(null));
        expect(view.queryByRole("group", { name: SETUP })).toBeNull();
      });

      it("asks nothing of a step before the last, though they are here", async () => {
        answers.brain_host_status = () => fixture.brainHostSamples.running;
        answers.setup_status = () => done;
        answers.control_opening = () => null;
        kept.firstRun = at("you", true);
        const view = render(() => <App />);
        await waitFor(() => expect(asked("setup_status").length).toBeGreaterThan(0));
        await new Promise((r) => setTimeout(r, 0));
        expect(setup(view).getByText(/goes on from “Tell him about you”/)).toBeInTheDocument();
        expect(kept.firstRun).toEqual(at("you", true));
      });
    });

    /** Plan 22, R22. */
    it("put off, waits at the top of Settings and goes on from there", async () => {
      const view = render(() => <App />);
      await waitFor(() => expect(wizard(view)).not.toBeNull());
      fireEvent.click(view.getByRole("button", { name: "Continue" }));
      fireEvent.click(view.getByRole("button", { name: "Continue" }));
      await leaves(view);
      expect(steps()).toEqual([at("look"), at("keys"), at("keys", true)]);
      // The first thing on the page, and what the focus comes to.
      const group = view.getByRole("group", { name: SETUP });
      expect(sections(view)!.firstElementChild).toBe(group);
      expect(document.activeElement).toBe(group);
      expect(group).toHaveAccessibleName("Setup isn't finished: it goes on from “Learn his keys”");
      expect(group).toHaveTextContent("Setup isn't finishedIt goes on from “Learn his keys”. What you've set so far is kept.");
      fireEvent.click(setup(view).getByRole("button", { name: "Continue setup" }));
      expect(heading(view)).toBe("Learn his keys");
      expect(document.activeElement).toBe(view.container.querySelector(".wizard-title"));
      // Under way again: quit now, it opens at the next start.
      await waitFor(() => expect(kept.firstRun).toEqual(at("keys")));
      fireEvent.click(view.getByRole("button", { name: "Back" }));
      await waitFor(() => expect(kept.firstRun).toEqual(at("look")));
      fireEvent.click(view.getByRole("button", { name: "Learn his keys" }));
      fireEvent.click(view.getByRole("button", { name: "Continue" }));
      await waitFor(() => expect(kept.firstRun).toEqual(at(null)));
      // Nothing left to do in it.
      await leaves(view);
      expect(kept.firstRun).toEqual(at(null));
      expect(view.queryByRole("group", { name: SETUP })).toBeNull();
      expect(document.activeElement).toBe(view.container.querySelector("#fritz h2"));
    });

    it("put off, is in Settings at the next start, from its first step while there is nothing to connect to", async () => {
      answers.control_opening = () => null;
      kept.firstRun = at("keys", true);
      const view = render(() => <App />);
      await waitFor(() => expect(setup(view).getByText(/goes on from “Learn his keys”/)).toBeInTheDocument());
      answers.get_token_present = () => false;
      window.dispatchEvent(new Event("focus"));
      await waitFor(() => expect(setup(view).getByText(/goes on from “Connect his brain”/)).toBeInTheDocument());
      fireEvent.click(setup(view).getByRole("button", { name: "Continue setup" }));
      expect(heading(view)).toBe("Connect his brain");
      view.unmount();
      // A step of a Fritz who has others.
      answers.get_token_present = () => true;
      kept.firstRun = at("wardrobe", true);
      const other = render(() => <App />);
      await waitFor(() => expect(setup(other).getByText(/goes on from “Connect his brain”/)).toBeInTheDocument());
    });

    it("put off, is under way again once it opens by itself for want of an access code", async () => {
      answers.get_token_present = () => false;
      kept.firstRun = at("keys", true);
      const view = render(() => <App />);
      await waitFor(() => expect(wizard(view)).not.toBeNull());
      expect(heading(view)).toBe("Connect his brain");
      // Its place is no further back for it.
      await waitFor(() => expect(kept.firstRun).toEqual(at("keys")));
      view.unmount();
      // One that wasn't put off is left as it is.
      const before = steps().length;
      const again = render(() => <App />);
      await waitFor(() => expect(wizard(again)).not.toBeNull());
      expect(steps()).toHaveLength(before);
    });

    it("says the step it will be at, wherever his brain runs by now", async () => {
      answers.control_opening = () => null;
      kept.firstRun = at("models", true);
      const view = render(() => <App />);
      // Left with one Fritz ran, and the owner runs one now.
      await waitFor(() => expect(setup(view).getByText(/goes on from “Connect his brain”/)).toBeInTheDocument());
      fireEvent.click(setup(view).getByRole("button", { name: "Continue setup" }));
      expect(heading(view)).toBe("Connect his brain");
      view.unmount();
      answers.brain_host_status = () => fixture.brainHostSamples.running;
      answers.setup_status = () => fixture.setupSamples.fresh;
      const his = render(() => <App />);
      await waitFor(() => expect(setup(his).getByText(/goes on from “Fetch his models”/)).toBeInTheDocument());
      his.unmount();
      // Its step for Guild Wars 2 is there while the owner plays it.
      kept.firstRun = at("gw2", true);
      const not = render(() => <App />);
      await waitFor(() => expect(setup(not).getByText(/goes on from “Tell him about you”/)).toBeInTheDocument());
      not.unmount();
      // Not known yet whether: as it was left.
      answers.setup_status = () => {
        throw "Not now.";
      };
      const unread = render(() => <App />);
      // Fritz is known to run his brain, as its sections show.
      await waitFor(() => expect(unread.container.querySelector("section#discord")).not.toBeNull());
      expect(setup(unread).getByText(/goes on from “Let him see Guild Wars 2”/)).toBeInTheDocument();
      unread.unmount();
      answers.setup_status = () => ({ ...fixture.setupSamples.fresh, choices: { ...fixture.setupSamples.fresh.choices, gw2: true } });
      const plays = render(() => <App />);
      await waitFor(() => expect(asked("setup_status").length).toBeGreaterThan(0));
      await new Promise((r) => setTimeout(r, 0));
      expect(setup(plays).getByText(/goes on from “Let him see Guild Wars 2”/)).toBeInTheDocument();
    });

    it("is skipped only once that has been asked about, and says when it can't be", async () => {
      answers.control_opening = () => null;
      kept.firstRun = at("look", true);
      const view = render(() => <App />);
      const press = (name: string) => fireEvent.click(setup(view).getByRole("button", { name }));
      await waitFor(() => expect(setup(view).getByRole("button", { name: "Skip the rest" })).toBeInTheDocument());
      press("Skip the rest");
      const question = () => view.getByRole("group", { name: "Skip the rest of setup?" });
      expect(question()).toHaveAccessibleDescription(SKIP_REST);
      expect(document.activeElement).toHaveTextContent("Keep it");
      press("Keep it");
      expect(document.activeElement).toBe(setup(view).getByRole("button", { name: "Skip the rest" }));
      expect(steps()).toEqual([]);
      const keep = answers.set_setting;
      answers.set_setting = () => {
        throw "No.";
      };
      press("Skip the rest");
      press("Skip the rest");
      await waitFor(() => expect(saidOn(view, "Setup isn't finished")).toBe("Couldn't skip the rest of setup: No."));
      expect(document.activeElement).toBe(setup(view).getByRole("button", { name: "Skip the rest" }));
      answers.set_setting = keep;
      press("Skip the rest");
      press("Skip the rest");
      await waitFor(() => expect(view.queryByRole("group", { name: SETUP })).toBeNull());
      expect(kept.firstRun).toEqual(at(null));
      await waitFor(() => expect(document.activeElement).toBe(view.container.querySelector("#fritz h2")));
    });

    it("says before it is skipped that it opens at each start while he has no brain", async () => {
      answers.control_opening = () => null;
      answers.get_token_present = () => false;
      kept.firstRun = at("brain", true);
      const view = render(() => <App />);
      fireEvent.click(await waitFor(() => setup(view).getByRole("button", { name: "Skip the rest" })));
      expect(view.getByRole("group", { name: "Skip the rest of setup?" })).toHaveAccessibleDescription(`${SKIP_REST} ${SKIP_REST_NO_BRAIN}`);
    });

    it("is done by a replay that summons him", async () => {
      answers.control_opening = () => null;
      answers.set_parked = () => ON_SCREEN;
      answers["plugin:window|hide"] = () => null;
      kept.firstRun = at("look", true);
      const view = render(() => <App />);
      await waitFor(() => expect(setup(view).getByRole("button", { name: "Continue setup" })).toBeInTheDocument());
      fireEvent.click(view.getByRole("button", { name: "Replay" }));
      expect(heading(view)).toBe("Connect his brain");
      expect(view.getByRole("button", { name: "Go to Settings" })).toBeInTheDocument();
      for (let i = 0; i < 3; i += 1) fireEvent.click(view.getByRole("button", { name: "Continue" }));
      expect(steps()).toEqual([]);
      fireEvent.click(view.getByRole("button", { name: "Summon Fritz" }));
      await waitFor(() => expect(wizard(view)).toBeNull());
      // Not on the row, which goes.
      expect(document.activeElement).toBe(view.container.querySelector("#fritz h2"));
      await waitFor(() => expect(kept.firstRun).toEqual(at(null)));
    });

    /** Pasted in Settings, it says whose brain he is to have. */
    it("goes on with a code pasted in Settings, not with the brain Fritz could run", async () => {
      const none = fixture.brainHostSamples.none;
      answers.brain_host_status = () => ({ ...none, available: true });
      answers.brain_already_here = () => false;
      answers.set_brain_hosted = () => null;
      answers.get_token_present = () => false;
      answers.set_token = () => null;
      const view = render(() => <App />);
      await waitFor(() => expect(wizard(view)).not.toBeNull());
      await waitFor(() => expect(view.getByRole("radio", { name: "Here, run by Fritz" })).toHaveAttribute("aria-checked", "true"));
      await leaves(view);
      await waitFor(() => expect(setup(view).getByRole("button", { name: "Continue setup" })).toBeInTheDocument());
      const field = () => view.getByLabelText("His brain's access code") as HTMLInputElement;
      fireEvent.input(field(), { target: { value: "t0k-pasted" } });
      fireEvent.click(view.getByRole("button", { name: "Continue setup" }));
      expect(heading(view)).toBe("Connect his brain");
      expect(field().value).toBe("t0k-pasted");
      expect(view.getByRole("radio", { name: "One I run myself" })).toHaveAttribute("aria-checked", "true");
      fireEvent.click(view.getByRole("button", { name: "Continue" }));
      await waitFor(() => expect(asked("set_token").map((c) => c.args)).toEqual([{ token: "t0k-pasted" }]));
      expect(asked("set_brain_hosted")).toEqual([]);
    });

    it("replayed, is no first run", async () => {
      const view = render(() => <App />);
      await waitFor(() => expect(wizard(view)).not.toBeNull());
      fireEvent.click(view.getByRole("button", { name: "Continue" }));
      await leaves(view);
      await waitFor(() => expect(steps()).toEqual([at("look"), at("look", true)]));
      // Nor does it start anywhere but at its first step, whatever is kept.
      kept = { ...kept, firstRun: at("keys") };
      const reads = asked("get_settings").length;
      window.dispatchEvent(new Event("focus"));
      await waitFor(() => expect(asked("get_settings")).toHaveLength(reads + 1));
      await new Promise((r) => setTimeout(r, 0));
      fireEvent.click(view.getByRole("button", { name: "Replay" }));
      expect(heading(view)).toBe("Connect his brain");
      fireEvent.click(view.getByRole("button", { name: "Continue" }));
      await leaves(view);
      await new Promise((r) => setTimeout(r, 0));
      expect(steps()).toHaveLength(2);
    });
  });

  /** Plan 19, I5: what the first run set up, in Settings. */
  it("has how his brain is set up in Settings while Fritz runs it, read again when the window comes back", async () => {
    const { none, running } = fixture.brainHostSamples;
    const { fresh, downloading } = fixture.setupSamples;
    answers.brain_host_status = () => running;
    answers.setup_status = () => fresh;
    answers.open_folder = () => null;
    answers.stop_setup_models = () => null;
    answers.set_brain_hosted = () => null;
    const view = render(() => <App />);
    const rows = (section: string) => [...view.container.querySelectorAll(`section#${section} .row-title`)].map((r) => r.textContent);
    await waitFor(() => expect(rows("you")).toEqual(["Time zone", "His weather", "Units", "You play Guild Wars 2", "Start a new conversation"]));
    expect(rows("brain").at(-1)).toBe("His models");
    expect(rows("discord")).toEqual(["His bot"]);
    expect(rows("data").slice(0, 4)).toEqual(["His documents", "Others may ask about them", "The web chat", "His panel"]);
    expect(rows("data")).toContain("Bring over what he knows");
    expect(view.getAllByRole("button", { name: /^(Discord|Documents & data)$/ })).toHaveLength(2);
    expect(asked("setup_status")).toHaveLength(1);
    // A game they don't play: he is asked nothing about its key.
    expect(asked("gw2_ask")).toEqual([]);
    expect(asked("begin_afresh")).toEqual([]);
    // Nothing of his is asked for by this alone.
    for (const cmd of ["setup_ollama", "check_discord", "find_place"]) expect(asked(cmd), cmd).toEqual([]);
    // His settings file, changed by hand meanwhile.
    answers.setup_status = () => ({ ...fresh, choices: { ...fresh.choices, unit: "celsius" } });
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(view.getByRole("radio", { name: "°C, km/h" })).toHaveAttribute("aria-checked", "true"));
    // He runs, so his panel is there; and the row under where he runs is
    // parted from it as the others are.
    expect(view.getByRole("button", { name: "Open his panel" })).not.toHaveAttribute("aria-disabled");
    expect(view.container.querySelector("section#brain .runs + .row .row-title")).toHaveTextContent("Connected");
    fireEvent.click(view.getByRole("button", { name: "Open his documents" }));
    await waitFor(() => expect(asked("open_folder").map((c) => c.args)).toEqual([{ which: "documents" }]));
    // Left to the owner, nothing would show that could stop his models.
    fireEvent.click(view.getByRole("radio", { name: "One I run myself" }));
    expect(asked("set_brain_hosted")).toEqual([]);
    fireEvent.click(view.getByRole("button", { name: "Switch" }));
    await waitFor(() => expect(asked("set_brain_hosted")).toHaveLength(1));
    expect(asked("stop_setup_models")).toEqual([]);
    emit("setup:models", downloading);
    await waitFor(() => expect(view.getByText(/Some are coming\./)).toBeInTheDocument());
    fireEvent.click(view.getByRole("radio", { name: "Here, run by Fritz" }));
    await waitFor(() => expect(asked("set_brain_hosted")).toHaveLength(2));
    expect(asked("stop_setup_models")).toEqual([]);
    fireEvent.click(view.getByRole("radio", { name: "One I run myself" }));
    // Not until it is said to switch: his models go on coming meanwhile.
    expect(asked("stop_setup_models")).toEqual([]);
    fireEvent.click(view.getByRole("button", { name: "Switch" }));
    await waitFor(() => expect(asked("stop_setup_models")).toHaveLength(1));
    const reads = asked("setup_status").length;
    answers.brain_host_status = () => ({ ...none, available: true });
    emit("brain:host", { ...none, available: true });
    await waitFor(() => expect(rows("you").slice(0, 2)).toEqual(["Time zone, weather and units", "What he holds"]));
    expect(rows("brain")).not.toContain("His models");
    // His bot is in his brain's own settings then: only the banner is here.
    expect([rows("discord"), rows("data")]).toEqual([["His banner"], []]);
    expect(view.queryAllByRole("button", { name: /^(Discord|Documents & data)$/ }).map((b) => b.textContent)).toEqual(["Discord"]);
    expect(asked("banner_ask"), "until it is wanted").toEqual([]);
    window.dispatchEvent(new Event("focus"));
    await new Promise((r) => setTimeout(r, 0));
    expect(asked("setup_status")).toHaveLength(reads);
  });

  it("Plex asks his brain through his window, for one the owner runs as for his own", async () => {
    answers.settings_kept = () => "yes";
    const view = render(() => <App />);
    const plex = () => view.container.querySelector<HTMLElement>("section#plex")!;
    await waitFor(() => expect(plex()).toHaveTextContent("PLEX_ENABLED=true"));
    expect(asked("plex_ask").map((c) => c.args)).toEqual([{ ask: { action: "status" } }]);
    const page = "https://app.plex.tv/auth#?clientID=0f&code=abc";
    answers.plex_ask = (a) => ({
      text: "", done: true, places: null, people: null,
      state: { ...PLEX_OFF, enabled: true, server: "up", sign_in: (a.ask as { action: string }).action === "sign_in" ? "waiting" : "out", page },
    });
    answers.open_plex_approval = () => null;
    window.dispatchEvent(new Event("focus"));
    fireEvent.click(await view.findByRole("button", { name: "Sign him in" }));
    await waitFor(() => expect(asked("open_plex_approval").map((c) => c.args)).toEqual([{ url: page }]));
    expect(asked("plex_ask").map((c) => c.args)).toEqual([{ ask: { action: "status" } }, { ask: { action: "status" } }, { ask: { action: "sign_in" } }]);
  });

  it("Plex Media Server is put in by the shell, which says how it goes", async () => {
    answers.settings_kept = () => "yes";
    answers.plex_ask = () => ({ text: "", done: true, places: null, people: null, state: { ...PLEX_OFF, enabled: true, beside: true, why: "Plex isn't answering here." } });
    answers.plex_server_status = () => fixture.plexServerSamples.none;
    answers.look_for_plex = () => fixture.plexOffer;
    answers.install_plex = () => ({ ...fixture.plexServerSamples.fetching, got: 0 });
    answers.stop_plex_install = () => fixture.plexServerSamples.fetching;
    answers.start_plex = () => {
      throw "Plex Media Server isn't installed on this PC.";
    };
    const view = render(() => <App />);
    const plex = () => view.container.querySelector<HTMLElement>("section#plex")!;
    answers.look_for_plex = () => ({ version: "" });
    fireEvent.click(await view.findByRole("button", { name: "Install it…" }));
    await waitFor(() => expect(within(plex()).getByRole("alert")).toHaveTextContent("didn't make sense"));
    answers.look_for_plex = () => fixture.plexOffer;
    fireEvent.click(view.getByRole("button", { name: "Install it…" }));
    fireEvent.click(await view.findByRole("button", { name: "Install it" }));
    await waitFor(() => expect(plex()).toHaveTextContent("Fetching it from Plex: 0 MB of 96 MB."));
    expect(asked("install_plex").map((c) => c.args)).toEqual([{}]);
    emit("plex:server", { stage: "asleep" });
    emit("plex:server", fixture.plexServerSamples.fetching);
    await waitFor(() => expect(plex()).toHaveTextContent("35 MB of 96 MB"));
    fireEvent.click(view.getByRole("button", { name: "Stop" }));
    await waitFor(() => expect(asked("stop_plex_install")).toHaveLength(1));
    emit("plex:server", fixture.plexServerSamples.here);
    fireEvent.click(await view.findByRole("button", { name: "Start it" }));
    await waitFor(() => expect(within(plex()).getByRole("alert")).toHaveTextContent("Couldn't start Plex: Plex Media Server isn't installed on this PC."));
  });

  it("the cinema is the shell's to switch, and what the owner says of it is his settings'", async () => {
    const { off, on } = fixture.cinemaSamples;
    answers.plex_ask = () => ({ text: "", done: true, state: { ...PLEX_OFF, enabled: true }, places: null, people: null, cinema: null });
    answers.set_cinema_on = () => ({ ...on, state: "starting" });
    answers.set_setting = () => {
      throw "the disk is full";
    };
    const view = render(() => <App />);
    const plex = () => within(view.container.querySelector<HTMLElement>("section#plex")!);
    fireEvent.click(await waitFor(() => plex().getByRole("switch", { name: "The cinema" })));
    await waitFor(() => expect(asked("set_cinema_on").map((c) => c.args)).toEqual([{ on: true }]));
    await waitFor(() => expect(plex().getByText("It is starting.")).toBeInTheDocument());
    expect(asked("door_status").length, "its parts are asked for again").toBeGreaterThan(1);
    emit("cinema:status", { there: true });
    emit("cinema:status", on);
    await waitFor(() => expect(plex().getByText(/^It runs on this PC/)).toBeInTheDocument());
    for (const [title, path, unit] of [["What your line sends", "cinema.line", "Mbps"], ["What it may take of the disk", "cinema.disk", "GB"]]) {
      fireEvent.input(plex().getByRole("textbox", { name: `${title}, in ${unit}` }), { target: { value: "460" } });
      fireEvent.click(plex().getByRole("button", { name: "Save" }));
      await waitFor(() => expect(asked("set_setting").at(-1)?.args).toEqual({ path, value: 460 }));
      await waitFor(() => expect(saidOn(view, title)).toBe(`Couldn't change ${CHANGES[path as Change]}: the disk is full`));
      fireEvent.input(plex().getByRole("textbox", { name: `${title}, in ${unit}` }), { target: { value: "" } });
    }
    emit("cinema:status", off);
    await waitFor(() => expect(plex().getByText("It is off, and nothing of it runs.")).toBeInTheDocument());
  });

  it("the cinema's converter is fetched and removed by the shell, which says how it goes", async () => {
    answers.cinema_status = () => fixture.cinemaSamples.on;
    answers.converter_status = () => fixture.converterSamples.none;
    answers.fetch_converter = () => ({ ...fixture.converterSamples.none, fetching: { file: "", got: 0, of: 0 } });
    answers.stop_converter = () => fixture.converterSamples.fetching;
    answers.remove_converter = () => {
      throw "it couldn't be deleted, as a film may be being cut with it";
    };
    const view = render(() => <App />);
    const plex = () => view.container.querySelector<HTMLElement>("section#plex")!;
    fireEvent.click(await waitFor(() => within(plex()).getByRole("button", { name: "Fetch it" })));
    await waitFor(() => expect(asked("fetch_converter").map((c) => c.args)).toEqual([{}]));
    emit("converter:status", { wanted: true });
    emit("converter:status", fixture.converterSamples.fetching);
    await waitFor(() => expect(plex()).toHaveTextContent("34.6 MB of 119.5 MB"));
    fireEvent.click(within(plex()).getByRole("button", { name: "Stop" }));
    await waitFor(() => expect(asked("stop_converter")).toHaveLength(1));
    emit("converter:status", fixture.converterSamples.here);
    fireEvent.click(await within(plex()).findByRole("button", { name: "Remove" }));
    fireEvent.click(within(plex()).getAllByRole("button", { name: "Remove" }).at(-1)!);
    await waitFor(() => expect(within(plex()).getByRole("alert")).toHaveTextContent("Couldn't remove what cuts a film: it couldn't be deleted, as a film may be being cut with it"));
  });

  it("the cinema's door is the shell's: its web server, its name, Windows' rule and a try of it", async () => {
    answers.cinema_status = () => fixture.cinemaSamples.on;
    answers.converter_status = () => fixture.converterSamples.here;
    answers.web_server_status = () => fixture.webServerSamples.none;
    answers.fetch_web_server = () => fixture.webServerSamples.fetching;
    answers.door_status = () => fixture.doorSamples.none;
    answers.set_door_name = () => ({ ...fixture.doorSamples.none, name: "something.duckdns.org", key: "kept" });
    answers.set_door_rule = () => {
      throw "Windows was told no, so nothing has changed.";
    };
    answers.try_door = () => null;
    const view = render(() => <App />);
    const plex = () => within(view.container.querySelector<HTMLElement>("section#plex")!);
    fireEvent.click(await waitFor(() => plex().getByRole("button", { name: "Fetch it" })));
    await waitFor(() => expect(asked("fetch_web_server").map((c) => c.args)).toEqual([{}]));
    emit("door:server", { wanted: true });
    emit("door:server", fixture.webServerSamples.here);
    await waitFor(() => expect(plex().getByText(/Caddy 2\.11\.9 is here/)).toBeInTheDocument());
    fireEvent.click(plex().getByRole("button", { name: "Give it one" }));
    fireEvent.input(plex().getByLabelText("The name of its links"), { target: { value: "something.duckdns.org" } });
    fireEvent.input(plex().getByLabelText("Your Duck DNS key"), { target: { value: "a-key" } });
    fireEvent.click(plex().getByRole("button", { name: "Save" }));
    await waitFor(() => expect(asked("set_door_name").map((c) => c.args)).toEqual([{ name: "something.duckdns.org", key: "a-key" }]));
    fireEvent.click(await waitFor(() => plex().getByRole("button", { name: "Let them in…" })));
    await waitFor(() => expect(plex().getByRole("alert")).toHaveTextContent("Windows was told no, so nothing has changed."));
    expect(asked("set_door_rule").map((c) => c.args)).toEqual([{ there: true }]);
    emit("door:status", { wanted: true });
    emit("door:status", fixture.doorSamples.ready);
    fireEvent.click(await waitFor(() => {
      const open = plex().getAllByRole("button", { name: "Open it" }).at(-1)!;
      expect(open).not.toHaveAttribute("aria-disabled");
      return open;
    }));
    await waitFor(() => expect(asked("try_door").map((c) => c.args)).toEqual([{ on: true }]));
    emit("door:status", fixture.doorSamples.trying);
    fireEvent.click(await waitFor(() => {
      const close = plex().getByRole("button", { name: "Close it" });
      expect(close).not.toHaveAttribute("aria-disabled");
      return close;
    }));
    await waitFor(() => expect(asked("try_door").at(-1)!.args).toEqual({ on: false }));
  });

  it("says of Plex Media Server why the shell can't tell whether it is here", async () => {
    answers.settings_kept = () => "yes";
    answers.plex_ask = () => ({ text: "", done: true, places: null, people: null, state: { ...PLEX_OFF, enabled: true, beside: true, why: "Plex isn't answering here." } });
    answers.plex_server_status = () => {
      throw "One moment: he is still starting.";
    };
    const view = render(() => <App />);
    const row = () => view.getByText("Plex Media Server", { selector: ".row-title" }).closest<HTMLElement>(".row")!;
    await waitFor(() => expect(within(row()).getByRole("alert")).toHaveTextContent("Couldn't tell whether Plex Media Server is here: One moment: he is still starting."));
  });

  it.each([["ws://127.0.0.1:8001/companion", true], ["wss://brain.example/companion", false]])("takes a folder for Plex where his brain is this PC's: %s", async (url, here) => {
    answers.settings_kept = () => "yes";
    answers.get_settings = () => ({ ...SETTINGS, brain: { ...SETTINGS.brain, url } });
    answers.plex_ask = () => ({ text: "", done: true, places: [], people: null, state: { ...PLEX_OFF, enabled: true, beside: true, server: "up", sign_in: "in" } });
    const view = render(() => <App />);
    await waitFor(() => expect(view.container.querySelector("section#plex")).toHaveTextContent("Add a folder"));
    expect(view.queryByRole("button", { name: "Add a folder of films" }) !== null).toBe(here);
  });

  it("About says since when he has been here, where that is known, and what leaves this PC", async () => {
    vi.useFakeTimers({ toFake: ["Date"], now: new Date(2026, 11, 27, 23) });
    onTestFinished(() => void vi.useRealTimers());
    const unknown = render(() => <App />);
    await waitFor(() => expect(asked("first_day")).toHaveLength(1));
    const about = (view: typeof unknown) => view.container.querySelector<HTMLElement>("section#about")!;
    await waitFor(() => expect(about(unknown)).toHaveTextContent("What leaves this PC"));
    expect(about(unknown).querySelector(".about-service")).toBeNull();
    unknown.unmount();
    answers.first_day = () => new Date(2026, 10, 14, 9).getTime() / 1000;
    const view = render(() => <App />);
    await waitFor(() => expect(about(view)).toHaveTextContent("In your service since November 14, 202643 days on this PC."));
    // Left open past midnight, it counts on as the window is come back to.
    vi.setSystemTime(new Date(2026, 11, 28, 0, 5));
    window.dispatchEvent(new Event("focus"));
    expect(about(view)).toHaveTextContent("44 days on this PC.");
  });

  it("About opens the releases page, which is all a copy not put there by his installer can do", async () => {
    const view = render(() => <App />);
    await waitFor(() => expect(view.container.querySelector("section#about")).not.toBeNull());
    const about = view.container.querySelector<HTMLElement>("section#about")!;
    await waitFor(() => expect(about).toHaveTextContent(/Newer versions.*he can't update it.*LICENSES\.txt/));
    expect(within(about).getAllByRole("button").map((b) => b.textContent)).toEqual(["Releases", "Replay"]);
    expect(within(about).queryByRole("switch")).toBeNull();
    fireEvent.click(within(about).getByRole("button", { name: "Releases" }));
    await waitFor(() => expect(asked("open_page").map((c) => c.args)).toEqual([{ which: "releases" }]));
    answers.open_page = () => {
      throw "Windows couldn't open it";
    };
    fireEvent.click(within(about).getByRole("button", { name: "Releases" }));
    await waitFor(() => expect(view.getByRole("alert")).toHaveTextContent("Couldn't open his releases page: Windows couldn't open it"));
  });

  /** Plan 19, I8: looked for, then fetched and put in on a click. */
  it("About looks for a newer version, fetches it, and restarts him as it when told", async () => {
    const { newest, found, fetching, ready } = fixture.updateSamples;
    const idle = { ...newest, stage: "idle", looked: null };
    answers.update_status = () => idle;
    const view = render(() => <App />);
    const about = () => view.container.querySelector<HTMLElement>("section#about")!;
    const button = (name: string) => within(about()).getByRole("button", { name });
    await waitFor(() => expect(about()).toHaveTextContent("He hasn't looked since he started."));
    // Shown, and nothing asked for yet.
    expect(asked("look_for_update").length + asked("fetch_update").length + asked("update_fritz").length).toBe(0);
    const bar = () => within(about()).queryByRole("progressbar");
    const title = () => about().querySelector("#about-updates .row-title")!;
    const news = () => [...about().querySelectorAll("details")].find((d) => d.textContent!.startsWith("New in "));
    // What is new in this one, folded away.
    expect(news()!.open).toBe(false);
    expect(news()).toHaveTextContent(`New in ${whatsNew.version}${whatsNew.notes.join("")}`);
    // Unfolded, it stays so when they come back to this window.
    news()!.open = true;
    const reads = asked("update_status").length;
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(asked("update_status").length).toBeGreaterThan(reads));
    await new Promise((r) => setTimeout(r, 0));
    expect(news()!.open).toBe(true);
    news()!.open = false;
    let answer = (_: unknown) => {};
    answers.look_for_update = () => new Promise((r) => (answer = r));
    fireEvent.click(button("Look now"));
    await waitFor(() => expect(asked("look_for_update").map((c) => c.args)).toEqual([{}]));
    emit("update:status", { ...idle, stage: "looking" });
    await waitFor(() => expect(waits(button("Look now"))).toBe(true));
    emit("update:status", newest);
    await waitFor(() => expect(about()).toHaveTextContent(/This is the newest\. He last looked on .*2026/));
    // The answer to the click, older than what was said meanwhile.
    answer(idle);
    await new Promise((r) => setTimeout(r, 0));
    expect(about()).toHaveTextContent("This is the newest.");

    // The daily look found one.
    emit("update:status", found);
    await waitFor(() => expect(waits(button("Update to 0.8.0"))).toBe(false));
    expect(title()).toHaveTextContent("0.8.0 is out");
    expect(title()).toHaveAttribute("aria-live", "polite");
    expect(about()).toHaveTextContent(/Updating fetches it \(127\.6 MB, from GitHub\)/);
    expect(news()!.open).toBe(true);
    expect(news()).toHaveTextContent("New in 0.8.0He updates himself.His cards line up.");
    answers.open_page = () => null;
    fireEvent.click(button("Releases"));
    await waitFor(() => expect(asked("open_page").map((c) => c.args)).toEqual([{ which: "releases" }]));
    answers.fetch_update = () => {
      throw "There is nothing to update to just now.";
    };
    fireEvent.click(button("Update to 0.8.0"));
    await waitFor(() => expect(within(about()).getByRole("alert")).toHaveTextContent("Couldn't fetch it: There is nothing to update to just now."));
    expect(bar()).toBeNull();
    answers.fetch_update = () => fetching;
    fireEvent.click(button("Update to 0.8.0"));
    await waitFor(() => expect(title()).toHaveTextContent("Fetching 0.8.0"));
    expect(about()).toHaveTextContent("34.6 MB of 127.6 MB.");
    expect(within(about()).queryByRole("alert")).toBeNull();
    expect(bar()).toHaveAttribute("aria-valuenow", "27");
    expect(bar()).toHaveAccessibleName("Fetching 0.8.0");
    expect(waits(button("Update to 0.8.0"))).toBe(true);

    // Folded, it stays so while more of it comes.
    news()!.open = false;
    emit("update:status", { ...fetching, got: fetching.got + 2_097_152 });
    await waitFor(() => expect(bar()).toHaveAttribute("aria-valuenow", "28"));
    expect(news()!.open).toBe(false);
    news()!.open = true;

    // Stopped: the keyboard's place is on the title, where a second Enter
    // begins nothing again.
    answers.stop_update = () => ({ ...fetching, stopping: true });
    button("Cancel").focus();
    fireEvent.click(button("Cancel"));
    expect(title()).toHaveFocus();
    await waitFor(() => expect(about()).toHaveTextContent("Stopping…"));
    expect(waits(button("Cancel"))).toBe(true);
    emit("update:status", found);
    await waitFor(() => expect(bar()).toBeNull());
    // The second click of two on Cancel isn't for what took its place.
    fireEvent.click(button("Releases"), { detail: 2 });
    fireEvent.click(button("Update to 0.8.0"), { detail: 2 });
    expect(asked("open_page")).toHaveLength(1);
    expect(asked("fetch_update")).toHaveLength(2);

    // Nor is what a held Enter would press; the first of it is.
    expect(fireEvent.keyDown(button("Update to 0.8.0"), { key: "Enter", repeat: true })).toBe(false);
    expect(fireEvent.keyDown(button("Update to 0.8.0"), { key: "Enter" })).toBe(true);
    expect(fireEvent.keyDown(button("Update to 0.8.0"), { key: "Tab", repeat: true })).toBe(true);

    // Here, he waits for their word, or to be quit.
    emit("update:status", ready);
    await waitFor(() => expect(title()).toHaveTextContent("0.8.0 is here"));
    expect(about()).toHaveTextContent("It goes in when you quit Fritz from his menu.");
    expect(about()).not.toHaveTextContent("cuts short what he is answering");
    expect(asked("update_fritz")).toHaveLength(0);
    answers.update_fritz = () => ({ ...ready, stage: "waiting" });
    fireEvent.click(button("Restart now"));
    await waitFor(() => expect(about()).toHaveTextContent("once he has finished"));
    expect(waits(button("Restart now"))).toBe(true);
    expect(waits(button("Cancel"))).toBe(false);
    emit("update:status", { ...ready, stage: "updating" });
    await waitFor(() => expect(about()).toHaveTextContent("He closes now"));
    expect(within(about()).queryByRole("button", { name: "Cancel" })).toBeNull();
    expect(asked("update_fritz")).toHaveLength(1);
    expect(asked("stop_update")).toHaveLength(1);

    emit("update:status", { ...found, failed: "Couldn't fetch it: the connection to GitHub broke off." });
    await waitFor(() => expect(within(about()).getByRole("alert")).toHaveTextContent("Couldn't fetch it: the connection to GitHub broke off."));
    expect(waits(button("Update to 0.8.0"))).toBe(false);
    // Taken back, say, and another published since, which says nothing of
    // what is new in it.
    expect(waits(button("Releases"))).toBe(false);
    expect(waits(button("Look again"))).toBe(false);
    expect(asked("look_for_update")).toHaveLength(1);
    // So with one that is here, and that Windows won't start.
    emit("update:status", { ...ready, failed: "Couldn't put it in: Windows wouldn't start its installer." });
    await waitFor(() => expect(waits(button("Restart now"))).toBe(false));
    answers.look_for_update = () => ({ ...found, version: "0.8.1", notes: [] });
    button("Look again").focus();
    fireEvent.click(button("Look again"));
    expect(title()).toHaveFocus();
    await waitFor(() => expect(waits(button("Update to 0.8.1"))).toBe(false));
    expect(waits(button("What's new"))).toBe(false);
    expect(asked("look_for_update")).toHaveLength(2);
    expect(within(about()).queryByRole("button", { name: "Look again" })).toBeNull();
    expect(news()).toBeUndefined();
  });

  it("About keeps a newer version out of his quitting, if told to", async () => {
    answers.update_status = () => fixture.updateSamples.ready;
    answers.brain_host_status = () => fixture.brainHostSamples.running;
    const view = render(() => <App />);
    const about = () => view.container.querySelector<HTMLElement>("section#about")!;
    const quits = () => view.getByRole("switch", { name: "Put a newer version in when you quit" });
    await waitFor(() => expect(quits()).toHaveAttribute("aria-checked", "true"));
    await waitFor(() => expect(about()).toHaveTextContent("Either cuts short what he is answering on Discord."));
    answers.set_setting = () => ({ ...SETTINGS, updates: { look: true, onQuit: false } });
    fireEvent.click(quits());
    await waitFor(() => expect(quits()).toHaveAttribute("aria-checked", "false"));
    expect(asked("set_setting").map((c) => c.args)).toEqual([{ path: "updates.onQuit", value: false }]);
    expect(about()).toHaveTextContent("It goes in when you restart him here");
  });

  it("About turns the daily look off, and says so when it can't", async () => {
    answers.update_status = () => fixture.updateSamples.newest;
    const view = render(() => <App />);
    const daily = () => view.getByRole("switch", { name: "Look for a newer version once a day" });
    await waitFor(() => expect(daily()).toHaveAttribute("aria-checked", "true"));
    answers.set_setting = () => ({ ...SETTINGS, updates: { look: false, onQuit: true } });
    fireEvent.click(daily());
    await waitFor(() => expect(daily()).toHaveAttribute("aria-checked", "false"));
    expect(asked("set_setting").map((c) => c.args)).toEqual([{ path: "updates.look", value: false }]);
    answers.update_status = () => {
      throw "only Fritz's own Settings may ask that";
    };
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(view.getByRole("alert")).toHaveTextContent(/^Couldn't tell whether there is a newer version: only/));
    // Whatever the shell says next is newer than its refusal.
    emit("update:status", fixture.updateSamples.newest);
    await waitFor(() => expect(view.queryByRole("alert")).toBeNull());
  });

  /** The tray's *Update to …*. */
  it("shows the section the shell names, unless the first run is open", async () => {
    const shown: string[] = [];
    const before = Element.prototype.scrollIntoView;
    Element.prototype.scrollIntoView = function (this: Element) {
      shown.push(this.id);
    };
    try {
      const view = render(() => <App />);
      await waitFor(() => expect(view.container.querySelector("section#about")).not.toBeNull());
      // Only a section is gone to, whatever else is on the page.
      view.container.id = "page";
      emit("control:section", "page");
      emit("control:section", "nowhere");
      emit("control:section", "about");
      await waitFor(() => expect(shown).toEqual(["about"]));
      expect(document.activeElement, "a keyboard carries on from there").toBe(view.getByRole("heading", { name: "About" }));
      emit("control:section", "about-updates");
      expect(shown).toEqual(["about", "about-updates"]);
      expect(document.activeElement).toBe(view.getByText("Newer versions"));
      fireEvent.click(view.getByRole("button", { name: "Replay" }));
      const focused = document.activeElement;
      // His brain's own rows are in the first run too: it stays put.
      for (const at of ["about", "brain"]) emit("control:section", at);
      await new Promise((r) => setTimeout(r, 0));
      expect(shown).toEqual(["about", "about-updates"]);
      expect(document.activeElement).toBe(focused);
      expect(wizard(view)).not.toBeNull();
      // The sections come back at their top, and the list says so.
      await leaves(view);
      expect(view.container.querySelector("nav [aria-current]")).toHaveTextContent("Fritz");
      view.unmount();
      // Named at the start, it is gone to once the page has been read.
      shown.length = 0;
      answers.control_opening = () => "about-updates";
      const named = render(() => <App />);
      await waitFor(() => expect(shown).toEqual(["about-updates"]));
      expect(document.activeElement).toBe(named.getByText("Newer versions"));
    } finally {
      Element.prototype.scrollIntoView = before;
    }
  });

  it("credits the weather's and the towns' sources, with every licence, folded under About", async () => {
    const view = render(() => <App />);
    await waitFor(() => expect(view.container.querySelector("section#about")).not.toBeNull());
    const fold = view.container.querySelector<HTMLDetailsElement>("section#about details:last-of-type")!;
    expect(fold.open).toBe(false);
    expect(fold.querySelector("summary")).toHaveTextContent("Credits and licences");
    // What he speaks and reads Google with, which no row names.
    expect(fold).toHaveTextContent(/Kokoro, espeak-ng and ONNX Runtime, and reads Google with workspace-mcp/);
    expect(fold).toHaveTextContent(/Open-Meteo\.com \(CC BY 4\.0\).*GeoNames/);
    expect(fold).toHaveTextContent(/DivoraVoiceMod \(MIT.*SIL Open Font License.*LICENSES\.txt/);
    // Whether there is a newer version comes before all of it.
    expect(view.container.querySelector("section#about .row")).toHaveAttribute("id", "about-updates");
  });

  it("has a list of its sections, in the page's order, each headed by its name", async () => {
    answers.setup_status = () => fixture.setupSamples.fresh;
    for (const [host, without] of [["none", ["data"]], ["running", []]] as const) {
      answers.brain_host_status = () => fixture.brainHostSamples[host];
      const view = render(() => <App />);
      const ids = () => [...view.container.querySelectorAll("main > section")].map((s) => s.id);
      const want = fixture.controlSections.filter((s) => !(without as readonly string[]).includes(s));
      await waitFor(() => expect(ids()).toEqual(want));
      expect(view.getByRole("heading", { level: 1 })).toHaveTextContent("Settings");
      const names = view.getAllByRole("heading", { level: 2 }).map((h) => h.textContent);
      expect(within(view.getByRole("navigation", { name: "Settings' sections" })).getAllByRole("button").map((b) => b.textContent)).toEqual(names);
      expect(names).toHaveLength(want.length);
      view.unmount();
    }
  });

  /** Each place the tray or a line can name is on the page, once, under the
   * words it is said by, where the focus lands. */
  it("has every place there is a way to, by its words", async () => {
    const view = render(() => <App />);
    const at = (id: string) => view.container.querySelectorAll(`main [id="${id}"]`);
    await waitFor(() => expect(at("about-updates")).toHaveLength(1));
    for (const [id, words] of Object.entries(WITHIN)) {
      expect(at(id), id).toHaveLength(1);
      expect(at(id)[0].querySelector('[tabindex="-1"]')?.textContent, id).toBe(words);
      expect(at(id)[0].closest("section")!.id, id).toBe(id.split("-")[0]);
    }
  });

  it("makes a way of what a refusal says, on its row and at the foot, but not over the first run", async () => {
    const shown = scrolls();
    answers.set_setting = () => {
      throw "his voice isn't installed: fetch it in Settings › Voice";
    };
    const view = render(() => <App />);
    fireEvent.click(await waitFor(() => view.getByRole("switch", { name: "Clicks on him" })));
    const alert = await waitFor(() => view.getByRole("alert"));
    expect(alert).toHaveTextContent("Couldn't change whether you can click him: his voice isn't installed: fetch it in Settings › Voice");
    fireEvent.click(within(alert).getByRole("button", { name: "Settings › Voice" }));
    expect(shown).toEqual(["voice"]);
    // How he is has no row: the window's foot says it.
    answers.avatar_status = () => {
      throw "see Settings › Diagnostics";
    };
    window.dispatchEvent(new Event("focus"));
    const said = () => view.container.querySelector<HTMLElement>(".problem [role=alert]")!;
    await waitFor(() => expect(said()).not.toBeNull());
    const foot = said();
    expect(foot).toHaveTextContent("Couldn't ask Fritz how he is: see Settings › Diagnostics");
    fireEvent.click(within(foot).getByRole("button", { name: "Settings › Diagnostics" }));
    expect(shown).toEqual(["voice", "diagnostics"]);
    fireEvent.click(view.getByRole("button", { name: "Replay" }));
    // What a row said is that row's: it doesn't follow to the first run.
    expect(within(view.getByRole("alert")).queryByRole("button")).toBeNull();
    expect(view.getByRole("alert")).toHaveTextContent(/^Couldn't ask Fritz how he is: see Settings › Diagnostics$/);
  });

  /** Plan 22, R23: what goes wrong is said where it was pressed. */
  describe("what goes wrong", () => {
    const REFUSED = "No, not now.";
    const no = () => {
      throw REFUSED;
    };
    const his = { ...fixture.brainHostSamples.running, available: true };
    const press = (view: View, title: string, name: string | RegExp) =>
      fireEvent.click(within(rowOf(view, title)).getByRole("button", { name }));

    it("is said on the row of each setting, by name, and never at the foot", async () => {
      answers.set_setting = no;
      answers.autostart_status = () => AUTOSTART_OFF;
      answers.update_status = () => fixture.updateSamples.newest;
      answers.voice_status = () => VOICE_THERE;
      answers.get_settings = () => ({ ...SETTINGS, cards: { ...SETTINGS.cards, bells: true, tyria: true } });
      const rows: Record<Exclude<Change, "tour.spoken" | "brain.url" | "cinema.line" | "cinema.disk">, [title: string, choice?: string]> = {
        "audio.inputDevice": ["Your microphone", "Microphone (USB)"],
        "audio.readTyped": ["Read typed answers aloud"],
        "audio.ttsVoice": ["How he sounds", "af_heart"],
        "avatar.clicks": ["Clicks on him"],
        "avatar.hiddenFromCapture": ["Keep him out of screen shares and recordings"],
        "avatar.lookatCursor": ["His eyes follow the cursor"],
        "cards.agenda": ["Agenda"],
        "cards.agendaTitles": ["What your agenda says", "Times only"],
        "cards.bells": ["Bells"],
        "cards.bellWords": ["What his bells say", "Times only"],
        "cards.clock": ["Clock"],
        "cards.desk": ["His desk"],
        "cards.deskWords": ["What his desk says", "His note only"],
        "cards.inbox": ["Inbox"],
        "cards.inboxSubjects": ["What your inbox says", "Count only"],
        "cards.drawings": ["Drawings on the cards"],
        "cards.omen": ["Omen"],
        "cards.open": ["Cards that are open", "Weather"],
        "cards.tyria": ["Tyria"],
        "cards.weather": ["Weather"],
        "diagnostics.foregroundLog": ["Record which app has the keyboard"],
        "quiet.withWindows": ["Quiet when you're busy"],
        "theme.accent": ["Accent", "Violet"],
        "theme.grain": ["Parchment grain"],
        "theme.mood": ["Colour mood", "Midnight"],
        "theme.motion": ["Motion", "Rich"],
        "theme.motionUser": ["Keep his motion when Windows asks for less"],
        "theme.textSize": ["Text size", "130%"],
        "theme.theme": ["Theme", "Light"],
        "theme.wordsStay": ["His words stay", "Longer"],
        "updates.look": ["Look for one once a day"],
        "updates.onQuit": ["Put it in when you quit"],
        "wallpaper.moments": ["Rare moments", "None"],
        "wallpaper.on": ["Study scene behind the icons"],
        "wallpaper.scene": ["Which scene", "Quiet"],
        "wallpaper.visitor": ["The visitor"],
      };
      const view = render(() => <App />);
      await waitFor(() => expect(view.getByRole("switch", { name: "Parchment grain" })).toBeEnabled());
      await waitFor(() => expect(rowOf(view, "Look for one once a day")).toBeTruthy());
      for (const [path, [title, choice]] of Object.entries(rows)) {
        const row = within(rowOf(view, title));
        const select = row.queryByRole("combobox");
        const button = choice ? row.queryByRole("button", { name: choice }) : null;
        const radios = choice && !select && !button ? row.getAllByRole("radio") : [];
        if (select) fireEvent.change(select, { target: { value: choice } });
        else if (button) fireEvent.click(button);
        else fireEvent.click(choice ? radios.find((r) => r.getAttribute("aria-checked") === "false")! : row.getByRole("switch"));
        await waitFor(() => expect(saidOn(view, title), path).toBe(`Couldn't change ${CHANGES[path as Change]}: ${REFUSED}`));
        expect(asked("set_setting").at(-1)!.args.path, title).toBe(path);
      }
      // Each stays while others are tried, and none is the window's.
      expect(view.getAllByRole("alert")).toHaveLength(Object.keys(rows).length);
      expect(view.container.querySelector(".problem")).toBeNull();
    });

    it("is said on the row of each thing he is asked to do", async () => {
      answers.avatar_status = () => ({ ...ON_SCREEN, mode: "locked", canArrange: true });
      for (const c of ["set_parked", "set_avatar_mode", "open_folder", "reload_model", "open_page", "companion_connect", "companion_say", "set_setting", "unplace_widget"]) answers[c] = no;
      answers.get_settings = () => ({ ...SETTINGS, widgetLayout: { clock: { x: 10, y: 10, scale: 1 } } });
      const view = render(() => <App />);
      await waitFor(() => expect(waits(view.getByRole("button", { name: "Arrange…" }))).toBe(false));
      const asks: [title: string, button: string, what: string][] = [
        ["Hide him", "Hide", "hide him"],
        ["Arrange him", "Arrange…", "arrange him"],
        ["His model's folder", "Open", "open his model's folder"],
        ["Load it again", "Load", "load his model"],
        ["His brain's access code", "Reconnect", "reconnect"],
        ["Put the clock back", "Put back the clock", "put the clock back"],
        ["Fritz's logs", "Open", "open the logs"],
        ["Newer versions", "Releases", "open his releases page"],
      ];
      for (const [title, button, what] of asks) {
        press(view, title, button);
        await waitFor(() => expect(saidOn(view, title), title).toBe(`Couldn't ${what}: ${REFUSED}`));
      }
      fireEvent.input(view.getByLabelText("Ask him something"), { target: { value: "Good evening" } });
      press(view, "Ask him something", "Ask");
      await waitFor(() => expect(saidOn(view, "Ask him something")).toBe(`Couldn't ask him: ${REFUSED}`));
      const address = view.getByLabelText("His brain's address");
      fireEvent.input(address, { target: { value: "http://elsewhere:8900" } });
      fireEvent.keyDown(address, { key: "Enter" });
      await waitFor(() => expect(saidOn(view, "Where his brain is")).toBe(`Couldn't change his brain's address: ${REFUSED}`));
      expect(view.container.querySelector(".problem")).toBeNull();
      // Its line is still there: what it is, then what went wrong.
      expect(rowOf(view, "Fritz's logs").querySelector(".row-desc")).toHaveTextContent(/^What he noted as he started/);
    });

    /** Plan 22, R32: Settings › Voice asks the shell for each. */
    it("is said on the rows of his voice and the microphone", async () => {
      answers.voice_status = () => VOICE_THERE;
      for (const c of ["hear_voice", "try_microphone", "mute_microphone"]) answers[c] = no;
      const view = render(() => <App />);
      await waitFor(() => expect(rowOf(view, "How he sounds")).toBeTruthy());
      press(view, "How he sounds", "Hear him");
      await waitFor(() => expect(saidOn(view, "How he sounds")).toBe(`Couldn't have him heard: ${REFUSED}`));
      expect(asked("hear_voice")[0]!.args).toEqual({ voice: "bm_george" });
      await waitFor(() => expect(waits(within(rowOf(view, "Your microphone")).getByRole("button"))).toBe(false));
      press(view, "Your microphone", "Try it");
      await waitFor(() => expect(saidOn(view, "Your microphone")).toBe(`Couldn't try it: ${REFUSED}`));
      const off = view.getByRole("switch", { name: "Microphone off" });
      fireEvent.click(off);
      await waitFor(() => expect(saidOn(view, "Microphone off")).toBe(`Couldn't turn the microphone off: ${REFUSED}`));
      emit("settings:changed", { ...SETTINGS, audio: { ...SETTINGS.audio, muted: true } });
      await waitFor(() => expect(off).toHaveAttribute("aria-checked", "true"));
      fireEvent.click(off);
      await waitFor(() => expect(saidOn(view, "Microphone off")).toBe(`Couldn't turn the microphone back on: ${REFUSED}`));
      expect(asked("mute_microphone").map((c) => c.args)).toEqual([{ on: true }, { on: false }]);
      expect(asked("set_setting")).toEqual([]);
      expect(view.container.querySelector(".problem")).toBeNull();
    });

    /** Plan 22, R32: nobody is left to see it, or to hear him. */
    it("a try of the microphone shows how loud, and ends as the window is put away", async () => {
      let end!: (tried: unknown) => void;
      answers.try_microphone = () => new Promise((r) => (end = r));
      answers.stop_trying = () => end({ heard: null });
      answers["plugin:window|hide"] = () => null;
      const view = render(() => <App />);
      await waitFor(() => expect(waits(within(rowOf(view, "Your microphone")).getByRole("button"))).toBe(false));
      press(view, "Your microphone", "Try it");
      await waitFor(() => expect(view.container.querySelector(".mic-level")).not.toBeNull());
      const shown = () => view.container.querySelector<HTMLElement>(".mic-level")!.style.clipPath;
      const quiet = shown();
      emit("mic:level", fixture.micLevelSample);
      expect(shown()).not.toBe(quiet);
      fireEvent.click(view.getByRole("button", { name: "Close" }));
      await waitFor(() => expect(asked("stop_trying")).toHaveLength(1));
      await waitFor(() => expect(view.container.querySelector(".mic-level")).toBeNull());
    });

    it("what he said to be heard, and what came of a try, go as the shell puts the window away", async () => {
      answers.voice_status = () => VOICE_THERE;
      answers.try_microphone = () => ({ heard: "well" });
      answers.hear_voice = no;
      const view = render(() => <App />);
      await waitFor(() => expect(rowOf(view, "How he sounds")).toBeTruthy());
      await waitFor(() => expect(waits(within(rowOf(view, "Your microphone")).getByRole("button"))).toBe(false));
      press(view, "Your microphone", "Try it");
      const came = () => rowOf(view, "Your microphone").querySelector("[role=status]")!.textContent;
      await waitFor(() => expect(came()).toBe("He heard you well."));
      press(view, "How he sounds", "Hear him");
      await waitFor(() => expect(saidOn(view, "How he sounds")).not.toBeNull());
      // Alt+F4, or the taskbar's Close, which the page's own × isn't.
      answers.open_folder = no;
      press(view, "Fritz's logs", "Open");
      await waitFor(() => expect(saidOn(view, "Fritz's logs")).not.toBeNull());
      // For a tour it comes back, and what the other rows said with it.
      emit("control:closed", true);
      expect([came(), saidOn(view, "How he sounds")]).toEqual(["", null]);
      expect(saidOn(view, "Fritz's logs")).not.toBeNull();
      emit("control:closed", false);
      expect(saidOn(view, "Fritz's logs")).toBeNull();
      let late!: (samples: ArrayBuffer) => void;
      answers.hear_voice = () => new Promise((r) => (late = r));
      press(view, "How he sounds", "Hear him");
      await waitFor(() => expect(within(rowOf(view, "How he sounds")).getByRole("button")).toHaveTextContent("Stop"));
      emit("control:closed", false);
      expect(within(rowOf(view, "How he sounds")).getByRole("button")).toHaveTextContent("Hear him");
      late(new Float32Array(9).buffer);
      await new Promise((r) => setTimeout(r, 0));
      expect(saidOn(view, "How he sounds"), "nothing was played, or tried").toBeNull();
    });

    it("goes once it is tried again, and stays while anything else is", async () => {
      answers.open_folder = no;
      const view = render(() => <App />);
      await waitFor(() => expect(view.getByRole("switch", { name: "Clicks on him" })).toBeEnabled());
      press(view, "Fritz's logs", "Open");
      await waitFor(() => expect(saidOn(view, "Fritz's logs")).toBe(`Couldn't open the logs: ${REFUSED}`));
      answers.set_setting = () => SETTINGS;
      fireEvent.click(view.getByRole("switch", { name: "Clicks on him" }));
      await waitFor(() => expect(asked("set_setting")).toHaveLength(1));
      expect(saidOn(view, "Fritz's logs")).not.toBeNull();
      let open!: () => void;
      answers.open_folder = () => new Promise<void>((r) => (open = r));
      press(view, "Fritz's logs", "Open");
      expect(saidOn(view, "Fritz's logs"), "at once, so the same again is said again").toBeNull();
      open();
      await new Promise((r) => setTimeout(r, 0));
      expect(saidOn(view, "Fritz's logs")).toBeNull();
    });

    it("is said on the one row that was pressed, where two have the button", async () => {
      answers.brain_host_status = () => his;
      answers.setup_status = () => (fixture.setupSamples.done);
      answers.restart_brain = no;
      answers.open_folder = no;
      const view = render(() => <App />);
      const restarts = () => view.getAllByRole("button", { name: "Restart" });
      // Brain's, and Discord's.
      fireEvent.click(await waitFor(() => view.getByRole("button", { name: "Change how he is on Discord" })));
      await waitFor(() => expect(restarts()).toHaveLength(2));
      for (const button of restarts()) {
        fireEvent.click(button);
        const row = button.closest(".row")!;
        await waitFor(() => expect(row.querySelector("[role=alert]")).toHaveTextContent(`Couldn't restart his brain: ${REFUSED}`));
        fireEvent.click(within(row as HTMLElement).getByRole("button", { name: "Open his log" }));
        await waitFor(() => expect(row.querySelector("[role=alert]")).toHaveTextContent(`Couldn't open his log: ${REFUSED}`));
        expect(view.getAllByText(new RegExp(`^Couldn't open his log`))).toHaveLength(restarts().indexOf(button) + 1);
      }
    });

    it("is said on the row of each thing Google is asked for, and no read takes it away", async () => {
      answers.brain_host_status = () => his;
      answers.google_parts_status = () => fixture.googlePartsSamples.here;
      answers.google_client = () => fixture.googleClientSamples.set;
      answers.google_account = () => fixture.googleAccountSamples.in;
      answers.look_for_update = no;
      answers.update_status = () => fixture.updateSamples.newest;
      for (const c of ["set_google_enabled", "forget_google", "remove_google_parts"]) answers[c] = no;
      const view = render(() => <App />);
      await waitFor(() => expect(view.getByText("Signed in", { selector: ".row-title" })).toBeInTheDocument());
      const on = within(rowOf(view, "Let him read it")).getByRole("switch").getAttribute("aria-checked") === "true";
      fireEvent.click(within(rowOf(view, "Let him read it")).getByRole("switch"));
      press(view, "Forget", "Forget");
      fireEvent.click(within(view.getByRole("group", { name: "Forget his Google sign-in?" })).getByRole("button", { name: "Forget" }));
      press(view, "His Google parts", "Remove");
      fireEvent.click(within(view.getByRole("group", { name: "Remove his Google parts?" })).getByRole("button", { name: "Remove" }));
      press(view, "Newer versions", "Look now");
      const each = () => ["Signed in", "Let him read it", "Forget", "His Google parts", "Newer versions"].map((title) => saidOn(view, title));
      const refused = [
        null,
        `Couldn't ${on ? "stop him reading Google" : "let him read Google"}: ${REFUSED}`,
        `Couldn't forget his sign-in: ${REFUSED}`,
        `Couldn't remove what he reads Google with: ${REFUSED}`,
        `Couldn't look for a newer version: ${REFUSED}`,
      ];
      await waitFor(() => expect(each()).toEqual(refused));
      // The window left and come back to: everything is read afresh.
      const reads = asked("google_account").length;
      window.dispatchEvent(new Event("focus"));
      await waitFor(() => expect(asked("google_account").length).toBeGreaterThan(reads));
      await new Promise((r) => setTimeout(r, 0));
      expect(each()).toEqual(refused);
      expect(view.container.querySelector(".problem")).toBeNull();
      // The shell's own word of one is newer than its refusal.
      emit("update:status", fixture.updateSamples.newest);
      emit("google:parts", fixture.googlePartsSamples.here);
      await waitFor(() => expect(each()).toEqual([...refused.slice(0, 3), null, null]));
    });

    it("of the sign-in goes with the shell's next word of it", async () => {
      answers.brain_host_status = () => his;
      answers.google_parts_status = () => fixture.googlePartsSamples.here;
      answers.google_client = () => fixture.googleClientSamples.set;
      answers.sign_in_to_google = no;
      const view = render(() => <App />);
      await waitFor(() => expect(view.getByRole("button", { name: "Sign in" })).toBeInTheDocument());
      press(view, "Sign in", "Sign in");
      await waitFor(() => expect(saidOn(view, "Sign in")).toBe(`Couldn't begin the sign-in: ${REFUSED}`));
      emit("google:sign-in", fixture.googleAccountSamples.out);
      await waitFor(() => expect(saidOn(view, "Sign in")).toBeNull());
    });

    it("is said of a card's size on its size's row, and of its place on its place's", async () => {
      answers.place_widget = no;
      const view = render(() => <App />);
      const size = await waitFor(() => view.getByRole("slider", { name: "Size of the clock" }));
      await waitFor(() => expect(size).toBeEnabled());
      fireEvent.input(size, { target: { value: "1.5" } });
      fireEvent.change(size);
      await waitFor(() => expect(saidOn(view, "Size of the clock")).toBe(`Couldn't resize the clock: ${REFUSED}`));
      expect(saidOn(view, "Where the clock sits")).toBeNull();
      const down = view.getByRole("slider", { name: "How far down the clock sits" });
      fireEvent.input(down, { target: { value: "30" } });
      fireEvent.change(down);
      await waitFor(() => expect(saidOn(view, "Where the clock sits")).toBe(`Couldn't place the clock: ${REFUSED}`));
      expect(saidOn(view, "Size of the clock")).not.toBeNull();
    });

    it("goes once what couldn't be done to him has been done some other way", async () => {
      answers.avatar_status = () => ({ ...ON_SCREEN, mode: "locked", canArrange: true });
      answers.set_parked = no;
      answers.set_avatar_mode = no;
      const view = render(() => <App />);
      await waitFor(() => expect(waits(view.getByRole("button", { name: "Arrange…" }))).toBe(false));
      press(view, "Hide him", "Hide");
      press(view, "Arrange him", "Arrange…");
      await waitFor(() => expect(saidOn(view, "Arrange him")).not.toBeNull());
      expect(saidOn(view, "Hide him")).not.toBeNull();
      // Asked again, he stands as he did: it is still so.
      window.dispatchEvent(new Event("focus"));
      await new Promise((r) => setTimeout(r, 0));
      expect(saidOn(view, "Hide him")).not.toBeNull();
      // Hidden by his key.
      answers.avatar_status = () => ({ ...ON_SCREEN, mode: "locked", canArrange: true, parked: true });
      window.dispatchEvent(new Event("focus"));
      await waitFor(() => expect(rowOf(view, "Show him")).toBeTruthy());
      expect([saidOn(view, "Show him"), saidOn(view, "Arrange him")]).toEqual([null, null]);
      // Arranged from his menu: he is on screen before and after.
      answers.avatar_status = () => ({ ...ON_SCREEN, mode: "locked", canArrange: true });
      window.dispatchEvent(new Event("focus"));
      await waitFor(() => expect(waits(view.getByRole("button", { name: "Arrange…" }))).toBe(false));
      press(view, "Arrange him", "Arrange…");
      await waitFor(() => expect(saidOn(view, "Arrange him")).not.toBeNull());
      answers.avatar_status = () => ({ ...ON_SCREEN, mode: "arrange" });
      window.dispatchEvent(new Event("focus"));
      await waitFor(() => expect(saidOn(view, "Arrange him")).toBeNull());
    });

    it("goes once his brain's address is left as it is", async () => {
      answers.set_setting = no;
      const view = render(() => <App />);
      const address = await waitFor(() => view.getByLabelText("His brain's address") as HTMLInputElement);
      await waitFor(() => expect(address).toBeEnabled());
      const kept = address.value;
      const refuse = async () => {
        fireEvent.input(address, { target: { value: "http://elsewhere:8900" } });
        fireEvent.keyDown(address, { key: "Enter" });
        await waitFor(() => expect(saidOn(view, "Where his brain is")).not.toBeNull());
      };
      await refuse();
      fireEvent.keyDown(address, { key: "Escape" });
      expect([address.value, saidOn(view, "Where his brain is")]).toEqual([kept, null]);
      await refuse();
      fireEvent.input(address, { target: { value: kept } });
      fireEvent.blur(address);
      expect(saidOn(view, "Where his brain is")).toBeNull();
    });

    it("is put away at the foot with its ×, the focus going to what is being read", async () => {
      answers.avatar_status = no;
      const view = render(() => <App />);
      const foot = () => view.container.querySelector(".problem");
      await waitFor(() => expect(foot()).toHaveTextContent(`Couldn't ask Fritz how he is: ${REFUSED}`));
      expect(foot()).not.toHaveClass("info");
      expect(foot()).toHaveClass("note");
      expect(foot()!.querySelector(".note-sigil")).not.toBeNull();
      // The plain sentence first, and why after it (plan 28, F21).
      expect([".note-plain", ".note-why"].map((part) => foot()!.querySelector(part)!.textContent)).toEqual(["Couldn't ask Fritz how he is:", REFUSED]);
      const away = view.getByRole("button", { name: "Dismiss" });
      away.focus();
      fireEvent.click(away);
      expect(foot()).toBeNull();
      expect(document.activeElement).toBe(view.container.querySelector("#fritz h2"));
      // Asked again, it is said again; answered, it goes.
      window.dispatchEvent(new Event("focus"));
      await waitFor(() => expect(foot()).not.toBeNull());
      answers.avatar_status = () => ON_SCREEN;
      window.dispatchEvent(new Event("focus"));
      await waitFor(() => expect(foot()).toBeNull());
    });

    it("is put away in the first run too, whose summon has no row", async () => {
      answers.control_opening = () => "wizard";
      answers.set_parked = no;
      const view = render(() => <App />);
      await waitFor(() => expect(wizard(view)).not.toBeNull());
      for (let i = 0; i < 6 && !view.queryByRole("button", { name: "Summon Fritz" }); i += 1) {
        fireEvent.click(view.getByRole("button", { name: "Continue" }));
        await new Promise((r) => setTimeout(r, 0));
      }
      fireEvent.click(view.getByRole("button", { name: "Summon Fritz" }));
      await waitFor(() => expect(view.container.querySelector(".problem")).toHaveTextContent(`Couldn't summon him: ${REFUSED}`));
      fireEvent.click(view.getByRole("button", { name: "Dismiss" }));
      expect(view.container.querySelector(".problem")).toBeNull();
      expect(document.activeElement).toBe(view.container.querySelector(".wizard-title"));
    });

    it("of the first run is gone once he is summoned, which closes the window too", async () => {
      answers.control_opening = () => "wizard";
      answers.set_setting = (a) => (a.path === "wallpaper.on" ? no() : SETTINGS);
      answers.set_parked = () => ON_SCREEN;
      answers["plugin:window|hide"] = () => null;
      const view = render(() => <App />);
      await waitFor(() => expect(wizard(view)).not.toBeNull());
      for (let i = 0; i < 6 && !view.queryByRole("button", { name: "Summon Fritz" }); i += 1) {
        const mine = view.queryByRole("radio", { name: STUDY_MINE });
        if (mine) {
          fireEvent.click(mine);
          await waitFor(() => expect(view.getByRole("alert")).toHaveTextContent("Couldn't change whether his study is behind your icons"));
        }
        fireEvent.click(view.getByRole("button", { name: "Continue" }));
        await new Promise((r) => setTimeout(r, 0));
      }
      expect(asked("set_setting").map((c) => c.args.path)).toContain("wallpaper.on");
      fireEvent.click(view.getByRole("button", { name: "Summon Fritz" }));
      await waitFor(() => expect(asked("plugin:window|hide")).toHaveLength(1));
      await waitFor(() => expect(rowOf(view, "Study scene behind the icons")).toBeTruthy());
      expect(saidOn(view, "Study scene behind the icons")).toBeNull();
    });

    it("is gone once the window has been closed with its ×", async () => {
      answers.open_folder = no;
      answers["plugin:window|hide"] = () => null;
      const view = render(() => <App />);
      await waitFor(() => expect(view.getByRole("switch", { name: "Clicks on him" })).toBeEnabled());
      press(view, "Fritz's logs", "Open");
      await waitFor(() => expect(saidOn(view, "Fritz's logs")).not.toBeNull());
      fireEvent.click(view.getByRole("button", { name: "Close" }));
      await waitFor(() => expect(asked("plugin:window|hide")).toHaveLength(1));
      expect(saidOn(view, "Fritz's logs")).toBeNull();
    });
  });

  it("says what Hide, Arrange and Give a tour wait for, before anything is known of him and after", async () => {
    let answer!: (s: unknown) => void;
    answers.avatar_status = () => new Promise((r) => (answer = r));
    const view = render(() => <App />);
    const line = (title: string) => rowOf(view, title).querySelector(".row-desc")?.textContent;
    const button = (name: string) => view.getByRole("button", { name });
    await waitFor(() => expect(waits(button("Hide"))).toBe(true));
    for (const title of ["Hide him", "Arrange him", "Give a tour"]) expect(line(title), title).toBe("Waiting for Fritz…");
    // Read out with the button: its row, and what it waits for.
    expect(button("Arrange…")).toHaveAccessibleDescription("Arrange him Waiting for Fritz…");
    expect(button("Give a tour")).toHaveAccessibleDescription("Waiting for Fritz…");
    fireEvent.click(button("Arrange…"));
    fireEvent.click(button("Hide"));
    expect([asked("set_avatar_mode"), asked("set_parked")]).toEqual([[], []]);
    answer({ ...ON_SCREEN, mode: "locked", canArrange: true });
    await waitFor(() => expect(waits(button("Arrange…"))).toBe(false));
    expect(line("Arrange him")).toMatch(/^Drag him where you like/);
    expect(button("Arrange…")).toHaveAccessibleDescription("Arrange him");
    expect(button("Give a tour")).not.toHaveAttribute("aria-describedby");
    expect(within(rowOf(view, "Fritz's logs")).getByRole("button")).toHaveAccessibleDescription("Fritz's logs");
  });

  it("stays at his brain, and says why, when the shell won't run it", async () => {
    answers.control_opening = () => "wizard";
    answers.get_token_present = () => false;
    answers.brain_host_status = () => ({ ...fixture.brainHostSamples.none, available: true });
    answers.brain_already_here = () => false;
    answers.set_brain_hosted = () => {
      throw "settings.json can't be written";
    };
    const view = render(() => <App />);
    await waitFor(() => expect(view.getByText(/Press Continue, and Fritz starts it/)).toBeInTheDocument());
    fireEvent.click(view.getByRole("button", { name: "Continue" }));
    await waitFor(() => expect(saidOn(view, "Where his brain runs")).toBe("Couldn't have Fritz run his brain: settings.json can't be written"));
    expect(view.getByRole("heading", { name: "Connect his brain" })).toBeInTheDocument();
  });

  it("a read of the brain he runs, sent before the shell's word, can't undo it", async () => {
    let answer: (v: unknown) => void = () => {};
    answers.brain_host_status = () => new Promise((r) => (answer = r));
    const view = render(() => <App />);
    await waitFor(() => expect(asked("brain_host_status")).toHaveLength(1));
    emit("brain:host", fixture.brainHostSamples.failed);
    await waitFor(() => expect(view.getByText("His brain isn't running")).toBeInTheDocument());
    answer(fixture.brainHostSamples.none);
    await new Promise((r) => setTimeout(r, 0));
    expect(view.getByText("His brain isn't running")).toBeInTheDocument();
  });

  it("a fetch's first answer, come after the shell's word, can't undo it", async () => {
    let answer: (v: unknown) => void = () => {};
    answers.fetch_voice = () => new Promise((r) => (answer = r));
    const view = render(() => <App />);
    const button = () => view.getByRole("button", { name: /Fetch/ });
    await waitFor(() => expect(waits(button())).toBe(false));
    fireEvent.click(button());
    await waitFor(() => expect(asked("fetch_voice")).toHaveLength(1));
    // The fetch failed at once, and said so before the command answered.
    emit("voice:status", { ...VOICE_NONE, failed: "the network: no route" });
    await waitFor(() => expect(button()).toHaveTextContent("Fetch again"));
    answer({ ...VOICE_NONE, fetching: { file: "", got: 0, of: 0 } });
    await new Promise((r) => setTimeout(r, 0));
    expect(waits(button())).toBe(false);
    expect(view.getByText("The last fetch stopped: the network: no route")).toBeInTheDocument();
  });

  it("a read sent before the shell's word can't undo it", async () => {
    let answer: (v: unknown) => void = () => {};
    const view = render(() => <App />);
    await waitFor(() => expect(waits(view.getByRole("button", { name: "Fetch his voice" }))).toBe(false));
    answers.voice_status = () => new Promise((r) => (answer = r));
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(asked("voice_status")).toHaveLength(2));
    emit("voice:status", VOICE_THERE);
    await waitFor(() => expect(view.getByText("Here. He speaks his answers to what you ask him aloud.")).toBeInTheDocument());
    answer(VOICE_NONE);
    await new Promise((r) => setTimeout(r, 0));
    expect(view.getByText("Here. He speaks his answers to what you ask him aloud.")).toBeInTheDocument();
  });

  it("says on its row when the shell won't fetch, or can't tell, until it can", async () => {
    answers.voice_status = () => {
      throw "the folder can't be read";
    };
    answers.fetch_voice = () => {
      throw "his voice is already being fetched";
    };
    const view = render(() => <App />);
    const row = () => view.getByText("His voice", { selector: ".row-title" }).closest(".row")!;
    await waitFor(() => expect(row().querySelector("[role=alert]")).toHaveTextContent(
      "Couldn't tell whether his voice is here: the folder can't be read",
    ));
    expect(view.queryByRole("button", { name: /Fetch/ })).toBeNull();
    answers.voice_status = () => VOICE_NONE;
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(row().querySelector("[role=alert]")).toBeNull());
    fireEvent.click(view.getByRole("button", { name: "Fetch his voice" }));
    await waitFor(() => expect(row().querySelector("[role=alert]")).toHaveTextContent(
      "Couldn't fetch his voice: his voice is already being fetched",
    ));
    expect(view.container.querySelector(".problem")).toBeNull();
  });

  /** Plan 25, W4: Google's parts and the owner's client, for the brain he
   * runs, through the shell. */
  it("gives the brain he runs Google's parts and a client, through the shell", async () => {
    const { none, fetching, here } = fixture.googlePartsSamples;
    const id = fixture.googleClientSamples.set.id;
    answers.brain_host_status = () => fixture.brainHostSamples.running;
    answers.fetch_google_parts = () => ({ ...none, fetching: { file: "", got: 0, of: 0 } });
    answers.stop_google_parts = () => fetching;
    answers.remove_google_parts = () => none;
    answers.set_google_client = (a) => ({ id: a.id, secretEnds: "wxYz", address: a.address });
    const view = render(() => <App />);
    const inside = () => within(view.container.querySelector("section#google") as HTMLElement);
    await waitFor(() => expect(inside().getByRole("button", { name: "Fetch them" })).toBeInTheDocument());
    fireEvent.click(inside().getByRole("button", { name: "Fetch them" }));
    await waitFor(() => expect(inside().getByRole("button", { name: "Stop" })).toBeInTheDocument());
    expect(asked("fetch_google_parts").map((c) => c.args)).toEqual([{}]);
    fireEvent.click(inside().getByRole("button", { name: "Stop" }));
    await waitFor(() => expect(asked("stop_google_parts").map((c) => c.args)).toEqual([{}]));
    // Something that isn't a status is no word at all.
    emit("google:parts", { here: "maybe" });
    await new Promise((r) => setTimeout(r, 0));
    expect(waits(inside().getByRole("button", { name: "Stopping…" }))).toBe(true);
    emit("google:parts", here);
    await waitFor(() => expect(inside().getByRole("button", { name: "Remove" })).toBeInTheDocument());
    // Now the client.
    fireEvent.input(inside().getByLabelText("Your Google client's ID"), { target: { value: id } });
    fireEvent.input(inside().getByLabelText("Your Google client's secret"), { target: { value: "GOCSPX-abcdefghijklmnopqrstu-wxYz" } });
    fireEvent.input(inside().getByLabelText("Your Google address"), { target: { value: "owner@example.com" } });
    fireEvent.click(inside().getByRole("button", { name: "Save" }));
    await waitFor(() => expect(inside().getByText(`${id}. Its secret ends wxYz.`)).toBeInTheDocument());
    expect(asked("set_google_client").map((c) => c.args)).toEqual([
      { id, secret: "GOCSPX-abcdefghijklmnopqrstu-wxYz", address: "owner@example.com" },
    ]);
    // A read sent before the change, answered after it, doesn't undo it.
    let late: (v: unknown) => void = () => {};
    answers.google_parts_status = () => here;
    answers.google_client = () => new Promise((r) => (late = r));
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(asked("google_client")).toHaveLength(2));
    fireEvent.click(inside().getByRole("button", { name: "Change" }));
    fireEvent.input(inside().getByLabelText("Your Google address"), { target: { value: "other@example.com" } });
    fireEvent.click(inside().getByRole("button", { name: "Save" }));
    await waitFor(() => expect(inside().getByText("other@example.com")).toBeInTheDocument());
    late(fixture.googleClientSamples.set);
    await new Promise((r) => setTimeout(r, 0));
    expect(inside().getByText("other@example.com")).toBeInTheDocument();
    // Removed once asked; a refusal is said on the row.
    answers.remove_google_parts = () => {
      throw "his Google folder is being fetched: stop that first";
    };
    fireEvent.click(inside().getByRole("button", { name: "Remove" }));
    fireEvent.click(inside().getAllByRole("button", { name: "Remove" }).at(-1)!);
    await waitFor(() => expect(inside().getByRole("alert")).toHaveTextContent(
      "Couldn't remove what he reads Google with: his Google folder is being fetched: stop that first",
    ));
    answers.remove_google_parts = () => none;
    // A read sent before the removal, answered after it, doesn't undo it.
    let lateParts: (v: unknown) => void = () => {};
    answers.google_parts_status = () => new Promise((r) => (lateParts = r));
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(asked("google_parts_status")).toHaveLength(3));
    fireEvent.click(inside().getByRole("button", { name: "Remove" }));
    fireEvent.click(inside().getAllByRole("button", { name: "Remove" }).at(-1)!);
    await waitFor(() => expect(inside().getByRole("button", { name: "Fetch them" })).toBeInTheDocument());
    expect(asked("remove_google_parts")).toHaveLength(2);
    expect(inside().queryByRole("alert")).toBeNull();
    lateParts(here);
    await new Promise((r) => setTimeout(r, 0));
    expect(inside().getByRole("button", { name: "Fetch them" })).toBeInTheDocument();
    expect(inside().queryByRole("button", { name: "Remove" })).toBeNull();
    // A brain of the owner's: the README's way.
    emit("brain:host", { ...fixture.brainHostSamples.none, available: true });
    await waitFor(() => expect(inside().getByText(OWN_BRAIN)).toBeInTheDocument());
    expect(inside().queryByText("His Google parts")).toBeNull();
  });

  /** Plan 25, W4: the sign-in, the switch and Forget, for the brain he
   * runs, through the shell, followed by its word. */
  it("signs the brain he runs in to Google, lets him read it, and forgets, through the shell", async () => {
    const { starting, waiting, in: signedIn, out, forgotten } = fixture.googleAccountSamples;
    answers.brain_host_status = () => fixture.brainHostSamples.running;
    answers.google_parts_status = () => fixture.googlePartsSamples.here;
    answers.google_client = () => fixture.googleClientSamples.set;
    answers.sign_in_to_google = () => starting;
    answers.open_google_sign_in = () => waiting;
    answers.restart_brain = () => null;
    const view = render(() => <App />);
    const inside = () => within(view.container.querySelector("section#google") as HTMLElement);
    await waitFor(() => expect(inside().getByRole("button", { name: "Sign in" })).toBeInTheDocument());
    fireEvent.click(inside().getByRole("button", { name: "Sign in" }));
    await waitFor(() => expect(inside().getByText("Signing in", { selector: ".row-title" })).toBeInTheDocument());
    expect(asked("sign_in_to_google").map((c) => c.args)).toEqual([{}]);
    answers.stop_google_sign_in = () => starting;
    fireEvent.click(inside().getByRole("button", { name: "Stop" }));
    await waitFor(() => expect(asked("stop_google_sign_in").map((c) => c.args)).toEqual([{}]));
    expect(asked("sign_in_to_google")).toHaveLength(1);
    emit("google:sign-in", waiting);
    fireEvent.click(await waitFor(() => inside().getByRole("button", { name: "Open it again" })));
    await waitFor(() => expect(asked("open_google_sign_in").map((c) => c.args)).toEqual([{}]));
    // Something that isn't an account is no word at all.
    emit("google:sign-in", { signedIn: "maybe" });
    await new Promise((r) => setTimeout(r, 0));
    expect(inside().getByRole("button", { name: "Open it again" })).toBeInTheDocument();
    // A read sent before its end, answered after it, doesn't undo it.
    let late: (v: unknown) => void = () => {};
    answers.google_account = () => new Promise((r) => (late = r));
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(asked("google_account").length).toBeGreaterThanOrEqual(2));
    emit("google:sign-in", signedIn);
    await waitFor(() => expect(inside().getByText(/^As owner@example\.com\./)).toBeInTheDocument());
    late(out);
    await new Promise((r) => setTimeout(r, 0));
    expect(inside().getByText(/^As owner@example\.com\./)).toBeInTheDocument();
    // The switch, and the restart.
    // A read asked while it is under way, answered after it, doesn't undo
    // it either.
    const toggle = () => inside().getByRole("switch", { name: "Let him read it" });
    expect(toggle()).toHaveAttribute("aria-checked", "true");
    let toggled: (v: unknown) => void = () => {};
    answers.set_google_enabled = () => new Promise((r) => (toggled = r));
    fireEvent.click(toggle());
    await waitFor(() => expect(asked("set_google_enabled").map((c) => c.args)).toEqual([{ on: false }]));
    answers.google_account = () => new Promise((r) => (late = r));
    const reading = asked("google_account").length;
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(asked("google_account").length).toBeGreaterThan(reading));
    toggled({ ...signedIn, enabled: false });
    await waitFor(() => expect(toggle()).toHaveAttribute("aria-checked", "false"));
    late(signedIn);
    await new Promise((r) => setTimeout(r, 0));
    expect(toggle()).toHaveAttribute("aria-checked", "false");
    fireEvent.click(inside().getByRole("button", { name: "Restart his brain" }));
    await waitFor(() => expect(asked("restart_brain")).toHaveLength(1));
    // Forget, refused, then the client too. A read sent before the
    // refusal, answered after it, leaves what it says.
    answers.google_account = () => new Promise((r) => (late = r));
    const before = asked("google_account").length;
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(asked("google_account").length).toBeGreaterThan(before));
    answers.forget_google = () => {
      throw "A sign-in is under way: stop it first.";
    };
    fireEvent.click(inside().getByRole("button", { name: "Forget" }));
    fireEvent.click(inside().getAllByRole("button", { name: "Forget" }).at(-1)!);
    const refused = "Couldn't forget his sign-in: A sign-in is under way: stop it first.";
    await waitFor(() => expect(inside().getByRole("alert")).toHaveTextContent(refused));
    late(signedIn);
    await new Promise((r) => setTimeout(r, 0));
    expect(inside().getByRole("alert")).toHaveTextContent(refused);
    // Nor does one that fails.
    let failing: (e: unknown) => void = () => {};
    answers.google_account = () => new Promise((_, no) => (failing = no));
    const readsThen = asked("google_account").length;
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(asked("google_account").length).toBeGreaterThan(readsThen));
    fireEvent.click(await waitFor(() => inside().getByRole("button", { name: "Forget" })));
    fireEvent.click(inside().getAllByRole("button", { name: "Forget" }).at(-1)!);
    await waitFor(() => expect(asked("forget_google")).toHaveLength(2));
    await new Promise((r) => setTimeout(r, 0));
    failing("denied");
    await new Promise((r) => setTimeout(r, 0));
    expect(inside().getByRole("alert")).toHaveTextContent(refused);
    answers.forget_google = () => forgotten;
    answers.google_account = () => forgotten;
    answers.google_client = () => fixture.googleClientSamples.none;
    const clientReads = asked("google_client").length;
    fireEvent.click(await waitFor(() => inside().getByRole("button", { name: "Forget" })));
    fireEvent.click(inside().getByRole("button", { name: "Forget the client too" }));
    await waitFor(() => expect(inside().getByRole("alert")).toHaveTextContent(forgotten.said!));
    expect(asked("forget_google").map((c) => c.args)).toEqual([{ clientToo: false }, { clientToo: false }, { clientToo: true }]);
    await waitFor(() => expect(asked("google_client").length).toBe(clientReads + 1));
    await waitFor(() => expect(inside().getByText("Sign in", { selector: ".row-title" }).closest(".row")).toHaveClass("waiting"));
    // A brain of the owner's: asked no more.
    const reads = asked("google_account").length;
    answers.brain_host_status = () => ({ ...fixture.brainHostSamples.none, available: true });
    emit("brain:host", { ...fixture.brainHostSamples.none, available: true });
    await waitFor(() => expect(inside().queryByText("Sign in", { selector: ".row-title" })).toBeNull());
    window.dispatchEvent(new Event("focus"));
    await new Promise((r) => setTimeout(r, 0));
    expect(asked("google_account")).toHaveLength(reads);
  });

  it("asks again whether he is signed in once the client is saved", async () => {
    answers.brain_host_status = () => fixture.brainHostSamples.running;
    answers.google_parts_status = () => fixture.googlePartsSamples.here;
    answers.google_account = () => fixture.googleAccountSamples.in;
    answers.set_google_client = (a) => ({ id: a.id, secretEnds: "wxYz", address: a.address });
    const view = render(() => <App />);
    const inside = () => within(view.container.querySelector("section#google") as HTMLElement);
    await waitFor(() => expect(inside().getByText("Signed in", { selector: ".row-title" })).toBeInTheDocument());
    // Another address isn't known to be signed in until it is asked, and
    // a read asked before the save doesn't say it is.
    const reading: ((v: unknown) => void)[] = [];
    answers.google_account = () => new Promise((r) => reading.push(r));
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(reading.length).toBeGreaterThan(0));
    const before = reading.length;
    fireEvent.input(inside().getByLabelText("Your Google client's ID"), { target: { value: fixture.googleClientSamples.set.id } });
    fireEvent.input(inside().getByLabelText("Your Google client's secret"), { target: { value: "GOCSPX-abcdefghijklmnopqrstu-wxYz" } });
    fireEvent.input(inside().getByLabelText("Your Google address"), { target: { value: "owner@example.com" } });
    fireEvent.click(inside().getByRole("button", { name: "Save" }));
    await waitFor(() => expect(reading).toHaveLength(before + 1));
    await waitFor(() => expect(inside().getByRole("button", { name: "Sign in" })).toBeInTheDocument());
    for (const old of reading.slice(0, before)) old(fixture.googleAccountSamples.in);
    await new Promise((r) => setTimeout(r, 0));
    expect(inside().queryByText("Signed in", { selector: ".row-title" })).toBeNull();
    reading[before](fixture.googleAccountSamples.in);
    await waitFor(() => expect(inside().getByText(/^As owner@example\.com\./)).toBeInTheDocument());
    // Nor is another client, at the same address: its sign-in was the one
    // before's.
    fireEvent.click(inside().getByRole("button", { name: "Replace" }));
    fireEvent.input(inside().getByLabelText("Your Google client's ID"), { target: { value: "987654321098-zyxwvutsrqponmlkjihgfedcba543210.apps.googleusercontent.com" } });
    fireEvent.input(inside().getByLabelText("Your Google client's secret"), { target: { value: "GOCSPX-abcdefghijklmnopqrstu-wxYz" } });
    fireEvent.input(inside().getByLabelText("Your Google address"), { target: { value: "owner@example.com" } });
    fireEvent.click(inside().getByRole("button", { name: "Save" }));
    await waitFor(() => expect(inside().getByRole("button", { name: "Sign in" })).toBeInTheDocument());
    await waitFor(() => expect(reading).toHaveLength(before + 2));
    reading[before + 1](fixture.googleAccountSamples.replaced);
    await waitFor(() => expect(inside().getByRole("button", { name: "Forget" })).toBeInTheDocument());
    expect(inside().queryByText("Signed in", { selector: ".row-title" })).toBeNull();
  });

  /** Another sign-in, given up or refused: the one before it is still there. */
  it("asks again whether he is signed in once a sign-in came to nothing", async () => {
    const { in: signedIn, failed, waiting } = fixture.googleAccountSamples;
    answers.brain_host_status = () => fixture.brainHostSamples.running;
    answers.google_parts_status = () => fixture.googlePartsSamples.here;
    answers.google_client = () => fixture.googleClientSamples.set;
    answers.google_account = () => signedIn;
    answers.sign_in_to_google = () => ({ ...signedIn, signingIn: true });
    const view = render(() => <App />);
    const inside = () => within(view.container.querySelector("section#google") as HTMLElement);
    fireEvent.click(await waitFor(() => inside().getByRole("button", { name: "Sign in again" })));
    await waitFor(() => expect(asked("sign_in_to_google")).toHaveLength(1));
    const reads = asked("google_account").length;
    emit("google:sign-in", { ...waiting, signedIn: null });
    await waitFor(() => expect(inside().getByRole("button", { name: "Open it again" })).toBeInTheDocument());
    expect(asked("google_account"), "not while it is under way").toHaveLength(reads);
    answers.google_account = () => ({ ...signedIn, failed: failed.failed });
    emit("google:sign-in", failed);
    await waitFor(() => expect(inside().getByText("Signed in", { selector: ".row-title" })).toBeInTheDocument());
    expect(asked("google_account")).toHaveLength(reads + 1);
    expect(inside().getByRole("alert")).toHaveTextContent(failed.failed.say);
  });

  it("says on Settings › Google's row when his client couldn't be read, until it is kept", async () => {
    answers.brain_host_status = () => fixture.brainHostSamples.running;
    answers.google_parts_status = () => fixture.googlePartsSamples.here;
    answers.google_client = () => {
      throw "His settings file couldn't be read: denied";
    };
    answers.set_google_client = (a) => ({ id: a.id, secretEnds: "wxYz", address: a.address });
    const view = render(() => <App />);
    const inside = () => within(view.container.querySelector("section#google") as HTMLElement);
    await waitFor(() => expect(inside().getByRole("alert")).toHaveTextContent("Couldn't read his Google client: His settings file couldn't be read: denied"));
    fireEvent.input(inside().getByLabelText("Your Google client's ID"), { target: { value: fixture.googleClientSamples.set.id } });
    fireEvent.input(inside().getByLabelText("Your Google client's secret"), { target: { value: "GOCSPX-abcdefghijklmnopqrstu-wxYz" } });
    fireEvent.input(inside().getByLabelText("Your Google address"), { target: { value: "owner@example.com" } });
    fireEvent.click(inside().getByRole("button", { name: "Save" }));
    await waitFor(() => expect(inside().getByRole("button", { name: "Replace" })).toBeInTheDocument());
    expect(inside().queryByRole("alert")).toBeNull();
  });
});
