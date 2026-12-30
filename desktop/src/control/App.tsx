/**
 * The control window (tray > Settings…): a list of its sections down the
 * side (Rail.tsx), and the sections in one page: where Fritz is, his keys,
 * his voice, his model, his brain, how the house looks, where his widgets
 * sit, your Guild Wars 2 key, Google, diagnostics and the app itself; or,
 * at the first run (no token yet) and from About, the first-run wizard in
 * their place.
 *
 * What it shows comes from the shell (status events, settings:changed,
 * companion:status and a fresh read whenever the window is focused); what
 * it says comes from view.ts, which is tested. Layout's sizes, asked for as
 * it opens and heard as they change, are the plumbing of LorraineAtelier's
 * control.ts (the owner's own app, at d62b7ec; in docs/LIFTED.md).
 */
import { createEffect, createMemo, createSignal, For, Match, on, onCleanup, onMount, Show, Switch, type JSX } from "solid-js";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { getVersion } from "@tauri-apps/api/app";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { STATUS_EVENT, parseStatus, type AvatarStatus } from "../avatar/status";
import {
  SECTIONS, BRAIN_HOST_EVENT, COMPANION_STATUS_EVENT, CONTROL_CLOSED_EVENT, CONTROL_SECTION_EVENT, CONTROL_SHOWN_EVENT, CONVERTER_EVENT, GOOGLE_PARTS_EVENT, HEARING_STATUS_EVENT, HOOK_STATUS_EVENT, LOADED_EVENT, PLEX_SERVER_EVENT, SETTINGS_EVENT, UPDATE_STATUS_EVENT, VOICE_STATUS_EVENT,
  WIDGET_SIZES_EVENT, WIDGET_STATES_EVENT, WIZARD, arrange,
  askHim, autostartStatus, avatarModel, avatarStatus, bannerAsk, beginAfresh, brainHostStatus, chooseFilms, chooseModel, companionConnect, companionSay, companionStatus, controlOpening, fetchHearing, fetchVoice, firstDay, getSettings, hearingStatus, muteMicrophone, gw2Ask,
  getTokenPresent, hotkeysBound, hotkeysTyped, mouseHookStatus, settingsKept, sharingRefused, openFolder, openPlexApproval, parseBrainHost, parseCompanionStatus, parseHearingStatus, parseHookStatus, parseCardStates, parseLayoutView,
  lookForUpdate, parseSpot, parseSettings, parseUpdateStatus, parseVoiceStatus, placeWidget, plexAsk, reloadModel, restartBrain, setAutostart, setBrainHosted, setHotkey, setParked, setSetting, setToken, startTour, tourLeft, parseTourLeft, TOUR_LEFT_EVENT, unplaceWidget,
  fetchUpdate, stopUpdate, updateFritz, updateStatus, voiceStatus, widgetLayoutView, widgetStates, widgetsNow, clockFormat, peekStudy, type AutostartStatus, type BrainHost, type CardStates, type CardWords, type ControlSettings, type HookStatus, type HotkeysTyped, type HotkeyAction, type HotkeysBound, type LayoutView,
  type ModelInfo, type SettingsKept, type TourLeft, type UpdateStatus,
  fetchGoogleParts, googleClient, googlePartsStatus, parsePartsStatus, removeGoogleParts, setGoogleClient, stopGoogleParts, type GoogleClient,
  converterStatus, fetchConverter, parseConverterStatus, removeConverter, stopConverter,
  CINEMA_EVENT, cinemaStatus, parseCinemaStatus, setCinemaOn, type CinemaStatus,
  DOOR_EVENT, doorStatus, fetchWebServer, parseDoorStatus, parseWebServerStatus, removeWebServer, setDoorName, setDoorRule, stopWebServer, tryDoor, WEB_SERVER_EVENT, webServerStatus, type DoorStatus,
  GOOGLE_SIGN_IN_EVENT, forgetGoogle, googleAccount, openGoogleSignIn, parseGoogleAccount, setGoogleEnabled, signInToGoogle, stopGoogleSignIn,
  type GoogleAccount,
  installPlex, lookForPlex, parsePlexServer, plexServerStatus, startPlex, stopPlexInstall,
} from "./api";
import { onThisPc, type LinkStatus } from "../shared/companion";
import { afterAsking } from "../shared/asking";
import { Toggle } from "../divora/components/Toggle";
import { Sigil } from "../divora/sigils/Sigil";
import { FMark } from "../shared/FMark";
import { bearing } from "./bearing";
import { NameBar } from "./NameBar";
import { localMark } from "../shared/link";
import { reducedMotion, windowsLight } from "../divora/theme";
import { createFailures, type Failures } from "./failures";
import { Act, Advanced, Failing, Goes, Plainly, Row, Section } from "./layout";
import { WhatLeaves } from "./WhatLeaves";
import { AboutYou } from "./sections/AboutYou";
import { Appearance } from "./sections/Appearance";
import { Updates, type UpdatesProps } from "./sections/Updates";
import { StartWithWindows, type StartWithWindowsProps } from "./sections/Autostart";
import { Brain } from "./sections/Brain";
import { Google, type GoogleProps } from "./sections/Google";
import type { Gw2Props } from "./sections/Gw2";
import { HisFigure } from "./sections/HisFigure";
import { HisData, HisDiscord, HisModels, readsHim } from "./sections/HisSetup";
import { Hotkeys, type HotkeysProps } from "./sections/Hotkeys";
import { Layout, THE } from "./sections/Layout";
import type { ClockFormat } from "../wallpaper/widgets/text";
import { ModelRows, type ModelRowsProps } from "./sections/Model";
import { Offered } from "./sections/Offered";
import { Plex, SERVER_ACT } from "./sections/Plex";
import { Unfinished } from "./sections/Unfinished";
import { Voice, type FetchProps, type SoundProps } from "./sections/Voice";
import type { BrainProps } from "./sections/Brain";
import { hasMind, openPage } from "./setup";
import { createSetup } from "./setupStore";
import { CHANGES, CLICKS_DESC, QUIET_DESC, SHARING_DESC, SHARING_REFUSED, clicksAlert, hookLine, onScreenForTour, orPress, serviceLine, standing, tourRow, type Change } from "./view";
import { hereLines, leftAt, stepIn, stepsWith, type WizardStep } from "./firstRun";
import { Wizard, type TourOffer, type WizardProps } from "./Wizard";
import { wornTheme, type Theme } from "../shared/settings";
import { hideSecrets } from "./Secret";
import { spread, watchHand } from "./moving";
import { wearTheme } from "./wear";
import { ONLY_HIS } from "./places";
import { createGoing, Sections } from "./Rail";
import { createAudition } from "./audition";
import { createMicrophone } from "./microphone";

/** How long a tour asked for at the first run's end waits for him to be on
 * screen: his window may have had to open again. */
export const TOUR_WAIT_MS = 15_000;

/** How long he is said to be changing with no word of it from his page, which
 * a model too much for it can end. Loading a large one takes seconds. */
export const CHANGING_MS = 60_000;
/** How often it is asked whether a change that couldn't be saved is by now. */
export const KEPT_LOOK_MS = 5_000;
/** Said where what is changed here won't outlast him. */
export const NOT_KEPT: Record<Exclude<SettingsKept, "yes">, string> = {
  unread:
    "Fritz couldn't read his settings as he started, so he runs without them, and what you change now is lost when he quits. They are still in their file: quit him and start him again.",
  unsaved: "Your last change couldn't be saved, and is lost if he quits now. He goes on trying: see that his disk isn't full.",
};
/** Said when he didn't come on screen for it in time. */
export const TOUR_LATE = "Couldn't give a tour: he didn't come on screen in time. Settings › Fritz › Give a tour has it whenever you like.";

export function App(): JSX.Element {
  // What went wrong, each on the row that did it, or at the foot.
  const failures = createFailures();
  return (
    <Failing.Provider value={failures}>
      <Page failures={failures} />
    </Failing.Provider>
  );
}

function Page(props: { failures: Failures }): JSX.Element {
  const [status, setStatus] = createSignal<AvatarStatus | null>(null);
  const [settings, setSettings] = createSignal<ControlSettings | null>(null);
  const [model, setModel] = createSignal<ModelInfo | null>(null);
  /** Models he has loaded since this window opened: his figure in Settings ›
   * Model puts each on too. */
  const [loads, setLoads] = createSignal(0);
  /** Models he was asked to put on, that his page hasn't said the end of. */
  const [changing, setChanging] = createSignal(0);
  let changingWait: ReturnType<typeof setTimeout> | undefined;
  const [version, setVersion] = createSignal("");
  const { failures } = props;
  const [link, setLink] = createSignal<LinkStatus | null>(null);
  const [tokenPresent, setTokenPresent] = createSignal<boolean | null>(null);
  /** The keys the shell holds now, which may not be the ones set. */
  const [bound, setBound] = createSignal<HotkeysBound | null>(null);
  const [typed, setTyped] = createSignal<HotkeysTyped | null>(null);
  /** The mouse hook, for Diagnostics: read with the rest, and kept up to
   * date by the shell's word whenever it goes in or out. */
  const [hook, setHook] = createSignal<HookStatus | null>(null);
  /** Hook reports heard, so a late answer can't undo a newer one. */
  let hookEvents = 0;
  const readHook = (): void => {
    const heard = hookEvents;
    void mouseHookStatus().then((h) => {
      if (h && heard === hookEvents) setHook(h);
    }, () => {});
  };
  /** Where the last tour stopped, for its row: the newest of what the shell
   * said and answered. */
  const [left, setLeft] = createSignal<TourLeft | null>(null);
  const tookLeft = (now: TourLeft | null): void => {
    if (now) setLeft((have) => (have !== null && have.seq > now.seq ? have : now));
  };
  const readTourLeft = (): void => void tourLeft().then(tookLeft, () => {});
  /** Windows refused to keep one of his windows out of screen shares: asked
   * as the hook is, the newest answer kept. */
  const [shared, setShared] = createSignal(false);
  let sharedAsks = 0;
  const readShared = (): void => {
    const ask = ++sharedAsks;
    void sharingRefused().then((r) => {
      if (r !== null && ask === sharedAsks) setShared(r);
    }, () => {});
  };
  /** Whether what is changed here is kept: asked with the settings, after
   * each change, and again while the last isn't. The newest answer is kept. */
  const [kept, setKept] = createSignal<SettingsKept>("yes");
  let keptAsks = 0;
  const readKept = (): void => {
    const ask = ++keptAsks;
    void settingsKept().then((k) => {
      if (k && ask === keptAsks) setKept(k);
    }, () => {});
  };
  createEffect(() => {
    if (kept() !== "unsaved") return;
    const again = setInterval(readKept, KEPT_LOOK_MS);
    onCleanup(() => clearInterval(again));
  });
  /** His first day here. How long ago that is, is asked anew as Settings
   * comes to the front: it may be open past midnight. */
  const [since, setSince] = createSignal<Date | null>(null);
  const [today, setToday] = createSignal(new Date());
  const service = createMemo(() => {
    const day = since();
    return day && serviceLine(day, today());
  });
  void firstDay().then((day) => setSince(day), () => {});
  const notKept = () => {
    const k = kept();
    return k === "yes" ? null : NOT_KEPT[k];
  };
  /** What his keys would type, asked with them: a keyboard may have been
   * added since. The newest answer is kept. */
  let typedAsks = 0;
  const readTyped = async (): Promise<void> => {
    const ask = ++typedAsks;
    const t = await hotkeysTyped().catch(() => null);
    if (t && ask === typedAsks) setTyped(t);
  };
  /** What he holds, and what those keys would type, asked again. */
  const readKeys = async (): Promise<void> => {
    await Promise.all([hotkeysBound().then((b) => b && setBound(b), () => {}), readTyped()]);
  };
  /** Starting with Windows, for Settings › Fritz and the first run's last
   * step: read with the rest, and kept to the shell's answer to a change. */
  const [autostart, setAutostartNow] = createSignal<AutostartStatus | null>(null);
  /** Why the last read failed, if it did. */
  const [autostartUnread, setAutostartUnread] = createSignal<string | null>(null);
  /** The shell's answers to a change, counted, so a read sent before one
   * (which may have been answered as things were) can't undo it. */
  let autostartChanges = 0;
  const readAutostart = (): void => {
    const heard = autostartChanges;
    void autostartStatus().then((a) => {
      setAutostartUnread(null);
      if (a && heard === autostartChanges) setAutostartNow(a);
    }, (e) => setAutostartUnread(`Couldn't tell whether he starts with Windows: ${typeof e === "string" ? e : String(e)}`));
  };
  const autostartProps = (): StartWithWindowsProps => ({
    status: autostart(),
    unread: autostartUnread(),
    set: (on) => void attempt("autostart", on ? "start him with Windows" : "stop him starting with Windows", async () => {
      const a = await setAutostart(on);
      if (a) {
        autostartChanges += 1;
        setAutostartNow(a);
      }
    }),
  });
  /** What the shell fetches for Settings › Voice: how it stands is read with
   * the rest, and kept up to date by the shell's word as a fetch goes and
   * when it ends. Its row is called `act` (failures.ts). */
  const follow = <Status extends object>(act: string, what: string, read: () => Promise<Status | null>, fetch: () => Promise<Status | null>) => {
    const [status, setStatus] = createSignal<Status | null>(null);
    /** Why the last read failed. */
    const [unread, setUnread] = createSignal<string | null>(null);
    /** The shell's word heard, counted, so an answer sent before it (the
     * fetch's first status, or a read) can't undo it. */
    let events = 0;
    const took = (v: Status | null, heard: number): void => {
      if (v && heard === events) setStatus(() => v);
    };
    /** Ask the shell to `run` (fetch, stop, remove): what it answers is
     * taken unless its word came first, and is its word then; a refusal is
     * said on the row, and a read later doesn't take it away. */
    const ask = (run: () => Promise<Status | null>, doing: string): Promise<boolean> => {
      setUnread(null);
      const heard = events;
      return attempt(act, doing, async () => {
        const v = await run();
        if (!v || heard !== events) return;
        // The shell's word: a read sent before it can't undo it.
        events += 1;
        setStatus(() => v);
      });
    };
    return {
      read: (): void => {
        const heard = events;
        void read().then((v) => {
          setUnread(null);
          took(v, heard);
        }, (e) => setUnread(`Couldn't tell whether ${what} is here: ${typeof e === "string" ? e : String(e)}`));
      },
      told: (v: Status | null): void => {
        if (!v) return;
        events += 1;
        setUnread(null);
        failures.clear(act);
        setStatus(() => v);
      },
      status,
      unread,
      ask,
      props: (): FetchProps<Status> => ({
        status: status(),
        unread: unread(),
        act,
        fetch: () => void ask(fetch, `fetch ${what}`),
      }),
    };
  };
  /** A line of his to choose a voice by, and a try of the microphone. Both
   * end as this window is put away: nobody is left to hear, or see. */
  const audition = createAudition();
  const mic = createMicrophone();
  const hush = (): void => {
    audition.forget();
    mic.stop();
    mic.forget();
    hideSecrets();
  };
  createEffect(on(failures.closed, hush, { defer: true }));
  /** This window is put away: closing it only hides it. */
  const [away, setAway] = createSignal(false);
  const shut = (): Promise<void> => {
    setAway(true);
    return getCurrentWindow().hide();
  };
  /** It shows itself again, to say why he can't do what was asked. */
  const reveal = (): void => {
    setAway(false);
    void getCurrentWindow().show();
  };
  onCleanup(hush);
  const soundProps = (): SoundProps => ({
    audio: settings()?.audio ?? null,
    set,
    mute: (on) => void attempt("audio.muted", on ? "turn the microphone off" : "turn the microphone back on", () => muteMicrophone(on)),
    mic,
    audition,
  });
  const voice = follow("voice.fetch", "his voice", voiceStatus, fetchVoice);
  const hearing = follow("hearing.fetch", "his hearing", hearingStatus, fetchHearing);
  /** Only the brain Fritz runs is given it. A fetch begun for it goes on
   * when the owner changes to one of their own, and is shown until it ends. */
  const hearingProps = () => ((host()?.available && host()!.hosted) || hearing.status()?.fetching ? hearing.props() : null);
  /** What the brain Fritz runs reads Google with, for Settings › Google, as
   * his hearing is. */
  const google = follow("google.parts", "what he reads Google with", googlePartsStatus, fetchGoogleParts);
  /** Plex Media Server on this PC, for Settings › Plex. */
  const plexServer = follow(SERVER_ACT, "Plex Media Server", plexServerStatus, installPlex);
  /** What cuts a film for the cinema, for its row there. */
  const converter = follow("converter.fetch", "what cuts a film", converterStatus, fetchConverter);
  /** The web server at the cinema's door, for its row there, and the door:
   * what is asked of that says itself what went wrong (Door.tsx). */
  const webServer = follow("webServer.fetch", "the web server", webServerStatus, fetchWebServer);
  /** The cinema itself: whether there is one, its switch, and how it runs. */
  const [cinema, setCinema] = createSignal<CinemaStatus | null>(null);
  let cinemaEvents = 0;
  const askCinema = async (run: () => Promise<CinemaStatus | null>): Promise<void> => {
    const heard = cinemaEvents;
    const c = await run();
    if (c && heard === cinemaEvents) setCinema(c);
  };
  /** Switched, its parts are the owner's to fetch, or no longer. */
  const turnCinema = async (on: boolean): Promise<void> => {
    await askCinema(() => setCinemaOn(on));
    converter.read();
    webServer.read();
    void askDoor(doorStatus).catch(() => {});
  };
  const [door, setDoor] = createSignal<DoorStatus | null>(null);
  let doorEvents = 0;
  const askDoor = async (run: () => Promise<DoorStatus | null>): Promise<void> => {
    const heard = doorEvents;
    const d = await run();
    if (d && heard === doorEvents) setDoor(d);
  };
  /** The Google client and address in its settings: read with the rest,
   * and kept to the shell's answer to a change, which a read sent before it
   * can't undo. */
  const [client, setClient] = createSignal<GoogleClient | null>(null);
  const [clientUnread, setClientUnread] = createSignal<string | null>(null);
  let clientChanges = 0;
  const readClient = (): void => {
    const heard = clientChanges;
    void googleClient().then((c) => {
      setClientUnread(null);
      if (c && heard === clientChanges) setClient(c);
    }, (e) => setClientUnread(`Couldn't read his Google client: ${typeof e === "string" ? e : String(e)}`));
  };
  /** A newer version of him, for Settings › About: read with the rest, and
   * kept up to date by the shell's word, as his voice is. */
  const [update, setUpdate] = createSignal<UpdateStatus | null>(null);
  const [updateUnread, setUpdateUnread] = createSignal<string | null>(null);
  let updateEvents = 0;
  const readUpdate = async (ask = updateStatus): Promise<void> => {
    const heard = updateEvents;
    const u = await ask();
    setUpdateUnread(null);
    if (u && heard === updateEvents) setUpdate(u);
  };
  const updatesProps = (): UpdatesProps => ({
    status: update(),
    unread: updateUnread(),
    daily: settings()?.updates.look ?? null,
    setDaily: (on) => void set("updates.look", on),
    onQuit: settings()?.updates.onQuit ?? null,
    setOnQuit: (on) => void set("updates.onQuit", on),
    hosted: hostsHim(),
    look: () => void attempt("updates", "look for a newer version", () => readUpdate(lookForUpdate)),
    fetch: () => void attempt("updates", "fetch it", () => readUpdate(fetchUpdate)),
    stop: () => void attempt("updates", "stop it", () => readUpdate(stopUpdate)),
    restart: () => void attempt("updates", "update him", () => readUpdate(updateFritz)),
    open: () => void attempt("updates", "open his releases page", () => openPage("releases")),
  });
  /** The brain Fritz runs, or could, for Settings › Brain: read with the
   * rest, and kept up to date by the shell's word. */
  const [host, setHost] = createSignal<BrainHost | null>(null);
  let hostEvents = 0;
  const readHost = (): void => {
    const heard = hostEvents;
    void brainHostStatus().then((h) => {
      if (h && heard === hostEvents) setHost(h);
    }, () => {});
  };
  /** How his sign-in to Google stands, for the brain Fritz runs: read with
   * the rest, and kept to the shell's word (a sign-in's events, and its
   * answers), which a read sent before it can't undo. */
  const [account, setAccount] = createSignal<GoogleAccount | null>(null);
  const [accountUnread, setAccountUnread] = createSignal<string | null>(null);
  let accountEvents = 0;
  const hostsHim = createMemo(() => host()?.available === true && host()!.hosted);
  const readAccount = (): void => {
    if (!hostsHim()) return;
    const heard = accountEvents;
    void googleAccount().then((a) => {
      if (heard !== accountEvents) return;
      setAccountUnread(null);
      if (a) setAccount(a);
    }, (e) => {
      if (heard === accountEvents) setAccountUnread(`Couldn't tell whether he is signed in to Google: ${typeof e === "string" ? e : String(e)}`);
    });
  };
  /** One of the account's acts, on the row called `act`: any read asked
   * before it is older than its answer, or its refusal. */
  const askAccount = (act: string, run: () => Promise<GoogleAccount | null>, doing: string, then?: () => void): Promise<boolean> => {
    setAccountUnread(null);
    const heard = ++accountEvents;
    return attempt(act, doing, async () => {
      const a = await run();
      if (a && heard === accountEvents) {
        accountEvents += 1;
        setAccount(a);
      }
      then?.();
    });
  };
  createEffect(on(hostsHim, (hosts) => hosts && readAccount()));
  /** How far that brain is set up, for the first run: kept here, as his
   * models go on downloading whatever shows. */
  const setup = createSetup();
  /** The sections on the page. */
  const sections = createMemo(() => SECTIONS.filter((s) => hostsHim() || !ONLY_HIS.includes(s)));
  /** Where his brain answers: the one Fritz runs, else the settings'. */
  const brainUrl = () => (host()?.hosted ? host()!.url : null) ?? settings()?.brain.url ?? null;
  /** The primary monitor and the scene's cards, for Layout: read with the
   * rest, and kept up to date by the shell's word as the cards or the
   * primary monitor change. */
  const [layoutView, setLayoutView] = createSignal<LayoutView | null>(null);
  let sizesEvents = 0;
  /** How the cards stand, for Layout: read with the rest, and as the shell
   * says they changed. */
  const [cardStates, setCardStates] = createSignal<CardStates | null>(null);
  let statesEvents = 0;
  const readStates = (): void => {
    const heard = statesEvents;
    void widgetStates().then((s) => {
      if (s && heard === statesEvents) setCardStates(s);
    }, () => {});
  };
  /** What each card says, for Layout's copy, which draws them: asked for
   * with their states, and after each word of a change in those. The last
   * asked is the one kept. */
  const [cardWords, setCardWords] = createSignal<CardWords>({});
  let wordsAsked = 0;
  const readWords = (): void => {
    const asked = (wordsAsked += 1);
    void widgetsNow().then((w) => {
      if (w && asked === wordsAsked) setCardWords(w);
    }, () => {});
  };
  /** How the owner writes the time, for the clock's card. */
  const [timeFormat, setTimeFormat] = createSignal<ClockFormat>({});
  const readFormat = (): void => void clockFormat().then(setTimeFormat, () => {});
  const readLayout = (): void => {
    const heard = sizesEvents;
    void widgetLayoutView().then((v) => {
      if (v && heard === sizesEvents) setLayoutView(v);
    }, () => {});
  };
  /** The first run, shown in place of the sections; null until the shell
   * has said where to open, so neither view shows only to be replaced. */
  const [wizard, setWizard] = createSignal<boolean | null>(null);
  readsHim(setup, () => (wizard() === false ? host() : null));
  /** It is the first run itself, not one replayed from About: where it
   * stands is kept, and a Fritz quit in the middle takes it up again. */
  const [first, setFirst] = createSignal(false);
  const keepPlace = async (at: string | null, later = false): Promise<void> => took(await setSetting("firstRun", { at, later }));
  const reached = (step: WizardStep | null): void => {
    if (first()) void keepPlace(step).catch(() => {});
  };
  /** The first run itself, at the step it was left at. Under way from here
   * on, whether or not it had been put off: quit in the middle, it opens at
   * the next start. */
  const openFirst = (): void => {
    const was = settings()?.firstRun;
    if (was?.later) void keepPlace(was.at).catch(() => {});
    setFirst(true);
    setWizard(true);
  };
  /** The sections in its place, the focus on the first thing they say. */
  const showSections = (to = ".unfinished, #fritz h2"): void => {
    setFirst(false);
    setWizard(false);
    shell?.querySelector<HTMLElement>(to)?.focus({ preventScroll: true });
  };
  /** Finish later: it goes on from `step`, by the row Settings has for it
   * (plan 22, R22), and no more opens by itself as Fritz starts. Nothing
   * left to do in it, it is done. */
  const later = async (step: WizardStep | null): Promise<void> => {
    if (first()) await attempt("setup", "keep where you left setup", () => keepPlace(step, step !== null));
    showSections();
  };
  /** Where a first run left for later goes on from; with nothing to connect
   * to, its first step isn't done. */
  const unfinished = createMemo((): WizardStep | null => {
    const at = settings()?.firstRun.at;
    return at == null ? null : ((tokenPresent() && leftAt(at)) || "brain");
  });
  /** The brain he runs has nothing to think with yet, for all that is
   * known. */
  const mindless = () => hostsHim() && !hasMind(setup.status(), setup.ollama());
  // Summoned while his models were still to come (`summon`), he was all but
  // set up: once they are here, he is.
  createEffect(() => {
    if (wizard() === false && unfinished() === "ready" && hostsHim() && hasMind(setup.status(), setup.ollama())) void keepPlace(null).catch(() => {});
  });
  /** Where the page is, and the way to its places. */
  const going = createGoing();
  /** Link reports heard, so a late answer to `companion_status` can't undo
   * a newer one. */
  let linkEvents = 0;

  onCleanup(watchHand());
  const reduced = reducedMotion();
  const [lessMotion, setLessMotion] = createSignal(reduced.now());
  const light = windowsLight();
  const [isLight, setIsLight] = createSignal(light.now());
  /** Put on the look the settings have, as they are when it is put on. */
  const wear = (): void => spread(() => {
    const t = settings()?.theme;
    if (t) wearTheme(document, wornTheme(t, light.now()), reduced.now());
  });
  const took = (s: ControlSettings | null) => {
    if (!s) return;
    const was = settings()?.theme.textSize;
    setSettings(s);
    readKept();
    wear();
    // Layout's cards are as many times larger: the scene says so once it has
    // drawn them, but only while it is on.
    if (was !== undefined && was !== s.theme.textSize) readLayout();
  };
  /** Run a command, `what` it does said on the row called `act` if it
   * fails (failures.ts), rather than nothing; whether it went through. */
  const attempt = async (act: string, what: string, run: () => Promise<unknown>): Promise<boolean> => {
    failures.clear(act);
    try {
      await run();
      failures.clear(act);
      return true;
    } catch (e) {
      failures.fail(act, `Couldn't ${what}: ${typeof e === "string" ? e : String(e)}`);
      return false;
    }
  };
  /** Ask the shell how everything stands. Its own failure has no row: it is
   * said at the window's foot until it next succeeds. */
  const refresh = async (): Promise<void> => {
    try {
      const heard = linkEvents;
      const [st, se, mo, tp, li, bo] = await Promise.all([
        avatarStatus(), getSettings(), avatarModel(), getTokenPresent(), companionStatus(), hotkeysBound(),
      ]);
      if (st) setStatus(st);
      took(se);
      setModel(mo);
      setTokenPresent(tp);
      if (bo) setBound(bo);
      if (li) setLink(afterAsking<LinkStatus | null>(li, heard, linkEvents, link()));
      failures.clear("asking");
    } catch (e) {
      failures.fail("asking", `Couldn't ask Fritz how he is: ${typeof e === "string" ? e : String(e)}`);
    }
    void readTyped();
    readTourLeft();
    readHook();
    readShared();
    readLayout();
    readStates();
    readWords();
    readFormat();
    readAutostart();
    voice.read();
    mic.read();
    hearing.read();
    google.read();
    plexServer.read();
    converter.read();
    webServer.read();
    // Without it there is no row to say so on.
    void askDoor(doorStatus).catch(() => {});
    void askCinema(cinemaStatus).catch(() => {});
    readClient();
    readAccount();
    void readUpdate().catch((e) => setUpdateUnread(`Couldn't tell whether there is a newer version: ${typeof e === "string" ? e : String(e)}`));
    readHost();
    // His settings file is the owner's to change too.
    if (host()?.hosted) void setup.read();
  };

  const unlisten: Promise<UnlistenFn>[] = [];
  /** How often this window came forward, for what asks his brain then. */
  const [looks, setLooks] = createSignal(0);
  const onFocus = () => {
    setAway(false);
    setLooks((n) => n + 1);
    setToday(new Date());
    void refresh();
  };
  let offAsked = () => {};
  onMount(() => {
    unlisten.push(listen<unknown>(STATUS_EVENT, (e) => {
      const s = parseStatus(e.payload);
      if (s) setStatus(s);
    }));
    unlisten.push(listen<unknown>(SETTINGS_EVENT, (e) => {
      const s = parseSettings(e.payload);
      const was = settings()?.audio.muted;
      took(s);
      // Muted or unmuted: push-to-talk's key was let go of,
      // or taken again, before this was said, so what is held is asked anew.
      if (s && was !== undefined && s.audio.muted !== was) {
        void readKeys();
      }
    }));
    unlisten.push(listen<unknown>(TOUR_LEFT_EVENT, (e) => {
      const l = parseTourLeft(e.payload);
      if (!l) return;
      // What refused one before (a tour was on, say) is no longer so.
      failures.clear("tour");
      tookLeft(l);
    }));
    // The mouse hook went in or out.
    unlisten.push(listen<unknown>(HOOK_STATUS_EVENT, (e) => {
      const h = parseHookStatus(e.payload);
      if (!h) return;
      hookEvents += 1;
      setHook(h);
    }));
    // What Layout shows changed, as the study scene's report found it: its
    // cards' sizes, or the primary monitor. (With no scene to report, the
    // window's own look on focus finds a changed monitor.)
    unlisten.push(listen<unknown>(WIDGET_SIZES_EVENT, (e) => {
      const v = parseLayoutView(e.payload);
      if (!v) return;
      sizesEvents += 1;
      setLayoutView(v);
    }));
    // A card's news came, or the brain said which it feeds this desk.
    unlisten.push(listen<unknown>(WIDGET_STATES_EVENT, (e) => {
      const s = parseCardStates(e.payload, performance.now());
      if (!s) return;
      statesEvents += 1;
      setCardStates(s);
      readWords();
    }));
    // A fetch of his voice, or his hearing, moved on, or ended.
    unlisten.push(listen<unknown>(VOICE_STATUS_EVENT, (e) => voice.told(parseVoiceStatus(e.payload))));
    unlisten.push(listen<unknown>(HEARING_STATUS_EVENT, (e) => hearing.told(parseHearingStatus(e.payload))));
    unlisten.push(listen<unknown>(GOOGLE_PARTS_EVENT, (e) => google.told(parsePartsStatus(e.payload))));
    unlisten.push(listen<unknown>(PLEX_SERVER_EVENT, (e) => plexServer.told(parsePlexServer(e.payload))));
    unlisten.push(listen<unknown>(CONVERTER_EVENT, (e) => converter.told(parseConverterStatus(e.payload))));
    unlisten.push(listen<unknown>(WEB_SERVER_EVENT, (e) => webServer.told(parseWebServerStatus(e.payload))));
    unlisten.push(listen<unknown>(CINEMA_EVENT, (e) => {
      const c = parseCinemaStatus(e.payload);
      if (!c) return;
      cinemaEvents += 1;
      setCinema(c);
    }));
    unlisten.push(listen<unknown>(DOOR_EVENT, (e) => {
      const d = parseDoorStatus(e.payload);
      if (!d) return;
      doorEvents += 1;
      setDoor(d);
    }));
    unlisten.push(listen<unknown>(GOOGLE_SIGN_IN_EVENT, (e) => {
      const a = parseGoogleAccount(e.payload);
      if (!a) return;
      accountEvents += 1;
      setAccountUnread(null);
      failures.clear("google.signIn");
      setAccount(a);
      // One that came to nothing: he may be signed in as he was before it.
      if (a.signedIn === null && !a.signingIn) readAccount();
    }));
    unlisten.push(listen<unknown>(UPDATE_STATUS_EVENT, (e) => {
      const u = parseUpdateStatus(e.payload);
      if (!u) return;
      updateEvents += 1;
      setUpdateUnread(null);
      failures.clear("updates");
      setUpdate(u);
    }));
    // The tray's way to a section, or a place in one. The first run stays
    // where it is.
    unlisten.push(listen<unknown>(CONTROL_SECTION_EVENT, (e) => {
      const at = parseSpot(e.payload);
      if (at && wizard() === false) going.go(at);
    }));
    // The brain Fritz runs stands otherwise; run by him or not any more,
    // whether there is a token to connect with changes too.
    unlisten.push(listen<unknown>(BRAIN_HOST_EVENT, (e) => {
      const h = parseBrainHost(e.payload);
      if (!h) return;
      hostEvents += 1;
      setHost(h);
      void getTokenPresent().then(setTokenPresent, () => {});
    }));
    unlisten.push(setup.hear());
    unlisten.push(mic.hear());
    // As its own × does: read by now, and nobody is left to hear him. A tour
    // brings it back after, with what it said still to be read.
    unlisten.push(listen<unknown>(CONTROL_CLOSED_EVENT, (e) => {
      setAway(true);
      if (e.payload === true) hush();
      else failures.clearAll();
    }));
    unlisten.push(listen<unknown>(CONTROL_SHOWN_EVENT, () => setAway(false)));
    // The avatar's page says where the brain's link stands, on every change.
    unlisten.push(listen<unknown>(COMPANION_STATUS_EVENT, (e) => {
      const s = parseCompanionStatus(e.payload);
      if (!s) return;
      linkEvents += 1;
      setLink(s);
      // The token may have been saved some other way than this window's
      // Connect (or the file taken away): ask again with each report.
      void getTokenPresent().then(setTokenPresent, () => {});
    }));
    // The avatar's page has loaded a model (at start, or after Load): what it
    // wears now, and why if not the export.
    unlisten.push(listen<unknown>(LOADED_EVENT, () => {
      setLoads((n) => n + 1);
      void lookAtModel().then(() => setChanging((n) => Math.max(0, n - 1)));
    }));
    // The owner may have dropped a model in the folder since: look again
    // whenever the window comes forward.
    window.addEventListener("focus", onFocus);
    // Windows asking for less motion (or no longer) changes the level, and
    // its light or dark a theme left to it.
    const asked = (): void => {
      setLessMotion(reduced.now());
      setIsLight(light.now());
      const s = settings();
      if (s) wear();
    };
    const off = [reduced.onChange(asked), light.onChange(asked)];
    offAsked = () => off.forEach((f) => f());
    void getVersion().then(setVersion, () => setVersion("?"));
    // Open at the first run (no token yet), or at the section the shell
    // names (FRITZ_SHOW_SETTINGS=appearance) once what's above it has its
    // content.
    const opening = controlOpening().catch(() => null);
    void opening.then((at) => at !== WIZARD && setWizard(false));
    void Promise.all([refresh(), opening]).then(([, at]) => {
      if (at === WIZARD) {
        // Once the settings are read: they say where it was left.
        openFirst();
      } else if (at) going.go(at);
    });
  });
  onCleanup(() => {
    window.removeEventListener("focus", onFocus);
    offAsked();
    for (const u of unlisten) void u.then((f) => f());
  });

  /** Change a setting: its path is what its row goes by. */
  const set = (path: Change, value: unknown) =>
    attempt(path, `change ${CHANGES[path]}`, async () => took(await setSetting(path, value)));
  /** Bind a key: null once it is bound and saved, else the shell's words,
   * said on its own row rather than the window's banner. What the shell
   * holds is asked again either way. */
  const rebind = async (action: HotkeyAction, accelerator: string): Promise<string | null> => {
    try {
      took(await setHotkey(action, accelerator));
      return null;
    } catch (e) {
      return typeof e === "string" ? e : String(e);
    } finally {
      await readKeys();
    }
  };
  const saveToken = async (token: string) => {
    const ok = await attempt("brain.code", "save the access code", () => setToken(token));
    if (ok) setTokenPresent(true);
    return ok;
  };

  /** The sections' props, which the first run's steps share. */
  /** An access code pasted and not saved yet. Here, so that it isn't lost
   * without a word as the first run opens over Settings, or as his brain is
   * handed over and back in it. */
  const code = createSignal("");
  const brainProps = (): BrainProps => ({
    draft: code,
    url: brainUrl(),
    host: host(),
    setHosted: (on) => {
      // His models go on coming whatever shows: left to the owner, nothing
      // shows that would stop them.
      if (!on && setup.models()?.running) void setup.stop();
      return attempt("brain.hosted", on ? "have Fritz run his brain" : "leave his brain to you", () => setBrainHosted(on));
    },
    restart: (row) => void attempt(row, "restart his brain", restartBrain),
    openLog: (row) => void attempt(row, "open his log", () => openFolder("brain")),
    link: link(),
    avatar: status(),
    tokenPresent: tokenPresent(),
    promptKey: bound()?.prompt ?? null,
    setUrl: (url) => set("brain.url", url),
    saveToken,
    reconnect: () => void attempt("brain.code", "reconnect", companionConnect),
    ask: (text) => attempt("brain.ask", "ask him", () => companionSay(text)),
  });
  const hotkeysProps = (): HotkeysProps => ({
    keys: settings()?.hotkeys ?? null,
    bound: bound(),
    typed: typed(),
    muted: settings()?.audio.muted ?? false,
    set: rebind,
  });
  const lookAtModel = () => avatarModel().then(setModel, () => {});
  const notChanging = (): void => {
    clearTimeout(changingWait);
    setChanging(0);
    void lookAtModel();
  };
  /** Have him put on what his settings now say. `first` settles that, or
   * settles on nothing (false). His page says when he has it on, or couldn't;
   * with his window closed there is no page to ask, nor to wait for. */
  const dress = (act: string, what: string, first?: () => Promise<boolean>): Promise<unknown> =>
    attempt(act, what, async () => {
      if (first && !(await first())) return;
      if (!status()?.open) {
        setLoads((n) => n + 1);
        return void lookAtModel();
      }
      setChanging((n) => n + 1);
      clearTimeout(changingWait);
      changingWait = setTimeout(notChanging, CHANGING_MS);
      await reloadModel();
    });
  // His window closed on it: what he was putting on, he isn't.
  createEffect(on(() => status()?.open === false, (closed) => closed && notChanging(), { defer: true }));
  onCleanup(() => clearTimeout(changingWait));
  const modelProps = (): ModelRowsProps => ({
    model: model(),
    changing: changing() > 0,
    choose: () =>
      dress("model.own", "dress him in that", async () => {
        const s = await chooseModel();
        took(s);
        return s !== null;
      }),
    takeOff: () =>
      void dress("model.own", "take it off him", async () => {
        took(await setSetting("avatar.vrmPath", null));
        return true;
      }),
    openFolder: () => void attempt("model.folder", "open his model's folder", () => openFolder("avatar")),
    reload: () => void dress("model.load", "load his model"),
  });
  /** Each asked for by itself: a new colour is no reason to load him again. */
  const figureProps: WizardProps["look"] = {
    get theme() {
      const s = settings();
      return s ? wornTheme(s.theme, isLight()) : null;
    },
    get lessMotion() {
      return lessMotion();
    },
    get loads() {
      return loads();
    },
    get away() {
      return away();
    },
    get changed() {
      return model()?.changed ?? false;
    },
  };
  const gw2Props = (): Gw2Props => ({
    url: brainUrl(),
    link: link(),
    hosted: host()?.hosted === true,
    ask: (action, key) =>
      gw2Ask(action, key).then(
        (ok) => ({ ok }),
        (e: unknown) => ({ why: typeof e === "string" ? e : String(e) }),
      ),
  });
  const googleProps = (): GoogleProps => ({
    // A fetch begun for the brain Fritz runs is shown until it ends, as his
    // hearing's is.
    hosted: host() ? (host()!.available && host()!.hosted) || google.status()?.fetching != null : null,
    parts: {
      ...google.props(),
      stop: () => google.ask(stopGoogleParts, "stop the fetch"),
      remove: () => void google.ask(removeGoogleParts, "remove what he reads Google with"),
    },
    client: client(),
    clientUnread: clientUnread(),
    saveClient: async (id, secret, address) => {
      try {
        const before = client();
        const c = await setGoogleClient(id, secret, address);
        clientChanges += 1;
        setClientUnread(null);
        if (c) setClient(c);
        // Signed in is of the address and the client: another isn't known
        // until asked.
        accountEvents += 1;
        if (c && (c.address !== before?.address || c.id !== before?.id)) setAccount((a) => a && { ...a, signedIn: null, notAllowed: [] });
        readAccount();
        return null;
      } catch (e) {
        return typeof e === "string" ? e : String(e);
      }
    },
    open: (which) => openPage(which).then(() => null, (e: unknown) => (typeof e === "string" ? e : String(e))),
    account: account(),
    accountUnread: accountUnread(),
    signIn: () => void askAccount("google.signIn", signInToGoogle, "begin the sign-in"),
    openAgain: () => void askAccount("google.signIn", openGoogleSignIn, "open Google's page"),
    stopSignIn: () => void askAccount("google.signIn", stopGoogleSignIn, "stop the sign-in"),
    setEnabled: (on) => void askAccount("google.read", () => setGoogleEnabled(on), on ? "let him read Google" : "stop him reading Google"),
    forget: (clientToo) => askAccount("google.forget", () => forgetGoogle(clientToo), "forget his sign-in", clientToo ? readClient : undefined),
    restart: () => void attempt("google.read", "restart his brain", restartBrain),
  });
  /** The first run's last step: bring him onto the desktop (opening his
   * window again if need be), then put the first run and this window
   * away, as the × does. Refused, both stay, and it says why at its foot:
   * the first run has no row for him. */
  const summon = async (): Promise<boolean> => {
    const shown = await attempt("show", "summon him", async () => {
      const s = await setParked(false);
      if (s) setStatus(s);
    });
    if (!shown) return false;
    failures.clearAll();
    // Done, by a replay too: nothing is left to go on with, but for models
    // still to come. Those may fail while nobody looks, and Settings says so.
    const waits = mindless();
    if (unfinished()) void keepPlace(waits ? "ready" : null, waits).catch(() => {});
    showSections("#fritz h2");
    await shut();
    return true;
  };
  /** What the tour that came too late is called: no row's to say, and gone
   * once one is given. */
  const LATE = "tour.late";
  const giveTour = (carryOn = false): Promise<boolean> => {
    failures.clear(LATE);
    return attempt("tour", carryOn ? "carry on the tour" : "give a tour", () => startTour(carryOn));
  };
  const tour = () => tourRow(left()?.left ?? null, here().tourWaits);
  let tourButton: HTMLButtonElement | undefined;
  /** The first run's Show me summoned him: a tour is due once he is on
   * screen, for TOUR_WAIT_MS at most (each by its number; null with none). */
  const [tourDue, setTourDue] = createSignal<number | null>(null);
  let toursDue = 0;
  let tourWait: ReturnType<typeof setTimeout> | undefined;
  const dueTour = (): void => {
    const due = ++toursDue;
    setTourDue(due);
    clearTimeout(tourWait);
    // Not in time: this window comes back to say so.
    tourWait = setTimeout(() => {
      if (tourDue() !== due) return;
      setTourDue(null);
      failures.fail(LATE, TOUR_LATE, true);
      reveal();
    }, TOUR_WAIT_MS);
  };
  onCleanup(() => clearTimeout(tourWait));
  createEffect(() => {
    if (tourDue() === null || !onScreenForTour(status())) return;
    // Its wait, when it runs out, finds none due.
    setTourDue(null);
    // Refused, this window comes back to say why, at its row.
    void giveTour().then((given) => {
      if (given) return;
      going.go("fritz-tour");
      reveal();
    });
  });
  const tourOffer = (): TourOffer => ({
    ask: !first() || settings()?.tour.offered !== true,
    spoken: settings()?.tour.spoken ?? true,
    setSpoken: (on) => void set("tour.spoken", on),
    answered: () => void setSetting("tour.offered", true).then(took, () => {}),
    show: async () => {
      if (await summon()) dueTour();
    },
  });

  const here = () => standing(status());
  // Shown, hidden or arranged since, by his keys or his menu: what couldn't
  // be done to him then says nothing of him now.
  createEffect(on(createMemo(() => `${here().offerShow} ${status()?.mode}`), () => {
    failures.clear("show");
    failures.clear("arrange");
  }, { defer: true }));

  const showHim = (act: string, on: boolean): Promise<boolean> =>
    attempt(act, on ? "show him" : "hide him", async () => {
      const s = await setParked(!on);
      if (s) setStatus(s);
    });
  const his = createMemo(() => bearing(link(), status(), tokenPresent(), settings()?.audio.muted ?? false, setup.status() !== null && mindless()));
  // What his name bar couldn't do for how he stood then is old news as well.
  createEffect(on(createMemo(() => his().line), () => failures.clear("bar"), { defer: true }));

  let shell: HTMLDivElement | undefined;
  /** What is said at the foot, put away: the focus goes from its button to
   * the heading of what is being read, not to nothing. */
  const putAway = (act: string): void => {
    failures.clear(act);
    shell?.querySelector<HTMLElement>(`#${going.at()} h2, .wizard-title`)?.focus({ preventScroll: true });
  };

  return (
    <div class="shell" ref={shell}>
      <header class="titlebar" data-tauri-drag-region>
        <NameBar
          bearing={his()}
          firstRun={wizard() !== false}
          act={(fits) => {
            switch (fits) {
              case "ask": return void attempt("bar", "open the prompt", askHim);
              case "show": return void showHim("bar", true);
              case "try": return void attempt("bar", "try his brain again", companionConnect);
              case "start": return void attempt("bar", "start his brain", restartBrain);
              case "code":
              case "why":
              case "models": return going.go("brain");
            }
          }}
        />
        <h1 class="eyebrow" data-tauri-drag-region>{wizard() === true ? "First run" : "Settings"}</h1>
        <span class="titlebar-local" data-tauri-drag-region>
          <Sigil name="lock" size={13} /> {localMark(link()?.local === true)}
        </span>
        <div class="titlebar-buttons">
          <button type="button" class="icon-btn" aria-label="Minimise" onClick={() => void getCurrentWindow().minimize()}>
            <Sigil name="minus" size={16} />
          </button>
          <button
            type="button"
            class="icon-btn is-close"
            aria-label="Close"
            onClick={() => {
              // Read by now: opened again later, it would be old news.
              failures.clearAll();
              void shut();
            }}
          >
            <Sigil name="x" size={16} />
          </button>
        </div>
      </header>

      <Switch>
        <Match when={wizard() === true}>
          <Wizard
            brain={brainProps()}
            setup={setup}
            model={modelProps()}
            look={figureProps}
            colours={{ theme: settings()?.theme ?? null, windowsLight: isLight(), set: (path, value) => void set(path, value) }}
            hotkeys={hotkeysProps()}
            gw2={gw2Props()}
            autostart={autostartProps()}
            voice={voice.props()}
            hearing={hearingProps()}
            link={link()}
            modelInfo={model()}
            bound={bound()}
            clicks={settings()?.avatar.clicks ?? true}
            quiet={settings()?.quiet.withWindows ?? true}
            tokenPresent={tokenPresent()}
            from={first() ? unfinished() : null}
            reached={reached}
            keeps={first()}
            later={later}
            summon={summon}
            tour={tourOffer()}
            study={{ on: settings()?.wallpaper.on ?? null, set: (on) => void set("wallpaper.on", on) }}
          />
        </Match>
        <Match when={wizard() === false}>
          <Sections going={going} sections={sections()}>
            <Show when={unfinished()}>
              {(at) => (
                <Unfinished
                  // As the first run finds it: where his brain runs may have changed since.
                  at={host() ? stepIn(at(), stepsWith(hostsHim(), setup.status()?.choices.gw2 !== false)) : at()}
                  waits={at() === "ready" && mindless() ? hereLines(setup.status(), setup.models(), setup.ollama())[0]?.text : null}
                  hasBrain={tokenPresent() !== false}
                  resume={openFirst}
                  skip={async () => {
                    const gone = await attempt("setup", "skip the rest of setup", () => keepPlace(null));
                    if (gone) shell?.querySelector<HTMLElement>("#fritz h2")?.focus({ preventScroll: true });
                    return gone;
                  }}
                />
              )}
            </Show>
            <Show when={settings()?.wallpaper.on && settings()?.wallpaper.offer}>
              <Offered
                choose={async (scene) => {
                  // Gone with the choice: the focus goes to what is now first.
                  if (await set("wallpaper.scene", scene)) shell?.querySelector<HTMLElement>("#fritz h2")?.focus({ preventScroll: true });
                }}
              />
            </Show>
            <Section id="fritz" line="Where he is" desc={here().line}>
              <Row
                title={here().offerShow ? "Show him" : "Hide him"}
                desc={status() ? orPress(bound()?.park) || undefined : here().line}
                act="show"
              >
                <Act
                  class="btn btn-secondary"
                  can={status() !== null}
                  onClick={() => void showHim("show", here().offerShow)}
                >
                  {here().offerShow ? "Show" : "Hide"}
                </Act>
              </Row>
              <Row
                title="Arrange him"
                desc={here().arrangeWaits ?? `Drag him where you like and resize him from the corner; Esc locks him there.${
                  orPress(bound()?.arrange) ? ` ${orPress(bound()?.arrange)}` : ""}`}
                act="arrange"
              >
                <Act class="btn btn-secondary" can={here().arrangeWaits === null} onClick={() => void attempt("arrange", "arrange him", arrange)}>
                  Arrange…
                </Act>
              </Row>
              <Row id="fritz-tour" title="Give a tour" desc={tour().desc} act="tour">
                <div class="row-line">
                  {/* One button for both, so the focus is on it as this
                      window comes back after a stop, and why it stopped is
                      read out with it. Named: its row's title, the same
                      words, isn't read out again. */}
                  <Act
                    ref={tourButton}
                    class="btn btn-secondary"
                    aria-label={tour().carryOn === null ? "Give a tour" : `Carry on from ${tour().carryOn}`}
                    can={here().tourWaits === null}
                    reads={left()?.left != null}
                    onClick={() => void giveTour(tour().carryOn !== null)}
                  >
                    {tour().carryOn === null ? "Give a tour" : "Carry on"}
                  </Act>
                  <Show when={tour().carryOn !== null}>
                    <Act
                      class="btn btn-ghost"
                      can={here().tourWaits === null}
                      onClick={(e) => {
                        // It goes as the tour begins; the one that stays has
                        // the focus by then. Refused, it stays, and has it
                        // back: pressed again, it is this that is tried.
                        const me = e.currentTarget;
                        const had = document.activeElement === me;
                        if (had) tourButton?.focus();
                        void giveTour().then((given) => {
                          if (had && !given && document.activeElement === tourButton) me.focus();
                        });
                      }}
                    >
                      Start again
                    </Act>
                  </Show>
                </div>
              </Row>
              <Row title="His eyes follow the cursor" desc="His head turns a little toward it too." act="avatar.lookatCursor">
                <Toggle
                  ariaLabel="His eyes follow the cursor"
                  on={settings()?.avatar.lookatCursor ?? false}
                  disabled={!settings()}
                  onChange={(on) => void set("avatar.lookatCursor", on)}
                />
              </Row>
              <Row title="Clicks on him" desc={CLICKS_DESC} alert={clicksAlert(hook())} act="avatar.clicks">
                <Toggle
                  ariaLabel="Clicks on him"
                  on={settings()?.avatar.clicks ?? false}
                  disabled={!settings()}
                  onChange={(on) => void set("avatar.clicks", on).then(readHook)}
                />
              </Row>
              <Row title="Quiet when you're busy" desc={QUIET_DESC} act="quiet.withWindows">
                <Toggle
                  ariaLabel="Quiet when you're busy"
                  on={settings()?.quiet.withWindows ?? false}
                  disabled={!settings()}
                  onChange={(on) => void set("quiet.withWindows", on)}
                />
              </Row>
              <Row
                title="Keep him out of screen shares and recordings"
                desc={SHARING_DESC}
                alert={shared() && settings()?.avatar.hiddenFromCapture ? SHARING_REFUSED : null}
                act="avatar.hiddenFromCapture"
              >
                <Toggle
                  ariaLabel="Keep him out of screen shares and recordings"
                  on={settings()?.avatar.hiddenFromCapture ?? false}
                  disabled={!settings()}
                  onChange={(on) => void set("avatar.hiddenFromCapture", on).then(readShared)}
                />
              </Row>
              <StartWithWindows {...autostartProps()} />
            </Section>

            <Hotkeys {...hotkeysProps()} />

            <Voice {...voice.props()} {...soundProps()} hearing={hearingProps()} />

            <Section
              id="model"
              line="What he looks like"
              desc="His own body, or a VRM model of yours in its place."
            >
              <HisFigure {...figureProps} />
              <ModelRows {...modelProps()} />
            </Section>

            <Brain {...brainProps()} more={<Show when={hostsHim()}><HisModels setup={setup} /></Show>} />

            <AboutYou setup={setup} host={host()} gw2={gw2Props()} afresh={beginAfresh} />

            <Show when={hostsHim()}>
              <HisData
                setup={setup}
                host={host()}
                openDocuments={() => void attempt("documents", "open his documents", () => openFolder("documents"))}
              />
            </Show>

            <Appearance
              theme={settings()?.theme ?? null}
              wallpaper={settings()?.wallpaper.on ?? null}
              scene={settings()?.wallpaper.scene ?? null}
              moments={settings()?.wallpaper.moments ?? null}
              visitor={settings()?.wallpaper.visitor ?? false}
              lessMotion={lessMotion()}
              windowsLight={isLight()}
              set={(path, value) => void set(path, value)}
            />

            <Layout
              saved={settings()?.widgetLayout ?? null}
              cards={settings()?.cards ?? null}
              set={(path, value) => void set(path, value)}
              view={layoutView()}
              sceneOn={settings()?.wallpaper.on ?? null}
              scene={settings()?.wallpaper.scene ?? "quiet"}
              states={cardStates()}
              words={cardWords()}
              askKey={bound()?.prompt ?? null}
              format={timeFormat()}
              online={link() ? link()!.link === "online" : null}
              his={{ here: hostsHim(), signedIn: hostsHim() ? (account()?.signedIn ?? null) : null }}
              place={(name, p, sized) => attempt(sized ? "layout.size" : "layout.place", `${sized ? "resize" : "place"} ${THE[name]}`, async () => took(await placeWidget(name, p)))}
              reset={(name) => attempt("layout.reset", `put ${THE[name]} back`, async () => took(await unplaceWidget(name)))}
              peek={() => void attempt("layout.peek", "show you the study", peekStudy)}
            />

            <HisDiscord here={hostsHim()} setup={setup} brain={brainProps()} banner={bannerAsk} />

            <Google {...googleProps()} />

            <Plex
              link={link()}
              here={onThisPc(brainUrl() ?? "")}
              setup={setup}
              host={host()}
              ask={plexAsk}
              approve={openPlexApproval}
              chooseFolder={chooseFilms}
              looks={looks()}
              pc={{
                status: plexServer.status(),
                unread: plexServer.unread(),
                look: lookForPlex,
                install: () => void plexServer.ask(installPlex, "install Plex"),
                stop: () => void plexServer.ask(stopPlexInstall, "stop fetching Plex"),
                start: () => void plexServer.ask(startPlex, "start Plex"),
              }}
              cinema={{
                status: cinema(),
                turn: turnCinema,
                line: settings()?.cinema.line ?? null,
                disk: settings()?.cinema.disk ?? null,
                keep: (what, value) => set(`cinema.${what}`, value),
                converter: {
                  ...converter.props(),
                  stop: () => converter.ask(stopConverter, "stop the fetch"),
                  remove: () => void converter.ask(removeConverter, "remove what cuts a film"),
                },
                door: {
                  status: door(),
                  save: (name, key) => askDoor(() => setDoorName(name, key)),
                  rule: (there) => askDoor(() => setDoorRule(there)),
                  tryIt: tryDoor,
                  server: {
                    ...webServer.props(),
                    stop: () => webServer.ask(stopWebServer, "stop the fetch"),
                    remove: () => void webServer.ask(removeWebServer, "remove the web server"),
                  },
                },
              }}
            />

            <Section id="diagnostics" line="If something goes wrong" desc="Everything stays on this PC.">
              <Row title="Fritz's logs" desc="What he noted as he started and as he ran, and of any crash. His settings are there too." act="logs">
                <Act class="btn btn-secondary" onClick={() => void attempt("logs", "open the logs", () => openFolder("logs"))}>
                  Open
                </Act>
              </Row>
              <Advanced id="diagnostics">
                <Row
                  title="Record which app has the keyboard"
                  desc="To see whether Fritz ever takes it from the app you're in. From the next start, he writes other apps' window titles to diagnostics\foreground.log."
                  act="diagnostics.foregroundLog"
                >
                  <Toggle
                    ariaLabel="Record which app has the keyboard"
                    on={settings()?.diagnostics.foregroundLog ?? false}
                    disabled={!settings()}
                    onChange={(on) => void set("diagnostics.foregroundLog", on)}
                  />
                </Row>
                <Row title="The mouse hook" desc={hookLine(hook())} />
              </Advanced>
            </Section>

            <Section id="about" line={`Mister Fritz ${version()}`} desc="Fritz's body on the Windows desktop.">
              <div class="about-mark">
                <FMark size={64} as="disc" />
                <Show when={service()}>
                  {(s) => (
                    <p class="about-service">
                      <strong>{s().since}</strong>
                      <span>{s().days}</span>
                    </p>
                  )}
                </Show>
              </div>
              <Updates {...updatesProps()} />
              <Row title="Replay the first run" desc="Its steps again, from his brain to summoning him.">
                <Act class="btn btn-secondary" onClick={() => setWizard(true)}>
                  Replay
                </Act>
              </Row>
              <WhatLeaves />
              <details class="fold">
                <summary>Credits and licences</summary>
                <For each={[
                  "Parts of the window shell, and this window's styling, controls and sigils, are lifted from DivoraVoiceMod (MIT, Copyright (c) 2026 Divora Contributors).",
                  "The typefaces are Bricolage Grotesque, Space Grotesk and Space Mono, under the SIL Open Font License.",
                  "Some plumbing follows the owner's LorraineAtelier.",
                  "He speaks with Kokoro, espeak-ng and ONNX Runtime, and reads Google with workspace-mcp.",
                  "The weather and its towns come from Open-Meteo.com (CC BY 4.0), which has the towns from GeoNames.",
                  "What else he is made of, and every licence, is in LICENSES.txt, where he is installed.",
                ]}>
                  {(line) => <Row title={line} />}
                </For>
              </details>
            </Section>
          </Sections>
        </Match>
      </Switch>

      {/* For as long as it is so: nothing puts it away. */}
      <Show when={notKept()}>
        {(say) => (
          <div class="note problem">
            <Sigil name="warning" size={15} class="note-sigil" />
            <span class="problem-said" role="alert">
              <Plainly text={say()} />
            </span>
          </div>
        )}
      </Show>
      <Show when={failures.elsewhere()}>
        {(f) => (
          <div class="note problem" classList={{ info: f().info }}>
            <Show when={!f().info}>
              <Sigil name="warning" size={15} class="note-sigil" />
            </Show>
            <span class="problem-said" role="alert">
              <Show when={wizard() === false} fallback={<Plainly text={f().say} />}>
                <Goes.Provider value={going.go}>
                  <Plainly text={f().say} />
                </Goes.Provider>
              </Show>
            </span>
            <button type="button" class="icon-btn" aria-label="Dismiss" onClick={() => putAway(f().act)}>
              ×
            </button>
          </div>
        )}
      </Show>
    </div>
  );
}
