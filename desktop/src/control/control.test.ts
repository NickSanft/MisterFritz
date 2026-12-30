import { describe, expect, it } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import frames from "../shared/protocol.fixtures.json";
import {
  LOADED_CMD, RELOAD_EVENT, loadedArgs, parseStatus, vrmFetchError, type AvatarStatus,
} from "../avatar/status";
import {
  AUTOSTART_STATES, BRAIN_HOST_EVENT, BRAIN_HOST_STATES, CMD, COMPANION_STATUS_EVENT, CONTROL_CLOSED_EVENT, CONTROL_SECTION_EVENT, CONTROL_SHOWN_EVENT, HEARING_STATUS_EVENT, HOOK_KEYS, HOOK_STATUS_EVENT, HOTKEY_ACTIONS, HOTKEY_DEFAULTS, LOADED_EVENT, SECTIONS,
  SETTINGS_EVENT, SETTINGS_KEPT, UPDATE_STAGES, UPDATE_STATUS_EVENT, VOICE_STATUS_EVENT, WIDGET_SIZES_EVENT, WIDGET_STATES_EVENT, WIZARD, args, parseAutostart, parseBannerAnswer, parseBrainHost, parseCardStates, parseCardWords, parseCompanionStatus, parseGw2Answer, parseHookStatus, parseHotkeysBound, parseHotkeysTyped,
  HEARD, MIC_LEVEL_EVENT, VOICES, VOICE_DEFAULT, parseMicLevel, parseMicrophones, parsePlexAnswer, parseTried,
  parseLayoutView, parseHearingStatus, parseModelInfo, parseOpening, parseSpot, ANCHORS, parseSettings, parseUpdateStatus, parseVoiceStatus, type HookStatus, type ModelInfo,
  type VoiceStatus, TOUR_LEFT_EVENT, parseTourLeft, PLEX_SERVER_EVENT, parsePlexOffer, parsePlexServer, CONVERTER_EVENT, parseConverterStatus, CINEMA_EVENT, parseCinemaStatus, DOOR_EVENT, DOOR_KEYS, DOOR_OPENED, DOOR_RULES, parseDoorStatus, parseWebServerStatus, WEB_SERVER_EVENT,
} from "./api";
import {
  AUTOSTART_DOES, CLICKS_DESC, HOOK_REFUSED, HOTKEY_DOES, PTT_MUTED_LINE, autostartLine, bytesLine, clicksAlert, connectionLines, hookLine, hostLines, hotkeyLine, identityLine, megabytes,
  hearingLine, modelLines, onScreenForTour, onThisPc, orPress, SPOKEN_LABEL, standing, TOUR_ASK, TOUR_DESC, TOUR_LATER, TOUR_STOPPED, tourRow, updateLine, updateShare, updateTitle, voiceLine,
  STUDY_ABOUT, STUDY_CHOICE, STUDY_DESC, STUDY_KEEP, STUDY_MINE, STUDY_OFF, STUDY_OFF_DESC, STUDY_ON, serviceLine,
} from "./view";
import { winNamed } from "../shared/keys";
import { COMBOS, contrast, token } from "../shared/testContrast";
import { HOST_TITLES, hostWords, localMark } from "../shared/link";
import { HOST_WORDS, type HostWord } from "../shared/companion";
// @ts-expect-error: plain ESM scripts, no types
import { filesUnder } from "../../scripts/check-css-vars.mjs";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import type { LinkStatus } from "../shared/companion";

/** The mouse hook out while he is hidden, and in. */
const HOOK_OUT: HookStatus = {
  on: true, installed: false, why: fixture.hookOff.hidden, events: 0, presses: 0, onShape: 0, covered: 0, taken: 0,
  gestures: 0, slowestMicros: 0, putBack: 0, panicked: false,
};
const HOOK_IN: HookStatus = {
  ...HOOK_OUT, installed: true, why: null, events: 812, presses: 9, onShape: 2, gestures: 1, slowestMicros: 41,
};

/** A status sample from the fixture, read as the page reads one. */
function status(name: keyof typeof fixture.statusSamples): AvatarStatus {
  const s = parseStatus(fixture.statusSamples[name]);
  if (!s) throw new Error(`the fixture's ${name} sample isn't a status`);
  return s;
}

const info: ModelInfo = {
  from: "folder",
  path: "C:\\data\\avatar\\fritz.vrm",
  found: true,
  bytes: 12_582_912,
  tooBig: false,
  wearing: "export",
  loadError: null,
  changed: false,
};

describe("the control window's wire", () => {
  it("calls the commands the shell registers, with the arguments it takes", () => {
    const c = fixture.commands;
    expect(CMD.getSettings).toBe(c.getSettings.name);
    expect(CMD.setSetting).toBe(c.setSetting.name);
    expect(Object.keys(args.setSetting("avatar.lookatCursor", false))).toEqual(c.setSetting.args);
    expect(CMD.setParked).toBe(c.setParked.name);
    expect(CMD.tourStart).toBe(c.tourStart.name);
    expect(Object.keys(args.startTour(true))).toEqual(c.tourStart.args);
    expect(CMD.tourLeft).toBe(c.tourLeft.name);
    expect(c.tourLeft.args).toEqual([]);
    expect(Object.keys(args.setParked(true))).toEqual(c.setParked.args);
    expect(CMD.avatarStatus).toBe(c.status.name);
    expect(CMD.avatarModel).toBe(c.avatarModel.name);
    expect(c.avatarModel.args).toEqual([]);
    expect(CMD.openFolder).toBe(c.openFolder.name);
    expect(Object.keys(args.openFolder("logs"))).toEqual(c.openFolder.args);
    expect(CMD.reloadModel).toBe(c.reloadModel.name);
    expect(c.reloadModel.args).toEqual([]);
    expect(CMD.chooseModel).toBe(c.chooseModel.name);
    expect(c.chooseModel.args).toEqual([]);
    expect(CMD.mode).toBe(c.mode.name);
    expect(fixture.modeRequests).toContain(args.mode("arrange").mode);
  });

  it("hears the events the shell sends", () => {
    expect(SETTINGS_EVENT).toBe(fixture.events.settings);
    expect(RELOAD_EVENT).toBe(fixture.events.reload);
    expect(LOADED_EVENT).toBe(fixture.events.loaded);
    expect(TOUR_LEFT_EVENT).toBe(fixture.events.tourLeft);
  });

  /** Where the last tour stopped (plan 22, R30): a step there is more
   * after, and a reason that cuts a tour short. */
  it("reads where a tour stopped strictly", () => {
    const sample = fixture.tourLeftSample;
    expect(parseTourLeft(sample)).toEqual(sample);
    expect(parseTourLeft({ seq: 0, left: null })).toEqual({ seq: 0, left: null });
    const last = fixture.tourPanelSample.steps - 1;
    const at = (left: unknown) => parseTourLeft({ seq: 3, left });
    expect(at({ why: "reminder", step: 0 })).not.toBeNull();
    expect(at({ why: "reminder", step: last - 1 })).not.toBeNull();
    for (const bad of [undefined, [], "reminder", {}, { why: "reminder" }, { step: 3 }, { why: "bored", step: 3 }, { why: "reminder", step: last },
      { why: "reminder", step: -1 }, { why: "reminder", step: 1.5 }, { why: "reminder", step: "3" }, { why: "finished", step: 3 }, { why: "quit", step: 3 }]) {
      expect(at(bad), JSON.stringify(bad)).toBeNull();
    }
    for (const bad of [null, [], "x", { left: null }, { seq: -1, left: null }, { seq: "1", left: null }, { seq: 1.5, left: null }]) expect(parseTourLeft(bad), JSON.stringify(bad)).toBeNull();
    // Every reason that cuts one short has its words.
    expect(Object.keys(TOUR_STOPPED).sort()).toEqual(fixture.tourStops.filter((s) => s !== "finished" && s !== "quit").sort());
  });

  /** The avatar's page says what it loaded, by the command the shell has. */
  it("hears from the page which model it loaded", () => {
    expect(LOADED_CMD).toBe(fixture.commands.avatarLoaded.name);
    expect(Object.keys(loadedArgs("placeholder", "bad file"))).toEqual(fixture.commands.avatarLoaded.args);
    // "none" from avatar_vrm is no export at all, not an error.
    expect(vrmFetchError("none")).toBeNull();
    expect(vrmFetchError("C:\\m\\fritz.vrm is larger than 268435456 bytes")).toContain("larger");
    expect(vrmFetchError(new Error("read failed"))).toBe("read failed");
  });

  /** FRITZ_SHOW_SETTINGS=<section>: the shell answers with one of the
   * page's section ids, and anything else is no section. */
  it("opens at a section the page has", () => {
    expect(CMD.controlOpening).toBe(fixture.commands.controlOpening.name);
    expect(fixture.commands.controlOpening.args).toEqual([]);
    expect([...SECTIONS]).toEqual(fixture.controlSections);
    expect([...ANCHORS]).toEqual(fixture.controlAnchors);
    for (const s of [...SECTIONS, ...ANCHORS]) expect(parseSpot(s)).toBe(s);
    for (const bad of [null, "", "Appearance", "Brain", "brain-", "brain-nowhere", 1, {}]) expect(parseSpot(bad)).toBeNull();
    expect(SECTIONS[0], "Fritz comes first").toBe("fritz");
  });

  /** The first run: the shell's CONTROL_WIZARD, which no section is. */
  it("opens at the first run when the shell says so", () => {
    expect(WIZARD).toBe(fixture.controlWizard);
    expect(parseOpening("wizard")).toBe("wizard");
    for (const s of [...SECTIONS, ...ANCHORS]) expect(parseOpening(s)).toBe(s);
    for (const bad of [null, "", "Wizard", "wizards", 1, {}]) expect(parseOpening(bad)).toBeNull();
    expect(parseSpot("wizard"), "not a section").toBeNull();
  });

  /** Settings › Layout places the scene's widgets by their own commands,
   * and hears how big the scene draws them. */
  it("places the widgets by the shell's commands, and hears their sizes", () => {
    const c = fixture.commands;
    expect(CMD.placeWidget).toBe(c.placeWidget.name);
    expect(Object.keys(args.placeWidget("desk", { x: 1, y: 2, scale: 1.5 }))).toEqual(c.placeWidget.args);
    expect(args.placeWidget("desk", { x: 1, y: 2, scale: 1.5 })).toEqual({ name: "desk", x: 1, y: 2, scale: 1.5 });
    expect(CMD.unplaceWidget).toBe(c.unplaceWidget.name);
    expect(Object.keys(args.unplaceWidget("clock"))).toEqual(c.unplaceWidget.args);
    expect(CMD.widgetLayoutView).toBe(c.widgetLayoutView.name);
    expect(c.widgetLayoutView.args).toEqual([]);
    expect(WIDGET_SIZES_EVENT).toBe(fixture.events.widgetSizes);
    expect(CMD.widgetStates).toBe(c.widgetStates.name);
    expect(c.widgetStates.args).toEqual([]);
    expect(WIDGET_STATES_EVENT).toBe(fixture.events.widgetStates);
    // What Layout's copy draws, and its Peek.
    for (const [mine, shells] of [[CMD.widgetsNow, c.widgetsNow], [CMD.clockFormat, c.wallpaperClock], [CMD.peekStudy, c.peekStudy], [CMD.askHim, c.askHim]] as const) {
      expect(mine).toBe(shells.name);
      expect(shells.args).toEqual([]);
    }
    // The scene's own command is the scene's, not this window's.
    expect(Object.values(CMD)).not.toContain(c.widgetSizesSeen.name);
  });

  it("reads how the cards stand strictly, by the page's clock", () => {
    const sample = fixture.widgetStatesSample;
    expect(parseCardStates(sample, 1_000_000)).toEqual({
      fed: ["clock", "weather", "desk"],
      heard: { clock: { ttlS: 120, at: 970_000 }, desk: { ttlS: 0, at: 100_000 } },
    });
    expect(parseCardStates({ fed: null, heard: [] }, 0)).toEqual({ fed: null, heard: {} });
    // One the scene draws no card for is let be.
    expect(parseCardStates({ fed: ["radio"], heard: [{ name: "radio", ttlS: 0, ageMs: 0 }] }, 0)).toEqual({ fed: ["radio"], heard: {} });
    for (const bad of [
      null, [], {}, { fed: null }, { heard: [] }, { ...sample, fed: "clock" }, { ...sample, fed: [1] }, { ...sample, heard: {} },
      { ...sample, heard: [null] }, { ...sample, heard: [{ name: "clock", ttlS: 1 }] }, { ...sample, heard: [{ name: "clock", ageMs: 1 }] },
      { ...sample, heard: [{ name: 5, ttlS: 1, ageMs: 1 }] }, { ...sample, heard: [{ name: "clock", ttlS: -1, ageMs: 1 }] },
      { ...sample, heard: [{ name: "clock", ttlS: 1, ageMs: 0.5 }] },
    ]) {
      expect(parseCardStates(bad, 0), JSON.stringify(bad)).toBeNull();
    }
  });

  it("reads what the cards say strictly, by the page's clock", () => {
    const seen = { name: "clock", ttlS: 120, ageMs: 30_000, payload: { now: "x" } };
    expect(parseCardWords([seen, { ...seen, name: "radio" }], 1_000_000)).toEqual({ clock: { payload: { now: "x" }, at: 970_000, ttlS: 120 } });
    expect(parseCardWords([], 0)).toEqual({});
    for (const bad of [null, {}, "clock", [null], [{ ...seen, name: 5 }], [seen, { ...seen, ageMs: -1 }], [{ ...seen, ttlS: "1" }]]) {
      expect(parseCardWords(bad, 0), JSON.stringify(bad)).toBeNull();
    }
  });

  it("reads the layout's view strictly", () => {
    const sample = fixture.layoutViewSample;
    expect(parseLayoutView(sample)).toEqual(sample);
    const larger = { ...sample, page: { ...sample.page, text: 1.3 } };
    expect(parseLayoutView(larger)).toEqual(larger);
    const none = { work: null, page: null, icons: 0, sizes: {}, him: null };
    expect(parseLayoutView(none)).toEqual(none);
    for (const bad of [
      null, [], {}, { work: null, page: null, icons: 0, him: null }, { sizes: {} }, { ...sample, extra: 1 },
      { work: sample.work, icons: 0, sizes: {}, him: null },
      { work: null, page: null, sizes: {}, him: null },
      { work: null, page: null, icons: 0, sizes: {} },
      { ...sample, him: undefined },
      { ...sample, him: [] },
      { ...sample, him: { ...sample.him, x: undefined } },
      { ...sample, him: { ...sample.him, z: 1 } },
      { ...sample, him: { ...sample.him, left: 0.5 } },
      { ...sample, him: { ...sample.him, width: 0 } },
      { ...sample, him: { ...sample.him, height: -1 } },
      { ...sample, icons: -1 },
      { ...sample, icons: 1.5 },
      { ...sample, icons: null },
      { ...sample, page: null },
      { ...sample, work: null },
      { ...sample, page: { height: 1200 } },
      { ...sample, page: { height: 1200, dpr: 0, text: 1 } },
      { ...sample, page: { height: 1200, dpr: 2, text: 0 } },
      { ...sample, page: { height: 1200, dpr: 2 } },
      { ...sample, page: { height: Number.POSITIVE_INFINITY, dpr: 2, text: 1 } },
      { ...sample, page: { height: 1200, dpr: 2, text: 1, x: 1 } },
      { ...sample, work: { width: 0, height: 10 } },
      { ...sample, work: { width: 10.5, height: 10 } },
      { ...sample, work: { width: 10, height: 0 } },
      { ...sample, work: { width: 10, height: 2.5 } },
      { ...sample, work: { width: 10 } },
      { ...sample, work: { width: 10, height: 10, x: 0 } },
      { ...sample, sizes: null },
      { ...sample, sizes: { dock: { w: 1, h: 1 } } },
      { ...sample, sizes: { clock: { w: 0, h: 1 } } },
      { ...sample, sizes: { clock: { w: 1, h: 100.5 } } },
      { ...sample, sizes: { clock: { w: Number.NaN, h: 1 } } },
      { ...sample, sizes: { clock: { w: 1 } } },
      { ...sample, sizes: { clock: { w: 1, h: 1, x: 1 } } },
      { ...sample, sizes: { clock: [1, 1] } },
    ]) {
      expect(parseLayoutView(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  /** The brain's link: the window saves the token and asks for the link,
   * and never asks for the token itself (`companion_config` is the avatar
   * page's alone). */
  it("hears of the brain's link, and only saves the token", () => {
    const c = fixture.commands;
    expect(CMD.getTokenPresent).toBe(c.getTokenPresent.name);
    expect(c.getTokenPresent.args).toEqual([]);
    expect(CMD.setToken).toBe(c.setToken.name);
    expect(Object.keys(args.setToken("t0k"))).toEqual(c.setToken.args);
    expect(CMD.companionStatus).toBe(c.companionStatus.name);
    expect(c.companionStatus.args).toEqual([]);
    expect(CMD.companionConnect).toBe(c.companionConnect.name);
    expect(CMD.companionSay).toBe(c.companionSay.name);
    expect(Object.keys(args.companionSay("good evening"))).toEqual(c.companionSay.args);
    // Settings › About you (G8): the key goes as null when there is none.
    expect(CMD.gw2Ask).toBe(c.gw2Ask.name);
    expect(Object.keys(args.gw2Ask("status"))).toEqual(c.gw2Ask.args);
    expect(args.gw2Ask("status")).toEqual({ action: "status", key: null });
    expect(args.gw2Ask("register", "k")).toEqual({ action: "register", key: "k" });
    expect(CMD.beginAfresh).toBe(c.beginAfresh.name);
    expect(CMD.bannerAsk).toBe(c.bannerAsk.name);
    const banner = { text: "It is up.", up: true, picture: "iVBORw0KGgo=" };
    expect(parseBannerAnswer(banner)).toEqual(banner);
    expect(parseBannerAnswer({ ...banner, up: null, picture: "" })).toEqual({ ...banner, up: null, picture: "" });
    for (const bad of [null, {}, { ...banner, up: "yes" }, { ...banner, text: 1 }, { ...banner, picture: "x\" onerror=" }]) {
      expect(parseBannerAnswer(bad), JSON.stringify(bad)).toBeNull();
    }
    expect(Object.keys(args.bannerAsk("put_up"))).toEqual(c.bannerAsk.args);
    // Settings › Plex: the brain's frame, but for what it is and answers.
    expect([CMD.plexAsk, CMD.openPlexApproval, CMD.chooseFilms]).toEqual([c.plexAsk.name, c.openPlexApproval.name, c.chooseFilms.name]);
    expect(Object.keys(args.plexAsk({ action: "status" }))).toEqual(c.plexAsk.args);
    expect(Object.keys(args.openPlexApproval("https://app.plex.tv/auth#?"))).toEqual(c.openPlexApproval.args);
    expect(c.chooseFilms.args).toEqual([]);
    for (const name of ["plexServerStatus", "lookForPlex", "installPlex", "stopPlexInstall", "startPlex"] as const) expect(c[name]).toEqual({ name: CMD[name], args: [] });
    expect(PLEX_SERVER_EVENT).toBe(fixture.events.plexServer);
    for (const good of Object.values(fixture.plexServerSamples)) expect(parsePlexServer(good)).toEqual(good);
    const none = fixture.plexServerSamples.none;
    for (const bad of [null, { ...none, stage: "asleep" }, { ...none, got: -1 }, { ...none, size: 0.5 }, { ...none, failed: 1 }, { ...none, installed: 1 }, { ...none, more: 1 }]) {
      expect(parsePlexServer(bad), JSON.stringify(bad)).toBeNull();
    }
    for (const name of ["converterStatus", "fetchConverter", "stopConverter", "removeConverter"] as const) expect(c[name]).toEqual({ name: CMD[name], args: [] });
    expect(CONVERTER_EVENT).toBe(fixture.events.converter);
    for (const good of Object.values(fixture.converterSamples)) expect(parseConverterStatus(good)).toEqual(good);
    const unmade = fixture.converterSamples.none;
    const { wanted: _w, ...noCinema } = unmade;
    for (const bad of [null, noCinema, { ...unmade, wanted: 1 }, { ...unmade, here: null }, { ...unmade, more: 1 }]) expect(parseConverterStatus(bad), JSON.stringify(bad)).toBeNull();
    for (const name of ["webServerStatus", "fetchWebServer", "stopWebServer", "removeWebServer", "doorStatus"] as const) expect(c[name]).toEqual({ name: CMD[name], args: [] });
    expect([WEB_SERVER_EVENT, DOOR_EVENT]).toEqual([fixture.events.webServer, fixture.events.door]);
    for (const good of Object.values(fixture.webServerSamples)) expect(parseWebServerStatus(good)).toEqual(good);
    const unfetched = fixture.webServerSamples.none;
    for (const bad of [null, unmade, { ...unfetched, version: 2 }, { ...unfetched, newer: undefined }, { ...unfetched, more: 1 }]) expect(parseWebServerStatus(bad), JSON.stringify(bad)).toBeNull();
    expect([CMD.setDoorName, CMD.setDoorRule, CMD.tryDoor]).toEqual([c.setDoorName.name, c.setDoorRule.name, c.tryDoor.name]);
    expect([args.setDoorName("a.b", null), args.setDoorRule(true), args.tryDoor(true)].map(Object.keys)).toEqual([c.setDoorName.args, c.setDoorRule.args, c.tryDoor.args]);
    expect(c.cinemaStatus).toEqual({ name: CMD.cinemaStatus, args: [] });
    expect([CMD.setCinemaOn, Object.keys(args.setCinemaOn(true))]).toEqual([c.setCinemaOn.name, c.setCinemaOn.args]);
    expect(CINEMA_EVENT).toBe(fixture.events.cinema);
    for (const good of Object.values(fixture.cinemaSamples)) expect(parseCinemaStatus(good)).toEqual(good);
    const off = fixture.cinemaSamples.off;
    for (const bad of [null, {}, { ...off, on: 1 }, { ...off, state: "asleep" }, { ...off, why: 1 }, { ...off, more: 1 }]) expect(parseCinemaStatus(bad), JSON.stringify(bad)).toBeNull();
    // The word he and the cinema know each other by is the avatar page's alone.
    expect(Object.values(CMD)).not.toContain(c.cinemaHere.name);
    const doors = Object.values(fixture.doorSamples);
    for (const good of doors) expect(parseDoorStatus(good)).toEqual(good);
    const shut = fixture.doorSamples.none;
    for (const bad of [
      null, { ...shut, key: "yes" }, { ...shut, rule: null }, { ...shut, opened: "ajar" }, { ...shut, name: null }, { ...shut, address: 1 }, { ...shut, trying: -1 },
      { ...shut, turned: "1" }, { ...shut, led: {} }, { ...shut, certificate: { well: true } }, { ...shut, evening: 0 }, { ...shut, more: 1 },
    ]) expect(parseDoorStatus(bad), JSON.stringify(bad)).toBeNull();
    for (const [names, of] of [[DOOR_KEYS, "key"], [DOOR_RULES, "rule"], [DOOR_OPENED, "opened"]] as const) {
      for (const d of doors) expect(names).toContain(d[of]);
    }
    expect(parsePlexOffer(fixture.plexOffer)).toEqual(fixture.plexOffer);
    for (const bad of [null, {}, { version: "", size: 1 }, { version: "1", size: -1 }]) expect(parsePlexOffer(bad)).toBeNull();
    const { type: _, ask_id: __, ...plex } = frames.server.valid.find((f) => f.why === "plex_said")!.frame as Record<string, unknown>;
    expect(parsePlexAnswer(plex)).toEqual(plex);
    expect(parsePlexAnswer({ ...plex, state: null, places: null, people: null })).not.toBeNull();
    for (const bad of [null, {}, { ...plex, done: "yes" }, { ...plex, state: {} }, { ...plex, places: [{}] }]) expect(parsePlexAnswer(bad), JSON.stringify(bad)).toBeNull();
    expect(c.companionConnect.args).toEqual([]);
    expect(Object.values(CMD)).not.toContain(c.companionConfig.name);
    expect(COMPANION_STATUS_EVENT).toBe(fixture.events.companionStatus);
  });

  it("reads the link strictly", () => {
    for (const [name, sample] of Object.entries(fixture.companionStatusSamples)) {
      expect(parseCompanionStatus(sample), name).toEqual(sample);
    }
    const online = fixture.companionStatusSamples.online;
    for (const bad of [
      { ...online, link: "sideways" },
      { ...online, reason: "sulking" },
      { ...online, retryIn: -1 },
      { ...online, retryIn: 1.5 },
      { ...online, retryIn: "4" },
      { ...online, identity: 3 },
      { ...online, threadId: undefined },
      // What the brain can take: the protocol's caps, in a list.
      { ...online, serverCaps: ["text", "hearing"] },
      { ...online, serverCaps: "audio-in" },
      { ...online, serverCaps: [3] },
      { ...online, serverCaps: undefined },
      // Where the brain is, and how the one Fritz runs stands: the shell's
      // yes or no, and its words.
      { ...online, local: "yes" },
      { ...online, local: null },
      { ...online, host: "sulking" },
      { ...online, host: true },
      [online],
      null,
    ]) {
      expect(parseCompanionStatus(bad), JSON.stringify(bad)).toBeNull();
    }
    const { local: _l, host: _h, ...bare } = online;
    expect(parseCompanionStatus(bare)).toMatchObject({ local: false, host: null });
    for (const host of HOST_WORDS) {
      expect(parseCompanionStatus({ ...online, local: true, host })).toMatchObject({ local: true, host });
    }
    // The pillar says LOCAL only of a brain on this PC (plan 22, R4).
    expect(localMark(true)).toBe("LOCAL · NO ACCOUNT");
    expect(localMark(false)).toBe("NO ACCOUNT");
  });

  /** Settings › Hotkeys: a key is bound through `set_hotkey` (never
   * `set_setting`, which the shell refuses for hotkeys), and what is held
   * is read from `hotkeys_bound`, strictly. */
  it("binds keys through the shell's own command, for its actions", () => {
    const c = fixture.commands;
    expect(CMD.setHotkey).toBe(c.setHotkey.name);
    expect(Object.keys(args.setHotkey("prompt", "Ctrl+Alt+K"))).toEqual(c.setHotkey.args);
    expect(CMD.hotkeysBound).toBe(c.hotkeysBound.name);
    expect(c.hotkeysBound.args).toEqual([]);
    expect([...HOTKEY_ACTIONS].sort()).toEqual(fixture.hotkeyActions);
    expect(HOTKEY_DEFAULTS).toEqual(fixture.hotkeyDefaults);
    const bound = { prompt: "Ctrl+Alt+F", arrange: null, park: "Ctrl+Alt+H", ptt: "Ctrl+Alt+V" };
    expect(parseHotkeysBound(bound)).toEqual(bound);
    for (const bad of [
      null,
      [bound],
      { ...bound, prompt: 3 },
      { ...bound, ptt: 3 },
      { prompt: "Ctrl+Alt+F", arrange: null, park: "Ctrl+Alt+H" },
      { ...bound, mute: "Ctrl+Alt+M" },
      { arrange: null, park: null },
      { ...bound, park: undefined },
    ]) {
      expect(parseHotkeysBound(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  /** What his keys would type: read strictly, as the shell's own tests
   * have it (`hotkeysTypedSample`). */
  it("reads what his keys type strictly", () => {
    expect(CMD.hotkeysTyped).toBe(fixture.commands.hotkeysTyped.name);
    expect(fixture.commands.hotkeysTyped.args).toEqual([]);
    const good = fixture.hotkeysTypedSample;
    expect(parseHotkeysTyped(good)).toEqual(good);
    const none = { ...good, arrange: { ...good.arrange, instead: null } };
    expect(parseHotkeysTyped(none)).toEqual(none);
    const { ptt: _, ...short } = good;
    for (const bad of [
      null,
      [good],
      short,
      { ...good, mute: null },
      { ...good, ptt: undefined },
      { ...good, ptt: "@" },
      { ...good, arrange: { ...good.arrange, key: 3 } },
      { ...good, arrange: { ...good.arrange, types: null } },
      { ...good, arrange: { ...good.arrange, keyboard: undefined } },
      { ...good, arrange: { ...good.arrange, instead: undefined } },
    ]) {
      expect(parseHotkeysTyped(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  /** Settings › Diagnostics › The mouse hook: its status is read from
   * `mouse_hook_status` and heard as `hook:status`, strictly. */
  it("reads the mouse hook's status strictly", () => {
    expect(CMD.mouseHookStatus).toBe(fixture.commands.mouseHookStatus.name);
    expect(CMD.sharingRefused).toBe(fixture.commands.sharingRefused.name);
    expect(CMD.settingsKept).toBe(fixture.commands.settingsKept.name);
    expect(SETTINGS_KEPT).toEqual(fixture.settingsKeptSamples);
    expect(CMD.firstDay).toBe(fixture.commands.firstDay.name);
    expect(fixture.commands.mouseHookStatus.args).toEqual([]);
    expect(HOOK_STATUS_EVENT).toBe(fixture.events.hookStatus);
    expect(HOOK_KEYS).toEqual([...fixture.hookStatusKeys].sort());
    expect(parseHookStatus(HOOK_OUT)).toEqual(HOOK_OUT);
    expect(parseHookStatus(HOOK_IN)).toEqual(HOOK_IN);
    const { putBack: _, ...short } = HOOK_IN;
    for (const bad of [
      null,
      [HOOK_IN],
      short,
      { ...HOOK_IN, x: 1 },
      { ...HOOK_IN, on: "yes" },
      { ...HOOK_IN, installed: 1 },
      { ...HOOK_IN, panicked: null },
      { ...HOOK_IN, why: 3 },
      { ...HOOK_IN, events: -1 },
      { ...HOOK_IN, slowestMicros: 0.5 },
      { ...HOOK_IN, putBack: "2" },
      { ...HOOK_IN, onShape: Number.NaN },
    ]) {
      expect(parseHookStatus(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  /** Settings › Fritz › Start with Windows: read with `autostart_status`
   * and set with `set_autostart`, strictly. */
  it("reads and sets starting with Windows by the shell's commands, strictly", () => {
    const c = fixture.commands;
    expect(CMD.autostartStatus).toBe(c.autostartStatus.name);
    expect(c.autostartStatus.args).toEqual([]);
    expect(CMD.setAutostart).toBe(c.setAutostart.name);
    expect(Object.keys(args.setAutostart(true))).toEqual(c.setAutostart.args);
    expect(args.setAutostart(false)).toEqual({ on: false });
    expect([...AUTOSTART_STATES]).toEqual(fixture.autostartStates);
    for (const state of AUTOSTART_STATES) {
      expect(parseAutostart({ state, target: null })).toEqual({ state, target: null });
      expect(parseAutostart({ state, target: "C:\\Fritz\\fritz.exe" })).toEqual({ state, target: "C:\\Fritz\\fritz.exe" });
    }
    for (const bad of [
      null,
      "on",
      [{ state: "on", target: null }],
      { state: "on" },
      { target: null },
      { state: "on", target: null, x: 1 },
      { state: "On", target: null },
      { state: "maybe", target: null },
      { state: true, target: null },
      { state: "on", target: 3 },
      { state: "on", target: undefined },
    ]) {
      expect(parseAutostart(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  it("reads and fetches his hearing by the shell's commands, strictly", () => {
    const c = fixture.commands;
    expect(CMD.hearingStatus).toBe(c.hearingStatus.name);
    expect(c.hearingStatus.args).toEqual([]);
    expect(CMD.fetchHearing).toBe(c.fetchHearing.name);
    expect(c.fetchHearing.args).toEqual([]);
    expect(HEARING_STATUS_EVENT).toBe(fixture.events.hearingStatus);
    for (const good of Object.values(fixture.hearingStatusSamples)) expect(parseHearingStatus(good)).toEqual(good);
    const deaf = fixture.hearingStatusSamples.deaf;
    for (const bad of [
      null,
      [],
      { ...deaf, here: "no" },
      { ...deaf, failed: 1 },
      { ...deaf, size: -1 },
      { ...deaf, fetching: { file: "x", got: 1 } },
      { ...deaf, fetching: "x" },
      { ...deaf, extra: 1 },
      { here: true, fetching: null, failed: null },
    ]) {
      expect(parseHearingStatus(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  /** Placed on the page, it would make the page as tall as where it stands
   * (jsdom lays nothing out): what is read out alone is in its row. */
  it("places what is for a screen reader alone in its own row", () => {
    const css = readFileSync("src/control/control.css", "utf8").replaceAll("\r\n", "\n");
    expect(css).toContain(".row-text:has(> .unseen) {\n  position: relative;\n}");
    expect(css).toMatch(/\.row-outcome\.unseen \{\n  position: absolute;/);
  });

  /** Settings › Voice (plan 22, R32): his voices, a line in one, and the
   * microphone's list, try and mute, by the shell's names, strictly. */
  it("has him heard, and the microphone tried and muted, by the shell's commands", () => {
    const c = fixture.commands;
    for (const [name, made] of [
      ["hearVoice", args.hearVoice("bm_george")], ["microphones", {}], ["tryMicrophone", {}], ["stopTrying", {}], ["muteMicrophone", args.muteMicrophone(true)],
    ] as const) {
      expect(CMD[name]).toBe(c[name].name);
      expect(Object.keys(made)).toEqual(c[name].args);
    }
    expect(MIC_LEVEL_EVENT).toBe(fixture.events.micLevel);
    expect(VOICES).toEqual(fixture.voice.presets);
    expect(VOICE_DEFAULT).toBe(fixture.voice.default);
    expect(parseMicrophones(fixture.microphonesSample)).toEqual(fixture.microphonesSample);
    expect(parseMicrophones({ default: null, names: [] })).toEqual({ default: null, names: [] });
    for (const bad of [null, [], {}, { default: null }, { default: 3, names: [] }, { names: [] }, { default: null, names: "USB" }, { default: null, names: [3] }]) {
      expect(parseMicrophones(bad), JSON.stringify(bad)).toBeNull();
    }
    expect(fixture.triedSamples.map(parseTried)).toEqual([...HEARD, null]);
    for (const bad of [null, {}, { heard: "loudly" }, { heard: 1 }]) expect(parseTried(bad)).toBeNull();
    expect(parseMicLevel(fixture.micLevelSample)).toBe(fixture.micLevelSample.level);
    for (const bad of [null, {}, { level: "1" }, { level: -0.1 }, { level: 1.1 }, { level: Number.NaN }]) expect(parseMicLevel(bad), JSON.stringify(bad)).toBeNull();
  });

  /** Settings › Voice: read with `voice_status`, fetched with
   * `fetch_voice`, and told by `voice:status`, strictly. */
  it("reads and fetches his voice by the shell's commands, strictly", () => {
    const c = fixture.commands;
    expect(CMD.voiceStatus).toBe(c.voiceStatus.name);
    expect(c.voiceStatus.args).toEqual([]);
    expect(CMD.fetchVoice).toBe(c.fetchVoice.name);
    expect(c.fetchVoice.args).toEqual([]);
    expect(VOICE_STATUS_EVENT).toBe(fixture.events.voiceStatus);
    const there: VoiceStatus = { installed: true, missing: [], fetching: null, failed: null, size: 121_758_895 };
    expect(parseVoiceStatus(there)).toEqual(there);
    const going = { ...there, installed: false, missing: ["onnxruntime.dll"], fetching: { file: "kokoro-config.json", got: 5, of: 9 } };
    expect(parseVoiceStatus(going)).toEqual(going);
    expect(parseVoiceStatus({ ...there, failed: "a: b" })).toEqual({ ...there, failed: "a: b" });
    for (const bad of [
      null,
      [],
      { ...there, installed: "yes" },
      { ...there, missing: "onnxruntime.dll" },
      { ...there, missing: [3] },
      { ...there, failed: 1 },
      { ...there, size: -1 },
      { ...there, size: 1.5 },
      { ...there, fetching: { file: "x", got: 1 } },
      { ...there, fetching: { file: 3, got: 1, of: 2 } },
      { ...there, fetching: { file: "x", got: -1, of: 2 } },
      { ...there, fetching: { file: "x", got: 1, of: 2, extra: 1 } },
      { ...there, fetching: "x" },
      { ...there, extra: 1 },
      { installed: true, missing: [], fetching: null, failed: null },
    ]) {
      expect(parseVoiceStatus(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  /** Settings › About: a newer version, read with `update_status`, looked
   * for with `look_for_update`, fetched, stopped and put in, and told by
   * `update:status`, strictly. */
  it("looks for a newer version and updates by the shell's commands, strictly", () => {
    const c = fixture.commands;
    for (const name of ["updateStatus", "lookForUpdate", "fetchUpdate", "stopUpdate", "updateFritz"] as const) {
      expect(CMD[name]).toBe(c[name].name);
      expect(c[name].args).toEqual([]);
    }
    expect(UPDATE_STATUS_EVENT).toBe(fixture.events.updateStatus);
    expect(CONTROL_SECTION_EVENT).toBe(fixture.events.controlSection);
    expect(CONTROL_CLOSED_EVENT).toBe(fixture.events.controlClosed);
    expect(CONTROL_SHOWN_EVENT).toBe(fixture.events.controlShown);
    expect([...UPDATE_STAGES]).toEqual(fixture.updateStages);
    const samples = fixture.updateSamples;
    for (const [name, s] of Object.entries(samples)) expect(parseUpdateStatus(s), name).toEqual(s);
    const { failed: _, ...short } = samples.found;
    for (const bad of [
      null,
      [],
      short,
      { ...samples.found, extra: 1 },
      { ...samples.found, available: 1 },
      { ...samples.found, stage: "here" },
      { ...samples.found, notes: "He updates himself." },
      { ...samples.found, notes: ["He updates himself.", 1] },
      { ...samples.found, stopping: null },
      { ...samples.ready, version: null },
      { ...samples.found, version: 8 },
      { ...samples.found, version: null },
      { ...samples.fetching, version: null },
      { ...samples.fetching, stage: "waiting", version: null },
      { ...samples.fetching, stage: "updating", version: null },
      { ...samples.found, size: -1 },
      { ...samples.found, got: 1.5 },
      { ...samples.found, looked: "today" },
      { ...samples.found, failed: 1 },
    ]) {
      expect(parseUpdateStatus(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  it("says how it stands with a newer version", () => {
    const read = (name: keyof typeof fixture.updateSamples, more = {}) => parseUpdateStatus({ ...fixture.updateSamples[name], ...more })!;
    const how = { onQuit: true, hosted: false };
    const at = (name: keyof typeof fixture.updateSamples, more = {}) => updateLine(read(name, more), how);
    expect(updateLine(null, how)).toBe("Not known yet.");
    expect(at("none")).toMatch(/can't update it.*releases page/);
    expect(at("newest", { stage: "idle", looked: null })).toBe("He hasn't looked since he started.");
    expect(at("newest", { stage: "looking" })).toBe("Looking…");
    const when = new Date(fixture.updateSamples.newest.looked).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
    expect(at("newest")).toBe(`This is the newest. He last looked on ${when}.`);
    expect(at("found")).toMatch(/^Updating fetches it \(127\.6 MB, from GitHub\) and checks it, while he carries on\. Then you choose/);
    expect(at("fetching")).toBe("34.6 MB of 127.6 MB.");
    for (const stage of ["fetching", "waiting"]) expect(at("fetching", { stage, stopping: true })).toBe("Stopping…");
    // Here: whether quitting him puts it in, and what of his goes with him.
    expect(at("ready")).toBe("It goes in when you quit Fritz from his menu. Or restart him now: he is back in a few minutes.");
    expect(updateLine(read("ready"), { onQuit: false, hosted: false })).toBe("It goes in when you restart him here: he is back in a few minutes.");
    expect(updateLine(read("ready"), { onQuit: true, hosted: true })).toMatch(/minutes\. Either cuts short what he is answering on Discord\.$/);
    expect(updateLine(read("ready"), { onQuit: false, hosted: true })).toMatch(/minutes\. That cuts short what he is answering on Discord\.$/);
    expect(at("fetching", { stage: "waiting" })).toBe("He goes once he has finished what he is saying here.");
    expect(at("fetching", { stage: "updating" })).toBe("He closes now, and starts again as 0.8.0 in a few minutes.");

    // Its title, which is read out as it changes.
    const titles = UPDATE_STAGES.map((stage) => updateTitle(read("fetching", { stage })));
    expect(titles).toEqual(["Newer versions", "Newer versions", "Newer versions", "0.8.0 is out", "Fetching 0.8.0", "0.8.0 is here", "Updating to 0.8.0", "Updating to 0.8.0"]);
    for (const s of [null, read("none"), read("newest")]) expect(updateTitle(s)).toBe("Newer versions");
    // How far it is, while there is any far to be.
    expect(updateShare(read("fetching"))).toBeCloseTo(34603008 / 127624618);
    expect(updateShare(read("fetching", { got: 200000000 }))).toBe(1);
    for (const s of [null, read("found"), read("ready"), read("fetching", { stage: "waiting" }), read("fetching", { size: 0 })]) expect(updateShare(s)).toBeNull();
  });

  /** Settings › Brain: the brain Fritz runs, read with
   * `brain_host_status`, switched with `set_brain_hosted`, started anew
   * with `restart_brain`, and told by `brain:host`, strictly. */
  it("reads and switches the brain he runs by the shell's commands, strictly", () => {
    const c = fixture.commands;
    expect(CMD.brainHostStatus).toBe(c.brainHostStatus.name);
    expect(c.brainHostStatus.args).toEqual([]);
    expect(CMD.setBrainHosted).toBe(c.setBrainHosted.name);
    expect(Object.keys(args.setBrainHosted(true))).toEqual(c.setBrainHosted.args);
    expect(CMD.restartBrain).toBe(c.restartBrain.name);
    expect(c.restartBrain.args).toEqual([]);
    expect(BRAIN_HOST_EVENT).toBe(fixture.events.brainHost);
    expect([...BRAIN_HOST_STATES]).toEqual(fixture.brainHostStates);
    const samples = fixture.brainHostSamples;
    for (const [name, s] of Object.entries(samples)) expect(parseBrainHost(s), name).toEqual(s);
    const { why: _, ...short } = samples.failed;
    for (const bad of [
      null,
      [],
      short,
      { ...samples.failed, extra: 1 },
      { ...samples.failed, available: "yes" },
      { ...samples.failed, hosted: 1 },
      { ...samples.failed, state: "well" },
      { ...samples.failed, why: 3 },
      { ...samples.failed, retryIn: -1 },
      { ...samples.failed, retryIn: 1.5 },
      { ...samples.failed, lines: "a line" },
      { ...samples.failed, lines: [1] },
      { ...samples.failed, url: 3 },
    ]) {
      expect(parseBrainHost(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  it("says how the brain he runs stands, or leaves it to the link", () => {
    const at = (name: keyof typeof fixture.brainHostSamples, more = {}) =>
      hostLines(parseBrainHost({ ...fixture.brainHostSamples[name], ...more }));
    expect(hostLines(null)).toBeNull();
    expect(at("none")).toBeNull();
    expect(at("running")).toBeNull();
    // Left to the owner, however the one he ran stands meanwhile.
    expect(at("waiting", { hosted: false })).toBeNull();
    expect(at("waiting")).toEqual({
      title: "His brain stopped",
      detail: "It stopped by itself (status 1). Fritz starts it again in 2 s.",
      tone: "warn",
    });
    expect(at("failed")).toEqual({ title: "His brain isn't running", detail: "Discord refused his bot's token.", tone: "bad" });
    expect(at("running", { state: "stopping" })).toEqual({ title: "His brain is stopping…", detail: "", tone: "quiet" });
    for (const state of ["off", "starting"]) {
      expect(at("running", { state })).toEqual({ title: "His brain is starting…", detail: "It takes a few seconds.", tone: "quiet" });
      expect(at("waiting", { state })).toEqual({
        title: "His brain is starting…", detail: "Trying again. It stopped by itself (status 1).", tone: "warn",
      });
    }
  });

  it("asks only for the folders the shell opens", () => {
    for (const which of ["logs", "avatar", "brain", "documents"] as const) expect(fixture.folders).toContain(args.openFolder(which).which);
  });

  const settings = {
    version: 1,
    brain: { url: "ws://127.0.0.1:8001/companion", clientId: "nick-pc", clientName: "NICK-PC" },
    avatar: { rect: null, scale: 1, parked: false, vrmPath: null, lookatCursor: true, clicks: true, hiddenFromCapture: true },
    hotkeys: { prompt: "Ctrl+Alt+F", ptt: "Ctrl+Alt+V", arrange: "Ctrl+Alt+A", park: "Ctrl+Alt+H" },
    audio: { inputDevice: null, outputDevice: null, muted: false, ttsVoice: "bm_george", readTyped: false },
    firstRun: { at: "discord", later: true },
    diagnostics: { foregroundLog: false },
    updates: { look: true, onQuit: true },
    wallpaper: { on: true, scene: "study", offer: false, moments: "all", visitor: true },
    quiet: { asked: true, until: 1_700_000_000_000, withWindows: true },
    tour: { spoken: true, offered: false },
    cinema: { on: true, name: "something.duckdns.org", line: 460, disk: null },
    widgetLayout: { desk: { x: 40, y: 12.5, scale: 1.25, vertical: false } },
    cards: { ...fixture.cardsDefaults, inbox: false, agendaTitles: false },
    theme: { theme: "dark", mood: "ink", accent: "brand", motion: 0.6, grain: true, motionUser: false, wordsStay: "briefly", textSize: "100" },
  };

  it("reads the settings it uses, strictly", () => {
    expect(parseSettings(settings)).toEqual({
      brain: { url: "ws://127.0.0.1:8001/companion", clientId: "nick-pc", clientName: "NICK-PC" },
      avatar: { lookatCursor: true, clicks: true, hiddenFromCapture: true, vrmPath: null },
      hotkeys: { prompt: "Ctrl+Alt+F", arrange: "Ctrl+Alt+A", park: "Ctrl+Alt+H", ptt: "Ctrl+Alt+V" },
      audio: { muted: false, inputDevice: null, ttsVoice: "bm_george", readTyped: false },
      firstRun: { at: "discord", later: true },
      diagnostics: { foregroundLog: false },
      updates: { look: true, onQuit: true },
      theme: { theme: "dark", mood: "ink", accent: "brand", motion: 0.6, grain: true, motionUser: false, wordsStay: "briefly", textSize: "100" },
      wallpaper: { on: true, scene: "study", offer: false, moments: "all", visitor: true },
      quiet: { withWindows: true },
      tour: { spoken: true, offered: false },
      cinema: { line: 460, disk: null },
      widgetLayout: { desk: { x: 40, y: 12.5, scale: 1.25 } },
      cards: { clock: true, weather: true, desk: true, agenda: true, inbox: false, bells: false, omen: false, tyria: false, deskWords: true, agendaTitles: false, inboxSubjects: true, bellWords: true, open: [], drawings: true, spread: true },
    });
    for (const name of Object.keys(fixture.cardsDefaults)) {
      for (const bad of [undefined, "yes", 1]) expect(parseSettings({ ...settings, cards: { ...fixture.cardsDefaults, [name]: bad } }), name).toBeNull();
    }
    expect(parseSettings({ ...settings, cards: undefined })).toBeNull();
    expect(parseSettings({ ...settings, cards: { ...fixture.cardsDefaults, open: ["desk", "clock"] } })?.cards.open).toEqual(["desk", "clock"]);
    expect(parseSettings({ ...settings, cards: { ...fixture.cardsDefaults, open: ["desk", 1] } })).toBeNull();
    expect(parseSettings({ ...settings, tour: { spoken: false, offered: true } })?.tour).toEqual({ spoken: false, offered: true });
    for (const tour of [undefined, {}, { spoken: true }, { offered: false }, { spoken: "yes", offered: false }, { spoken: true, offered: 1 }]) {
      expect(parseSettings({ ...settings, tour }), JSON.stringify(tour)).toBeNull();
    }
    for (const cinema of [undefined, {}, { line: 1 }, { line: "1", disk: null }, { line: null, disk: -1 }]) expect(parseSettings({ ...settings, cinema }), JSON.stringify(cinema)).toBeNull();
    expect(parseSettings({ ...settings, firstRun: { at: null, later: false } })?.firstRun).toEqual({ at: null, later: false });
    for (const firstRun of [undefined, {}, { at: 3, later: false }, { at: null }, { at: null, later: "no" }]) expect(parseSettings({ ...settings, firstRun })).toBeNull();
    const { prompt: _p, ...noPrompt } = settings.hotkeys;
    expect(parseSettings({ ...settings, hotkeys: noPrompt })).toBeNull();
    const { ptt: _t, ...noPtt } = settings.hotkeys;
    expect(parseSettings({ ...settings, hotkeys: noPtt })).toBeNull();
    expect(parseSettings({ ...settings, hotkeys: { ...settings.hotkeys, ptt: null } })).toBeNull();
    expect(parseSettings({ ...settings, hotkeys: { ...settings.hotkeys, prompt: 7 } })).toBeNull();
    expect(parseSettings({ ...settings, avatar: { ...settings.avatar, vrmPath: "D:/m/fritz.vrm" } })?.avatar.vrmPath)
      .toBe("D:/m/fritz.vrm");
    expect(parseSettings(null)).toBeNull();
    expect(parseSettings({ ...settings, avatar: { ...settings.avatar, lookatCursor: "yes" } })).toBeNull();
    expect(parseSettings({ ...settings, avatar: { ...settings.avatar, clicks: false } })?.avatar.clicks).toBe(false);
    expect(parseSettings({ ...settings, avatar: { ...settings.avatar, clicks: "yes" } })).toBeNull();
    for (const hiddenFromCapture of [undefined, "yes", 1]) expect(parseSettings({ ...settings, avatar: { ...settings.avatar, hiddenFromCapture } })).toBeNull();
    const { clicks: _c, ...noClicks } = settings.avatar;
    expect(parseSettings({ ...settings, avatar: noClicks })).toBeNull();
    expect(parseSettings({ ...settings, avatar: { ...settings.avatar, vrmPath: 3 } })).toBeNull();
    expect(parseSettings({ ...settings, hotkeys: { ...settings.hotkeys, park: null } })).toBeNull();
    expect(parseSettings({ ...settings, diagnostics: {} })).toBeNull();
    const other = { on: false, scene: "quiet", offer: true, moments: "still", visitor: false };
    expect(parseSettings({ ...settings, wallpaper: other })?.wallpaper).toEqual(other);
    for (const [name, bads] of Object.entries({ on: ["yes"], scene: ["attic"], offer: [1], moments: ["some", true], visitor: ["no"] })) {
      for (const bad of [undefined, ...bads]) expect(parseSettings({ ...settings, wallpaper: { ...other, [name]: bad } }), `${name}: ${bad}`).toBeNull();
    }
    expect(parseSettings({ ...settings, quiet: { withWindows: false } })?.quiet).toEqual({ withWindows: false });
    for (const quiet of [undefined, {}, { withWindows: "yes" }]) expect(parseSettings({ ...settings, quiet })).toBeNull();
    expect(parseSettings({ ...settings, updates: { look: false, onQuit: false } })?.updates).toEqual({ look: false, onQuit: false });
    for (const updates of [undefined, {}, { look: true }, { onQuit: true }, { look: "yes", onQuit: true }, { look: true, onQuit: 1 }]) expect(parseSettings({ ...settings, updates })).toBeNull();
    const { wallpaper: _w, ...noWallpaper } = settings;
    expect(parseSettings(noWallpaper)).toBeNull();
    // The widgets' places: as the scene reads them, a bad one left out.
    const { widgetLayout: _l, ...noLayout } = settings;
    expect(parseSettings(noLayout)).toBeNull();
    for (const bad of [null, [], "here"]) expect(parseSettings({ ...settings, widgetLayout: bad }), String(bad)).toBeNull();
    expect(parseSettings({ ...settings, widgetLayout: {} })?.widgetLayout).toEqual({});
    expect(parseSettings({
      ...settings,
      widgetLayout: { clock: { x: "3", y: 3, scale: 1 }, weather: { x: 5, y: 6, scale: 2 }, dock: { x: 1, y: 1, scale: 1 } },
    })?.widgetLayout).toEqual({ weather: { x: 5, y: 6, scale: 2 } });
    expect(parseSettings({ ...settings, audio: { ...settings.audio, muted: true } })?.audio.muted).toBe(true);
    expect(parseSettings({ ...settings, audio: { ...settings.audio, muted: "yes" } })).toBeNull();
    const chosen = { muted: false, inputDevice: "Microphone (USB)", ttsVoice: "af_heart", readTyped: true };
    expect(parseSettings({ ...settings, audio: { ...settings.audio, ...chosen } })?.audio).toEqual(chosen);
    for (const bad of [{ inputDevice: 3 }, { inputDevice: undefined }, { ttsVoice: null }, { readTyped: 1 }, { readTyped: undefined }]) {
      expect(parseSettings({ ...settings, audio: { ...settings.audio, ...bad } }), JSON.stringify(bad)).toBeNull();
    }
    const { muted: _m, ...noMuted } = settings.audio;
    expect(parseSettings({ ...settings, audio: noMuted })).toBeNull();
    const { audio: _a, ...noAudio } = settings;
    expect(parseSettings(noAudio)).toBeNull();
    expect(parseSettings({ ...settings, theme: { ...settings.theme, mood: 1 } })).toBeNull();
    expect(parseSettings({ ...settings, theme: { ...settings.theme, mood: "violet" } })).toBeNull();
    const { avatar: _, ...noAvatar } = settings;
    expect(parseSettings(noAvatar)).toBeNull();
    expect(parseSettings({ ...settings, brain: { ...settings.brain, url: null } })).toBeNull();
    const { brain: __, ...noBrain } = settings;
    expect(parseSettings(noBrain)).toBeNull();
  });

  it("reads the model's report strictly", () => {
    expect(Object.keys(info).sort()).toEqual(fixture.modelInfoKeys);
    expect(parseModelInfo(info)).toEqual(info);
    expect(parseModelInfo({ ...info, bytes: null })).toEqual({ ...info, bytes: null });
    expect(parseModelInfo({ ...info, from: "elsewhere" })).toBeNull();
    expect(parseModelInfo({ ...info, bytes: -1 })).toBeNull();
    expect(parseModelInfo({ ...info, found: "yes" })).toBeNull();
    expect(parseModelInfo([info])).toBeNull();
    expect(parseModelInfo({ ...info, wearing: null })).toEqual({ ...info, wearing: null });
    expect(parseModelInfo({ ...info, wearing: "a hat" })).toBeNull();
    for (const wearing of fixture.wearings) expect(parseModelInfo({ ...info, wearing })).toEqual({ ...info, wearing });
    expect(parseModelInfo({ ...info, loadError: 3 })).toBeNull();
    expect(parseModelInfo({ ...info, changed: true })).toEqual({ ...info, changed: true });
    const { changed: _, ...unsaid } = info;
    expect(parseModelInfo(unsaid)).toBeNull();
  });
});

describe("what the control window says", () => {
  it("where he is", () => {
    const wait = "Waiting for Fritz…";
    expect(standing(null)).toEqual({ line: wait, offerShow: false, arrangeWaits: wait, tourWaits: wait });
    const shown: AvatarStatus = { ...status("arranging"), mode: "locked", canArrange: true };
    expect(standing(shown)).toEqual({ line: "He's on your desktop.", offerShow: false, arrangeWaits: null, tourWaits: null });
    expect(standing({ ...shown, canArrange: false }).arrangeWaits).toBe("In a moment: he's still getting ready.");
    const parked = standing(status("parked"));
    expect(parked.offerShow).toBe(true);
    expect(parked.arrangeWaits).toBe("Show him first: he's out of sight.");
    expect(parked.line).toContain("out of sight");
    // Hidden, a tour shows him, and hides him again after.
    expect(parked.tourWaits).toBeNull();
    expect(standing({ ...status("parked"), mode: "arrange" }).tourWaits).toBe("Show him first, then press Esc: you were arranging him.");
    const closed = standing(status("closed"));
    expect(closed.offerShow).toBe(true);
    expect(closed.line).toContain("closed");
    const shut = "Show him first: his window is closed.";
    expect([closed.arrangeWaits, closed.tourWaits]).toEqual([shut, shut]);
    const closing = standing(status("watchdog"));
    expect(closing.offerShow).toBe(true);
    expect(closing.tourWaits).toBe(shut);
    // Closed on him: why, for as long as there is no other.
    const why = status("watchdog").error;
    expect(why).toContain("didn't start");
    expect([closing.line, standing({ ...status("closed"), error: why }).line]).toEqual([why, why]);
    // Locked in place for not answering, he is there all the same.
    const lost = { ...shown, error: "Fritz stopped responding." };
    expect(standing(lost)).toEqual({ ...standing(shown), line: "Fritz stopped responding." });
    expect(standing({ ...lost, parked: true }).line).toContain("out of sight");
    expect(standing({ ...shown, open: false }).tourWaits).toBe(shut);
    expect(standing({ ...shown, phase: "closed" }).tourWaits).toBe(shut);
    const arranging = standing(status("arranging"));
    expect(arranging.arrangeWaits).toBe("You're arranging him now: press Esc when he's where you want him.");
    expect(arranging.offerShow).toBe(false);
    expect(arranging.line).toContain("Esc");
    expect(arranging.tourWaits).toBe("Press Esc first: you're arranging him.");
  });

  it("when he is on screen for a tour asked for at the first run's end", () => {
    const shown: AvatarStatus = { ...status("arranging"), mode: "locked" };
    expect(onScreenForTour(shown)).toBe(true);
    expect(onScreenForTour({ ...shown, phase: "shown" })).toBe(true);
    expect(onScreenForTour(null)).toBe(false);
    for (const not of [status("parked"), status("arranging"), status("visiting"), status("closed"), status("watchdog"), { ...shown, phase: "starting" as const }, { ...shown, open: false }]) {
      expect(onScreenForTour(not), JSON.stringify([not.phase, not.parked, not.mode, not.visit])).toBe(false);
    }
  });

  it("offers the tour in the panel's own words, and says where it lives", () => {
    const panel = readFileSync(fileURLToPath(new URL("../tour/Panel.tsx", import.meta.url)), "utf8");
    expect(panel).toContain(`export const SOUND_LABEL = "${SPOKEN_LABEL}";`);
    expect(TOUR_ASK).toBe("Would you like a short tour of what he can do?");
    expect(TOUR_LATER).toContain("Settings › Fritz › Give a tour");
  });

  it("whether his voice is here, and a fetch's progress", () => {
    const none: VoiceStatus = { installed: false, missing: ["a", "b", "c"], fetching: null, failed: null, size: 121_758_895 };
    expect(voiceLine(null)).toBe("Not known yet.");
    expect(voiceLine(none)).toBe(
      "Not here yet. Fetching it takes about 121.8 MB from GitHub and PyPI, once, and every file is checked before it is kept.",
    );
    expect(voiceLine({ ...none, missing: ["onnxruntime.dll"] })).toMatch(/^Not here yet \(onnxruntime\.dll is missing\)\. /);
    expect(voiceLine({ ...none, missing: ["a.dll", "b.exe"] })).toMatch(/^Not here yet \(a\.dll and b\.exe are missing\)\. /);
    expect(voiceLine({ ...none, installed: true, missing: [] })).toBe("Here. He speaks his answers to what you ask him aloud.");
    expect(voiceLine({ ...none, fetching: { file: "", got: 0, of: 0 } })).toBe("Looking at what is here already…");
    expect(voiceLine({ ...none, fetching: { file: "kokoro-v1.0.int8.onnx", got: 41_200_000, of: 121_758_895 } })).toBe(
      "Fetching kokoro-v1.0.int8.onnx: 41.2 MB of 121.8 MB.",
    );
    // A fetch under way says so even over what is there.
    expect(voiceLine({ ...none, installed: true, fetching: { file: "x", got: 2_351, of: 2_351 } })).toBe("Fetching x: 2.4 KB of 2.4 KB.");
    const { deaf, fetching, failed, hears } = fixture.hearingStatusSamples;
    expect(hearingLine(null)).toBe("Not known yet.");
    expect(hearingLine(deaf)).toMatch(/^Not here yet, so you type to him\. Fetching it takes about 535\.1 MB from PyPI and Hugging Face, once, /);
    expect(hearingLine(failed)).toMatch(/ about 483\.5 MB /);
    expect(hearingLine(fetching)).toBe("Fetching model.bin: 51.5 MB of 535.1 MB.");
    expect(hearingLine(hears)).toMatch(/^Here\. /);
    expect(hearingLine({ ...failed, size: 0 })).toMatch(/^Not here yet, so you type to him\. It is fetched already, and has only to be unpacked\. Then /);
    expect(bytesLine(99_999)).toBe("100.0 KB");
    expect(bytesLine(100_000)).toBe("0.1 MB");
    expect(bytesLine(0)).toBe("0.0 KB");
  });

  it("which model he wears", () => {
    expect(megabytes(12_582_912)).toBe("12.0 MB");
    const ok = modelLines(info);
    expect(ok.tone).toBe("ok");
    expect(ok.detail).toContain("12.0 MB");
    expect(modelLines({ ...info, found: false, bytes: null }).tone).toBe("quiet");
    expect(modelLines({ ...info, found: false, bytes: null }).detail).not.toContain(info.path);
    const missing = modelLines({ ...info, from: "setting", found: false, bytes: null });
    expect(missing.tone).toBe("warn");
    expect(missing.title).toBe("Your model isn't where you chose it");
    expect(missing.detail).toMatch(/ Choose it again, or take it off\.$/);
    const big = { ...info, bytes: 300 * 1024 * 1024, tooBig: true, wearing: "fritz", loadError: "it is larger" } as const;
    expect(modelLines(big).tone).toBe("warn");
    expect(modelLines(big).detail).toBe(`${info.path} is 300.0 MB, more than he can load. He wears his own body.`);
    expect(modelLines({ ...big, wearing: "placeholder" }).detail)
      .toBe(`${info.path} is 300.0 MB, more than he can load. His own body didn't load either, so he wears the placeholder.`);
    expect(modelLines({ ...big, wearing: null }).detail, "before its first load").toBe(`${info.path} is 300.0 MB, more than he can load.`);
    expect(modelLines(null).tone).toBe("quiet");
    // There, but the page couldn't use it: never "Your model".
    const failed = modelLines({ ...info, wearing: "fritz", loadError: "That file has no VRM in it." });
    expect(failed.tone).toBe("warn");
    expect(failed.title).toBe("Your model didn't load");
    expect(failed.detail).toBe(`${info.path}: That file has no VRM in it. He wears his own body.`);
    expect(modelLines({ ...info, wearing: "fritz", loadError: null }).tone).toBe("warn");
    // Nor his own body, so the placeholder it is.
    expect(modelLines({ ...info, wearing: "placeholder", loadError: "no VRM." }).detail)
      .toBe(`${info.path}: no VRM. His own body didn't load either, so he wears the placeholder.`);
    // Before the page's first load, the file is what there is to go on.
    expect(modelLines({ ...info, wearing: null }).tone).toBe("ok");
  });

  it("his own body, when there's no model of the owner's", () => {
    const own = { ...info, found: false, bytes: null, wearing: "fritz" } as const;
    expect(modelLines(own)).toEqual({
      title: "His own body",
      detail: "You can dress him in a model of yours instead.",
      tone: "ok",
    });
    // Pointed at a file that isn't there: that's worth a word.
    expect(modelLines({ ...own, from: "setting" }).detail).toBe(`There is nothing at ${info.path}. He wears his own body. Choose it again, or take it off.`);
    expect(modelLines({ ...own, from: "setting", wearing: null }).detail).toBe(`There is nothing at ${info.path}. Choose it again, or take it off.`);
    // His own body is no use either: never called "His own body", and why.
    const broken = { ...own, wearing: "placeholder", loadError: "/fritz.vrm: 404" } as const;
    expect(modelLines(broken)).toEqual({
      title: "His own body didn't load",
      detail: "He wears the placeholder until it's loaded again (/fritz.vrm: 404).",
      tone: "warn",
    });
    expect(modelLines({ ...broken, from: "setting" }).detail).toBe(
      `There is nothing at ${info.path}. His own body didn't load either (/fritz.vrm: 404), so he wears the placeholder. Choose it again, or take it off.`,
    );
    // With no reason given, or one that was of a file since taken away.
    for (const was of [{ loadError: null }, { changed: true }]) {
      expect(modelLines({ ...broken, ...was }).detail).toBe("He wears the placeholder until it's loaded again.");
    }
    // Before the page's first load nothing is claimed as worn.
    expect(modelLines({ ...own, wearing: null }).tone).toBe("quiet");
  });

  it("a file that isn't the one he loaded", () => {
    // Dropped in where there was none, or in place of a broken one: not
    // tried yet, so never "didn't load", and an old error never shown.
    for (const wearing of ["fritz", "placeholder", "export"] as const) {
      const fresh = modelLines({ ...info, wearing, changed: true });
      expect(fresh.title).toBe("A new model is here");
      expect(fresh.tone).toBe("quiet");
      expect(fresh.detail).toBe(`${info.path} (12.0 MB). Load it again to wear it.`);
    }
    // The export he wears taken away: he still wears it, until a load.
    const gone = modelLines({ ...info, found: false, bytes: null, changed: true });
    expect(gone.tone).toBe("warn");
    expect(gone.title).toBe("Your model isn't there any more");
    expect(gone.detail).toBe(`Nothing is at ${info.path} now. He keeps wearing it until it's loaded again, then his own body.`);
    // His own body he wears, and nothing there now: as ever.
    const none = { ...info, found: false, bytes: null, wearing: "fritz", changed: true } as const;
    expect(modelLines(none)).toEqual(modelLines({ ...none, changed: false }));
    // A new file too large: it is too large, whatever he wears now.
    const big = modelLines({ ...info, bytes: 300 * 1024 * 1024, tooBig: true, changed: true });
    expect(big.title).toBe("Your model is too large to load");
    expect(big.detail).toBe(`${info.path} is 300.0 MB, more than he can load.`);
  });
});

describe("what Give a tour's row says (plan 22, R30)", () => {
  const study = fixture.tourLeftSample.left.step;

  it("is what a tour is, or what one waits for", () => {
    expect(tourRow(null, null)).toEqual({ desc: TOUR_DESC, carryOn: null });
    expect(tourRow(null, "Show him first.")).toEqual({ desc: "Show him first.", carryOn: null });
  });

  it("says why the last one stopped, and offers to carry on from its step", () => {
    expect(tourRow({ why: "reminder", step: study }, null)).toEqual({
      desc: "The tour stopped for a reminder. Carry on from The study?",
      carryOn: "The study",
    });
    // Stopped so he could be arranged: that comes first.
    expect(tourRow({ why: "arrange", step: study }, "Press Esc first: you're arranging him.")).toEqual({
      desc: "The tour stopped so you could arrange him. Press Esc first: you're arranging him.",
      carryOn: "The study",
    });
    // On its first step there is nothing to carry on: it is given anew.
    expect(tourRow({ why: "turn", step: 0 }, null)).toEqual({ desc: `The tour stopped so he could answer you. ${TOUR_DESC}`, carryOn: null });
  });

  /** Only what is known: a key stops it as it is pressed, whether or not he
   * can listen or the prompt opens, and the lock screen stops it as a
   * fullscreen app does. Only Stop is the person stopping it. */
  it("says each reason as the shell has it", () => {
    expect(TOUR_STOPPED).toEqual({
      panel: "You stopped the tour.",
      turn: "The tour stopped so he could answer you.",
      reminder: "The tour stopped for a reminder.",
      pushToTalk: "The tour stopped as you pressed push-to-talk.",
      summon: "The tour stopped as you called on him.",
      park: "The tour stopped as you hid him.",
      hide: "The tour stopped as you hid him.",
      arrange: "The tour stopped so you could arrange him.",
      fullscreen: "The tour stopped for a fullscreen app or the lock screen.",
      window: "The tour stopped as his window closed.",
    });
  });
});

/** Plan 22, R1: Settings › Appearance's switch says the same. */
describe("how long he has been here (plan 28, F20)", () => {
  const at = (...d: [number, number, number, number]) => new Date(...d);

  it("goes by the calendar, not by hours", () => {
    const first = at(2026, 10, 14, 23);
    expect(serviceLine(first, at(2026, 10, 14, 23))).toEqual({
      since: "In your service since November 14, 2026", days: "Today is his first day on this PC.",
    });
    expect(serviceLine(first, at(2026, 10, 15, 0))!.days).toBe("One day on this PC.");
    // Over the end of summer time or its start, a day is still a day.
    expect(serviceLine(at(2026, 2, 1, 1), at(2026, 2, 31, 0))!.days).toBe("30 days on this PC.");
    expect(serviceLine(first, at(2027, 10, 14, 1))!.days).toBe("365 days on this PC.");
  });

  it("says nothing of a day that hasn't come", () => {
    expect(serviceLine(at(2026, 10, 15, 0), at(2026, 10, 14, 23))).toBeNull();
  });
});

describe("what the first run says of his study", () => {
  it("that it takes the wallpaper's place, where it is, and how to keep either", () => {
    expect([STUDY_ON, STUDY_OFF, STUDY_ABOUT, STUDY_DESC, STUDY_OFF_DESC]).toEqual([
      "His study sits behind your icons, in place of your wallpaper",
      "Your wallpaper stays behind your icons",
      "His study can sit behind your icons, in place of your wallpaper",
      "On every monitor: a library at your own hour, a quieter scene, or an orrery. Settings › Appearance has all three, and can change it later.",
      "His study is off. Settings › Appearance can bring it back.",
    ]);
    expect([STUDY_CHOICE, STUDY_KEEP, STUDY_MINE]).toEqual(["His study or your wallpaper", "Keep his study", "Keep my wallpaper"]);
  });
});

describe("what the control window says of his brain", () => {
  const URL = "ws://127.0.0.1:8001/companion";
  const shown = { ...status("arranging"), mode: "locked" as const };
  const link = (name: keyof typeof fixture.companionStatusSamples, more: Partial<LinkStatus> = {}): LinkStatus => {
    const s = parseCompanionStatus(fixture.companionStatusSamples[name]);
    if (!s) throw new Error(`the fixture's ${name} sample isn't a link`);
    return { ...s, ...more };
  };

  it("asks for the access code first", () => {
    for (const s of [null, link("online"), link("refused")]) {
      const l = connectionLines(s, shown, false, URL);
      expect(l.title).toBe("He needs his brain's access code");
      expect(l.detail).toBe("Paste it above, then press Connect.");
      expect(l.tone).toBe("warn");
    }
  });

  it("says every link state in the words the tray has for it (plan 22, R4)", () => {
    // The fixture's table, which cargo reads against tray.rs's link_title.
    expect(fixture.linkTitleSamples.length).toBeGreaterThan(15);
    for (const row of fixture.linkTitleSamples) {
      const s = link("offline", { link: row.link as LinkStatus["link"], reason: row.reason as LinkStatus["reason"], host: row.host as HostWord | null, retryIn: null });
      // The shell has a token for the brain it runs.
      const tokenPresent = row.link !== "unconfigured" || row.host !== null;
      expect(connectionLines(s, { ...shown, open: row.open }, tokenPresent, URL).title, JSON.stringify(row)).toBe(row.title);
    }
  });

  it("says the brain Fritz runs first while it isn't running, as Settings › Brain heads it (plan 22, R4)", () => {
    for (const h of HOST_WORDS) {
      for (const name of ["offline", "connecting", "online", "refused"] as const) {
        expect(connectionLines(link(name, { host: h }), shown, true, URL), `${h} ${name}`).toEqual(hostWords(h));
      }
      // Settings › Brain's own heading for that state has the same title.
      const running = parseBrainHost(fixture.brainHostSamples.running);
      if (!running) throw new Error("the fixture's running sample");
      expect(hostLines({ ...running, hosted: true, state: h, why: null, retryIn: 3 })?.title, h).toBe(HOST_TITLES[h]);
    }
    expect(HOST_TITLES).toEqual({
      starting: "His brain is starting…",
      stopping: "His brain is stopping…",
      waiting: "His brain stopped",
      failed: "His brain isn't running",
    });
    // The shell's words, as companion.rs's Host serialises them.
    expect([...HOST_WORDS]).toEqual(fixture.hostWords);
    expect(hostWords("failed").tone).toBe("bad");
    expect(hostWords("waiting").tone).toBe("warn");
    expect(hostWords("starting").tone).toBe("quiet");
    expect(connectionLines(link("offline"), shown, true, URL).title).toBe("Can't reach his brain");
  });

  it("waits to hear before saying anything", () => {
    expect(connectionLines(link("online"), shown, null, URL).tone).toBe("quiet");
    expect(connectionLines(null, shown, true, URL).title).toContain("Asking");
  });

  it("says his window is closed, since his page holds the connection", () => {
    for (const s of [status("closed"), status("watchdog")]) {
      const l = connectionLines(link("online"), s, true, URL);
      expect(l.title).toBe("His window is closed");
      expect(l.detail).toBe(s.error ?? "Show him and he'll connect to his brain.");
      expect(l.tone).toBe("quiet");
    }
    // Not yet known: what the page last said stands.
    expect(connectionLines(link("online"), null, true, URL).title).toBe("Connected");
  });

  it("connecting, and connected", () => {
    for (const s of [link("connecting"), link("unconfigured")]) {
      expect(connectionLines(s, shown, true, URL)).toEqual({ title: "Connecting…", detail: `To his brain at ${URL}.`, tone: "quiet" });
    }
    expect(connectionLines(link("online"), shown, true, URL)).toEqual({ title: "Connected", detail: `To his brain at ${URL}.`, tone: "ok" });
  });

  it("while he tries again: why, and when", () => {
    const unreachable = connectionLines(link("offline"), shown, true, URL);
    expect(unreachable.title).toBe("Can't reach his brain");
    expect(unreachable.detail).toBe(`Nothing answers at ${URL}: is the brain running, and set to let desks in? Advanced, below, says what lets them in. Trying again in 4 s.`);
    // The brain Fritz runs is set by him: there is nothing to look up.
    expect(connectionLines(link("offline"), shown, true, URL, true).detail).toBe(`Nothing answers at ${URL}. Trying again in 4 s.`);
    expect(unreachable.tone).toBe("warn");
    expect(connectionLines(link("offline", { retryIn: null }), shown, true, URL).detail).toContain("Trying again now.");
    const full = connectionLines(link("offline", { reason: "full", retryIn: 30 }), shown, true, URL);
    expect(full.title).toContain("all the desks");
    expect(full.detail).toBe("As many as it takes are connected to it already: Advanced, below, says what sets how many. Trying again in 30 s.");
    expect(connectionLines(link("offline", { reason: "full", retryIn: 30 }), shown, true, URL, true).detail).toBe(
      "As many as it takes are connected to it already. Trying again in 30 s.",
    );
    const quiet = connectionLines(link("offline", { reason: "quiet", retryIn: 1 }), shown, true, URL);
    expect(quiet.title).toBe("His brain stopped answering");
    expect(quiet.tone).toBe("warn");
  });

  it("each refusal, and what to do about it", () => {
    const token = connectionLines(link("refused"), shown, true, URL);
    expect(token.title).toBe("His brain refused the access code");
    expect(token.detail).toContain("COMPANION_TOKEN");
    expect(token.tone).toBe("bad");
    const version = connectionLines(link("refused", { reason: "version" }), shown, true, URL);
    expect(version.title).toBe("His brain speaks another version");
    expect(version.tone).toBe("bad");
    const hello = connectionLines(link("refused", { reason: "hello" }), shown, true, URL);
    expect(hello.title).toBe("His brain couldn't read his hello");
    expect(hello.detail).toContain("log");
    expect(hello.tone).toBe("bad");
  });

  it("who he is to the brain, while online", () => {
    expect(identityLine(link("online"))).toBe("desktop-nick-pc, talking with Nick, in the thread desktop-nick-pc#desktop.");
    expect(identityLine(link("online", { displayName: null, threadId: null }))).toBe("desktop-nick-pc.");
    expect(identityLine(link("offline"))).toBeNull();
    expect(identityLine(link("online", { identity: null }))).toBeNull();
    expect(identityLine(null)).toBeNull();
  });

  it("whether the brain is on this PC", () => {
    for (const url of [URL, "ws://localhost:8001/companion", "WSS://LOCALHOST/x", "ws://[::1]:8001/companion",
      "ws://127.255.0.9:1/x", "ws://fritz.localhost/x"]) {
      expect(onThisPc(url), url).toBe(true);
    }
    for (const url of ["ws://10.0.0.5:8001/companion", "wss://brain.example/companion", "ws://128.0.0.1/x",
      "ws://localhost.example/x", "ws://127.0.0.1.example/x", "not a url", ""]) {
      expect(onThisPc(url), url).toBe(false);
    }
  });
});

describe("what Settings says of clicks on him", () => {
  it("the switch says what is watched, and that no record is kept", () => {
    expect(CLICKS_DESC).toMatch(/^Double-click him to ask him something; right-click him for his menu\. /);
    expect(CLICKS_DESC).toMatch(/A click on his body is his and never reaches the window behind; around him, clicks go through\./);
    expect(CLICKS_DESC).toMatch(/mouse buttons across the desktop/);
    expect(CLICKS_DESC).toMatch(/keeps no record of where you click/);
  });

  it("the mouse hook's line: in and how quick, or out and why, and every time it went quiet and was put back", () => {
    expect(hookLine(null)).toBe("Not known.");
    expect(hookLine(HOOK_OUT)).toBe(`Out: ${fixture.hookOff.hidden}.`);
    expect(hookLine({ ...HOOK_OUT, on: false, why: fixture.hookOff.switch })).toBe(
      "Out: clicks on him are off in Settings.",
    );
    expect(hookLine({ ...HOOK_OUT, why: null })).toBe("Out.");
    expect(hookLine(HOOK_IN)).toBe("In while he or a card that opens is there to click; the slowest answer took 0.04 ms.");
    expect(hookLine({ ...HOOK_IN, slowestMicros: 1234 })).toBe("In while he or a card that opens is there to click; the slowest answer took 1.23 ms.");
    expect(hookLine({ ...HOOK_IN, events: 0, slowestMicros: 0 })).toBe("In while he or a card that opens is there to click.");
    // "In" only while it is in, whatever else it has heard.
    expect(hookLine({ ...HOOK_IN, installed: false, why: "he's hidden" })).toBe("Out: he's hidden.");
    expect(hookLine({ ...HOOK_IN, putBack: 1 })).toMatch(/ It went quiet once while the mouse moved, and Fritz put it back\.$/);
    expect(hookLine({ ...HOOK_IN, putBack: 3 })).toMatch(/ It went quiet 3 times while the mouse moved, and Fritz put it back each time\.$/);
    expect(hookLine({ ...HOOK_OUT, panicked: true })).toBe(
      "Out: he's hidden. It failed, and lets every click through until it goes in again.",
    );
    // Failed while still in: what puts it in again.
    expect(hookLine({ ...HOOK_IN, panicked: true })).toBe(
      "In while he or a card that opens is there to click; the slowest answer took 0.04 ms. It failed, and lets every click through until it is put in again: turn Clicks on him off and on.",
    );
  });
});

describe("what Clicks on him says when it doesn't work (plan 22, R21)", () => {
  it("says so, and what mends it: the hook's own line is under Advanced", () => {
    expect(HOOK_REFUSED).toBe(fixture.hookOff.refused);
    expect(clicksAlert({ ...HOOK_IN, panicked: true })).toBe(
      "This stopped working, so every click goes through him. Turn it off and on again, and it works.",
    );
    expect(clicksAlert({ ...HOOK_OUT, why: HOOK_REFUSED })).toBe(
      "Windows won't let Fritz see clicks just now, so every one goes through him. He keeps trying.",
    );
  });

  it("says nothing while it works, isn't known, or is out for a reason of its own", () => {
    for (const s of [null, HOOK_IN, HOOK_OUT, { ...HOOK_OUT, why: null }, { ...HOOK_OUT, on: false, why: fixture.hookOff.switch },
      // Failed, but out since: it goes in again by itself.
      { ...HOOK_OUT, panicked: true },
      // Turned off since Windows refused it.
      { ...HOOK_OUT, on: false, why: HOOK_REFUSED },
    ]) {
      expect(clicksAlert(s), JSON.stringify(s)).toBeNull();
    }
  });
});

describe("what Settings says of starting with Windows", () => {
  it("what it does, the exe it starts while on, and Task Manager's switch when that has him off", () => {
    expect(AUTOSTART_DOES).toBe("When you sign in to Windows, he starts as he was left, shown or hidden.");
    expect(autostartLine(null)).toBe(AUTOSTART_DOES);
    expect(autostartLine({ state: "off", target: null })).toBe(AUTOSTART_DOES);
    expect(autostartLine({ state: "on", target: "C:\\Fritz\\fritz.exe" })).toBe(`${AUTOSTART_DOES} It starts C:\\Fritz\\fritz.exe.`);
    // A shortcut whose exe couldn't be read: on, with nothing to name.
    expect(autostartLine({ state: "on", target: null })).toBe(AUTOSTART_DOES);
    // Off, its shortcut still there: its exe isn't news.
    expect(autostartLine({ state: "off", target: "C:\\Fritz\\fritz.exe" })).toBe(AUTOSTART_DOES);
    const tm = "Turned off in Task Manager's Startup apps: turn it back on there.";
    expect(autostartLine({ state: "offInTaskManager", target: "C:\\Fritz\\fritz.exe" })).toBe(tm);
    expect(autostartLine({ state: "offInTaskManager", target: null })).toBe(tm);
  });
});

describe("what Settings › Hotkeys says", () => {
  it("each row's line: the refusal, a key not working, or what it does", () => {
    const set = "Ctrl+Alt+K";
    expect(hotkeyLine("prompt", set, set, null)).toEqual({ text: HOTKEY_DOES.prompt, alert: false });
    expect(hotkeyLine("park", set, ` ${set} `, null)).toEqual({ text: HOTKEY_DOES.park, alert: false });
    // Until the shell says what it holds, the key set is taken to work.
    expect(hotkeyLine("arrange", set, undefined, null)).toEqual({ text: HOTKEY_DOES.arrange, alert: false });
    expect(hotkeyLine("prompt", set, null, null)).toEqual({
      text: "Not working: he couldn't have Ctrl+Alt+K (another app may hold it). Pick another.",
      alert: false,
    });
    expect(hotkeyLine("prompt", "Ctrl+Alt+Nope", "Ctrl+Alt+F", null)).toEqual({
      text: "Working on Ctrl+Alt+F: Ctrl+Alt+Nope couldn't be used. Pick another, or press Default.",
      alert: false,
    });
    // The shell's refusal of the key just tried comes first, as an alert,
    // and the row still says if its key isn't working.
    const why = "Ctrl+Alt+A is already Fritz's key to arrange him.";
    for (const active of [set, undefined]) {
      expect(hotkeyLine("prompt", set, active, why)).toEqual({ text: why, alert: true });
    }
    expect(hotkeyLine("prompt", set, null, why)).toEqual({
      text: `${why} Not working: he couldn't have Ctrl+Alt+K (another app may hold it). Pick another.`,
      alert: true,
    });
    expect(hotkeyLine("prompt", set, "Ctrl+Alt+F", why)).toEqual({
      text: `${why} Working on Ctrl+Alt+F: Ctrl+Alt+K couldn't be used. Pick another, or press Default.`,
      alert: true,
    });
    expect(new Set(Object.values(HOTKEY_DOES)).size).toBe(4);
  });

  it("push-to-talk's row, muted: says so, or the shell's refusal alone", () => {
    const set = "Ctrl+Alt+V";
    for (const active of [null, set, undefined]) {
      expect(hotkeyLine("ptt", set, active, null, true)).toEqual({ text: PTT_MUTED_LINE, alert: false });
    }
    const why = "Push-to-talk is muted: unmute it from the tray first.";
    expect(hotkeyLine("ptt", set, null, why, true)).toEqual({ text: why, alert: true });
    expect(hotkeyLine("ptt", set, set, null, false)).toEqual({ text: HOTKEY_DOES.ptt, alert: false });
    // Only push-to-talk's row is muted.
    expect(hotkeyLine("prompt", "Ctrl+Alt+F", "Ctrl+Alt+F", null, true)).toEqual({ text: HOTKEY_DOES.prompt, alert: false });
    // The tray's item by its name (plan 22, R15).
    expect(PTT_MUTED_LINE).toContain("(Microphone off)");
  });

  /** The settings and the shell say Super; the owner's keycap says Win. */
  it("calls the Windows key Win", () => {
    expect(winNamed("Ctrl+Super+P is already Fritz's key to arrange him.")).toBe("Ctrl+Win+P is already Fritz's key to arrange him.");
    expect(winNamed("Super+F9, cmd+K and Command+J")).toBe("Win+F9, Win+K and Win+J");
    expect(winNamed("A Superb key: Super")).toBe("A Superb key: Super");
    expect(hotkeyLine("park", "Ctrl+Super+P", null, null).text).toContain("he couldn't have Ctrl+Win+P (another app");
    expect(hotkeyLine("park", "Ctrl+Super+P", "Super+J", null).text).toBe(
      "Working on Win+J: Ctrl+Win+P couldn't be used. Pick another, or press Default.",
    );
    expect(hotkeyLine("park", "F13", "F13", "Another app already uses Super+F13: pick another.").text)
      .toBe("Another app already uses Win+F13: pick another.");
    expect(orPress("Ctrl+Super+P")).toBe("Or press Ctrl+Win+P.");
  });

  it("offers a key only while it is held", () => {
    expect(orPress("Ctrl+Alt+H")).toBe("Or press Ctrl+Alt+H.");
    expect(orPress(null)).toBe("");
    expect(orPress(undefined)).toBe("");
  });

  /** DivoraVoice's hint is --text-lo at 11 px, below AA on the capture's
   * --surface-2 in every mood (worst in the dark ones); the lift says it
   * in --text-mid, and its keycaps are --text-hi on --surface-3. */
  it("the capture's words and keycaps are AA in every mood", () => {
    const css = readFileSync(fileURLToPath(new URL("../divora/components.css", import.meta.url)), "utf8")
      .replace(/\r\n/g, "\n");
    const rule = (sel: string) => {
      const at = css.indexOf(`\n${sel} {`);
      expect(at, sel).toBeGreaterThan(0);
      return css.slice(at, css.indexOf("}", at));
    };
    expect(rule(".hotkey-capture-hint")).toContain("color: var(--text-mid);");
    expect(rule(".kbd")).toContain("color: var(--text-hi);");
    expect(rule(".kbd")).toContain("background: var(--surface-3);");
    expect(rule(".hotkey-capture")).toContain("background: var(--surface-2);");
    // The ring follows the accent rather than DivoraVoice's violet.
    expect(rule(".hotkey-capture.is-capturing")).toContain("var(--indigo) 20%");
    let loFails = 0;
    for (const [name, selectors] of Object.entries(COMBOS)) {
      const s2 = token("--surface-2", selectors);
      expect(contrast(token("--text-mid", selectors), s2), `hint on ${name}`).toBeGreaterThanOrEqual(4.5);
      expect(contrast(token("--text-hi", selectors), token("--surface-3", selectors)), `keycap on ${name}`)
        .toBeGreaterThanOrEqual(4.5);
      if (contrast(token("--text-lo", selectors), s2) < 4.5) loFails += 1;
    }
    expect(loFails, "--text-lo fails in every mood, which is why it changed").toBe(Object.keys(COMBOS).length);
  });

  /** Each row's line saying what it is for (Layout's say what its sliders
   * and Put back do; its hint, how to use the copy, is its own line):
   * --text-mid on the panel, AA in every mood, where --text-lo was not. */
  it("the rows' lines are AA in every mood", () => {
    const css = readFileSync(fileURLToPath(new URL("./control.css", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
    const at = css.indexOf("\n.row-desc {");
    expect(at).toBeGreaterThan(0);
    expect(css.slice(at, css.indexOf("}", at))).toContain("color: var(--text-mid);");
    let loFails = 0;
    for (const [name, selectors] of Object.entries(COMBOS)) {
      const s1 = token("--surface-1", selectors);
      expect(contrast(token("--text-mid", selectors), s1), `row line on ${name}`).toBeGreaterThanOrEqual(4.5);
      if (contrast(token("--text-lo", selectors), s1) < 4.5) loFails += 1;
    }
    expect(loFails, "--text-lo fails in all but one mood, which is why it changed").toBe(Object.keys(COMBOS).length - 1);
  });

  it("sets a fold's rows in, so what follows it isn't taken for part of it", () => {
    const css = readFileSync(fileURLToPath(new URL("./control.css", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
    expect(css).toMatch(/\n\.fold > \.row \{\n {2}padding-left: calc\(var\(--s4\) \+ var\(--s6\)\);/);
  });

  /** Large text leaves a page as much less room (plan 22, R34): what
   * wraps, and what goes to a reader alone, in a block after every rule it
   * outweighs. jsdom lays nothing out: seen in a browser at 338 to 769
   * pixels across. */
  it("wraps its rows, and leaves the first run its numbers, with little room", () => {
    const css = readFileSync(fileURLToPath(new URL("./control.css", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
    const at = css.indexOf("@media (max-width: 720px) {");
    expect(at).toBeGreaterThan(css.lastIndexOf("\n.layout-slider"));
    // The last block but the title bar's, for less room still.
    const least = css.indexOf("@media (max-width: 620px) {");
    expect(least).toBeGreaterThan(at);
    expect(css.slice(least)).toMatch(/^@media \(max-width: 620px\) \{\n {2}\.titlebar h1 \{[^}]*clip-path: inset\(50%\);\n {2}\}\n\}\n$/);
    const little = css.slice(at, css.lastIndexOf("/*", least)).trimEnd().concat("\n");
    expect(little.endsWith("\n}\n") && !little.slice(1).includes("\n@media"), "one block").toBe(true);
    const rule = (sel: string) => {
      const i = little.indexOf(`\n  ${sel} {`);
      expect(i, sel).toBeGreaterThan(0);
      return little.slice(i, little.indexOf("}", i));
    };
    expect(rule(".row")).toContain("flex-wrap: wrap;");
    expect(rule(".row-text")).toContain("flex: 1 1 220px;");
    expect(rule(".row-control")).toMatch(/flex: 0 1 auto;\n\s+max-width: 100%;/);
    expect(rule(".row-line,\n  .seg,\n  .layout-slider")).toContain("flex-wrap: wrap;");
    expect(rule(".row-control .field")).toContain("max-width: 100%;");
    expect(rule(".secret")).toContain("max-width: 100%;");
    expect(rule(".secret .field")).toContain("min-width: 0;");
    expect(rule(".titlebar h1,\n  .titlebar .titlebar-local")).toMatch(/min-width: 0;\n\s+overflow: hidden;/);
    expect(rule(".titlebar-buttons")).toContain("flex: none;");
    expect(rule(".wizard-rail")).toContain("width: 56px;");
    expect(css.slice(css.indexOf("\n.wizard-rail {"), css.indexOf("}", css.indexOf("\n.wizard-rail {")))).toContain("overflow-y: auto;");
    expect(rule(".wizard-name")).toContain("clip-path: inset(50%);");
    expect(little, "read out still").not.toContain("display: none");
    expect(readFileSync(fileURLToPath(new URL("./Wizard.tsx", import.meta.url)), "utf8")).toContain('<span class="wizard-name">{STEP_TITLES[props.step]}</span>');
  });

  it("has what Layout says to a reader alone lie in the editor, never far down a page that would scroll to it", () => {
    const css = readFileSync(fileURLToPath(new URL("./control.css", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
    const rule = (sel: string) => css.slice(css.indexOf(`\n${sel} {`), css.indexOf("}", css.indexOf(`\n${sel} {`)));
    expect(rule(".layout-told")).toMatch(/position: absolute;[\s\S]*clip-path: inset\(50%\);/);
    expect(rule(".layout-editor")).toContain("position: relative;");
    expect(rule(".layout-over"), "its line kept with nothing to say").toContain("min-height: 1lh;");
    // Over every chip (they go to six), and never in the pointer's way.
    expect(rule(".layout-line")).toMatch(/z-index: 9;[\s\S]*pointer-events: none;/);
    // The mark outweighs the chosen chip's border, which stays as wide.
    expect(css.indexOf("\n.layout-chip.over {")).toBeGreaterThan(css.indexOf("\n.layout-chip.chosen {"));
  });

  it("keeps the lines of what he says of a Guild Wars 2 key", () => {
    const css = readFileSync(fileURLToPath(new URL("./control.css", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
    expect(css).toContain("\n.gw2-rows .row-desc {\n  white-space: pre-line;\n}");
  });

  /** The first run's words: its step line in --text-mid (not the
   * eyebrow's --text-lo) on the page, the rail in --text-mid on
   * --surface-1, and the numbers and ticks in the text's colours on
   * --surface-3. */
  it("the first run's words are AA in every mood", () => {
    const css = readFileSync(fileURLToPath(new URL("./control.css", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
    const rule = (sel: string) => {
      const at = css.indexOf(`\n${sel} {`);
      expect(at, sel).toBeGreaterThan(0);
      return css.slice(at, css.indexOf("}", at));
    };
    expect(rule(".wizard-count")).toContain("color: var(--text-mid);");
    expect(rule(".wizard-step")).toContain("color: var(--text-mid);");
    expect(rule(".wizard-num")).toContain("color: var(--text-mid);");
    expect(rule(".wizard-num")).toContain("background: var(--surface-3);");
    expect(rule(".wizard-step.is-done .wizard-num")).toContain("color: var(--text-hi);");
    expect(rule(".wizard-rail")).toContain("background: var(--surface-1);");
    for (const [name, selectors] of Object.entries(COMBOS)) {
      const t = (n: string) => token(n, selectors);
      expect(contrast(t("--text-mid"), t("--bg")), `step line on ${name}`).toBeGreaterThanOrEqual(4.5);
      expect(contrast(t("--text-mid"), t("--surface-1")), `rail on ${name}`).toBeGreaterThanOrEqual(4.5);
      expect(contrast(t("--text-mid"), t("--surface-3")), `number on ${name}`).toBeGreaterThanOrEqual(4.5);
      expect(contrast(t("--text-hi"), t("--surface-3")), `tick on ${name}`).toBeGreaterThanOrEqual(4.5);
    }
  });
});

describe("Guild Wars 2's answer, for Settings › About you", () => {
  it("is the brain's words, whether it's on, and whether a key is held", () => {
    expect(parseGw2Answer({ text: "t", enabled: true, held: true })).toEqual({ text: "t", enabled: true, held: true });
    expect(parseGw2Answer({ text: "t", enabled: false, held: null })).toEqual({ text: "t", enabled: false, held: null });
    for (const bad of [null, "t", [], {}, { text: "t", enabled: true }, { text: 1, enabled: true, held: true },
      { text: "t", enabled: "yes", held: true }, { text: "t", enabled: true, held: "no" }]) {
      expect(parseGw2Answer(bad), JSON.stringify(bad)).toBeNull();
    }
  });
});

/** Plan 22, U1.6 (R19, R24, R35): his own layer over the lifted look. */
describe("the control window's look", () => {
  const read = (rel: string) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8").replace(/\r\n/g, "\n");
  const FRITZ = read("../shared/fritz.css");
  const CONTROL = read("./control.css");
  const LIFTED = read("../divora/components.css");
  const TOUR = read("../tour/panel.css");
  const FORCED = "@media (forced-colors: active) {";
  /** Each rule's selectors and body, comments left out; a rule inside a
   * media block is found too. */
  const rules = (css: string) =>
    [...css.replace(/\/\*[\s\S]*?\*\//g, "").matchAll(/([^{}]+)\{([^{}]*)\}/g)].map((m) => ({
      sels: m[1].split(",").map((x) => x.trim()).filter(Boolean),
      body: m[2],
    }));
  /** The bodies of every rule naming `sel`. */
  const bodyOf = (css: string, sel: string) => {
    const found = rules(css).filter((r) => r.sels.includes(sel)).map((r) => r.body);
    expect(found.length, sel).toBeGreaterThan(0);
    return found.join("\n");
  };
  /** Outside its contrast-theme block, and inside it. */
  const plain = (css: string) => (css.includes(FORCED) ? css.slice(0, css.indexOf(FORCED)) : css);
  const forced = (css: string) => css.slice(css.indexOf(FORCED));
  const RING = "outline: 2px solid var(--text-hi);";
  const SURFACES = ["--bg", "--surface-0", "--surface-1", "--surface-2", "--surface-3", "--surface-4"];

  it("is a layer of his own after the lifted one, which stays as it was lifted", () => {
    const main = read("./main.tsx");
    const order = ['"../divora/tokens.css"', '"../divora/components.css"', '"../shared/fritz.css"', '"./control.css"', '"./motion.css"'].map((f) => main.indexOf(f));
    expect(order.every((at) => at > 0)).toBe(true);
    expect([...order].sort((a, b) => a - b)).toEqual(order);
    // What it overrides is still there, as lifted: the buttons' glow, the
    // faint eyebrow and LOCAL mark, the grain over everything.
    expect(bodyOf(LIFTED, ".btn-primary:focus-visible")).toContain("outline: none;");
    expect(bodyOf(LIFTED, ".eyebrow")).toContain("color: var(--text-lo);");
    expect(bodyOf(LIFTED, ".titlebar-local")).toContain("color: var(--text-dim);");
    expect(bodyOf(LIFTED, "body.grain::after")).toContain("z-index: 100;");
  });

  it("gives every control a focus ring that shows, in a colour that stands out everywhere", () => {
    for (const sel of [".btn", ".icon-btn", ".toggle", ".seg-btn", ".field", ".hotkey-capture", ".rail-item", ".wizard-go", ".goes"]) {
      const body = bodyOf(plain(FRITZ), `${sel}:focus-visible`);
      expect(body, sel).toContain(RING);
      expect(body, sel).toContain("outline-offset: 2px;");
    }
    // What going to a place puts the focus on.
    for (const sel of [".section h2:focus-visible", ".row-title:focus-visible", ".figure-stage:focus-visible", ".unfinished:focus-visible", "input.check:focus-visible", '.layout-slider input[type="range"]:focus-visible']) {
      expect(bodyOf(CONTROL, sel), sel).toContain(RING);
    }
    expect(bodyOf(TOUR, ".tour-buttons button:focus-visible")).toContain(RING);
    expect(bodyOf(TOUR, ".tour-sound input:focus-visible")).toContain(RING);
    // The lifted rules that take the outline away are only the buttons',
    // which the ring for every .btn puts back (it comes later, and weighs
    // the same).
    const taken = rules(LIFTED).filter((r) => /outline:\s*none/.test(r.body)).flatMap((r) => r.sels);
    expect(taken).toEqual([".btn-primary:focus-visible", ".btn-secondary:focus-visible"]);
    // Nothing of his takes an outline away but from what is never a control.
    expect(FRITZ).not.toMatch(/outline:\s*none/);
    const away = rules(CONTROL).filter((r) => /outline:\s*none/.test(r.body)).flatMap((r) => r.sels);
    expect(away).toEqual([".unfinished:focus", ".wizard-title:focus:not(:focus-visible)", ".towns:focus", ".way-in:focus"]);
    for (const [name, selectors] of Object.entries(COMBOS)) {
      for (const s of SURFACES) {
        expect(contrast(token("--text-hi", selectors), token(s, selectors)), `ring on ${s}, ${name}`).toBeGreaterThanOrEqual(9.7);
      }
    }
  });

  it("draws the chosen picture's name on a contrast theme's own colour for it, and keeps its edge under the pointer (plan 28, F17)", () => {
    // Its name has the theme's HighlightText from fritz.css, whose rule for
    // what is under it is weaker than the picture's own.
    const own = CONTROL.indexOf(".pictured .seg-btn.is-on {");
    const theirs = CONTROL.indexOf(`${FORCED}\n  .pictured .seg-btn.is-on {\n    background: Highlight;\n    box-shadow: none;\n  }\n}`);
    expect(own).toBeGreaterThan(0);
    expect(theirs, "after it, being no stronger").toBeGreaterThan(own);
    expect(CONTROL).toContain("\n.pictured .seg-btn:hover:not(:disabled, .is-on) {");
    expect(CONTROL).not.toMatch(/\.pictured \.seg-btn:hover(?!:not\(:disabled, \.is-on\))/);
  });

  it("has the hand on every button, on the tour's panel too, which has no other sheet for it", () => {
    expect(FRITZ).toMatch(/\n\.btn \{\s*cursor: pointer;\s*\}/);
  });

  it("draws a switch that is on, and the chosen segment, in a contrast theme's own colours", () => {
    const f = forced(FRITZ);
    expect(bodyOf(f, ".toggle")).toContain("forced-color-adjust: none;");
    expect(bodyOf(f, ".toggle")).toContain("border-color: CanvasText;");
    expect(bodyOf(f, ".toggle-knob")).toContain("background: CanvasText;");
    for (const sel of [".toggle.is-on", ".toggle.tone-danger.is-on", ".toggle.tone-success.is-on"]) {
      expect(bodyOf(f, sel), sel).toContain("background: Highlight;");
    }
    expect(bodyOf(f, ".toggle.is-on .toggle-knob")).toContain("background: HighlightText;");
    expect(bodyOf(f, ".toggle.is-on:disabled .toggle-knob")).toContain("background: HighlightText;");
    // Given their own colours, their rings would keep the app's, which can
    // be the theme's Canvas: in the theme's own text colour instead.
    for (const sel of [".toggle:focus-visible", ".seg-btn.is-on:focus-visible"]) {
      expect(bodyOf(f, sel), sel).toContain("outline-color: CanvasText;");
    }
    for (const sel of [".seg-btn.is-on", ".seg-btn.is-on.is-accent"]) {
      const body = bodyOf(f, sel);
      expect(body, sel).toContain("forced-color-adjust: none;");
      expect(body, sel).toContain("background: Highlight;");
      expect(body, sel).toContain("color: HighlightText;");
    }
  });

  it("gives controls edges you can find: 3:1 or more on the panel and the track", () => {
    expect(bodyOf(plain(FRITZ), ":root")).toContain("--control-edge: var(--text-lo);");
    for (const sel of [".field", ".toggle", ".hotkey-capture"]) {
      expect(bodyOf(plain(FRITZ), sel), sel).toContain("border-color: var(--control-edge);");
    }
    // Not while it listens for a key, when the accent's edge says so.
    expect(bodyOf(plain(FRITZ), ".hotkey-capture:not(.is-capturing):hover")).toContain("border-color: var(--text-mid);");
    expect(FRITZ).not.toContain("\n.hotkey-capture:hover");
    expect(bodyOf(plain(FRITZ), ".seg-btn.is-on")).toContain("box-shadow: inset 0 0 0 1px var(--control-edge), var(--shadow-1);");
    for (const [name, selectors] of Object.entries(COMBOS)) {
      for (const s of ["--surface-1", "--surface-2"]) {
        expect(contrast(token("--text-lo", selectors), token(s, selectors)), `edge on ${s}, ${name}`).toBeGreaterThanOrEqual(3);
      }
    }
  });

  it("sets the words that orient you at 11 px in --text-mid, which reads wherever they sit", () => {
    for (const sel of [".eyebrow", ".titlebar-local"]) {
      const body = bodyOf(plain(FRITZ), sel);
      expect(body, sel).toContain("font-size: var(--t-xs);");
      expect(body, sel).toContain("color: var(--text-mid);");
    }
    expect(token("--t-xs", [":root"])).toBe("11px");
    for (const [name, selectors] of Object.entries(COMBOS)) {
      for (const s of ["--bg", "--surface-0", "--surface-1"]) {
        expect(contrast(token("--text-mid", selectors), token(s, selectors)), `on ${s}, ${name}`).toBeGreaterThanOrEqual(4.5);
      }
    }
    // Nothing under 11 px in the window's own sheet, but the Layout copy's
    // chips: a small copy of the screen, each card's name in it.
    expect([...CONTROL.matchAll(/font-size:\s*([\d.]+)px/g)].map((m) => Number(m[1])).filter((px) => px < 11)).toEqual([]);
    const micro = rules(CONTROL).filter((r) => r.body.includes("var(--t-micro)")).flatMap((r) => r.sels);
    expect(micro).toEqual([".layout-chip"]);
  });

  it("keeps the faint text colours for edges, never for words, here or on the study scene's cards", () => {
    const FAINT = /(?<![-\w])color:\s*var\(--text-(?:lo|dim)\)/;
    const sheets = filesUnder(fileURLToPath(new URL("..", import.meta.url)), [".css"]) as string[];
    const faint: string[] = [];
    for (const file of sheets) {
      if (file.replace(/\\/g, "/").endsWith("/shared/fritz.css")) continue;
      for (const r of rules(readFileSync(file, "utf8").replace(/\r\n/g, "\n"))) if (FAINT.test(r.body)) faint.push(...r.sels);
    }
    expect(faint.sort()).toEqual([".eyebrow", ".titlebar-local"]);
    for (const sel of faint) {
      // Overridden here, by his own layer, with a colour that reads.
      expect(bodyOf(plain(FRITZ), sel), sel).toMatch(/(?<![-\w])color:\s*var\(--text-(?:mid|hi)\)/);
    }
    expect(FRITZ).not.toMatch(FAINT);
  });

  /** The sections' list (R10): --text-mid on --surface-1, and the one being
   * read in --text-hi on --surface-3, marked by more than its colour. */
  it("draws the sections' list to be read, in every mood and a contrast theme", () => {
    const CSS = CONTROL.slice(0, CONTROL.indexOf("@media (max-width: 899px)"));
    expect(bodyOf(CSS, ".rail")).toContain("background: var(--surface-1);");
    expect(bodyOf(CSS, ".rail-item")).toContain("color: var(--text-mid);");
    expect(bodyOf(CSS, ".rail-name")).toContain("color: var(--text-mid);");
    const now = bodyOf(CSS, ".rail-item[aria-current]");
    expect(now).toContain("color: var(--text-hi);");
    expect(now).toContain("background: var(--surface-3);");
    expect(now).toContain("font-weight: 600;");
    expect(bodyOf(CSS, ".rail-item[aria-current]::before")).toContain("background: var(--text-hi);");
    expect(bodyOf(CONTROL, ".goes")).toContain("text-decoration: underline;");
    for (const [name, selectors] of Object.entries(COMBOS)) {
      const t = (n: string) => token(n, selectors);
      expect(contrast(t("--text-mid"), t("--surface-1")), name).toBeGreaterThanOrEqual(4.5);
      expect(contrast(t("--text-mid"), t("--surface-2")), `hovered, ${name}`).toBeGreaterThanOrEqual(4.5);
      expect(contrast(t("--text-hi"), t("--surface-3")), `read, ${name}`).toBeGreaterThanOrEqual(4.5);
    }
    const contrastTheme = CONTROL.slice(CONTROL.indexOf(FORCED));
    const chosen = bodyOf(contrastTheme, ".rail-item[aria-current]");
    for (const part of ["forced-color-adjust: none;", "color: HighlightText;", "background: Highlight;"]) expect(chosen).toContain(part);
    expect(bodyOf(contrastTheme, ".rail-item[aria-current]:focus-visible")).toContain("outline-color: CanvasText;");
  });

  /** As it opens the list has its names; the narrowest it can be, only the
   * sigils, their names hidden from the eye alone. */
  it("shows the list's names in the window as it opens, and its sigils alone in a narrow one", () => {
    const conf = JSON.parse(read("../../src-tauri/tauri.conf.json"));
    const size = conf.app.windows.find((w: { label: string }) => w.label === "control");
    const narrow = Number(CONTROL.match(/@media \(max-width: (\d+)px\)/)![1]);
    expect(size.width).toBeGreaterThan(narrow);
    expect(size.minWidth).toBeLessThanOrEqual(narrow);
    // The list, the widest column and what is around it all fit.
    const px = (body: string, prop: string) => Number(body.match(new RegExp(`(?<![-\\w])${prop}: (\\d+)px`))![1]);
    expect(px(bodyOf(CONTROL.slice(0, CONTROL.indexOf("@media (max-width")), ".rail"), "width") + px(bodyOf(CONTROL, ".section"), "max-width") + 40).toBeLessThanOrEqual(size.width);
    const small = CONTROL.slice(CONTROL.indexOf("@media (max-width: 899px)"), CONTROL.indexOf(FORCED));
    const hidden = bodyOf(small, ".rail-label");
    expect(hidden).toContain("clip-path: inset(50%);");
    expect(small).not.toMatch(/display:\s*none|visibility:\s*hidden/);
  });

  it("lays the grain beneath the panels, never over words", () => {
    expect(bodyOf(plain(FRITZ), "body.grain::after")).toContain("z-index: 0;");
    const shell = bodyOf(plain(FRITZ), ".shell");
    expect(shell).toContain("position: relative;");
    expect(shell).toContain("z-index: 1;");
    expect(read("./sections/Appearance.tsx")).toContain('desc="A paper texture on this window, beneath its panels, and on the study scene; never over him."');
  });

  it("stops a line that says more at about 65 characters", () => {
    for (const sel of [".section-desc", ".row-desc", ".part-desc", ".wizard-intro"]) {
      expect(bodyOf(CONTROL, sel), sel).toContain("max-width: 65ch;");
    }
  });

  it("draws the native parts for the theme, in the text's own colour; the others' on their panels", () => {
    expect(bodyOf(CONTROL, "html")).toContain("color-scheme: dark;");
    expect(bodyOf(CONTROL, ':root[data-theme="light"]')).toContain("color-scheme: light;");
    expect(bodyOf(CONTROL, '.layout-slider input[type="range"]')).toContain("accent-color: var(--text-hi);");
    expect(bodyOf(CONTROL, "input.check")).toContain("accent-color: var(--text-hi);");
    expect(bodyOf(TOUR, ".tour")).toContain("color-scheme: dark;");
    expect(bodyOf(TOUR, ':root[data-theme="light"] .tour')).toContain("color-scheme: light;");
    expect(bodyOf(TOUR, ".tour-sound input")).toContain("accent-color: var(--text-hi);");
    // Never on the page itself, which is transparent in the tour and the
    // prompt: a scheme there would be painted behind it.
    for (const [css, panel] of [[TOUR, ".tour"], [read("../prompt/prompt.css"), ".prompt"], [read("../said/said.css"), ".said"]] as const) {
      const schemed = rules(css).filter((r) => r.body.includes("color-scheme")).map((r) => [r.sels, r.body.trim()]);
      expect(schemed).toEqual([[[panel], "color-scheme: dark;"], [[`:root[data-theme="light"] ${panel}`], "color-scheme: light;"]]);
    }
  });
});
