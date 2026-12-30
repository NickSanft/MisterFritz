/**
 * The control window's side of the shell: the commands it calls and what
 * comes back, read strictly. The names and argument keys are the shell's
 * (src/avatar/wire.fixture.json holds both sides to them).
 */
import { invoke } from "@tauri-apps/api/core";
import { WEARINGS, parseStatus, type AvatarStatus, type Wearing } from "../avatar/status";
import type { LinkStatus } from "../shared/companion";
import { parseCompanionStatus } from "../shared/link";
import type { PlexAsked } from "../shared/companion";
import { isServerFrame, type BannerAction, type Gw2Action, type PlexSaid } from "../shared/protocol";
import { TOUR, TOUR_STOPS, type TourStop } from "../shared/tour";
import { spokenBy, type Spoken } from "../shared/spoken";
import { MOMENTS, SCENES, SETTINGS_EVENT, parseBrain, parseCards, parseTheme, type Brain, type Moments, type Scene, type Cards, type Theme } from "../shared/settings";
import { parseSeen } from "../wallpaper/feed";
import { WIDGETS, savedLayout, type Place, type WidgetName } from "../wallpaper/widgets/layout";
import { parseClockFormat, type ClockFormat } from "../wallpaper/widgets/text";
import type { Size, Sizes } from "../wallpaper/widgets/measure";

export const CMD = {
  getSettings: "get_settings",
  setSetting: "set_setting",
  setParked: "set_parked",
  tourStart: "tour_start",
  tourLeft: "tour_left",
  avatarStatus: "avatar_status",
  avatarModel: "avatar_model",
  openFolder: "open_folder",
  reloadModel: "reload_model",
  chooseModel: "choose_model",
  mode: "set_avatar_mode",
  controlOpening: "control_opening",
  getTokenPresent: "get_token_present",
  setToken: "set_token",
  companionStatus: "companion_status",
  companionConnect: "companion_connect",
  companionSay: "companion_say",
  gw2Ask: "gw2_ask",
  beginAfresh: "begin_afresh",
  bannerAsk: "banner_ask",
  plexAsk: "plex_ask",
  openPlexApproval: "open_plex_approval",
  chooseFilms: "choose_films",
  plexServerStatus: "plex_server_status",
  lookForPlex: "look_for_plex",
  installPlex: "install_plex",
  stopPlexInstall: "stop_plex_install",
  startPlex: "start_plex",
  setHotkey: "set_hotkey",
  hotkeysBound: "hotkeys_bound",
  hotkeysTyped: "hotkeys_typed",
  mouseHookStatus: "mouse_hook_status",
  sharingRefused: "sharing_refused",
  settingsKept: "settings_kept",
  firstDay: "first_day",
  autostartStatus: "autostart_status",
  setAutostart: "set_autostart",
  voiceStatus: "voice_status",
  fetchVoice: "fetch_voice",
  hearVoice: "hear_voice",
  microphones: "microphones",
  tryMicrophone: "try_microphone",
  stopTrying: "stop_trying",
  muteMicrophone: "mute_microphone",
  hearingStatus: "hearing_status",
  fetchHearing: "fetch_hearing",
  googlePartsStatus: "google_parts_status",
  fetchGoogleParts: "fetch_google_parts",
  stopGoogleParts: "stop_google_parts",
  removeGoogleParts: "remove_google_parts",
  converterStatus: "converter_status",
  fetchConverter: "fetch_converter",
  stopConverter: "stop_converter",
  removeConverter: "remove_converter",
  webServerStatus: "web_server_status",
  fetchWebServer: "fetch_web_server",
  stopWebServer: "stop_web_server",
  removeWebServer: "remove_web_server",
  cinemaStatus: "cinema_status",
  setCinemaOn: "set_cinema_on",
  doorStatus: "door_status",
  setDoorName: "set_door_name",
  setDoorRule: "set_door_rule",
  tryDoor: "try_door",
  googleClient: "google_client",
  setGoogleClient: "set_google_client",
  googleAccount: "google_account",
  signInToGoogle: "sign_in_to_google",
  openGoogleSignIn: "open_google_sign_in",
  stopGoogleSignIn: "stop_google_sign_in",
  setGoogleEnabled: "set_google_enabled",
  forgetGoogle: "forget_google",
  updateStatus: "update_status",
  lookForUpdate: "look_for_update",
  fetchUpdate: "fetch_update",
  stopUpdate: "stop_update",
  updateFritz: "update_fritz",
  brainHostStatus: "brain_host_status",
  setBrainHosted: "set_brain_hosted",
  restartBrain: "restart_brain",
  placeWidget: "place_widget",
  unplaceWidget: "unplace_widget",
  widgetLayoutView: "widget_layout_view",
  widgetStates: "widget_states",
  widgetsNow: "widgets_now",
  clockFormat: "wallpaper_clock",
  peekStudy: "peek_study",
  askHim: "ask_him",
} as const;

/** The actions a key may be set for, in the order Settings shows them
 * (the shell's hotkeys::ACTIONS; the fixture's hotkeyActions holds both). */
export const HOTKEY_ACTIONS = ["prompt", "arrange", "park", "ptt"] as const;
export type HotkeyAction = (typeof HOTKEY_ACTIONS)[number];

/** Each action's key by default (the shell's `Hotkeys::default()`). */
export const HOTKEY_DEFAULTS: Record<HotkeyAction, string> = {
  prompt: "Ctrl+Alt+F",
  arrange: "Ctrl+Alt+A",
  park: "Ctrl+Alt+H",
  ptt: "Ctrl+Alt+V",
};

/** Each action's key as Windows holds it now, or null when it has none. */
export type HotkeysBound = Record<HotkeyAction, string | null>;

/** What a key he holds would type on one of the owner's keyboards, were it
 * not his (the shell's altgr.rs): AltGr is Ctrl and Alt together. */
export interface HotkeyTyped {
  /** The key as it is held, in the settings' words. */
  key: string;
  types: string;
  /** The keyboard's language in English, or "". */
  keyboard: string;
  /** A key that types nothing, to have instead; null if there is none. */
  instead: string | null;
}

/** Each action's, or null where its key types nothing. */
export type HotkeysTyped = Record<HotkeyAction, HotkeyTyped | null>;

export { SETTINGS_EVENT };
/** The avatar's page has loaded a model: ask `avatar_model` again. */
export const LOADED_EVENT = "avatar:loaded";
export { COMPANION_STATUS_EVENT } from "../shared/link";
/** The mouse hook went in or out, was put back or failed: its status. */
export const HOOK_STATUS_EVENT = "hook:status";
/** What Layout shows changed, as the study scene's report found it (its
 * cards' sizes, or the primary monitor): the layout's view, anew. */
export const WIDGET_SIZES_EVENT = "widget:sizes";
/** A widget came, or the brain said which it feeds this desk: how they
 * stand, anew. */
export const WIDGET_STATES_EVENT = "widget:states";
/** A fetch of his voice moved on (each new file and each MB), or ended:
 * the voice's status, anew. */
export const VOICE_STATUS_EVENT = "voice:status";
/** How loud the microphone hears the owner, while it is tried: `{level}`,
 * its RMS, 20 times a second. */
export const MIC_LEVEL_EVENT = "mic:level";
/** The same, of what his brain hears with. */
export const HEARING_STATUS_EVENT = "hearing:status";
/** The same, of what his brain reads Google with. */
export const GOOGLE_PARTS_EVENT = "google:parts";
/** Plex Media Server is being fetched, put in or started, or that ended: its
 * status, anew. */
export const PLEX_SERVER_EVENT = "plex:server";
/** How the fetch of the cinema's converter goes: its payload is a
 * ConverterStatus. */
export const CONVERTER_EVENT = "converter:status";
/** The same, of the web server at the cinema's door; and the door itself
 * stands otherwise: its status, anew. */
export const WEB_SERVER_EVENT = "door:server";
export const DOOR_EVENT = "door:status";
export const CINEMA_EVENT = "cinema:status";
/** A sign-in to Google went on, or ended: how the account stands, anew. */
export const GOOGLE_SIGN_IN_EVENT = "google:sign-in";
/** The brain Fritz runs stands otherwise: its status, anew. */
export const BRAIN_HOST_EVENT = "brain:host";
/** Whether there is a newer version, or how far an update is, changed: the
 * update's status, anew. */
export const UPDATE_STATUS_EVENT = "update:status";
/** Show a section, or a place in one, by its id (the tray's *Update to …*). */
export const CONTROL_SECTION_EVENT = "control:section";
/** The shell has put this window away: false for Alt+F4 or the taskbar's
 * Close, true for a tour, which brings it back after. */
export const CONTROL_CLOSED_EVENT = "control:closed";
/** The shell has shown this window, whichever way it was asked to. */
export const CONTROL_SHOWN_EVENT = "control:shown";

export type Folder = "logs" | "avatar" | "brain" | "documents";

/** The window's sections, by their ids, in order (the shell's
 * CONTROL_SECTIONS; the fixture holds both). */
export const SECTIONS = ["fritz", "hotkeys", "voice", "model", "brain", "you", "data", "appearance", "layout", "discord", "google", "plex", "diagnostics", "about"] as const;
export type SectionId = (typeof SECTIONS)[number];
/** The places within them (the shell's CONTROL_ANCHORS), each its section's
 * id and a word. */
export const ANCHORS = ["fritz-tour", "fritz-autostart", "about-updates"] as const;
export type AnchorId = (typeof ANCHORS)[number];
/** Somewhere in Settings: a section, or a place in one. */
export type Spot = SectionId | AnchorId;

export function parseSpot(v: unknown): Spot | null {
  return ([...SECTIONS, ...ANCHORS] as readonly unknown[]).includes(v) ? (v as Spot) : null;
}

/** What `control_opening` answers for the first run (the shell's
 * CONTROL_WIZARD), which takes the sections' place while it is open. */
export const WIZARD = "wizard";
/** Where the window opens: a place in it, or the first run. */
export type Opening = Spot | typeof WIZARD;

export function parseOpening(v: unknown): Opening | null {
  return v === WIZARD ? WIZARD : parseSpot(v);
}

/** The settings the control window reads (the shell has more). */
export interface ControlSettings {
  brain: Brain;
  avatar: { lookatCursor: boolean; clicks: boolean; hiddenFromCapture: boolean; vrmPath: string | null };
  hotkeys: Record<HotkeyAction, string>;
  /** Push-to-talk muted (Microphone off, here or in the tray); the
   * microphone he hears with by its name, null for Windows' own choice; the
   * voice he speaks in; and whether he reads typed answers aloud. */
  audio: { muted: boolean; inputDevice: string | null; ttsVoice: string; readTyped: boolean };
  /** The step the first run was left at, null once it is done, or skipped;
   * `later`, the owner put the rest off. */
  firstRun: { at: string | null; later: boolean };
  diagnostics: { foregroundLog: boolean };
  /** Look for a newer version once a day. */
  updates: { look: boolean; onQuit: boolean };
  theme: Theme;
  /** The study scene behind the icons: whether it is there, which it is, and
   * whether the study is still to be offered (Offered.tsx). */
  wallpaper: { on: boolean; scene: Scene; offer: boolean; moments: Moments; visitor: boolean };
  /** He keeps quiet while Windows says the owner is busy (R16). */
  quiet: { withWindows: boolean };
  /** The tour (plan 20): he says its lines, and the first run has offered
   * it. */
  tour: { spoken: boolean; offered: boolean };
  /** What the owner's line sends, in Mbps, and the most the cinema's films may
   * take of the disk, in GB: null where they haven't said (plan 29, C24). */
  cinema: { line: number | null; disk: number | null };
  /** Where Settings › Layout has put the scene's widgets: a widget it
   * hasn't (or a place the scene can't read) isn't here. */
  widgetLayout: Partial<Record<WidgetName, Place>>;
  /** Which of them are drawn, and how much some say (plan 28, F9). */
  cards: Cards;
}

export interface ModelInfo {
  from: "setting" | "folder";
  path: string;
  found: boolean;
  bytes: number | null;
  tooBig: boolean;
  /** What the avatar's page says it last loaded; null before its first. */
  wearing: Wearing | null;
  /** Why the model meant for him (the one there now, else his own body)
   * didn't load. */
  loadError: string | null;
  /** The file there isn't the one the page last loaded: what he wears is
   * from before, and loading again wears what's there. */
  changed: boolean;
}

function obj(v: unknown): Record<string, unknown> | null {
  return typeof v === "object" && v !== null && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
}

/** Settings from the wire, or null when they aren't settings. */
export function parseSettings(v: unknown): ControlSettings | null {
  const o = obj(v);
  const avatar = obj(o?.avatar);
  const hotkeys = obj(o?.hotkeys);
  const audio = obj(o?.audio);
  const firstRun = obj(o?.firstRun);
  const diagnostics = obj(o?.diagnostics);
  const wallpaper = obj(o?.wallpaper);
  const quiet = obj(o?.quiet);
  const updates = obj(o?.updates);
  const tour = obj(o?.tour);
  const cinema = obj(o?.cinema);
  const layout = obj(o?.widgetLayout);
  const cards = parseCards(o?.cards);
  const theme = parseTheme(o?.theme);
  const brain = parseBrain(o?.brain);
  if (!brain || !avatar || !hotkeys || !audio || !firstRun || !diagnostics || !updates || !wallpaper || !quiet || !tour || !cinema || !layout || !cards || !theme) return null;
  if (typeof avatar.lookatCursor !== "boolean" || typeof avatar.clicks !== "boolean") return null;
  if (typeof avatar.hiddenFromCapture !== "boolean") return null;
  if (avatar.vrmPath !== null && typeof avatar.vrmPath !== "string") return null;
  if (!HOTKEY_ACTIONS.every((a) => typeof hotkeys[a] === "string")) return null;
  if (typeof audio.muted !== "boolean" || typeof audio.readTyped !== "boolean") return null;
  if (typeof audio.ttsVoice !== "string") return null;
  if (audio.inputDevice !== null && typeof audio.inputDevice !== "string") return null;
  if (firstRun.at !== null && typeof firstRun.at !== "string") return null;
  if (typeof firstRun.later !== "boolean") return null;
  if (typeof diagnostics.foregroundLog !== "boolean") return null;
  if (typeof updates.look !== "boolean" || typeof updates.onQuit !== "boolean") return null;
  if (typeof wallpaper.on !== "boolean" || !SCENES.includes(wallpaper.scene as Scene) || typeof wallpaper.offer !== "boolean") return null;
  if (!MOMENTS.includes(wallpaper.moments as Moments) || typeof wallpaper.visitor !== "boolean") return null;
  if (typeof quiet.withWindows !== "boolean") return null;
  if (typeof tour.spoken !== "boolean" || typeof tour.offered !== "boolean") return null;
  if (![cinema.line, cinema.disk].every((n) => n === null || count(n))) return null;
  return {
    brain,
    avatar: {
      lookatCursor: avatar.lookatCursor,
      clicks: avatar.clicks,
      hiddenFromCapture: avatar.hiddenFromCapture,
      vrmPath: avatar.vrmPath as string | null,
    },
    hotkeys: Object.fromEntries(HOTKEY_ACTIONS.map((a) => [a, hotkeys[a] as string])) as Record<HotkeyAction, string>,
    audio: { muted: audio.muted, inputDevice: audio.inputDevice, ttsVoice: audio.ttsVoice, readTyped: audio.readTyped },
    firstRun: { at: firstRun.at, later: firstRun.later },
    diagnostics: { foregroundLog: diagnostics.foregroundLog },
    updates: { look: updates.look, onQuit: updates.onQuit },
    theme,
    wallpaper: {
      on: wallpaper.on, scene: wallpaper.scene as Scene, offer: wallpaper.offer,
      moments: wallpaper.moments as Moments, visitor: wallpaper.visitor,
    },
    quiet: { withWindows: quiet.withWindows },
    tour: { spoken: tour.spoken, offered: tour.offered },
    cinema: { line: cinema.line as number | null, disk: cinema.disk as number | null },
    widgetLayout: savedLayout(o),
    cards,
  };
}

export function parseModelInfo(v: unknown): ModelInfo | null {
  const o = obj(v);
  if (!o) return null;
  if (o.from !== "setting" && o.from !== "folder") return null;
  if (typeof o.path !== "string" || typeof o.found !== "boolean" || typeof o.tooBig !== "boolean") return null;
  if (o.bytes !== null && (typeof o.bytes !== "number" || !(o.bytes >= 0))) return null;
  if (o.wearing !== null && !WEARINGS.includes(o.wearing as Wearing)) return null;
  if (o.loadError !== null && typeof o.loadError !== "string") return null;
  if (typeof o.changed !== "boolean") return null;
  return {
    from: o.from,
    path: o.path,
    found: o.found,
    bytes: o.bytes as number | null,
    tooBig: o.tooBig,
    wearing: o.wearing as ModelInfo["wearing"],
    loadError: o.loadError as string | null,
    changed: o.changed,
  };
}

export { parseCompanionStatus } from "../shared/link";

/** Whether he starts with Windows (the shell's autostart::State; the
 * fixture's autostartStates holds both). */
export const AUTOSTART_STATES = ["on", "off", "offInTaskManager"] as const;
export type AutostartState = (typeof AUTOSTART_STATES)[number];

/** Starting with Windows, as `autostart_status` reports it: on or off (or
 * off in Task Manager's *Startup apps*), and the exe the Startup folder's
 * shortcut starts, if there is one. */
export interface AutostartStatus {
  state: AutostartState;
  target: string | null;
}

/** The shell's word on starting with Windows, or null when it isn't one:
 * exactly its keys, each of its kind. */
export function parseAutostart(v: unknown): AutostartStatus | null {
  const o = obj(v);
  if (!o || Object.keys(o).sort().join() !== "state,target") return null;
  if (!(AUTOSTART_STATES as readonly unknown[]).includes(o.state)) return null;
  if (o.target !== null && typeof o.target !== "string") return null;
  return { state: o.state as AutostartState, target: o.target };
}

/** How far a fetch of his voice, or his hearing, is: the file being fetched (empty while
 * the files already there are looked at), and the bytes fetched so far of
 * those this fetch fetches. */
export interface VoiceProgress {
  file: string;
  got: number;
  of: number;
}

/** His voice, as `voice_status` reports it (the shell's voice_fetch::
 * Status): whether its files are all in his folder, those that aren't, a
 * fetch under way, why the last one failed, and what a fetch from nothing
 * fetches, in bytes. */
export interface VoiceStatus {
  installed: boolean;
  missing: string[];
  fetching: VoiceProgress | null;
  failed: string | null;
  size: number;
}

const count = (v: unknown): v is number => typeof v === "number" && Number.isSafeInteger(v) && v >= 0;

function parseVoiceProgress(v: unknown): VoiceProgress | null {
  const o = obj(v);
  if (!o || Object.keys(o).sort().join() !== "file,got,of") return null;
  if (typeof o.file !== "string" || !count(o.got) || !count(o.of)) return null;
  return { file: o.file, got: o.got, of: o.of };
}

/** The shell's word on his voice, or null when it isn't one: exactly its
 * keys, each of its kind. */
export function parseVoiceStatus(v: unknown): VoiceStatus | null {
  const o = obj(v);
  if (!o || Object.keys(o).sort().join() !== "failed,fetching,installed,missing,size") return null;
  if (typeof o.installed !== "boolean" || !count(o.size)) return null;
  if (!Array.isArray(o.missing) || !o.missing.every((m) => typeof m === "string")) return null;
  if (o.failed !== null && typeof o.failed !== "string") return null;
  const fetching = o.fetching === null ? null : parseVoiceProgress(o.fetching);
  if (o.fetching !== null && !fetching) return null;
  return { installed: o.installed, missing: [...(o.missing as string[])], fetching, failed: o.failed, size: o.size };
}

/** What the brain Fritz runs hears with, as `hearing_status` reports it (the
 * shell's hearing::Status): whether all of it is here, a fetch under way,
 * why the last one failed, and what a fetch would fetch, in bytes. */
export interface HearingStatus {
  here: boolean;
  fetching: VoiceProgress | null;
  failed: string | null;
  size: number;
}

export function parseHearingStatus(v: unknown): HearingStatus | null {
  const o = obj(v);
  if (!o || Object.keys(o).sort().join() !== "failed,fetching,here,size") return null;
  if (typeof o.here !== "boolean" || !count(o.size)) return null;
  if (o.failed !== null && typeof o.failed !== "string") return null;
  const fetching = o.fetching === null ? null : parseVoiceProgress(o.fetching);
  if (o.fetching !== null && !fetching) return null;
  return { here: o.here, fetching, failed: o.failed, size: o.size };
}

/** What the brain Fritz runs reads Google with, as `google_parts_status`
 * reports it (the shell's google_parts::Status): its hearing's shape, and
 * whether anything of them is there, whole or not (what Remove takes). */
export interface PartsStatus extends HearingStatus {
  anything: boolean;
}

export function parsePartsStatus(v: unknown): PartsStatus | null {
  const o = obj(v);
  if (!o || typeof o.anything !== "boolean") return null;
  const { anything, ...rest } = o;
  const s = parseHearingStatus(rest);
  return s && { ...s, anything };
}

/** The cinema's converter, as `converter_status` reports it (the shell's
 * converter::Status): the same, and whether there is a cinema for it that is
 * on. */
export interface ConverterStatus extends PartsStatus {
  wanted: boolean;
}

export function parseConverterStatus(v: unknown): ConverterStatus | null {
  const o = obj(v);
  if (!o || typeof o.wanted !== "boolean") return null;
  const { wanted, ...rest } = o;
  const s = parsePartsStatus(rest);
  return s && { ...s, wanted };
}

/** The web server at the cinema's door, as `web_server_status` reports it (the
 * shell's web_server::Status): the converter's shape, and which version is
 * here, and which is out if that is newer. */
export interface WebServerStatus extends ConverterStatus {
  version: string | null;
  newer: string | null;
}

const orNull = (v: unknown): v is string | null => v === null || typeof v === "string";

export function parseWebServerStatus(v: unknown): WebServerStatus | null {
  const o = obj(v);
  if (!o || !orNull(o.version) || !orNull(o.newer)) return null;
  const { version, newer, ...rest } = o;
  const s = parseConverterStatus(rest);
  return s && { ...s, version: version as string | null, newer: newer as string | null };
}

/** How something went that is somebody else's to do: the door's certificate,
 * or its name's being led here. */
export interface Went {
  well: boolean;
  why: string | null;
}

export const CINEMA_STATES = ["off", "starting", "running", "stopping", "waiting", "failed"] as const;

/** The cinema, as `cinema_status` reports it (the shell's cinema_host::Stands):
 * whether this copy of the desk has one, whether it is switched on, and how it
 * runs, with why where it doesn't. */
export interface CinemaStatus {
  there: boolean;
  on: boolean;
  state: (typeof CINEMA_STATES)[number];
  why: string | null;
}

export function parseCinemaStatus(v: unknown): CinemaStatus | null {
  const o = obj(v);
  if (!o || Object.keys(o).sort().join() !== "on,state,there,why") return null;
  if (typeof o.there !== "boolean" || typeof o.on !== "boolean" || !orNull(o.why)) return null;
  return (CINEMA_STATES as readonly unknown[]).includes(o.state) ? ({ ...o } as unknown as CinemaStatus) : null;
}

export const DOOR_KEYS = ["no", "kept", "unreadable"] as const;
export const DOOR_RULES = ["there", "missing", "blocked"] as const;
export const DOOR_OPENED = ["shut", "opening", "open", "failed"] as const;

/** The cinema's door, as `door_status` reports it (the shell's
 * cinema_door::Status): the name of its links; whether there is a key to lead
 * that here with; whether Windows' firewall lets callers in; this PC's
 * address at home; whether it is open, and why it isn't though it should be;
 * an evening is on, or it is being tried, for so many seconds more; how its
 * certificate and its name went; and how many it turned away. */
export interface DoorStatus {
  wanted: boolean;
  name: string;
  key: (typeof DOOR_KEYS)[number];
  rule: (typeof DOOR_RULES)[number];
  address: string | null;
  opened: (typeof DOOR_OPENED)[number];
  why: string | null;
  evening: boolean;
  trying: number | null;
  certificate: Went | null;
  led: Went | null;
  turned: number | null;
}

function isWent(v: unknown): v is Went | null {
  if (v === null) return true;
  const o = obj(v);
  return !!o && Object.keys(o).sort().join() === "well,why" && typeof o.well === "boolean" && orNull(o.why);
}

export function parseDoorStatus(v: unknown): DoorStatus | null {
  const o = obj(v);
  if (!o || Object.keys(o).sort().join() !== "address,certificate,evening,key,led,name,opened,rule,trying,turned,wanted,why") return null;
  if (typeof o.wanted !== "boolean" || typeof o.evening !== "boolean" || typeof o.name !== "string") return null;
  const one = (of: readonly string[], v: unknown) => of.includes(v as string);
  if (!one(DOOR_KEYS, o.key) || !one(DOOR_RULES, o.rule) || !one(DOOR_OPENED, o.opened)) return null;
  if (!orNull(o.address) || !orNull(o.why) || !isWent(o.certificate) || !isWent(o.led)) return null;
  if ([o.trying, o.turned].some((n) => n !== null && !count(n))) return null;
  return { ...o } as unknown as DoorStatus;
}

/** What is being done about Plex Media Server on this PC: nothing, or it is
 * fetched, or Windows asks about its installer and that works, or it is
 * waited for. */
export const PLEX_STAGES = ["rest", "fetching", "installing", "starting"] as const;
export type PlexStage = (typeof PLEX_STAGES)[number];

/** Plex Media Server on this PC, as `plex_server_status` reports it (the
 * shell's plex_server::Status): whether it is installed, running or not;
 * the bytes fetched, of how many (0 when that isn't known); and why the last
 * thing done came to nothing. */
export interface PlexServer {
  installed: boolean;
  stage: PlexStage;
  got: number;
  size: number;
  failed: string | null;
}

export function parsePlexServer(v: unknown): PlexServer | null {
  const o = obj(v);
  if (!o || Object.keys(o).sort().join() !== "failed,got,installed,size,stage") return null;
  if (typeof o.installed !== "boolean" || !PLEX_STAGES.includes(o.stage as PlexStage) || !count(o.got) || !count(o.size)) return null;
  if (o.failed !== null && typeof o.failed !== "string") return null;
  return { installed: o.installed, stage: o.stage as PlexStage, got: o.got, size: o.size, failed: o.failed };
}

/** The version of it Plex has to download, and how many bytes that is (0
 * when Plex doesn't say). */
export interface PlexOffer {
  version: string;
  size: number;
}

export function parsePlexOffer(v: unknown): PlexOffer | null {
  const o = obj(v);
  return o && typeof o.version === "string" && o.version !== "" && count(o.size) ? { version: o.version, size: o.size } : null;
}

/** The Google client the owner made and the address he reads, as
 * `google_client` reports them (the shell's google::Client): the secret by
 * its last four characters alone, empty for one too short to show any of. */
export interface GoogleClient {
  id: string | null;
  secretEnds: string | null;
  address: string | null;
}

export function parseGoogleClient(v: unknown): GoogleClient | null {
  const o = obj(v);
  if (!o || Object.keys(o).sort().join() !== "address,id,secretEnds") return null;
  const text = (x: unknown): x is string | null => x === null || typeof x === "string";
  if (!text(o.id) || !text(o.secretEnds) || !text(o.address)) return null;
  return { id: o.id, secretEnds: o.secretEnds, address: o.address };
}

/** How Settings › Google's last rows stand, as `google_account` reports it
 * (the shell's google_account::Account): signed in (null until the brain's
 * status step has said), what wasn't allowed him then, by its name, whether
 * there is a sign-in to forget (an earlier client's, say), whether he reads
 * Google as he starts, a sign-in under way and whether it has Google's page,
 * why the last one failed, and what Forget said. */
export interface GoogleAccount {
  signedIn: boolean | null;
  notAllowed: string[];
  toForget: boolean;
  enabled: boolean;
  signingIn: boolean;
  linked: boolean;
  failed: { why: string; say: string } | null;
  said: string | null;
}

export function parseGoogleAccount(v: unknown): GoogleAccount | null {
  const o = obj(v);
  if (!o || Object.keys(o).sort().join() !== "enabled,failed,linked,notAllowed,said,signedIn,signingIn,toForget") return null;
  if (o.signedIn !== null && typeof o.signedIn !== "boolean") return null;
  if (!Array.isArray(o.notAllowed) || !o.notAllowed.every((x) => typeof x === "string") || typeof o.toForget !== "boolean") return null;
  if (typeof o.enabled !== "boolean" || typeof o.signingIn !== "boolean" || typeof o.linked !== "boolean") return null;
  if (o.said !== null && typeof o.said !== "string") return null;
  let failed: GoogleAccount["failed"] = null;
  if (o.failed !== null) {
    const f = obj(o.failed);
    if (!f || Object.keys(f).sort().join() !== "say,why" || typeof f.why !== "string" || typeof f.say !== "string") return null;
    failed = { why: f.why, say: f.say };
  }
  return { signedIn: o.signedIn, notAllowed: o.notAllowed, toForget: o.toForget, enabled: o.enabled, signingIn: o.signingIn, linked: o.linked, failed, said: o.said };
}

export const UPDATE_STAGES = ["idle", "looking", "newest", "found", "fetching", "ready", "waiting", "updating"] as const;
export type UpdateStage = (typeof UPDATE_STAGES)[number];

/** A newer version of him, as `update_status` reports it (the shell's
 * updates::Status). */
export interface UpdateStatus {
  /** His installer put this copy here, so it can put in another. */
  available: boolean;
  stage: UpdateStage;
  /** The newer one, if one was found, and what is new in it, a line each. */
  version: string | null;
  notes: string[];
  /** Its installer's bytes, and how many are here while it is fetched. */
  size: number;
  got: number;
  /** Told to stop, which he is about to. */
  stopping: boolean;
  /** When he last heard what the newest is, in milliseconds since 1970. */
  looked: number | null;
  /** Why the last thing asked of him came to nothing. */
  failed: string | null;
}

export function parseUpdateStatus(v: unknown): UpdateStatus | null {
  const o = obj(v);
  if (!o || Object.keys(o).sort().join() !== "available,failed,got,looked,notes,size,stage,stopping,version") return null;
  const { available, stage, version, notes, size, got, stopping, looked, failed } = o;
  if (typeof available !== "boolean" || typeof stopping !== "boolean" || !UPDATE_STAGES.includes(stage as UpdateStage)) return null;
  if (!Array.isArray(notes) || !notes.every((n): n is string => typeof n === "string")) return null;
  if (!count(size) || !count(got) || (looked !== null && !count(looked))) return null;
  if ((version !== null && typeof version !== "string") || (failed !== null && typeof failed !== "string")) return null;
  // What it says from the moment one is found names it.
  if (version === null && ["found", "fetching", "ready", "waiting", "updating"].includes(stage as string)) return null;
  return { available, stage: stage as UpdateStage, version, notes, size, got, stopping, looked, failed };
}

export const BRAIN_HOST_STATES = ["off", "starting", "running", "waiting", "stopping", "failed"] as const;
export type BrainHostState = (typeof BRAIN_HOST_STATES)[number];

/** The brain Fritz runs, as `brain_host_status` reports it (the shell's
 * brain_host::Status). */
export interface BrainHost {
  /** This Fritz came with a brain to run. */
  available: boolean;
  /** The owner has him run it. */
  hosted: boolean;
  state: BrainHostState;
  /** Why it failed last, until it answers again. */
  why: string | null;
  /** Seconds until it is started again, as this was said. */
  retryIn: number | null;
  /** The last it printed, when it isn't started again by itself. */
  lines: string[];
  /** Where it answers, while `hosted`. */
  url: string | null;
}

/** The shell's word on the brain it runs, or null when it isn't one:
 * exactly its keys, each of its kind. */
export function parseBrainHost(v: unknown): BrainHost | null {
  const o = obj(v);
  if (!o || Object.keys(o).sort().join() !== "available,hosted,lines,retryIn,state,url,why") return null;
  if (typeof o.available !== "boolean" || typeof o.hosted !== "boolean") return null;
  if (!(BRAIN_HOST_STATES as readonly unknown[]).includes(o.state)) return null;
  if (o.why !== null && typeof o.why !== "string") return null;
  if (o.retryIn !== null && !count(o.retryIn)) return null;
  if (!Array.isArray(o.lines) || !o.lines.every((l) => typeof l === "string")) return null;
  if (o.url !== null && typeof o.url !== "string") return null;
  return {
    available: o.available,
    hosted: o.hosted,
    state: o.state as BrainHostState,
    why: o.why,
    retryIn: o.retryIn,
    lines: [...(o.lines as string[])],
    url: o.url,
  };
}

/** The mouse hook, as `mouse_hook_status` reports it: in or out and why,
 * and its counts. Never a point. */
export interface HookStatus {
  /** The switch (Settings › Fritz › Clicks on him). */
  on: boolean;
  installed: boolean;
  /** Why it is out; null while it is in. */
  why: string | null;
  events: number;
  presses: number;
  onShape: number;
  covered: number;
  taken: number;
  gestures: number;
  slowestMicros: number;
  putBack: number;
  panicked: boolean;
}

const HOOK_COUNTS = ["events", "presses", "onShape", "covered", "taken", "gestures", "slowestMicros", "putBack"] as const;
/** The status's keys, sorted (the shell's; the fixture's hookStatusKeys). */
export const HOOK_KEYS = [...HOOK_COUNTS, "on", "installed", "why", "panicked"].sort();

/** The hook's status, or null when it isn't one: exactly its keys, each of
 * its kind, every count a whole number of at least 0. */
export function parseHookStatus(v: unknown): HookStatus | null {
  const o = obj(v);
  if (!o || Object.keys(o).sort().join() !== HOOK_KEYS.join()) return null;
  if (typeof o.on !== "boolean" || typeof o.installed !== "boolean" || typeof o.panicked !== "boolean") return null;
  if (o.why !== null && typeof o.why !== "string") return null;
  for (const k of HOOK_COUNTS) {
    const n = o[k];
    if (typeof n !== "number" || !Number.isSafeInteger(n) || n < 0) return null;
  }
  return o as unknown as HookStatus;
}

/** `hotkeys_bound`'s answer, or null when it isn't one: exactly the
 * actions, each a key or null. */
export function parseHotkeysBound(v: unknown): HotkeysBound | null {
  const o = obj(v);
  if (!o || Object.keys(o).sort().join() !== [...HOTKEY_ACTIONS].sort().join()) return null;
  for (const a of HOTKEY_ACTIONS) {
    if (o[a] !== null && typeof o[a] !== "string") return null;
  }
  return Object.fromEntries(HOTKEY_ACTIONS.map((a) => [a, o[a] as string | null])) as HotkeysBound;
}

/** `hotkeys_typed`'s answer, or null when it isn't one: exactly the
 * actions, each null or what its key types. */
export function parseHotkeysTyped(v: unknown): HotkeysTyped | null {
  const o = obj(v);
  if (!o || Object.keys(o).sort().join() !== [...HOTKEY_ACTIONS].sort().join()) return null;
  for (const a of HOTKEY_ACTIONS) {
    if (o[a] === null) continue;
    const t = obj(o[a]);
    if (!t || typeof t.key !== "string" || typeof t.types !== "string" || typeof t.keyboard !== "string") return null;
    if (t.instead !== null && typeof t.instead !== "string") return null;
  }
  return o as unknown as HotkeysTyped;
}

/** What Settings › Layout shows (`widget_layout_view`, and `widget:sizes`
 * when the scene's report finds it changed: its cards' sizes, or the
 * primary monitor). */
export interface LayoutView {
  /** The primary monitor's work area, in physical pixels: the copy's
   * shape. Null when Windows names no monitor with an area. */
  work: { width: number; height: number } | null;
  /** The primary monitor's study scene page: its height in CSS pixels
   * and its scale, and how much larger its cards are for Text size. Null
   * when the work area is. */
  page: { height: number; dpr: number; text: number } | null;
  /** How much of the work area, from its left, the desktop's icons usually
   * take, in physical pixels; 0 while they are hidden. */
  icons: number;
  /** Each card the scene draws, as it last measured it. */
  sizes: Sizes;
  /** Fritz's window, and his core (the middle of his circle), in physical
   * pixels from the work area's corner; null while he isn't shown there. */
  him: { left: number; top: number; width: number; height: number; x: number; y: number } | null;
}

const SIZE_KEYS = ["h", "w"].join();
const HIM_KEYS = ["left", "top", "width", "height", "x", "y"] as const;

/** Fritz in the layout's view: whole pixels, and a window with an area;
 * undefined when it isn't that. */
function parseHim(v: unknown): LayoutView["him"] | undefined {
  if (v === null) return null;
  const o = obj(v);
  if (!o || Object.keys(o).length !== HIM_KEYS.length || !HIM_KEYS.every((k) => Number.isSafeInteger(o[k]))) return undefined;
  const him = o as unknown as NonNullable<LayoutView["him"]>;
  return him.width > 0 && him.height > 0 ? him : undefined;
}

/** The layout's view, or null when it isn't one: a work area of whole
 * pixels and its page (or neither), the icons' width there, each size a
 * widget's, its width and height above 0 and at most 100 percent, and Fritz
 * or null. */
export function parseLayoutView(v: unknown): LayoutView | null {
  const o = obj(v);
  if (!o || Object.keys(o).sort().join() !== ["him", "icons", "page", "sizes", "work"].join()) return null;
  if ((o.work === null) !== (o.page === null)) return null;
  let work: LayoutView["work"] = null;
  let page: LayoutView["page"] = null;
  if (o.work !== null) {
    const w = obj(o.work);
    const p = obj(o.page);
    if (!w || Object.keys(w).sort().join() !== ["height", "width"].join()) return null;
    if (!p || Object.keys(p).sort().join() !== ["dpr", "height", "text"].join()) return null;
    const whole = (n: unknown): n is number => typeof n === "number" && Number.isSafeInteger(n) && n > 0;
    const above = (n: unknown): n is number => typeof n === "number" && Number.isFinite(n) && n > 0;
    if (!whole(w.width) || !whole(w.height) || !above(p.height) || !above(p.dpr) || !above(p.text)) return null;
    work = { width: w.width, height: w.height };
    page = { height: p.height, dpr: p.dpr, text: p.text };
  }
  if (typeof o.icons !== "number" || !Number.isSafeInteger(o.icons) || o.icons < 0) return null;
  const sizes = obj(o.sizes);
  if (!sizes) return null;
  const out: Sizes = {};
  for (const [name, s] of Object.entries(sizes)) {
    const size = obj(s);
    if (!(WIDGETS as readonly string[]).includes(name) || !size || Object.keys(size).sort().join() !== SIZE_KEYS) return null;
    const within = (n: unknown): n is number => typeof n === "number" && n > 0 && n <= 100;
    if (!within(size.w) || !within(size.h)) return null;
    out[name as WidgetName] = { w: size.w, h: size.h } satisfies Size;
  }
  const him = parseHim(o.him);
  if (him === undefined) return null;
  return { work, page, icons: o.icons, sizes: out, him };
}

/** How the study's cards stand (`widget_states`, and `widget:states` as
 * that changes), without what one says, which is asked for apart
 * (`widgetsNow`). */
export interface CardStates {
  /** The widgets the brain feeds this desk, by its last word; null before
   * it has said. */
  fed: string[] | null;
  /** When each was last heard, by the page's clock (milliseconds), and how
   * long it holds from then (0: until the next). */
  heard: Partial<Record<WidgetName, { ttlS: number; at: number }>>;
}

/** The cards' states as the shell says them at `now` by the page's clock,
 * or null when they aren't that. A widget the scene draws no card for is
 * left out. */
export function parseCardStates(v: unknown, now: number): CardStates | null {
  const o = obj(v);
  if (!o || !Array.isArray(o.heard)) return null;
  if (o.fed !== null && !(Array.isArray(o.fed) && o.fed.every((n) => typeof n === "string"))) return null;
  const heard: CardStates["heard"] = {};
  const whole = (n: unknown): n is number => typeof n === "number" && Number.isSafeInteger(n) && n >= 0;
  for (const item of o.heard) {
    const s = obj(item);
    if (!s || typeof s.name !== "string" || !whole(s.ttlS) || !whole(s.ageMs)) return null;
    if ((WIDGETS as readonly string[]).includes(s.name)) heard[s.name as WidgetName] = { ttlS: s.ttlS, at: now - s.ageMs };
  }
  return { fed: o.fed as string[] | null, heard };
}

/** What each card says, when it was heard by the page's clock
 * (milliseconds), and how long it holds from then (0: until the next). The
 * card checks what it says (protocol.ts `isWidgetPayload`). */
export type CardWords = Partial<Record<WidgetName, { payload: unknown; at: number; ttlS: number }>>;

/** The cards' words as the shell says them at `now` by the page's clock
 * (`widgets_now`), or null when they aren't that. A widget the scene draws
 * no card for is left out. */
export function parseCardWords(v: unknown, now: number): CardWords | null {
  if (!Array.isArray(v)) return null;
  const out: CardWords = {};
  for (const item of v) {
    const s = parseSeen(item);
    if (!s) return null;
    if ((WIDGETS as readonly string[]).includes(s.name)) out[s.name as WidgetName] = { payload: s.payload, at: now - s.ageMs, ttlS: s.ttlS };
  }
  return out;
}

/** The argument objects, by the keys the shell's commands take. */
export const args = {
  setSetting: (path: string, value: unknown) => ({ path, value }),
  setParked: (on: boolean) => ({ on }),
  startTour: (carryOn: boolean) => ({ carryOn }),
  openFolder: (which: Folder) => ({ which }),
  setBrainHosted: (on: boolean) => ({ on }),
  hearVoice: (voice: string) => ({ voice }),
  muteMicrophone: (on: boolean) => ({ on }),
  mode: (mode: "arrange" | "locked") => ({ mode }),
  setToken: (token: string) => ({ token }),
  companionSay: (text: string) => ({ text }),
  gw2Ask: (action: Gw2Action, key?: string) => ({ action, key: key ?? null }),
  bannerAsk: (action: BannerAction) => ({ action }),
  plexAsk: (ask: PlexAsked) => ({ ask }),
  openPlexApproval: (url: string) => ({ url }),
  setHotkey: (action: HotkeyAction, accelerator: string) => ({ action, accelerator }),
  setAutostart: (on: boolean) => ({ on }),
  placeWidget: (name: WidgetName, p: Place) => ({ name, x: p.x, y: p.y, scale: p.scale }),
  unplaceWidget: (name: WidgetName) => ({ name }),
  setGoogleClient: (id: string, secret: string | null, address: string) => ({ id, secret, address }),
  setCinemaOn: (on: boolean) => ({ on }),
  setDoorName: (name: string, key: string | null) => ({ name, key }),
  setDoorRule: (there: boolean) => ({ there }),
  tryDoor: (on: boolean) => ({ on }),
  setGoogleEnabled: (on: boolean) => ({ on }),
  forgetGoogle: (clientToo: boolean) => ({ clientToo }),
};

/** Put a widget's card at `p` on the study scene, and save it: the
 * settings after it, or the shell's refusal. */
export async function placeWidget(name: WidgetName, p: Place): Promise<ControlSettings | null> {
  return parseSettings(await invoke<unknown>(CMD.placeWidget, args.placeWidget(name, p)));
}

/** Put a widget's card back where it sat at first, at its first size. */
export async function unplaceWidget(name: WidgetName): Promise<ControlSettings | null> {
  return parseSettings(await invoke<unknown>(CMD.unplaceWidget, args.unplaceWidget(name)));
}

/** The primary monitor's work area, and the cards' sizes, now. */
export async function widgetLayoutView(): Promise<LayoutView | null> {
  return parseLayoutView(await invoke<unknown>(CMD.widgetLayoutView));
}

/** How the study's cards stand now. */
export async function widgetStates(): Promise<CardStates | null> {
  return parseCardStates(await invoke<unknown>(CMD.widgetStates), performance.now());
}

/** What the study's cards say now. */
export async function widgetsNow(): Promise<CardWords | null> {
  return parseCardWords(await invoke<unknown>(CMD.widgetsNow), performance.now());
}

/** How the owner writes the time, for the clock's card. */
export async function clockFormat(): Promise<ClockFormat> {
  return parseClockFormat(await invoke<unknown>(CMD.clockFormat));
}

/** Put Settings out of sight while its button is held; done once it is
 * back. */
export async function peekStudy(): Promise<void> {
  await invoke<unknown>(CMD.peekStudy);
}

/** Open the prompt, as his menu's Ask Fritz… does. */
export async function askHim(): Promise<void> {
  await invoke<unknown>(CMD.askHim);
}

/** Bind a key to an action and save it: the settings after it, or the
 * shell's refusal (the old key still working). */
export async function setHotkey(action: HotkeyAction, accelerator: string): Promise<ControlSettings | null> {
  return parseSettings(await invoke<unknown>(CMD.setHotkey, args.setHotkey(action, accelerator)));
}

/** Each action's key as Windows holds it now. */
export async function hotkeysBound(): Promise<HotkeysBound | null> {
  return parseHotkeysBound(await invoke<unknown>(CMD.hotkeysBound));
}

/** What each action's key would type, were it not his. */
export async function hotkeysTyped(): Promise<HotkeysTyped | null> {
  return parseHotkeysTyped(await invoke<unknown>(CMD.hotkeysTyped));
}

/** The mouse hook now. */
export async function mouseHookStatus(): Promise<HookStatus | null> {
  return parseHookStatus(await invoke<unknown>(CMD.mouseHookStatus));
}

/** Whether Windows lets one of his windows show in screen shares though the
 * setting says not; null if the shell says neither. */
export async function sharingRefused(): Promise<boolean | null> {
  const r = await invoke<unknown>(CMD.sharingRefused);
  return typeof r === "boolean" ? r : null;
}

/** Whether what is changed here outlasts him: not where his settings file
 * couldn't be read as he started ("unread"), or where the last save failed
 * ("unsaved"), which he goes on trying. */
export const SETTINGS_KEPT = ["yes", "unread", "unsaved"] as const;
export type SettingsKept = (typeof SETTINGS_KEPT)[number];

export async function settingsKept(): Promise<SettingsKept | null> {
  const k = await invoke<unknown>(CMD.settingsKept);
  return SETTINGS_KEPT.find((known) => known === k) ?? null;
}

/** When he first ran on this PC, or null where that isn't known. */
export async function firstDay(): Promise<Date | null> {
  const at = await invoke<unknown>(CMD.firstDay);
  return typeof at === "number" && Number.isSafeInteger(at) && at > 0 ? new Date(at * 1000) : null;
}

/** Whether he starts with Windows now. */
export async function autostartStatus(): Promise<AutostartStatus | null> {
  return parseAutostart(await invoke<unknown>(CMD.autostartStatus));
}

/** Start him with Windows, or stop: how it stands after, or the shell's
 * refusal. */
export async function setAutostart(on: boolean): Promise<AutostartStatus | null> {
  return parseAutostart(await invoke<unknown>(CMD.setAutostart, args.setAutostart(on)));
}

/** His voice now: whether it is there, and any fetch. */
export async function voiceStatus(): Promise<VoiceStatus | null> {
  return parseVoiceStatus(await invoke<unknown>(CMD.voiceStatus));
}

/** Fetch his voice: the status as the fetch starts (it goes on in the
 * shell, told by VOICE_STATUS_EVENT), or the shell's refusal. */
export async function fetchVoice(): Promise<VoiceStatus | null> {
  return parseVoiceStatus(await invoke<unknown>(CMD.fetchVoice));
}

/** A line of his in `voice`, whichever he speaks in now: its samples, or
 * why not. */
export const hearVoice = (voice: string): Promise<Spoken> => spokenBy(() => invoke<unknown>(CMD.hearVoice, args.hearVoice(voice)));

/** The microphones Windows has, by the names it shows, and the one it would
 * choose itself, if there is any. */
export interface Microphones {
  default: string | null;
  names: string[];
}

export function parseMicrophones(v: unknown): Microphones | null {
  const o = obj(v);
  if (!o || !Array.isArray(o.names) || !o.names.every((n): n is string => typeof n === "string")) return null;
  if (o.default !== null && typeof o.default !== "string") return null;
  return { default: o.default, names: [...o.names] };
}

export async function microphones(): Promise<Microphones | null> {
  return parseMicrophones(await invoke<unknown>(CMD.microphones));
}

/** His voices, in the order they are offered (the shell's
 * kokoro_tts::PRESET_VOICES; the fixture's voice.presets holds both). */
export const VOICES: readonly { id: string; name: string }[] = [
  { id: "af_heart", name: "Aria — warm (US)" },
  { id: "af_bella", name: "Bella — bright (US)" },
  { id: "af_aoede", name: "Aoede — clear (US)" },
  { id: "am_michael", name: "Michael — deep (US)" },
  { id: "am_puck", name: "Puck — lively (US)" },
  { id: "bf_emma", name: "Emma — soft (UK)" },
  { id: "bm_george", name: "George — crisp (UK)" },
];
/** The one he speaks in when his settings name none of them. */
export const VOICE_DEFAULT = "bm_george";

/** How well he heard the owner as the microphone was tried (the shell's
 * audio_in::Heard; the fixture's triedSamples holds both). */
export const HEARD = ["well", "faint", "nothing"] as const;
export type Heard = (typeof HEARD)[number];

/** What came of a try: null when it was stopped before that could be told. */
export function parseTried(v: unknown): Heard | null {
  const heard = obj(v)?.heard;
  return (HEARD as readonly unknown[]).includes(heard) ? (heard as Heard) : null;
}

/** Try the microphone, for ten seconds at most, told of by MIC_LEVEL_EVENT
 * as it goes: how well he heard, once it is over, or the shell's refusal. */
export async function tryMicrophone(): Promise<Heard | null> {
  return parseTried(await invoke<unknown>(CMD.tryMicrophone));
}

/** That's enough of it. */
export async function stopTrying(): Promise<void> {
  await invoke(CMD.stopTrying);
}

export function parseMicLevel(v: unknown): number | null {
  const level = obj(v)?.level;
  return typeof level === "number" && level >= 0 && level <= 1 ? level : null;
}

/** Microphone off, or on again: told by SETTINGS_EVENT once it is. */
export async function muteMicrophone(on: boolean): Promise<void> {
  await invoke(CMD.muteMicrophone, args.muteMicrophone(on));
}

/** Whether the brain Fritz runs can hear, and any fetch. */
export async function hearingStatus(): Promise<HearingStatus | null> {
  return parseHearingStatus(await invoke<unknown>(CMD.hearingStatus));
}

/** Fetch what it hears with, as fetchVoice does his voice (told by
 * HEARING_STATUS_EVENT). His brain starts again once it is here. */
export async function fetchHearing(): Promise<HearingStatus | null> {
  return parseHearingStatus(await invoke<unknown>(CMD.fetchHearing));
}

/** Whether the brain Fritz runs has what it reads Google with, and any
 * fetch. */
export async function googlePartsStatus(): Promise<PartsStatus | null> {
  return parsePartsStatus(await invoke<unknown>(CMD.googlePartsStatus));
}

/** Fetch them, as fetchHearing does his hearing (told by
 * GOOGLE_PARTS_EVENT). He takes them up as he next starts. */
export async function fetchGoogleParts(): Promise<PartsStatus | null> {
  return parsePartsStatus(await invoke<unknown>(CMD.fetchGoogleParts));
}

/** Stop the fetch under way at its next piece: the status as it is asked
 * (its end is told by GOOGLE_PARTS_EVENT). */
export async function stopGoogleParts(): Promise<PartsStatus | null> {
  return parsePartsStatus(await invoke<unknown>(CMD.stopGoogleParts));
}

/** Remove them: the status after, or the shell's refusal (they are being
 * fetched, or his brain is reading Google with them). */
export async function removeGoogleParts(): Promise<PartsStatus | null> {
  return parsePartsStatus(await invoke<unknown>(CMD.removeGoogleParts));
}

/** Whether the cinema has its converter, and any fetch; the fetch itself
 * (told by CONVERTER_EVENT), its stop, and the converter's removal, which is
 * refused while it is being fetched or cuts a film. */
export async function converterStatus(): Promise<ConverterStatus | null> {
  return parseConverterStatus(await invoke<unknown>(CMD.converterStatus));
}
export async function fetchConverter(): Promise<ConverterStatus | null> {
  return parseConverterStatus(await invoke<unknown>(CMD.fetchConverter));
}
export async function stopConverter(): Promise<ConverterStatus | null> {
  return parseConverterStatus(await invoke<unknown>(CMD.stopConverter));
}
export async function removeConverter(): Promise<ConverterStatus | null> {
  return parseConverterStatus(await invoke<unknown>(CMD.removeConverter));
}

/** The web server at the cinema's door, as the converter is. */
export async function webServerStatus(): Promise<WebServerStatus | null> {
  return parseWebServerStatus(await invoke<unknown>(CMD.webServerStatus));
}
export async function fetchWebServer(): Promise<WebServerStatus | null> {
  return parseWebServerStatus(await invoke<unknown>(CMD.fetchWebServer));
}
export async function stopWebServer(): Promise<WebServerStatus | null> {
  return parseWebServerStatus(await invoke<unknown>(CMD.stopWebServer));
}
export async function removeWebServer(): Promise<WebServerStatus | null> {
  return parseWebServerStatus(await invoke<unknown>(CMD.removeWebServer));
}

/** How the cinema's door stands (told by DOOR_EVENT too); its name kept, with
 * the key that has it led here (null leaves the one there is, and an empty one
 * forgets it); Windows' rule for it made or taken away, which Windows asks
 * about first; and the door opened for a few minutes, or closed again. Each
 * throws why it wasn't done. */
/** Whether there is a cinema here, and how it runs (told by CINEMA_EVENT). */
export async function cinemaStatus(): Promise<CinemaStatus | null> {
  return parseCinemaStatus(await invoke<unknown>(CMD.cinemaStatus));
}

/** Switch it on or off. The shell's refusal says why it wasn't. */
export async function setCinemaOn(on: boolean): Promise<CinemaStatus | null> {
  return parseCinemaStatus(await invoke<unknown>(CMD.setCinemaOn, args.setCinemaOn(on)));
}

export async function doorStatus(): Promise<DoorStatus | null> {
  return parseDoorStatus(await invoke<unknown>(CMD.doorStatus));
}
export async function setDoorName(name: string, key: string | null): Promise<DoorStatus | null> {
  return parseDoorStatus(await invoke<unknown>(CMD.setDoorName, args.setDoorName(name, key)));
}
export async function setDoorRule(there: boolean): Promise<DoorStatus | null> {
  return parseDoorStatus(await invoke<unknown>(CMD.setDoorRule, args.setDoorRule(there)));
}
export const tryDoor = (on: boolean) => invoke<void>(CMD.tryDoor, args.tryDoor(on));

/** The Google client and address the settings of the brain beside him
 * have. */
export async function googleClient(): Promise<GoogleClient | null> {
  return parseGoogleClient(await invoke<unknown>(CMD.googleClient));
}

/** Keep a client and address in them (`secret` null keeps the one there,
 * for the same client): what they have then, or the shell's refusal. */
export async function setGoogleClient(id: string, secret: string | null, address: string): Promise<GoogleClient | null> {
  return parseGoogleClient(await invoke<unknown>(CMD.setGoogleClient, args.setGoogleClient(id, secret, address)));
}

/** Whether the brain beside him is signed in to Google, whether he reads it
 * as he starts, and how a sign-in stands. */
export async function googleAccount(): Promise<GoogleAccount | null> {
  return parseGoogleAccount(await invoke<unknown>(CMD.googleAccount));
}

/** Begin a sign-in, for the brain Fritz runs: how it stands as it begins
 * (it goes on, and ends, by GOOGLE_SIGN_IN_EVENT). */
export async function signInToGoogle(): Promise<GoogleAccount | null> {
  return parseGoogleAccount(await invoke<unknown>(CMD.signInToGoogle));
}

/** Open the sign-in's page on Google again. */
export async function openGoogleSignIn(): Promise<GoogleAccount | null> {
  return parseGoogleAccount(await invoke<unknown>(CMD.openGoogleSignIn));
}

/** Stop the sign-in (its end is told by GOOGLE_SIGN_IN_EVENT). */
export async function stopGoogleSignIn(): Promise<GoogleAccount | null> {
  return parseGoogleAccount(await invoke<unknown>(CMD.stopGoogleSignIn));
}

/** Whether he reads Google as he starts, into his settings. */
export async function setGoogleEnabled(on: boolean): Promise<GoogleAccount | null> {
  return parseGoogleAccount(await invoke<unknown>(CMD.setGoogleEnabled, args.setGoogleEnabled(on)));
}

/** Forget his sign-in (and with `clientToo`, the client and address): how
 * it stands then, or the shell's refusal. */
export async function forgetGoogle(clientToo: boolean): Promise<GoogleAccount | null> {
  return parseGoogleAccount(await invoke<unknown>(CMD.forgetGoogle, args.forgetGoogle(clientToo)));
}

/** Whether there is a newer version of him, as far as he knows. */
export async function updateStatus(): Promise<UpdateStatus | null> {
  return parseUpdateStatus(await invoke<unknown>(CMD.updateStatus));
}

/** Look for one now: how it stands once he has. */
export async function lookForUpdate(): Promise<UpdateStatus | null> {
  return parseUpdateStatus(await invoke<unknown>(CMD.lookForUpdate));
}

/** Fetch the one that was found: the status as it begins (it goes on in the
 * shell, told by UPDATE_STATUS_EVENT), or the shell's refusal. */
export async function fetchUpdate(): Promise<UpdateStatus | null> {
  return parseUpdateStatus(await invoke<unknown>(CMD.fetchUpdate));
}

/** No more of fetching it, or of waiting to restart for it. */
export async function stopUpdate(): Promise<UpdateStatus | null> {
  return parseUpdateStatus(await invoke<unknown>(CMD.stopUpdate));
}

/** Put in the one that is here: once he has finished speaking he goes, and
 * starts again as it. As fetchUpdate. */
export async function updateFritz(): Promise<UpdateStatus | null> {
  return parseUpdateStatus(await invoke<unknown>(CMD.updateFritz));
}

/** The brain Fritz runs now. */
export async function brainHostStatus(): Promise<BrainHost | null> {
  return parseBrainHost(await invoke<unknown>(CMD.brainHostStatus));
}

/** Have Fritz run his brain, or leave that to the owner; what comes of it
 * is told by BRAIN_HOST_EVENT. */
export async function setBrainHosted(on: boolean): Promise<void> {
  await invoke(CMD.setBrainHosted, args.setBrainHosted(on));
}

/** Stop the brain Fritz runs and start it anew. */
export async function restartBrain(): Promise<void> {
  await invoke(CMD.restartBrain);
}

export async function getSettings(): Promise<ControlSettings | null> {
  return parseSettings(await invoke<unknown>(CMD.getSettings));
}

/** Change one setting; the settings after it, or the shell's refusal. */
export async function setSetting(path: string, value: unknown): Promise<ControlSettings | null> {
  return parseSettings(await invoke<unknown>(CMD.setSetting, args.setSetting(path, value)));
}

/** Give a tour (plan 20), from its start or from where the last one stopped:
 * refused while he can't be shown, or one is on. */
export async function startTour(carryOn = false): Promise<void> {
  await invoke(CMD.tourStart, args.startTour(carryOn));
}

/** The shell says where the last tour stopped, as that changes and as each
 * ends: this window's alone, and before it is brought back. */
export const TOUR_LEFT_EVENT = "tour:left";

/** A tour that stopped before its last step: why, and the step it was on. */
export interface LeftOff {
  why: CutShort;
  step: number;
}
/** What stops a tour short: not its own end, nor Fritz quitting. */
export type CutShort = Exclude<TourStop, "finished" | "quit">;

/** `seq` grows with every change of the tour, so the newest is known. */
export interface TourLeft {
  seq: number;
  left: LeftOff | null;
}

const isCutShort = (v: unknown): v is CutShort => (TOUR_STOPS as readonly unknown[]).includes(v) && v !== "finished" && v !== "quit";

export function parseTourLeft(v: unknown): TourLeft | null {
  const o = obj(v);
  const n = (x: unknown): x is number => typeof x === "number" && Number.isSafeInteger(x) && x >= 0;
  if (!o || !n(o.seq)) return null;
  if (o.left === null) return { seq: o.seq, left: null };
  const l = obj(o.left);
  if (!l || !isCutShort(l.why) || !n(l.step) || l.step >= TOUR.steps.length - 1) return null;
  return { seq: o.seq, left: { why: l.why, step: l.step } };
}

/** Where the last tour stopped, if there is any of it to carry on. */
export async function tourLeft(): Promise<TourLeft | null> {
  return parseTourLeft(await invoke<unknown>(CMD.tourLeft));
}

export async function setParked(on: boolean): Promise<AvatarStatus | null> {
  return parseStatus(await invoke<unknown>(CMD.setParked, args.setParked(on)));
}

export async function avatarStatus(): Promise<AvatarStatus | null> {
  return parseStatus(await invoke<unknown>(CMD.avatarStatus));
}

export async function avatarModel(): Promise<ModelInfo | null> {
  return parseModelInfo(await invoke<unknown>(CMD.avatarModel));
}

export async function openFolder(which: Folder): Promise<void> {
  await invoke(CMD.openFolder, args.openFolder(which));
}

export async function reloadModel(): Promise<void> {
  await invoke(CMD.reloadModel);
}

/** Have the owner choose a model of theirs in Windows' own window, and him
 * put it on; null when they chose none. */
export async function chooseModel(): Promise<ControlSettings | null> {
  return parseSettings(await invoke<unknown>(CMD.chooseModel));
}

/** Where to open (`FRITZ_SHOW_SETTINGS=appearance`, or the first run with
 * no token yet), if anywhere. */
export async function controlOpening(): Promise<Opening | null> {
  return parseOpening(await invoke<unknown>(CMD.controlOpening));
}

export async function arrange(): Promise<void> {
  await invoke(CMD.mode, args.mode("arrange"));
}

/** Whether there is a token (the window is never given the token itself). */
export async function getTokenPresent(): Promise<boolean> {
  return (await invoke<unknown>(CMD.getTokenPresent)) === true;
}

/** Save the token the owner pasted; the shell's refusal says why not. The
 * avatar's page connects with it at once. */
export async function setToken(token: string): Promise<void> {
  await invoke(CMD.setToken, args.setToken(token));
}

export async function companionStatus(): Promise<LinkStatus | null> {
  return parseCompanionStatus(await invoke<unknown>(CMD.companionStatus));
}

/** Have the avatar's page connect again now. */
export async function companionConnect(): Promise<void> {
  await invoke(CMD.companionConnect);
}

/** Ask the brain something, through his window: the reply shows in his
 * bubble. The shell's refusal says why not (nothing to ask, his window
 * closed, not connected). */
export async function companionSay(text: string): Promise<void> {
  await invoke(CMD.companionSay, args.companionSay(text));
}

/** The brain's answer to Settings › About you: its words, whether Guild
 * Wars 2 is on there, and whether it holds a key for this desk now (null:
 * it couldn't tell). */
export interface Gw2Answer {
  text: string;
  enabled: boolean;
  held: boolean | null;
}

/** The shell's `gw2_ask` answer, or null when it isn't one. */
export function parseGw2Answer(v: unknown): Gw2Answer | null {
  const o = obj(v);
  if (!o || typeof o.text !== "string" || typeof o.enabled !== "boolean") return null;
  if (!(o.held === null || typeof o.held === "boolean")) return null;
  return { text: o.text, enabled: o.enabled, held: o.held };
}

/** Ask the brain, through his window, to register `key` (register only),
 * or to say or forget the key it holds. The shell's refusal says why not
 * (his window closed, not connected, no answer in time, a key that may
 * not cross the network). */
export async function gw2Ask(action: Gw2Action, key?: string): Promise<Gw2Answer> {
  const answer = parseGw2Answer(await invoke<unknown>(CMD.gw2Ask, args.gw2Ask(action, key)));
  if (answer === null) throw "His brain's answer didn't make sense.";
  return answer;
}

/** Have the brain begin a new conversation at this desk, through his window:
 * what it says once the old one is deleted. The shell's refusal says why it
 * isn't. */
export async function beginAfresh(): Promise<string> {
  return await invoke<string>(CMD.beginAfresh);
}

/** What he says of his banner on Discord, whether it is up (null: there is
 * nothing to be done about it from here), and the picture itself, a PNG in
 * base64 ("" when he has none to show). */
export interface BannerAnswer {
  text: string;
  up: boolean | null;
  picture: string;
}

/** The shell's `banner_ask` answer, or null when it isn't one. */
export function parseBannerAnswer(v: unknown): BannerAnswer | null {
  const o = obj(v);
  if (!o || typeof o.text !== "string" || !(o.up === null || typeof o.up === "boolean")) return null;
  if (typeof o.picture !== "string" || !/^[A-Za-z0-9+/]*={0,2}$/.test(o.picture)) return null;
  return { text: o.text, up: o.up, picture: o.picture };
}

/** What his brain says of the owner's films, and how things stand after it. */
export type PlexAnswer = Omit<PlexSaid, "type" | "ask_id">;

/** The shell's `plex_ask` answer, or null when it isn't one. */
export function parsePlexAnswer(v: unknown): PlexAnswer | null {
  const said = { ...obj(v), type: "plex_said", ask_id: "" };
  if (!isServerFrame(said) || said.type !== "plex_said") return null;
  const { text, done, state, places, people, cinema } = said;
  return { text, done, state, places, people, cinema: cinema ?? null };
}

/** Ask the brain about the owner's Plex server, or have it do something about
 * it. The shell's refusal says why there is no answer. */
export async function plexAsk(ask: PlexAsked): Promise<PlexAnswer> {
  const answer = parsePlexAnswer(await invoke<unknown>(CMD.plexAsk, args.plexAsk(ask)));
  if (answer === null) throw "His brain's answer didn't make sense.";
  return answer;
}

/** Open Plex's page on which the owner lets him in, as his brain gave it. */
export async function openPlexApproval(url: string): Promise<void> {
  await invoke(CMD.openPlexApproval, args.openPlexApproval(url));
}

/** The folder of films or shows the owner chose, or null for none. */
export async function chooseFilms(): Promise<string | null> {
  const folder = await invoke<unknown>(CMD.chooseFilms);
  return typeof folder === "string" ? folder : null;
}

/** Whether Plex Media Server is on this PC, and what is being done about it. */
export async function plexServerStatus(): Promise<PlexServer | null> {
  return parsePlexServer(await invoke<unknown>(CMD.plexServerStatus));
}

/** Ask Plex which version it has. The shell's refusal says why there is none
 * to put in. */
export async function lookForPlex(): Promise<PlexOffer> {
  const offer = parsePlexOffer(await invoke<unknown>(CMD.lookForPlex));
  if (offer === null) throw "What the shell said of Plex's version didn't make sense.";
  return offer;
}

/** Fetch the one just looked for, and put it in (told by PLEX_SERVER_EVENT). */
export async function installPlex(): Promise<PlexServer | null> {
  return parsePlexServer(await invoke<unknown>(CMD.installPlex));
}

/** Stop that fetch at its next piece. */
export async function stopPlexInstall(): Promise<PlexServer | null> {
  return parsePlexServer(await invoke<unknown>(CMD.stopPlexInstall));
}

/** Start the server; one that has no owner yet, anew: that opens the page to
 * claim it on. */
export async function startPlex(): Promise<PlexServer | null> {
  return parsePlexServer(await invoke<unknown>(CMD.startPlex));
}

/** Have the brain, through his window, show his banner on Discord, put it up
 * or take it down. The shell's refusal says why it didn't. */
export async function bannerAsk(action: BannerAction): Promise<BannerAnswer> {
  const answer = parseBannerAnswer(await invoke<unknown>(CMD.bannerAsk, args.bannerAsk(action)));
  if (answer === null) throw "His brain's answer didn't make sense.";
  return answer;
}
