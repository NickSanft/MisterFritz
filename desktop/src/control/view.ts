/**
 * What the control window says, from what the shell reports: pure, so it is
 * tested without a window.
 */
import type { AvatarStatus } from "../avatar/status";
import type { LinkStatus } from "../shared/companion";
import type { CinemaEvening, CinemaFilm, CinemaLast } from "../shared/protocol";
import type { AutostartStatus, BrainHost, CutShort, DoorStatus, PartsStatus, Heard, HookStatus, HearingStatus, HotkeyAction, HotkeyTyped, LeftOff, Microphones, ModelInfo, UpdateStatus, VoiceProgress, VoiceStatus, WebServerStatus } from "./api";
import { winNamed } from "../shared/keys";
import { TOUR } from "../shared/tour";
import { HOST_TITLES, connectionLines, type ConnectionLines } from "../shared/link";

/** Whether the brain's address is this PC (a loopback host): shared/companion's,
 * beside privateUrl, which Settings › About you asks. */
export { onThisPc } from "../shared/companion";

/** What his quiet does, and where the owner asks for it themself (R16). */
export const QUIET_DESC =
  "While a fullscreen app is in front, you're presenting or a focus session is on, his reminders wait, he has no habits "
  + "and he goes to no card. For the same at any time, choose Quiet for an hour or Quiet until I say from his menu or the "
  + "tray: he still answers what you ask him.";

/** How long he has been here, for About (plan 28, F20): from his first day on
 * this PC to `now`, by the calendar. Null for a day that hasn't come yet. */
export function serviceLine(first: Date, now: Date): { since: string; days: string } | null {
  const day = (d: Date): number => Date.UTC(d.getFullYear(), d.getMonth(), d.getDate());
  const days = Math.round((day(now) - day(first)) / 86_400_000);
  if (days < 0) return null;
  return {
    since: `In your service since ${new Intl.DateTimeFormat("en", { dateStyle: "long" }).format(first)}`,
    days: days === 0 ? "Today is his first day on this PC." : days === 1 ? "One day on this PC." : `${days} days on this PC.`,
  };
}

/** What keeping him out of screen shares takes, and what it can't (R16). */
export const SHARING_DESC =
  "What you share, record or take a screenshot of shows what is behind him instead: himself and his bubble, the Ask Fritz "
  + "box, What he said and the tour's panel. A remote control app won't show him either. His voice is still heard, and "
  + "Settings, his menu and the study scene still show: its cards, and the copy of them in Settings › Layout, have his last "
  + "answer, your agenda, what is in your inbox and your reminders on them (Settings › Appearance turns the scene off, and the copy then only names them).";
/** Windows refused one of his windows as he started, or as it was made. */
export const SHARING_REFUSED =
  "Windows is letting screen shares show some of him all the same. Turn this off and on again, or start him again.";

/** What Settings › Fritz › Clicks on him says the switch does. */
export const CLICKS_DESC =
  "Double-click him to ask him something; right-click him for his menu. A click on his body is his and never reaches the window behind; around him, clicks go through. A click on one of his cards that has more to say, on your bare desktop, opens it or shuts it. While he or such a card is there to click, Fritz watches the mouse buttons across the desktop to tell a click on either from one beside it. He keeps no record of where you click.";

/** What *Give a tour* does (plan 20). */
export const TOUR_DESC =
  "He shows you what he can do in about two minutes, then goes back as he was. Your keys, a question, Hide or Arrange stop it.";

/** Why a tour stopped, as its row says it (plan 22, R30): only what is known
 * of it. A key stops it as it is pressed, whatever comes of the press. */
export const TOUR_STOPPED: Readonly<Record<CutShort, string>> = {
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
};

/** *Give a tour*'s row. `waits` is what it waits for, if anything; `left`,
 * where the last one stopped. `carryOn`: the step it can go on from, by its
 * name; none when it stopped on its first. */
export interface TourRow {
  desc: string;
  carryOn: string | null;
}

export function tourRow(left: LeftOff | null, waits: string | null): TourRow {
  if (left === null) return { desc: waits ?? TOUR_DESC, carryOn: null };
  const carryOn = left.step > 0 ? (TOUR.steps[left.step]?.title ?? null) : null;
  const next = waits ?? (carryOn === null ? TOUR_DESC : `Carry on from ${carryOn}?`);
  return { desc: `${TOUR_STOPPED[left.why]} ${next}`, carryOn };
}

/** What *Start with Windows* does. */
export const AUTOSTART_DOES = "When you sign in to Windows, he starts as he was left, shown or hidden.";

/** Settings › Fritz › Start with Windows (and the first run's last step):
 * what it does, and the exe it starts while it is on; or that Task
 * Manager has turned it off, which is turned back on there. */
export function autostartLine(s: AutostartStatus | null): string {
  if (s?.state === "offInTaskManager") return "Turned off in Task Manager's Startup apps: turn it back on there.";
  if (s?.state === "on" && s.target) return `${AUTOSTART_DOES} It starts ${s.target}.`;
  return AUTOSTART_DOES;
}

/** Bytes as a person reads them, in thousands: 2.4 KB, 92.4 MB, as
 * fetch_voice.py and the READMEs say his voice's sizes (megabytes() is in
 * 1024s, as Windows shows a file). */
export function bytesLine(n: number): string {
  return n >= 100_000 ? `${(n / 1e6).toFixed(1)} MB` : `${(n / 1e3).toFixed(1)} KB`;
}

const fetchingLine = (f: VoiceProgress): string =>
  f.file === "" ? "Looking at what is here already…" : `Fetching ${f.file}: ${bytesLine(f.got)} of ${bytesLine(f.of)}.`;

/** Settings › Voice: a fetch's progress, or whether his voice is here, or
 * what a fetch would fetch (naming what is missing when it is a file or
 * two). */
export function voiceLine(s: VoiceStatus | null): string {
  if (!s) return "Not known yet.";
  if (s.fetching) return fetchingLine(s.fetching);
  if (s.installed) return "Here. He speaks his answers to what you ask him aloud.";
  const [a, b] = s.missing;
  const which = s.missing.length === 1 ? ` (${a} is missing)` : s.missing.length === 2 ? ` (${a} and ${b} are missing)` : "";
  return `Not here yet${which}. Fetching it takes about ${bytesLine(s.size)} from GitHub and PyPI, once, and every file is checked before it is kept.`;
}

/** Settings › Voice, *How he sounds*: `saying`, a line of his being made or
 * played to choose it by. */
export function soundsLine(saying: "making" | "playing" | null): string {
  if (saying === "making") return "A moment, while he finds his voice. The first line takes him a few seconds.";
  return "The voice he speaks in. Press Hear him, and he says a line in it.";
}

/** Settings › Voice: reading typed answers aloud. `hosted`: Fritz runs his
 * brain, which is as new as he is; an older one answers in writing alone. */
export function readTypedLine(hosted: boolean): string {
  const line = "He answers aloud what you say to him. With this on, he answers aloud what you type as well, unless he is keeping quiet.";
  return hosted ? line : `${line} A brain you run yourself has to be as new as he is.`;
}

/** Settings › Voice: the microphone's row. `saved` is the one the settings
 * name, null for Windows' own choice. */
export function microphoneLine(list: Microphones | null, saved: string | null, muted: boolean, trying: boolean): string {
  if (!list) return "Not known yet.";
  if (trying) return "Say something to him: the bar is how loudly he hears you. None of it is kept.";
  if (list.names.length === 0) return "There is no microphone for him to hear you with.";
  const which = saved !== null && !list.names.includes(saved)
    ? "It isn't connected, so he uses Windows' own choice until it is."
    : "What he hears you with, while you hold push-to-talk.";
  return muted ? `${which} It is off now.` : `${which} Press Try it to see whether he hears you.`;
}

/** Read out as it is tried: the line above is for who sees the bar. */
export const TRYING_SAID = "He is listening: say something to him.";

/** What came of trying it. */
export const HEARD_LINES: Record<Heard, string> = {
  well: "He heard you well.",
  faint: "He could hardly hear you. Speak nearer to it, or turn it up in Windows' sound settings, and try it again.",
  nothing: "He heard nothing. It may be off by a switch of its own, or not be the one you're speaking into.",
};

/** Settings › Voice: Microphone off. */
export const MIC_OFF_DESC =
  "Keeps the microphone shut, whatever you hold, and leaves push-to-talk's key to other apps. The tray and his menu have the same switch.";

/** Settings › Voice: the same, of what his brain hears with. */
export function hearingLine(s: HearingStatus | null): string {
  if (!s) return "Not known yet.";
  if (s.fetching) return fetchingLine(s.fetching);
  if (s.here) return "Here. He hears you while you hold push-to-talk, and your voice messages on Discord. Both are turned into words on this PC.";
  const how = s.size
    ? `Fetching it takes about ${bytesLine(s.size)} from PyPI and Hugging Face, once, and every file is checked before it is kept.`
    : "It is fetched already, and has only to be unpacked.";
  return `Not here yet, so you type to him. ${how} Then his brain starts again, and he hears you while you hold push-to-talk.`;
}

/** Settings › Google: the same, of what his brain reads Google with. */
export function googlePartsLine(s: PartsStatus | null): string {
  if (!s) return "Not known yet.";
  if (s.fetching) return fetchingLine(s.fetching);
  if (s.here) return "Here. He takes them up as he next starts.";
  const how = s.size
    ? `Fetching them takes about ${bytesLine(s.size)} from PyPI, once, and each is checked before it is kept.`
    : "They are fetched already, and have only to be unpacked.";
  return `Not here yet. What he reads Google with isn't in his installer. ${how}`;
}

/** Settings › Plex: the same, of what cuts a film for the cinema. */
export function converterLine(s: PartsStatus | null): string {
  if (!s) return "Not known yet.";
  if (s.fetching) return fetchingLine(s.fetching);
  if (s.here) return "ffmpeg is here. It cuts a film into the pieces that are sent, on this PC, and leaves your files as they are.";
  const how = s.size
    ? `Fetching it takes about ${bytesLine(s.size)} from GitHub, where its Windows builds are published, once, and it is checked before it is kept.`
    : "It is fetched already, and has only to be unpacked.";
  return `Not here yet, so no film can be cut. It is ffmpeg, a free program of its own. ${how}`;
}

/** What the cinema sends and keeps, as its films' cards on Discord have it. */
const gb = (bytes: number): string => (bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`);
const cameLine = (came: number, served: number): string =>
  came === 0 ? "Nobody came." : `${came === 1 ? "1 person" : `${came} people`} came, and ${gb(served)} went out.`;

/** Settings › Plex › The cinema: an evening that is on. */
export function eveningLine(one: CinemaEvening): string {
  const until = new Date(one.until * 1000).toLocaleTimeString([], { timeStyle: "short" });
  const came = one.came === 0 ? "Nobody has come yet." : one.came === 1 ? `1 person has come, and ${gb(one.served)} went out.` : `${one.came} people have come, and ${gb(one.served)} went out.`;
  return `An evening is on, until ${until} at the latest. ${came}`;
}

/** And a film that is made ready for one. */
export function filmLine(one: CinemaFilm): string {
  if (one.broken) return `Some of it couldn't be cut, so it would stop there. It takes ${gb(one.size)} of the disk.`;
  if (one.done < 1) return `It is being made ready: ${Math.floor(one.done * 100)}% so far.`;
  return `It is ready to be shown, and takes ${gb(one.size)} of the disk.`;
}

/** And how the last evening went. */
export function lastEveningLine(last: CinemaLast): string {
  const when = new Date(last.at * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
  return `It ended on ${when}. ${last.came === null || last.served === null ? "How many came isn't known: the cinema stopped before he could ask it." : cameLine(last.came, last.served)}`;
}

/** Settings › Plex: the same, of the web server at the cinema's door. */
export function webServerLine(s: WebServerStatus | null): string {
  if (!s) return "Not known yet.";
  if (s.fetching) return fetchingLine(s.fetching);
  const from = `about ${bytesLine(s.size)} from GitHub, where its makers publish it`;
  if (s.newer) return `Caddy ${s.version} is here, and ${s.newer} is out. It reads whatever strangers send, so take the newer one: ${from}.`;
  if (s.here) return `Caddy ${s.version} is here. It reads what comes to the port, boxed in, and lets nothing past without an evening's link.`;
  return `Not here yet. It is Caddy, a free web server. Fetching it takes ${from}, once, and it is checked before it is kept.`;
}

/** The same place: whether its door is open, and what came to it. One that
 * failed to open says why in this one's place. */
export function doorLine(s: DoorStatus): string {
  const n = s.turned ?? 0;
  const turned = `${n === 1 ? "one caller without a link was" : `${n} callers without a link were`} turned away.`;
  switch (s.opened) {
    case "opening":
      // He serves nobody without one.
      if (!s.certificate) return "Its certificate is fetched first, which can take a minute.";
      return s.certificate.well ? "One moment…" : "Nobody comes in before it has a certificate. It is asked for again by itself.";
    case "open": {
      const how = s.evening ? "For as long as the evening lasts. Plug this PC in: it stays awake for it, but on battery Windows lets it sleep all the same." : "For five minutes at most.";
      const came = n > 0 ? ` So far ${turned}` : "";
      return how + came;
    }
    case "failed":
      return "";
    default:
      return n > 0 ? `Nothing listens there. The last time it was open, ${turned}` : "Nothing listens there but while an evening is on.";
  }
}

/** Settings › About › Newer versions: how it stands, in a word or two. */
export function updateTitle(s: UpdateStatus | null): string {
  switch (s?.stage) {
    case "found":
      return `${s!.version} is out`;
    case "fetching":
      return `Fetching ${s!.version}`;
    case "ready":
      return `${s!.version} is here`;
    case "waiting":
    case "updating":
      return `Updating to ${s!.version}`;
    default:
      return "Newer versions";
  }
}

/** How much of it is here while it is fetched, from 0 to 1. */
export function updateShare(s: UpdateStatus | null): number | null {
  return s?.stage === "fetching" && s.size ? Math.min(s.got / s.size, 1) : null;
}

/** And what updating to it does, or how far it is: `onQuit` is whether one
 * that is here goes in as he is quit, `hosted` whether his brain goes with
 * him. */
export function updateLine(s: UpdateStatus | null, { onQuit, hosted }: { onQuit: boolean; hosted: boolean }): string {
  if (!s) return "Not known yet.";
  if (!s.available) return "His installer didn't put this copy here, so he can't update it. Each new version is on his releases page.";
  const when = s.looked === null ? "" : new Date(s.looked).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
  if (s.stopping) return "Stopping…";
  switch (s.stage) {
    case "idle":
      return "He hasn't looked since he started.";
    case "looking":
      return "Looking…";
    case "newest":
      return `This is the newest. He last looked on ${when}.`;
    case "found":
      return `Updating fetches it (${bytesLine(s.size)}, from GitHub) and checks it, while he carries on. Then you choose when it goes in. What he knows and how he is set up stay as they are.`;
    case "fetching":
      return `${bytesLine(s.got)} of ${bytesLine(s.size)}.`;
    case "ready":
      return [
        onQuit ? "It goes in when you quit Fritz from his menu. Or restart him now: he is back in a few minutes." : "It goes in when you restart him here: he is back in a few minutes.",
        hosted ? (onQuit ? "Either" : "That").concat(" cuts short what he is answering on Discord.") : "",
      ].join(" ").trim();
    case "waiting":
      return "He goes once he has finished what he is saying here.";
    case "updating":
      return `He closes now, and starts again as ${s.version} in a few minutes.`;
  }
}

/** Settings › Diagnostics › The mouse hook: in or out and why, how quick
 * it is, how often it went quiet and was put back (Windows dropped it, or
 * the mouse was over an app run as administrator, which Windows never
 * shows it), and whether it failed. */
export function hookLine(s: HookStatus | null): string {
  if (!s) return "Not known.";
  const slowest = `${(s.slowestMicros / 1000).toFixed(2)} ms`;
  const head = s.installed
    ? s.events > 0
      ? `In while he or a card that opens is there to click; the slowest answer took ${slowest}.`
      : "In while he or a card that opens is there to click."
    : s.why
      ? `Out: ${s.why}.`
      : "Out.";
  const back = s.putBack > 0
    ? ` It went quiet ${s.putBack === 1 ? "once" : `${s.putBack} times`} while the mouse moved, and Fritz put it back${s.putBack === 1 ? "" : " each time"}.`
    : "";
  const failed = !s.panicked
    ? ""
    : s.installed
      ? " It failed, and lets every click through until it is put in again: turn Clicks on him off and on."
      : " It failed, and lets every click through until it goes in again.";
  return head + back + failed;
}

/** The shell's word (hook.rs) for a hook Windows won't take. */
export const HOOK_REFUSED = "Windows refused it";

/** What *Clicks on him* says while it is on and doesn't work: what the
 * hook's own line says is under Advanced. null: it works, or is out for a
 * reason of its own. */
export function clicksAlert(s: HookStatus | null): string | null {
  if (s?.installed && s.panicked) {
    return "This stopped working, so every click goes through him. Turn it off and on again, and it works.";
  }
  if (s?.on && s.why === HOOK_REFUSED) {
    return "Windows won't let Fritz see clicks just now, so every one goes through him. He keeps trying.";
  }
  return null;
}

/** What each setting changed here is called when it can't be: "Couldn't
 * change …". Each is by its path in his settings, which is also the name its
 * row goes by (failures.ts). */
export const CHANGES = {
  "audio.inputDevice": "which microphone he hears you with",
  "audio.readTyped": "whether he reads typed answers aloud",
  "audio.ttsVoice": "how he sounds",
  "avatar.clicks": "whether you can click him",
  "avatar.hiddenFromCapture": "whether screen shares show him",
  "avatar.lookatCursor": "whether his eyes follow the cursor",
  "brain.url": "his brain's address",
  "cinema.disk": "what the cinema may take of the disk",
  "cinema.line": "what your line sends",
  "cards.agenda": "whether your agenda shows",
  "cards.agendaTitles": "how much your agenda says",
  "cards.bells": "whether his bells show",
  "cards.bellWords": "how much his bells say",
  "cards.clock": "whether the clock shows",
  "cards.desk": "whether his desk shows",
  "cards.deskWords": "how much his desk says",
  "cards.inbox": "whether your inbox shows",
  "cards.inboxSubjects": "how much your inbox says",
  "cards.drawings": "the drawings on the cards",
  "cards.omen": "whether the omen shows",
  "cards.open": "which cards are open",
  "cards.tyria": "whether Tyria shows",
  "cards.weather": "whether the weather shows",
  "diagnostics.foregroundLog": "whether he records which app has the keyboard",
  "quiet.withWindows": "whether he's quiet when you're busy",
  "theme.accent": "the accent",
  "theme.grain": "the parchment grain",
  "theme.mood": "the colour mood",
  "theme.motion": "how much moves",
  "theme.motionUser": "whether he keeps his motion",
  "theme.textSize": "the size of text",
  "theme.theme": "the theme",
  "theme.wordsStay": "how long his words stay",
  "tour.spoken": "whether he speaks his lines",
  "updates.look": "whether he looks for a newer version",
  "updates.onQuit": "whether a newer version goes in as you quit",
  "wallpaper.moments": "the rare moments outside his window",
  "wallpaper.on": "whether his study is behind your icons",
  "wallpaper.scene": "which scene is behind your icons",
  "wallpaper.visitor": "whether the visitor comes",
} as const;
export type Change = keyof typeof CHANGES;

export interface Standing {
  /** One line on where he is. */
  line: string;
  /** Whether the button offers to show him (else to hide him). */
  offerShow: boolean;
  /** What *Arrange…* waits for, in its row; null when it may be pressed. */
  arrangeWaits: string | null;
  /** And *Give a tour*: his window up, and him not being arranged. The
   * shell says why for the rest. */
  tourWaits: string | null;
}

export function standing(s: AvatarStatus | null): Standing {
  if (!s) return { line: "Waiting for Fritz…", offerShow: false, arrangeWaits: "Waiting for Fritz…", tourWaits: "Waiting for Fritz…" };
  if (!s.open || s.phase === "closed" || s.phase === "closing") {
    const waits = "Show him first: his window is closed.";
    return { line: s.error ?? "His window is closed. Show him to open it again.", offerShow: true, arrangeWaits: waits, tourWaits: waits };
  }
  if (s.parked) {
    return {
      line: "He's out of sight: hidden, or stepped aside for a fullscreen app or the lock screen.",
      offerShow: true,
      arrangeWaits: "Show him first: he's out of sight.",
      tourWaits: s.mode === "arrange" ? "Show him first, then press Esc: you were arranging him." : null,
    };
  }
  if (s.mode === "arrange") {
    return {
      line: "You're arranging him: drag him, then press Esc.",
      offerShow: false,
      arrangeWaits: "You're arranging him now: press Esc when he's where you want him.",
      tourWaits: "Press Esc first: you're arranging him.",
    };
  }
  // He may have been locked in place for not answering.
  return { line: s.error ?? "He's on your desktop.", offerShow: false, arrangeWaits: s.canArrange ? null : "In a moment: he's still getting ready.", tourWaits: null };
}

/** He is on screen and free: what a tour asked for at the first run's end
 * waits for. */
export function onScreenForTour(s: AvatarStatus | null): boolean {
  return s !== null && s.open && (s.phase === "shown" || s.phase === "painted") && !s.parked && s.mode !== "arrange" && s.visit === null;
}

/** The first run's last step offers the tour (plan 20, T5). */
export const TOUR_ASK = "Would you like a short tour of what he can do?";
export const TOUR_ASK_DESC = "About two minutes, on your desktop. Nothing is sent or changed.";
/** Said once it is put off. */
export const TOUR_LATER = "Whenever you like: Settings › Fritz › Give a tour.";
/** The first run's study row (plan 22, R1): the scene is on from the
 * start (PR 12) and takes the wallpaper's place, so the first run says so,
 * and gives the wallpaper back in one click. */
export const STUDY_ON = "His study sits behind your icons, in place of your wallpaper";
export const STUDY_OFF = "Your wallpaper stays behind your icons";
/** Before the settings are read: what it is, not whether it is on. */
export const STUDY_ABOUT = "His study can sit behind your icons, in place of your wallpaper";
export const STUDY_DESC = "On every monitor: a library at your own hour, a quieter scene, or an orrery. Settings › Appearance has all three, and can change it later.";
export const STUDY_OFF_DESC = "His study is off. Settings › Appearance can bring it back.";
export const STUDY_CHOICE = "His study or your wallpaper";
export const STUDY_KEEP = "Keep his study";
export const STUDY_MINE = "Keep my wallpaper";

/** The tickbox beneath it, as the tour panel's sound toggle says it. */
export const SPOKEN_LABEL = "He speaks his lines";
export const SPOKEN_DESC = "Aloud, where his voice is installed. Without it, his bubble carries the words.";

/** A size in megabytes, to one decimal place. */
export function megabytes(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export interface ModelLines {
  title: string;
  detail: string;
  /** `warn` when he isn't in the model meant for him. */
  tone: "ok" | "warn" | "quiet";
}

/** While he puts another model on. */
export const CHANGING: ModelLines = { title: "He's getting changed…", detail: "", tone: "quiet" };

/** The row to choose one of the owner's, before and after. */
export const OWN_MODEL = "A VRM file (.vrm), wherever you keep it. He only reads it.";
export const OWN_MODEL_ON = "He wears it from where you keep it, so leave it there.";

export function modelLines(m: ModelInfo | null): ModelLines {
  if (!m) return { title: "Looking for his model…", detail: "", tone: "quiet" };
  const why = (m.loadError ?? "it couldn't be used").replace(/[\s.]+$/, "");
  // What he wears when it isn't the owner's, once the page has said.
  const worn = (reason = "") =>
    m.wearing === "fritz" ? " He wears his own body."
      : m.wearing === "placeholder" ? ` His own body didn't load either${reason}, so he wears the placeholder.`
        : "";
  // An error of a file since taken away was of that file, not of his body.
  const reason = m.loadError === null || m.changed ? "" : ` (${why})`;
  if (m.found && m.tooBig) {
    const size = m.bytes === null ? "over 256 MB" : megabytes(m.bytes);
    return {
      title: "Your model is too large to load",
      detail: `${m.path} is ${size}, more than he can load.${worn()}`,
      tone: "warn",
    };
  }
  // The file there isn't the one he loaded last: what he wears is from
  // before, and nothing is known yet of the new one.
  if (m.changed && m.found) {
    return {
      title: "A new model is here",
      detail: `${m.path}${m.bytes === null ? "" : ` (${megabytes(m.bytes)})`}. Load it again to wear it.`,
      tone: "quiet",
    };
  }
  if (m.changed && m.wearing === "export") {
    return {
      title: "Your model isn't there any more",
      detail: `Nothing is at ${m.path} now. He keeps wearing it until it's loaded again, then his own body.`,
      tone: "warn",
    };
  }
  if (m.found && m.wearing !== null && m.wearing !== "export") {
    return {
      title: "Your model didn't load",
      detail: `${m.path}: ${why}.${worn()}`,
      tone: "warn",
    };
  }
  if (m.found) {
    return {
      title: "Your model",
      detail: m.bytes === null ? m.path : `${m.path} (${megabytes(m.bytes)})`,
      tone: "ok",
    };
  }
  if (m.from === "setting") {
    return {
      title: "Your model isn't where you chose it",
      detail: `There is nothing at ${m.path}.${worn(reason)} Choose it again, or take it off.`,
      tone: "warn",
    };
  }
  if (m.wearing === "placeholder") {
    return {
      title: "His own body didn't load",
      detail: `He wears the placeholder until it's loaded again${reason}.`,
      tone: "warn",
    };
  }
  return {
    title: "His own body",
    detail: "You can dress him in a model of yours instead.",
    tone: m.wearing === "fritz" ? "ok" : "quiet",
  };
}

export { connectionLines, type ConnectionLines };

/** Settings › Brain: how the brain Fritz runs stands, or null when that is
 * for the link to say: it runs, or Fritz doesn't run it. */
export function hostLines(h: BrainHost | null): ConnectionLines | null {
  if (!h?.hosted) return null;
  switch (h.state) {
    case "running":
      return null;
    case "waiting":
      return {
        title: HOST_TITLES.waiting,
        detail: `${h.why ?? ""} Fritz starts it again in ${h.retryIn ?? 0} s.`.trim(),
        tone: "warn",
      };
    case "failed":
      return { title: HOST_TITLES.failed, detail: h.why ?? "", tone: "bad" };
    case "stopping":
      return { title: HOST_TITLES.stopping, detail: "", tone: "quiet" };
    case "off":
    case "starting":
      return {
        title: HOST_TITLES.starting,
        detail: h.why ? `Trying again. ${h.why}` : "It takes a few seconds.",
        tone: h.why ? "warn" : "quiet",
      };
  }
}

/** What each of his keys does. */
export const HOTKEY_DOES: Record<HotkeyAction, string> = {
  prompt: "Opens the prompt, to ask him something from any app.",
  arrange: "Lets you move and resize him; Esc locks him there.",
  park: "Hides him, or brings him back.",
  ptt: "Hold it while you speak, and he hears you, once his brain can hear. Press Esc before you let go, and what you said is thrown away.",
};

export interface HotkeyLine {
  text: string;
  /** The shell's refusal of the key just tried, said as an alert. */
  alert: boolean;
}

/** Push-to-talk's row while it is muted: its key is let go of. */
export const PTT_MUTED_LINE =
  "The microphone is off: its key is left to other apps until you turn it back on, in Settings › Voice or from the tray (Microphone off).";

/**
 * A hotkey row's line: the shell's refusal of the key just tried, as an
 * alert, followed by whether the key set is the one working; else that
 * alone, if it isn't (the default it fell back to, or none at all); else
 * what the key does. `active` is the key the shell holds for it, null for
 * none, undefined until it has said. Push-to-talk's, while `muted`, says
 * so instead (the shell's refusal alone, as the alert, if a key was tried).
 */
export function hotkeyLine(
  action: HotkeyAction,
  setting: string,
  active: string | null | undefined,
  refusal: string | null,
  muted = false,
): HotkeyLine {
  if (action === "ptt" && muted) {
    return refusal ? { text: winNamed(refusal), alert: true } : { text: PTT_MUTED_LINE, alert: false };
  }
  const status =
    active === null
      ? `Not working: he couldn't have ${setting} (another app may hold it). Pick another.`
      : active !== undefined && active.trim() !== setting.trim()
        ? `Working on ${active}: ${setting} couldn't be used. Pick another, or press Default.`
        : null;
  if (refusal) return { text: winNamed(status ? `${refusal} ${status}` : refusal), alert: true };
  if (status) return { text: winNamed(status), alert: false };
  return { text: HOTKEY_DOES[action], alert: false };
}

/** What a key of his keeps the owner from typing, for its row: AltGr's keys
 * are Ctrl and Alt, so on a Polish keyboard Ctrl+Alt+A is AltGr+A, an ą. */
export function typedLine(t: HotkeyTyped): string {
  const altgr = ["AltGr", ...t.key.split("+").map((k) => k.trim()).filter((k) => !/^(?:ctrl|control|alt|option)$/i.test(k))].join("+");
  // A space or a joiner shows as nothing, and a mark needs a letter's place.
  const types = /^[\p{Z}\p{Cf}]*$/u.test(t.types) ? "an invisible character" : `“${/^\p{M}/u.test(t.types) ? "◌" : ""}${t.types}”`;
  const on = t.keyboard ? `your ${t.keyboard} keyboard` : "your keyboard";
  return `AltGr is Ctrl and Alt together, so ${altgr} no longer types ${types} on ${on}, in any app, while this key is his.`;
}

/** "Or press Ctrl+Alt+H.", for a row whose action has a key; "" if none. */
export function orPress(active: string | null | undefined): string {
  return active ? winNamed(`Or press ${active}.`) : "";
}

/** Who the brain takes this desk to be, while online; else null. */
export function identityLine(s: LinkStatus | null): string | null {
  if (!s || s.link !== "online" || !s.identity) return null;
  const who = s.displayName ? `${s.identity}, talking with ${s.displayName}` : s.identity;
  return s.threadId ? `${who}, in the thread ${s.threadId}.` : `${who}.`;
}

