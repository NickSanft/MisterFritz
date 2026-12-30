// The film in the player (plan 29, C23): fetched piece by piece from the
// evening's link by hls.js. (An iPhone from before iOS 17.1 has nothing for it
// to work with, and is told so: what such a one plays by itself has no choice
// of sound or subtitles, and no word of what goes wrong.) Which picture is
// rungs.ts's to say; where the film is and whether it runs, inStep.ts's.
//
// Whatever goes wrong with a piece is tried again for as long as the evening
// lasts. What hls.js gives up on is begun anew, with lists as they are now.
import Hls, { ErrorDetails, ErrorTypes, Events, type ErrorData, type Fragment, type HlsConfig, type Level, type RetryConfig } from "hls.js";
import { Choice } from "./rungs";

export interface Picture {
  /** "original", "large" or "small", as cinema/order.py has it. */
  name: string;
  height: number;
  /** In HDR. */
  bright: boolean;
  /** This browser plays it. */
  plays: boolean;
}

/** What there is of the film, and what of it is on. */
export interface Showing {
  pictures: Picture[];
  /** The one on the screen; "" before there is one. */
  picture: string;
  /** Chosen by hand; "" where it is chosen for them. */
  chosen: string;
  sounds: string[];
  sound: string;
  words: string[];
  /** "" for none. */
  written: string;
  /** There is no film yet, or this browser plays none of it. */
  trouble: "" | "none" | "cant";
}

export interface Hears {
  /** Something of `showing` is another. */
  changed(showing: Showing): void;
  /** The cinema gives nothing any more: their pass may be none. */
  refused(): void;
}

const LOOK_MS = 1000;
const AGAIN_MS = [500, 1000, 2000, 4000, 8000];
/** Bits a second, where nothing has been measured. */
const UNKNOWN = 5e6;
/** One that this device can't keep up with is left for so long. */
const TOO_MUCH = 600;
/** Of a second's pictures so many were dropped, for so many looks. */
const DROPPED = 0.2;
const LOOKS = 5;

/** A piece that isn't cut yet is a 503, and a line that is gone is a 0. Of
 * the four hundreds there is nothing more to come. */
const again: RetryConfig = {
  maxNumRetry: 1e6,
  retryDelayMs: 500,
  maxRetryDelayMs: 8000,
  shouldRetry: (_, _n, slow, answer) => slow || !answer?.code || answer.code >= 500,
};
const patient = { default: { maxTimeToFirstByteMs: 20_000, maxLoadTimeMs: 120_000, timeoutRetry: again, errorRetry: again } };

const SETTINGS: Partial<HlsConfig> = {
  autoStartLoad: false,
  // A worker would be of a made-up address, which the page's own rules forbid.
  enableWorker: false,
  // These would have it move the player, which is inStep.ts's to move.
  lowLatencyMode: false,
  enableInterstitialPlayback: false,
  // The room a browser has for a film is counted in bytes: about 100 MB in
  // Firefox, 150 in Chrome. A disc's 4K fills that in a quarter of a minute.
  maxBufferSize: 60e6,
  maxBufferLength: 12,
  maxMaxBufferLength: 45,
  backBufferLength: 6,
  useMediaCapabilities: false,
  preserveManualLevelOnError: true,
  enableCEA708Captions: false,
  manifestLoadPolicy: patient,
  playlistLoadPolicy: patient,
  fragLoadPolicy: patient,
};

const nameOf = (url: string): string => /([a-z]+)\.m3u8/.exec(url)?.[1] ?? "";

/** What the line brought as this page itself came over it, in bits a second.
 * A browser may tell the time to a millisecond only. */
export function lineSoFar(entries = performance.getEntriesByType("resource") as PerformanceResourceTiming[]): number {
  let [bytes, ms] = [0, 0];
  for (const { transferSize, responseStart, responseEnd } of entries) {
    if (transferSize < 100_000) continue;
    [bytes, ms] = [bytes + transferSize, ms + Math.max(1, responseEnd - responseStart)];
  }
  return ms ? (bytes * 8000) / ms : UNKNOWN;
}

export class Projector {
  readonly showing: Showing = {
    pictures: [], picture: "", chosen: "", sounds: [], sound: "", words: [], written: "", trouble: "",
  };

  #video: HTMLVideoElement;
  #url: string;
  #where: () => number;
  #hears: Hears;
  #hls: Hls | null = null;
  #line = lineSoFar();
  #choice: Choice | null = null;
  /** The piece of the picture that is on its way. */
  #piece: Fragment | null = null;
  #tries = 0;
  #next: ReturnType<typeof setTimeout> | undefined;
  #looking: ReturnType<typeof setInterval>;
  #frames = { all: 0, dropped: 0, looks: 0 };

  /** `where` the film is now, in seconds: it is fetched from there on. */
  constructor(video: HTMLVideoElement, url: string, where: () => number, hears: Hears) {
    this.#video = video;
    this.#url = url;
    this.#where = where;
    this.#hears = hears;
    video.addEventListener("error", this.#broken);
    this.#looking = setInterval(this.#look, LOOK_MS);
    this.#begin();
  }

  close(): void {
    clearTimeout(this.#next);
    clearInterval(this.#looking);
    this.#video.removeEventListener("error", this.#broken);
    this.#hears = { changed() {}, refused() {} };
    this.#hls?.destroy();
    this.#hls = null;
    this.#video.removeAttribute("src");
    this.#video.load();
  }

  // ── What they choose ─────────────────────────────────────────────────────

  /** That picture and no other; "" for the best that goes. */
  choose(picture: string): void {
    this.showing.chosen = picture;
    if (picture) this.#to(picture, true);
    this.#look();
    this.#changed();
  }

  hear(sound: string): void {
    this.showing.sound = sound;
    this.#sound();
    this.#changed();
  }

  read(words: string): void {
    this.showing.written = words;
    this.#words();
    this.#changed();
  }

  // ── The player ───────────────────────────────────────────────────────────

  #begin(): void {
    if (!Hls.isSupported()) {
      this.#trouble("cant");
      return;
    }
    const hls = (this.#hls = new Hls({ ...SETTINGS, abrEwmaDefaultEstimate: this.#line, abrEwmaDefaultEstimateMax: this.#line }));
    hls.on(Events.MANIFEST_LOADED, (_, { levels }) => {
      this.showing.pictures = levels.map((one) => ({
        name: nameOf(one.url), height: one.height ?? 0, bright: !["SDR", undefined].includes(one.attrs["VIDEO-RANGE"]), plays: false,
      }));
    });
    hls.on(Events.MANIFEST_PARSED, () => void this.#start(hls));
    hls.on(Events.LEVEL_SWITCHED, (_, { level }) => {
      this.showing.picture = nameOf(hls.levels[level].uri);
      this.#frames = { all: 0, dropped: 0, looks: 0 };
      this.#changed();
    });
    hls.on(Events.AUDIO_TRACKS_UPDATED, () => this.#sound());
    hls.on(Events.SUBTITLE_TRACKS_UPDATED, () => this.#words());
    hls.on(Events.FRAG_LOADING, (_, { frag }) => {
      if (frag.type === "main") this.#piece = frag;
    });
    hls.on(Events.FRAG_LOADED, (_, { frag }) => {
      if (frag === this.#piece) this.#piece = null;
    });
    hls.on(Events.ERROR, (_, data) => this.#wrong(hls, data));
    hls.loadSource(this.#url);
    hls.attachMedia(this.#video);
  }

  /** What there is is known: with which picture to begin. */
  async #start(hls: Hls): Promise<void> {
    const said = await Promise.all(hls.levels.map(goes));
    if (hls !== this.#hls) return;
    const names = hls.levels.map((one) => nameOf(one.uri));
    const [plays, smooth] = [said.map((one) => one.supported), said.map((one) => one.supported && one.smooth)];
    for (const one of this.showing.pictures) one.plays = plays[names.indexOf(one.name)] ?? false;
    // hls.js has them in an order of its own; the cinema's is by their worth.
    const from = this.showing.pictures
      .map(({ name }) => ({ name, at: names.indexOf(name) }))
      .filter(({ at }) => at >= 0 && (smooth[at] || !smooth.includes(true)));
    this.#choice ??= new Choice(from.map(({ name, at }) => ({ name, bits: hls.levels[at].averageBitrate })));
    if (!this.showing.pictures.some((one) => one.plays && one.name === this.showing.chosen)) this.showing.chosen = "";
    const first = this.showing.chosen || this.#choice.best(this.#line, seconds());
    hls.startLevel = names.indexOf(first);
    hls.loadLevel = names.indexOf(first);
    hls.startLoad(this.#where());
    this.#trouble("");
  }

  #look = (): void => {
    const hls = this.#hls;
    if (!hls || !this.#choice || hls.loadLevel < 0) return;
    const now = seconds();
    const at = nameOf(hls.levels[hls.loadLevel]?.uri ?? "");
    const ahead = hls.mainForwardBufferInfo?.len ?? 0;
    this.#line = Math.min(hls.bandwidthEstimate || this.#line, this.#slowly(ahead));
    if (ahead > 2) this.#tries = 0;
    const tired = this.#dropsMany(at) && !this.showing.chosen;
    if (tired) this.#choice.failed(at, now, TOO_MUCH);
    const to = this.showing.chosen || this.#choice.look({ now, at, line: this.#line, ahead });
    if (to !== at) this.#to(to, tired);
  };

  /** What the line brings of a piece that comes too late; else no limit. */
  #slowly(ahead: number): number {
    if (!this.#piece) return Infinity;
    const { loaded, total, aborted, loading } = this.#piece.stats;
    const took = (performance.now() - loading.first) / 1000;
    if (aborted || !loading.first || took < 2) return Infinity;
    const brings = (loaded * 8) / took;
    return ((total - loaded) * 8) / brings > ahead ? brings : Infinity;
  }

  /** This device can't keep up with the picture that is fetched: for some
   * seconds in a row, so that a jump or a window that was away isn't taken for
   * it, nor for the next one's fault what is still on the screen of the last. */
  #dropsMany(at: string): boolean {
    const { totalVideoFrames: all, droppedVideoFrames: dropped } = this.#video.getVideoPlaybackQuality?.() ?? {
      totalVideoFrames: 0, droppedVideoFrames: 0,
    };
    const before = this.#frames;
    const many = document.visibilityState === "visible" && this.showing.picture === at && dropped - before.dropped > DROPPED * (all - before.all);
    this.#frames = { all, dropped, looks: many ? before.looks + 1 : 0 };
    return this.#frames.looks >= LOOKS;
  }

  /** Another picture: at once where it is better, they asked for it or this
   * device needs it, and else once what is here already has been seen. */
  #to(name: string, now: boolean): void {
    const hls = this.#hls;
    const level = hls?.levels.findIndex((one) => nameOf(one.uri) === name) ?? -1;
    if (!hls || level < 0) return;
    const rank = (one: string) => this.showing.pictures.findIndex((picture) => picture.name === one);
    if (now || rank(name) < rank(nameOf(hls.levels[hls.loadLevel]?.uri ?? ""))) hls.nextLevel = level;
    else hls.loadLevel = level;
    const piece = this.#piece;
    if (piece && piece.level !== level && !piece.stats.aborted) {
      // As hls.js itself lets go of one that comes too slowly.
      piece.abortRequests();
      hls.trigger(Events.FRAG_LOAD_EMERGENCY_ABORTED, { frag: piece, part: null, stats: piece.stats });
    }
  }

  /** Two groups of tracks have the same names in them: with five channels for
   * the original, and in stereo. Said as another picture brings the other
   * group, and `next`, or hls.js throws away all the sound that is here: it
   * would have to come again over a line that has just turned bad. */
  #sound(): void {
    const hls = this.#hls;
    if (!hls) return;
    const names = hls.audioTracks.map((one) => one.name);
    this.showing.sounds = names;
    if (!names.includes(this.showing.sound)) this.showing.sound = names[0] ?? "";
    const track = names.indexOf(this.showing.sound);
    if (track >= 0 && hls.audioTrack !== track) hls.nextAudioTrack = track;
    this.#changed();
  }

  #words(): void {
    const hls = this.#hls;
    if (!hls) return;
    const names = hls.subtitleTracks.map((one) => one.name);
    this.showing.words = names;
    if (!names.includes(this.showing.written)) this.showing.written = "";
    const track = names.indexOf(this.showing.written);
    hls.subtitleDisplay = track >= 0;
    if (hls.subtitleTrack !== track) hls.subtitleTrack = track;
    this.#changed();
  }

  // ── What goes wrong ──────────────────────────────────────────────────────

  #wrong(hls: Hls, data: ErrorData): void {
    const code = data.response?.code;
    if (data.details === ErrorDetails.MANIFEST_INCOMPATIBLE_CODECS_ERROR) {
      this.#trouble("cant");
      return;
    }
    if (data.type === ErrorTypes.MEDIA_ERROR && data.fatal) {
      const level = data.frag?.type === "audio" ? undefined : hls.levels[data.frag?.level ?? hls.loadLevel];
      if (level) this.#failed(nameOf(level.uri));
    }
    if (data.details === ErrorDetails.MANIFEST_LOAD_ERROR && code === 404) this.#trouble("none");
    // A piece that isn't there, though the list had it: the film is broken at
    // that place, which the cinema found out since. A new list says so.
    if (data.fatal || code === 403 || (data.details === ErrorDetails.FRAG_LOAD_ERROR && code === 404)) this.#anew();
    if (code === 403) this.#hears.refused();
  }

  /** The browser itself gave up on what it was given: on the picture it
   * shows, or on the one it was to begin with. */
  #broken = (): void => {
    if (!this.#video.error) return;
    const picture = this.showing.picture || nameOf(this.#hls?.levels[this.#hls.loadLevel]?.uri ?? "");
    if (picture) this.#failed(picture);
    this.#anew();
  };

  #failed(picture: string): void {
    this.#choice?.failed(picture, seconds());
    if (this.showing.chosen === picture) this.showing.chosen = "";
  }

  #anew(): void {
    this.#hls?.destroy();
    this.#hls = null;
    this.#piece = null;
    this.showing.picture = "";
    this.#changed();
    clearTimeout(this.#next);
    this.#next = setTimeout(() => this.#begin(), AGAIN_MS[Math.min(this.#tries++, AGAIN_MS.length - 1)]);
  }

  #trouble(what: Showing["trouble"]): void {
    this.showing.trouble = what;
    this.#changed();
  }

  #changed(): void {
    this.#hears.changed({ ...this.showing, pictures: [...this.showing.pictures] });
  }
}

const seconds = (): number => performance.now() / 1000;

/** Whether this device plays it and keeps up with it, as far as its browser can
 * say. Firefox has hls.js believe in HEVC where it has nothing to play it. */
async function goes(level: Level): Promise<{ supported: boolean; smooth: boolean }> {
  try {
    return await navigator.mediaCapabilities.decodingInfo({
      type: "media-source",
      video: {
        contentType: `video/mp4; codecs="${level.videoCodec}"`,
        width: level.width, height: level.height, bitrate: level.averageBitrate, framerate: 24,
      },
    });
  } catch {
    return { supported: true, smooth: true };
  }
}
