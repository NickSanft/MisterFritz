import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ErrorDetails, ErrorTypes, Events } from "hls.js";
import { lineSoFar, Projector, type Showing } from "./projector";

const MBIT = 1e6;
// As the cinema lists them; hls.js has the smallest first.
const LISTED = [
  { url: "https://cinema.test/w/film/original.m3u8", height: 2160, attrs: { "VIDEO-RANGE": "PQ" } },
  { url: "https://cinema.test/w/film/large.m3u8", height: 1080, attrs: { "VIDEO-RANGE": "SDR" } },
  { url: "https://cinema.test/w/film/small.m3u8", height: 720, attrs: {} },
];
const LEVELS = [
  { uri: LISTED[2].url, videoCodec: "avc1.64001f", width: 1280, height: 720, averageBitrate: 3 * MBIT },
  { uri: LISTED[1].url, videoCodec: "avc1.640028", width: 1920, height: 1080, averageBitrate: 8 * MBIT },
  { uri: LISTED[0].url, videoCodec: "hvc1.2.4.L153", width: 3840, height: 2160, averageBitrate: 48 * MBIT },
];
const [SMALL, LARGE, DISC] = [0, 1, 2];

/** hls.js as far as the page uses it. What is set is written down. */
class Hls {
  static made: Hls[] = [];
  static isSupported = () => true;
  levels = LEVELS;
  audioTracks = [{ name: "English" }, { name: "Commentary" }];
  subtitleTracks = [{ name: "English" }, { name: "Deutsch" }];
  audioTrack = 0;
  subtitleTrack = -1;
  subtitleDisplay = false;
  startLevel = -1;
  bandwidthEstimate = 0;
  mainForwardBufferInfo = { len: 0 };
  destroyed = false;
  did: [string, unknown][] = [];
  #level = -1;
  #hears = new Map<string, ((event: string, data: unknown) => void)[]>();

  constructor() {
    Hls.made.push(this);
  }

  on = (event: string, hears: (event: string, data: unknown) => void) => void this.#hears.set(event, [...(this.#hears.get(event) ?? []), hears]);
  trigger = (event: string, data: unknown) => this.#hears.get(event)?.forEach((hears) => hears(event, data));
  loadSource = (url: string) => this.did.push(["load", url]);
  attachMedia = () => {};
  startLoad = (at: number) => this.did.push(["start", at]);
  destroy = () => (this.destroyed = true);
  get loadLevel() {
    return this.#level;
  }
  set loadLevel(to) {
    this.did.push(["later", (this.#level = to)]);
  }
  set nextLevel(to: number) {
    this.did.push(["now", (this.#level = to)]);
  }
  set nextAudioTrack(to: number) {
    this.did.push(["sound", (this.audioTrack = to)]);
  }
}
vi.mock("hls.js", async (real) => ({
  ...(await real<object>()),
  // Hls itself isn't there yet as this is made.
  default: Object.assign(function () { return new Hls(); }, { isSupported: () => Hls.isSupported() }),
}));

let shown: Showing;
let refused = 0;
let plays: (video: { contentType: string }) => { supported: boolean; smooth: boolean };
let video: EventTarget & { getVideoPlaybackQuality(): object; error: object | null };
let one: Projector;
const newest = () => Hls.made.at(-1)!;

/** A page whose line has brought so much, as the film has come as far as its lists. */
async function begun(line = 460 * MBIT, afresh = true): Promise<Hls> {
  vi.spyOn(performance, "getEntriesByType").mockReturnValue([{ transferSize: line / 8, responseStart: 0, responseEnd: 1000 }] as never);
  one = new Projector(video as never, "https://cinema.test/w/film/master.m3u8", () => 600, { changed: (to) => (shown = to), refused: () => refused++ });
  return listed(afresh);
}
async function listed(afresh = true): Promise<Hls> {
  const hls = newest();
  hls.trigger(Events.MANIFEST_LOADED, { levels: LISTED });
  hls.trigger(Events.MANIFEST_PARSED, {});
  await vi.advanceTimersByTimeAsync(1);
  hls.trigger(Events.AUDIO_TRACKS_UPDATED, {});
  hls.trigger(Events.SUBTITLE_TRACKS_UPDATED, {});
  if (afresh) hls.did = [];
  hls.bandwidthEstimate = 460 * MBIT;
  hls.mainForwardBufferInfo.len = 12;
  return hls;
}
const wrong = (hls: Hls, details: string, code?: number, more = {}) =>
  hls.trigger(Events.ERROR, { type: ErrorTypes.NETWORK_ERROR, details, fatal: false, response: code === undefined ? undefined : { code }, ...more });

beforeEach(() => {
  vi.useFakeTimers();
  Hls.made = [];
  refused = 0;
  plays = () => ({ supported: true, smooth: true });
  video = Object.assign(new EventTarget(), {
    removeAttribute: vi.fn(), load: vi.fn(), error: null,
    getVideoPlaybackQuality: () => ({ totalVideoFrames: 0, droppedVideoFrames: 0 }),
  });
  vi.stubGlobal("document", { visibilityState: "visible" });
  vi.stubGlobal("navigator", { mediaCapabilities: { decodingInfo: async ({ video: its }: { video: { contentType: string } }) => plays(its) } });
});
afterEach(() => {
  one?.close();
  expect(vi.getTimerCount(), "nothing runs on once it is closed").toBe(0);
  Hls.isSupported = () => true;
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("the film in the player", () => {
  it("begins with its own picture where the film is, on a line that carries it", async () => {
    const hls = await begun();
    expect([hls.startLevel, hls.loadLevel]).toEqual([DISC, DISC]);
    expect(shown.pictures).toEqual([
      { name: "original", height: 2160, bright: true, plays: true }, { name: "large", height: 1080, bright: false, plays: true },
      { name: "small", height: 720, bright: false, plays: true },
    ]);
    expect([shown.picture, shown.chosen, shown.sounds, shown.sound, shown.words, shown.written])
      .toEqual(["", "", ["English", "Commentary"], "English", ["English", "Deutsch"], ""]);
    hls.trigger(Events.LEVEL_SWITCHED, { level: DISC });
    expect(shown.picture).toBe("original");
  });

  it("begins with less on a poorer line, and is fetched from where the film is", async () => {
    const hls = await begun(20 * MBIT, false);
    expect([hls.startLevel, hls.did]).toEqual([LARGE, [["load", "https://cinema.test/w/film/master.m3u8"], ["later", LARGE], ["start", 600]]]);
  });

  it("offers no picture this browser can't play, whatever hls.js believes", async () => {
    plays = ({ contentType }) => ({ supported: !contentType.includes("hvc1"), smooth: true });
    const hls = await begun();
    expect([hls.startLevel, shown.pictures.map((picture) => picture.plays)]).toEqual([LARGE, [false, true, true]]);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(hls.did, "nor goes to it by itself").toEqual([]);
  });

  it("doesn't begin with one this device would stumble over, but leaves it to them", async () => {
    plays = ({ contentType }) => ({ supported: true, smooth: !contentType.includes("hvc1") });
    const hls = await begun();
    expect([hls.startLevel, shown.pictures[0].plays]).toEqual([LARGE, true]);
    one.choose("original");
    expect([hls.did, shown.chosen]).toEqual([[["now", DISC]], "original"]);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(hls.loadLevel).toBe(DISC);
  });

  it("goes down without throwing away what is here, and up again at once", async () => {
    const hls = await begun();
    const piece = { type: "main", level: DISC, stats: { loaded: MBIT, total: 40 * MBIT, aborted: false, loading: { first: performance.now() + 1 } }, abortRequests: vi.fn() };
    const aborted = vi.fn();
    hls.on(Events.FRAG_LOAD_EMERGENCY_ABORTED, aborted);
    hls.trigger(Events.FRAG_LOADING, { frag: piece });
    hls.mainForwardBufferInfo.len = 7;
    await vi.advanceTimersByTimeAsync(4000);
    expect(hls.did, "what a slow piece brings counts, before it is all here").toEqual([["later", SMALL]]);
    expect([piece.abortRequests.mock.calls.length, aborted.mock.calls.length]).toEqual([1, 1]);
    piece.stats.aborted = true;
    hls.mainForwardBufferInfo.len = 20;
    await vi.advanceTimersByTimeAsync(3000);
    expect(hls.did.at(-1), "the disc has just failed here").toEqual(["now", LARGE]);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(hls.did.slice(1)).toEqual([["now", LARGE], ["now", DISC]]);
  });

  it("stays at the one they chose, until they leave it to the page again", async () => {
    const hls = await begun();
    one.choose("small");
    await vi.advanceTimersByTimeAsync(60_000);
    expect(hls.did).toEqual([["now", SMALL]]);
    one.choose("");
    expect([hls.did.at(-1), shown.chosen]).toEqual([["now", DISC], ""]);
  });

  it("leaves a picture this device drops too much of, but not for one bad second", async () => {
    const hls = await begun();
    hls.trigger(Events.LEVEL_SWITCHED, { level: DISC });
    const frames = { totalVideoFrames: 0, droppedVideoFrames: 0 };
    video.getVideoPlaybackQuality = () => ({ ...frames });
    const second = (dropped: number) => {
      frames.totalVideoFrames += 24;
      frames.droppedVideoFrames += dropped;
      return vi.advanceTimersByTimeAsync(1000);
    };
    for (const dropped of [0, 20, 20, 20, 20, 0]) await second(dropped);
    expect(hls.did).toEqual([]);
    for (let i = 0; i < 5; i++) await second(12);
    expect(hls.did, "at once: what is here already is the same").toEqual([["now", LARGE]]);
    // The last of it is still on the screen, and isn't the next one's fault.
    for (let i = 0; i < 9; i++) await second(12);
    expect(hls.did).toEqual([["now", LARGE]]);
    hls.trigger(Events.LEVEL_SWITCHED, { level: LARGE });
    for (let i = 0; i < 5; i++) await second(12);
    hls.trigger(Events.LEVEL_SWITCHED, { level: SMALL });
    for (let i = 0; i < 60; i++) await second(12);
    expect(hls.did, "and never back to what it can't do at all").toEqual([["now", LARGE], ["now", SMALL]]);
  });

  it("keeps their sound and its store as another picture brings other tracks", async () => {
    const hls = await begun();
    one.hear("Commentary");
    hls.audioTrack = 0;                                       // the other group's first
    hls.trigger(Events.AUDIO_TRACKS_UPDATED, {});
    expect(hls.did).toEqual([["sound", 1], ["sound", 1]]);
    hls.audioTracks = [{ name: "English" }];
    hls.trigger(Events.AUDIO_TRACKS_UPDATED, {});
    expect(shown.sound).toBe("English");
  });

  it("shows the subtitles they chose, and none again", async () => {
    const hls = await begun();
    one.read("Deutsch");
    expect([hls.subtitleTrack, hls.subtitleDisplay, shown.written]).toEqual([1, true, "Deutsch"]);
    one.read("");
    expect([hls.subtitleTrack, hls.subtitleDisplay]).toEqual([-1, false]);
  });
});

describe("what goes wrong with the film", () => {
  it("asks who they are where the cinema gives nothing", async () => {
    wrong(await begun(), ErrorDetails.FRAG_LOAD_ERROR, 403);
    expect([refused, newest().destroyed]).toEqual([1, true]);
    // The question may come to nothing, on a bad line. It is tried again.
    await vi.advanceTimersByTimeAsync(500);
    wrong(newest(), ErrorDetails.MANIFEST_LOAD_ERROR, 403, { fatal: true });
    await vi.advanceTimersByTimeAsync(1000);
    expect([refused, Hls.made.length]).toEqual([2, 3]);
  });

  it("looks for a film that isn't in yet, ever more seldom, and then plays it", async () => {
    await begun();
    for (let i = 0; i < 5; i++) {
      wrong(newest(), ErrorDetails.MANIFEST_LOAD_ERROR, 404, { fatal: true });
      expect([newest().destroyed, shown.trouble]).toEqual([true, "none"]);
      await vi.advanceTimersByTimeAsync(8000);
      expect(Hls.made.length).toBe(i + 2);
    }
    await listed();
    expect(shown.trouble).toBe("");
  });

  it("fetches the lists anew where a piece is gone, and keeps what they chose", async () => {
    await begun();
    one.choose("small");
    one.hear("Commentary");
    one.read("Deutsch");
    wrong(newest(), ErrorDetails.FRAG_LOAD_ERROR, 404);
    await vi.advanceTimersByTimeAsync(500);
    const hls = await listed();
    expect([Hls.made.length, hls.startLevel, hls.audioTrack, hls.subtitleTrack]).toEqual([2, SMALL, 1, 1]);
  });

  it("lets a piece that isn't cut yet be tried again", async () => {
    wrong(await begun(), ErrorDetails.FRAG_LOAD_ERROR, 503);
    await vi.advanceTimersByTimeAsync(9000);
    expect([Hls.made.length, shown.trouble]).toEqual([1, ""]);
  });

  it("goes on with another picture where one breaks the player", async () => {
    const hls = await begun();
    one.choose("original");
    wrong(hls, ErrorDetails.BUFFER_APPEND_ERROR, undefined, { type: ErrorTypes.MEDIA_ERROR, fatal: true, frag: { type: "main", level: DISC } });
    await vi.advanceTimersByTimeAsync(500);
    expect([(await listed()).startLevel, shown.chosen]).toEqual([LARGE, ""]);
  });

  it("leaves to hls.js what it tries again itself", async () => {
    const hls = await begun();
    one.choose("original");
    wrong(hls, ErrorDetails.BUFFER_APPEND_ERROR, undefined, { type: ErrorTypes.MEDIA_ERROR, frag: { type: "main", level: DISC } });
    await vi.advanceTimersByTimeAsync(5000);
    expect([Hls.made.length, hls.loadLevel, shown.chosen]).toEqual([1, DISC, "original"]);
  });

  it.each([false, true])("goes on to the next where a picture breaks before it was ever shown", async (first) => {
    await begun();
    if (first) newest().trigger(Events.LEVEL_SWITCHED, { level: DISC });
    video.error = { code: 3 };
    const tried = [newest().startLevel];
    for (let i = 0; i < 3; i++) {
      video.dispatchEvent(new Event("error"));
      await vi.advanceTimersByTimeAsync(4000);
      tried.push((await listed()).startLevel);
    }
    expect(tried).toEqual([DISC, LARGE, SMALL, SMALL]);
  });

  it("does the same where the browser itself gives up", async () => {
    const hls = await begun();
    video.dispatchEvent(new Event("error"));
    expect(hls.destroyed, "it says nothing is wrong").toBe(false);
    hls.trigger(Events.LEVEL_SWITCHED, { level: DISC });
    video.error = { code: 3 };
    video.dispatchEvent(new Event("error"));
    await vi.advanceTimersByTimeAsync(500);
    expect((await listed()).startLevel).toBe(LARGE);
  });

  it("says so where this browser plays none of it", async () => {
    wrong(await begun(), ErrorDetails.MANIFEST_INCOMPATIBLE_CODECS_ERROR, undefined, { type: ErrorTypes.MEDIA_ERROR, fatal: true });
    expect([shown.trouble, Hls.made.length]).toEqual(["cant", 1]);
  });

  it("tells a browser that has nothing for it to work with", () => {
    Hls.isSupported = () => false;
    one = new Projector(video as never, "the list", () => 0, { changed: (to) => (shown = to), refused() {} });
    expect([shown.trouble, Hls.made.length]).toEqual(["cant", 0]);
  });
});

describe("what the line brings", () => {
  const came = (transferSize: number, ms: number) => ({ transferSize, responseStart: 5, responseEnd: 5 + ms }) as PerformanceResourceTiming;
  it("is told by the page's own files, but for the small ones", () => {
    expect(lineSoFar([came(600_000, 100), came(400_000, 100), came(500, 900)])).toBe(40 * MBIT);
    expect(lineSoFar([came(200_000, 0)]), "less than a browser's clock tells").toBe(1600 * MBIT);
    expect(lineSoFar([came(500, 1)]), "or by nothing").toBe(5 * MBIT);
  });
});
