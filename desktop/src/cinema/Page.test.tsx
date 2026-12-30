import { render } from "solid-js/web";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Film, Hears as LineHears, RoomClock, Said } from "./inStep";
import { Page } from "./Page";
import type { Hears as FilmHears, Showing } from "./projector";
import { TestPlayer } from "./testPlayer";

const FILM: Film = {
  at: 0, since: null, plays: false, place: 1, lasts: 5400, for: 0, here: 2, named: 5, holds: false, host: false, anyone: false, wait: false,
};
const HOST = { holds: true, host: true };
const SHOWING: Showing = {
  pictures: [{ name: "original", height: 2160, bright: true, plays: false }, { name: "large", height: 1080, bright: false, plays: true }],
  picture: "large", chosen: "", sounds: ["English", "Commentary"], sound: "English", words: ["Deutsch"], written: "", trouble: "",
};

let at: HTMLElement;
let away: (() => void) | undefined;
let told: LineHears;
let its: FilmHears;
let known: boolean | null;
const line = { say: vi.fn((_: Said) => true), look: vi.fn(), close: vi.fn() };
const film = { choose: vi.fn(), hear: vi.fn(), read: vi.fn(), close: vi.fn() };
const fetched = vi.fn();
const anew = vi.fn();
/** jsdom has none: its elements have this one in them. */
let player: TestPlayer;
/** What is read, as a browser has it: a list of tracks that says when it grows. */
let tracks: EventTarget & { [Symbol.iterator](): Iterator<EventTarget>; all: EventTarget[] };

function lend(it: TestPlayer): void {
  player = it;
  for (const name of ["playing", "pause", "seeked", "canplay", "waiting", "ended"]) {
    it.addEventListener(name, () => at.querySelector("video")?.dispatchEvent(new Event(name)));
  }
}

/** The page, and its clock by which the cinema's says the same. */
function open(is: Partial<Film> | null = {}, poster?: string): void {
  away = render(() => (
    <Page title="Sintel" poster={poster} kit={{
      line(clock: RoomClock, hears) {
        told = hears;
        clock.heard(clock.mine() - 0.01, clock.mine(), clock.mine());
        return line;
      },
      film(_video, where, hears) {
        its = hears;
        fetched(where());
        return film;
      },
      known: async () => known,
      anew,
    }} />
  ), at);
  if (is) says(is);
}
const says = (is: Partial<Film>) => told.film({ ...FILM, ...is });
const runs = (since = 0) => ({ plays: true, since: performance.now() / 1000 - since });
const text = (what: string) => at.querySelector(what)?.textContent ?? null;
const button = (name: string) => [...at.querySelectorAll("button")].find((one) => one.title === name || one.textContent === name)!;
const video = () => at.querySelector("video")!;
const press = (key: string, on: Element = document.body, repeat = false) => on.dispatchEvent(new KeyboardEvent("keydown", { key, repeat, bubbles: true, cancelable: true }));
const did = () => line.say.mock.calls.map(([what]) => what).filter((what) => "do" in what);
/** A finger's, or a mouse's that comes from elsewhere. */
function tap(on: Element, pointerType = "touch"): void {
  on.dispatchEvent(Object.assign(new Event("pointerdown", { bubbles: true }), { pointerType }));
  on.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true }));
}
const later = (ms = 0) => vi.advanceTimersByTimeAsync(ms);
function change(what: Element, value: string): void {
  (what as HTMLInputElement).value = value;
  what.dispatchEvent(new Event("change", { bubbles: true }));
}

beforeEach(() => {
  vi.useFakeTimers();
  vi.clearAllMocks();
  line.say.mockReturnValue(true);
  localStorage.clear();
  known = true;
  lend(new TestPlayer({ lasts: FILM.lasts }));
  const its = HTMLMediaElement.prototype;
  for (const name of ["paused", "ended", "seeking", "readyState", "buffered", "currentTime", "playbackRate"] as const) {
    vi.spyOn(its, name, "get").mockImplementation(() => player[name]);
  }
  for (const name of ["currentTime", "playbackRate"] as const) vi.spyOn(its, name, "set").mockImplementation((to) => void (player[name] = to));
  tracks = Object.assign(new EventTarget(), { all: [] as EventTarget[], [Symbol.iterator]: () => tracks.all[Symbol.iterator]() });
  vi.spyOn(its, "textTracks", "get").mockImplementation(() => tracks as never);
  vi.spyOn(its, "play").mockImplementation(() => player.play());
  vi.spyOn(its, "pause").mockImplementation(() => player.pause());
  at = document.body.appendChild(document.createElement("div"));
});
afterEach(() => {
  away?.();
  player.pause();                                             // as one does whose film is taken away
  vi.advanceTimersByTime(1000);
  expect(vi.getTimerCount(), "nothing runs on once it is closed").toBe(0);
  at.remove();
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe("before they join", () => {
  it("says what is on and who is here, and fetches none of it", () => {
    open(null);
    expect([text("h1"), text("[role=status]"), button("Join the film").disabled]).toEqual(["Sintel", "One moment…", true]);
    says({ at: 754 });
    expect([text("[role=status]"), text(".who"), button("Join the film").disabled]).toEqual(["It stands at 12:34 of 1:30:00.", "2 of 5 are here", false]);
    expect(fetched).not.toHaveBeenCalled();
  });

  it("shows the film's own picture, where there is one and it comes", () => {
    open({});
    expect(at.querySelector("img")).toBeNull();
    away!();
    open({}, "/word/poster.jpg");
    const poster = at.querySelector<HTMLImageElement>(".card .poster")!;
    expect([poster.getAttribute("src"), poster.alt]).toEqual(["/word/poster.jpg", ""]);
    poster.dispatchEvent(new Event("error"));
    expect(at.querySelector("img")).toBeNull();
    expect(text("h1")).toBe("Sintel");
  });

  it("fetches it from where it is once they press Join", () => {
    open(runs(754));
    button("Join the film").click();
    expect(Math.round(fetched.mock.calls[0][0])).toBe(754);
    expect(document.activeElement).toBe(button("Stop for me"));
  });

  it("waits with them for a film that isn't in yet", () => {
    open({ lasts: 0 });
    button("Join the film").click();
    expect([text(".state"), fetched.mock.calls.length]).toEqual(["There is no film in here yet. It comes up by itself.", 0]);
    says({});
    expect(fetched).toHaveBeenCalledTimes(1);
    says({ here: 3 });
    expect(fetched).toHaveBeenCalledTimes(1);
  });
});

describe("who holds the film", () => {
  it("has a host play, stop and jump for everybody", async () => {
    open(HOST);
    button("Join the film").click();
    button("Play for everybody").click();
    says({ ...HOST, ...runs(100) });
    await later(300);
    button("Stop for everybody").click();
    for (const act of [
      () => button("Back 10 seconds").click(), () => change(at.querySelector("input.line")!, "600"), () => button("On 10 seconds").click(),
      () => press("ArrowLeft"), () => press("ArrowLeft"),
    ]) {
      act();
      await later(500);
    }
    expect(did().map((what) => ("at" in what ? Math.round(what.at) : what.do)), "each from where the last one goes").toEqual(["play", "pause", 90, 600, 610, 600, 590]);
  });

  it("makes two jumps of a key that is held down, and one press of it", async () => {
    open({ ...HOST, at: 100 });
    button("Join the film").click();
    press("ArrowRight");
    says({ ...HOST, at: 110, place: 2 });
    for (let i = 0; i < 240; i++) {
      await later(33);
      press("ArrowRight", document.body, true);
      if (i === 100) says({ ...HOST, at: 110, place: 3 });
    }
    expect(text(".time"), "they see where it goes").toBe("41:50 / 1:30:00");
    await later(400);
    expect(did()).toEqual([{ do: "seek", at: 110 }, { do: "seek", at: 2510 }]);
    for (const again of [false, true, true, true]) press("k", document.body, again);
    expect(did().slice(2)).toEqual([{ do: "play" }]);
  });

  it("shows where the film is again where a jump came to nothing", async () => {
    open({ ...HOST, at: 120 });
    button("Join the film").click();
    line.say.mockReturnValue(false);                          // the line is gone
    press("ArrowLeft");
    expect(text(".time")).toBe("2:00 / 1:30:00");
    line.say.mockReturnValue(true);
    const slider = at.querySelector<HTMLInputElement>("input.line")!;
    slider.value = "600";                                     // dragged, and let go where it was
    slider.dispatchEvent(new Event("input", { bubbles: true }));
    expect(text(".time")).toBe("10:00 / 1:30:00");
    await later(3000);
    expect(text(".time")).toBe("2:00 / 1:30:00");
    press("ArrowRight");
    expect(did().at(-1)).toEqual({ do: "seek", at: 130 });
  });

  it("listens to the keys after the slider was used, but for its own", () => {
    open({ ...HOST, at: 120 });
    button("Join the film").click();
    const slider = at.querySelector("input.line")!;
    press("ArrowLeft", slider);
    expect(did()).toEqual([]);
    press(" ", slider);
    press(" ", button("Play for everybody"));                 // which a browser makes a click of
    expect(did()).toEqual([{ do: "play" }]);
  });

  it("isn't pressed by the tap that has the buttons come back", async () => {
    open({ ...HOST, ...runs(5) });
    button("Join the film").click();
    await later(4000);
    const stop = button("Stop for everybody");
    tap(stop);
    expect([did(), at.querySelector(".house.still")]).toEqual([[], null]);
    stop.click();                                             // by a key
    tap(stop);
    expect(did()).toEqual([{ do: "pause" }, { do: "pause" }]);
    await later(4000);
    tap(stop, "mouse");
    expect(did()).toHaveLength(3);
  });

  it("jumps nowhere outside the film", async () => {
    open({ ...HOST, at: 5 });
    button("Join the film").click();
    press("ArrowLeft");
    expect(line.say).toHaveBeenLastCalledWith({ do: "seek", at: 0 });
    await later(500);
    says({ ...HOST, at: 5395, place: 2 });
    press("ArrowRight");
    expect(line.say).toHaveBeenLastCalledWith({ do: "seek", at: 5400 });
  });

  it("lets a guest stop it for themselves, and come back", async () => {
    open();
    button("Join the film").click();
    expect([button("Stop for me").disabled, at.querySelector<HTMLInputElement>("input.line")!.disabled, button("Back 10 seconds")]).toEqual([true, true, undefined]);
    says(runs(100));
    await later(2000);
    expect(player.paused).toBe(false);
    button("Stop for me").click();
    await later(300);
    expect([player.paused, text(".state")]).toEqual([true, "You have stopped it for yourself. The others are at 1:42."]);
    [...at.querySelectorAll("button")].find((one) => one.classList.contains("back"))!.click();
    await later(2000);
    expect([player.paused, text(".state")]).toEqual([false, ""]);
    press("ArrowLeft");
    expect(did()).toEqual([]);
  });

  it("says why it stands behind a hole in the film, where it can be stopped too", async () => {
    lend(new TestPlayer({ lasts: FILM.lasts, hole: [10, 20] }));
    open(runs(5));
    button("Join the film").click();
    await later(8000);
    expect([player.paused, text(".state")]).toEqual([true, "A bit of the film is missing here. It goes on in a moment."]);
    button("Stop for me").click();
    await later(12_000);
    expect([player.paused, text(".state")]).toEqual([true, "You have stopped it for yourself. The others are at 0:25."]);
  });

  it("shows a host alone what the others may", () => {
    open(HOST);
    button("Join the film").click();
    button("Picture and sound").click();
    const [anyone, wait] = at.querySelectorAll<HTMLInputElement>(".tick input");
    anyone.click();
    wait.click();
    expect(line.say.mock.calls.slice(-2)).toEqual([[{ do: "anyone", on: true }], [{ do: "wait", on: true }]]);
    says({ holds: true, anyone: true });
    expect([at.querySelectorAll(".tick").length, button("Play for everybody").disabled]).toEqual([0, false]);
  });
});

describe("what each has for themselves", () => {
  it("is a picture, a sound track and subtitles", () => {
    open();
    button("Join the film").click();
    its.changed(SHOWING);
    button("Picture and sound").click();
    const [picture, sound, words] = at.querySelectorAll("select");
    expect([...picture.options].map((one) => [one.text, one.disabled])).toEqual([["The best that goes", false], ["Original, 4K HDR", true], ["1080p", false]]);
    expect(at.querySelector(".choices")!.textContent).toMatch(/On now: 1080p.*can't play the film's own picture/);
    change(picture, "large");
    change(sound, "Commentary");
    change(words, "Deutsch");
    expect([film.choose, film.hear, film.read].map((one) => one.mock.calls)).toEqual([[["large"]], [["Commentary"]], [["Deutsch"]]]);
    press("Escape", picture);
    expect(at.querySelector(".choices"), "a list has its own use for the key").not.toBeNull();
    press("Escape");
    expect(at.querySelector(".choices")).toBeNull();
  });

  it("is a loudness, which is kept for the next evening", () => {
    localStorage.setItem("cinema.loudness", "0.4");
    open();
    button("Join the film").click();
    expect(video().volume).toBe(0.4);
    press("ArrowUp");
    press("m");
    expect([video().volume, video().muted, localStorage.getItem("cinema.loudness")]).toEqual([0.5, true, "0.5"]);
    press("ArrowDown");
    expect([video().volume.toFixed(1), video().muted]).toEqual(["0.4", false]);
  });

  it("is to read above the buttons, unless the film has a place of its own for it", async () => {
    open(runs(5));
    vi.spyOn(video(), "clientHeight", "get").mockReturnValue(700);
    vi.spyOn(video(), "clientWidth", "get").mockReturnValue(1200);
    button("Join the film").click();
    const [said, two, sign] = [{ line: "auto", text: "Yes." }, { line: "auto", text: "Is it\non?" }, { line: 3, text: "EXIT" }];
    const track = Object.assign(new EventTarget(), { activeCues: [said, two, sign] });
    tracks.all.push(track);
    tracks.dispatchEvent(Object.assign(new Event("addtrack"), { track }));
    track.dispatchEvent(new Event("cuechange"));
    expect([said, two, sign].map((cue) => cue.line)).toEqual([-3, -4, 3]);
    await later(4000);
    expect([said, two, sign].map((cue) => cue.line), "down again once they are gone").toEqual(["auto", "auto", 3]);
  });

  it("isn't disturbed by what stands on it", async () => {
    open(runs(5));
    button("Join the film").click();
    await later(2900);
    expect(at.querySelector(".house.still")).toBeNull();
    await later(200);
    expect(at.querySelector(".house.still")).not.toBeNull();
    at.querySelector(".house")!.dispatchEvent(new Event("pointermove", { bubbles: true }));
    expect(at.querySelector(".house.still")).toBeNull();
    await later(4000);
    says({ at: 9 });                                          // it stands, and says so
    expect([at.querySelector(".house.still"), text(".state")]).toEqual([null, "It stands. It goes on when a host presses play."]);
  });
});

describe("where it ends", () => {
  it.each([
    ["over", /over\. Good night/, null], ["out", /signed out/, "Sign in again"], ["elsewhere", /many other pages/, "Watch here"],
    ["odd", /don't understand/, "Load it anew"],
  ] as const)("says goodbye: %s", (why, words, does) => {
    open(runs(5));
    button("Join the film").click();
    told.bye(why);
    expect(text(".over")).toMatch(words);
    expect([film.close.mock.calls.length, line.close.mock.calls.length, at.querySelector("footer")]).toEqual([1, 1, null]);
    const [only, ...more] = at.querySelectorAll("button");
    expect([only?.textContent ?? null, more]).toEqual([does, []]);
    only?.click();
    expect(anew).toHaveBeenCalledTimes(does ? 1 : 0);
  });

  it("asks whether it is still known where the cinema doesn't answer", async () => {
    open(runs(5));
    button("Join the film").click();
    known = null;
    for (const tries of [1, 2, 3]) told.lost(tries);
    await later();
    expect([text(".state"), anew.mock.calls.length]).toEqual(["The cinema doesn't answer. Your line may be down, or the evening over. I keep trying.", 0]);
    told.open();
    expect(text(".state")).toBe("");
    known = false;
    told.lost(3);
    await later();
    expect(anew).toHaveBeenCalledTimes(1);
  });

  it("tells a pass that is none from a film they have had enough of", async () => {
    open(runs(5));
    button("Join the film").click();
    its.refused();
    await later();
    expect([text(".state"), film.close.mock.calls.length, anew.mock.calls.length]).toEqual([
      "You have been sent all of this film more than once, and the cinema sends no more of it.", 1, 0,
    ]);
    expect([line.say.mock.calls.at(-1), button("Stop for me").disabled], "nobody waits for them").toEqual([[{ is: "out" }], true]);
    says({ ...runs(5), here: 1, place: 2 });
    await later(5000);
    expect(line.say.mock.calls.at(-1)).toEqual([{ is: "out" }]);
    expect(fetched, "and it isn't begun again").toHaveBeenCalledTimes(1);
    known = false;
    its.refused();
    await later();
    expect(anew).toHaveBeenCalledTimes(1);
  });

  it("looks after its line as the device wakes or is online again", () => {
    open();
    window.dispatchEvent(new Event("online"));
    document.dispatchEvent(new Event("visibilitychange"));
    expect(line.look).toHaveBeenCalledTimes(2);
  });
});
