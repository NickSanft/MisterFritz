/** Settings › Plex › The cinema (Cinema.tsx). */
import { cleanup, fireEvent, render, within } from "@solidjs/testing-library";
import { createSignal } from "solid-js";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import fixture from "../../avatar/wire.fixture.json";
import type { PlexAsked } from "../../shared/companion";
import type { PlexCinema } from "../../shared/protocol";
import type { CinemaStatus, ConverterStatus, DoorStatus, PlexAnswer } from "../api";
import { createFailures } from "../failures";
import { Failing } from "../layout";
import { eveningLine, filmLine, lastEveningLine } from "../view";
import { Cinema, CINEMA_AFTER, CINEMA_MS } from "./Cinema";

const AT = fixture.cinemaSamples as Record<keyof typeof fixture.cinemaSamples, CinemaStatus>;
const CUTS = fixture.converterSamples as Record<keyof typeof fixture.converterSamples, ConverterStatus>;
const DOORS = fixture.doorSamples as Record<keyof typeof fixture.doorSamples, DoorStatus>;
const EVENING = { evening: "0123456789abcdef", name: "Sintel (2010)", until: 1_798_700_000, came: 0, served: 0 };
const FILM = { evening: "fedcba9876543210", name: "Big Buck Bunny", size: 4_200_000_000, done: 0.437, broken: false, shown: false };
const QUIET: PlexCinema = { there: true, evenings: [], films: [], last: null, back: "", known: null };

const settle = () => vi.advanceTimersByTimeAsync(0);
beforeEach(() => void vi.useFakeTimers());
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

async function mount(more: { status?: CinemaStatus | null; says?: PlexCinema | null; online?: boolean; enabled?: boolean; here?: boolean; line?: number | null; door?: DoorStatus } = {}) {
  const [status, setStatus] = createSignal<CinemaStatus | null>(more.status === undefined ? AT.on : more.status);
  const [online, setOnline] = createSignal(more.online ?? true);
  const [looks, setLooks] = createSignal(0);
  const [shut, setShut] = createSignal(false);
  const [line, setLine] = createSignal(more.line ?? null);
  const [converter, setConverter] = createSignal<ConverterStatus>(CUTS.here);
  const at = { says: more.says === undefined ? QUIET : more.says, text: "", done: true, fails: null as string | null };
  const ask = vi.fn(async (_: PlexAsked): Promise<PlexAnswer> => {
    if (at.fails) throw at.fails;
    return { text: at.text, done: at.done, state: null, places: null, people: null, cinema: at.says };
  });
  const turn = vi.fn(async (_: boolean): Promise<void> => {});
  const keep = vi.fn(async (_what: "line" | "disk", _value: number | null) => true);
  const open = vi.fn(async (): Promise<string | null> => null);
  const cuts = { fetch: vi.fn(), stop: vi.fn(async () => true), remove: vi.fn() };
  const view = render(() => (
    <Failing.Provider value={createFailures()}>
      <Cinema
        status={status()} turn={turn} line={line()} disk={null} keep={keep}
        converter={{ status: converter(), unread: null, act: "converter.fetch", ...cuts }}
        door={{ status: more.door ?? null, save: vi.fn(), rule: vi.fn(), tryIt: vi.fn(), server: { status: null, unread: null, act: "webServer.fetch", ...cuts } }}
        online={online()} enabled={more.enabled ?? true} here={more.here ?? true} ask={ask} looks={looks()} shut={shut()} open={open}
      />
    </Failing.Provider>
  ));
  await settle();
  const row = (title: string) => view.getAllByText(title, { selector: ".row-title" })[0].closest<HTMLElement>(".row")!;
  const rows = () => [...view.container.querySelectorAll(".row-title")].map((t) => t.textContent);
  const press = async (name: string | RegExp) => {
    fireEvent.click(view.getByRole("button", { name }));
    await settle();
  };
  const flip = async () => {
    fireEvent.click(view.getByRole("switch", { name: "The cinema" }));
    await settle();
  };
  const asked = () => ask.mock.calls.map(([a]) => a);
  return { view, at, setStatus, setOnline, setShut, setLine, setConverter, look: () => setLooks((n) => n + 1), ask, asked, turn, keep, open, cuts, row, rows, press, flip };
}

describe("its switch", () => {
  it("is there where this copy has a cinema, and he looks at Plex or it is on", async () => {
    for (const more of [{ status: null }, { status: AT.none }, { status: AT.off, enabled: false }]) {
      expect((await mount(more)).view.container).toBeEmptyDOMElement();
      cleanup();
    }
    const on = await mount({ status: AT.off });
    expect(on.rows(), "off, it is all there is").toEqual(["The cinema"]);
    expect(on.row("The cinema")).toHaveTextContent("It is off, and nothing of it runs.");
    expect(on.ask).not.toHaveBeenCalled();
    await on.flip();
    expect(on.turn).toHaveBeenCalledWith(true);
    cleanup();
    expect((await mount({ enabled: false })).row("The cinema")).toHaveTextContent("He doesn't look at Plex");
  });

  it("says how it runs, and why it doesn't", async () => {
    const on = await mount({ status: { ...AT.on, state: "starting" } });
    const its = () => on.row("The cinema");
    expect(its()).toHaveTextContent("It is starting.");
    on.setStatus(AT.on);
    await settle();
    expect(its()).toHaveTextContent("On Discord, press Watch together beneath a film's card");
    on.setStatus(AT.failed);
    expect(within(its()).getByRole("alert")).toHaveTextContent("It broke off.");
    on.setStatus(AT.on);
    on.setOnline(false);
    expect(its()).toHaveTextContent("He isn't connected");
    cleanup();
    const elsewhere = await mount({ here: false });
    expect(elsewhere.row("The cinema")).toHaveTextContent("his brain is on another, which can't reach it");
    expect(elsewhere.ask).not.toHaveBeenCalled();
    cleanup();
    expect((await mount({ says: { ...QUIET, there: false } })).row("The cinema")).toHaveTextContent("he hasn't found it yet");
  });

  it("asks first where an evening would end or a film be lost, and says why it wasn't switched", async () => {
    const on = await mount({ says: { ...QUIET, evenings: [EVENING] } });
    await on.flip();
    expect(on.turn).not.toHaveBeenCalled();
    await on.press("Leave it on");
    await on.flip();
    on.turn.mockRejectedValueOnce("This copy of the desktop app has no cinema in it.");
    await on.press("Switch it off");
    expect(on.turn.mock.calls).toEqual([[false]]);
    expect(within(on.row("The cinema")).getByRole("alert")).toHaveTextContent("has no cinema in it");
    cleanup();
    // He was closed, and the evening goes on without him.
    const alone = await mount({ online: false, door: DOORS.evening });
    expect(alone.row("The cinema")).toHaveTextContent("An evening is still on there, and he isn't");
    await alone.flip();
    expect(alone.turn).not.toHaveBeenCalled();
    await alone.press("Switch it off");
    expect(alone.turn).toHaveBeenCalledWith(false);
    alone.setOnline(true);
    await settle();
    expect(alone.row("The cinema")).toHaveTextContent("On Discord, press Watch together");
    cleanup();
    const idle = await mount();
    await idle.flip();
    expect(idle.turn, "with nothing to lose").toHaveBeenCalledWith(false);
  });
});

describe("what goes on there", () => {
  it("is asked as it starts and as the window is looked at, and a few times after", async () => {
    const on = await mount({ status: { ...AT.on, state: "starting" } });
    on.ask.mockClear();
    on.setStatus(AT.on);
    await settle();
    expect(on.asked()).toEqual([{ action: "cinema" }]);
    await vi.advanceTimersByTimeAsync(40 * CINEMA_MS);
    expect(on.ask).toHaveBeenCalledTimes(1 + CINEMA_AFTER);
    on.look();
    await settle();
    expect(on.ask).toHaveBeenCalledTimes(2 + CINEMA_AFTER);
  });

  it("is asked on while an evening is on or a film is cut, but not of a closed window, nor of a brain it can't reach", async () => {
    const on = await mount({ says: { ...QUIET, films: [FILM] } });
    await vi.advanceTimersByTimeAsync(20 * CINEMA_MS);
    expect(on.ask).toHaveBeenCalledTimes(21);
    on.setShut(true);
    await vi.advanceTimersByTimeAsync(20 * CINEMA_MS);
    expect(on.ask).toHaveBeenCalledTimes(21);
    on.setShut(false);
    on.setOnline(false);
    await vi.advanceTimersByTimeAsync(20 * CINEMA_MS);
    expect(on.ask).toHaveBeenCalledTimes(21);
    expect(on.rows(), "nor is what he said then still so").not.toContain("Big Buck Bunny");
  });

  it("ends an evening once that is asked, and says what came of it", async () => {
    const on = await mount({ says: { ...QUIET, evenings: [EVENING], films: [{ ...FILM, name: "Sintel (2010)", done: 1, shown: true }] } });
    expect(on.rows().filter((r) => r === "Sintel (2010)"), "a film that is shown is its evening's").toHaveLength(1);
    await on.press("End the evening with Sintel (2010)");
    await on.press("Let it go on");
    expect(on.asked().some((a) => a.action === "end_evening")).toBe(false);
    await on.press("End the evening with Sintel (2010)");
    Object.assign(on.at, { says: { ...QUIET, last: { at: 1_798_690_000, came: 3, served: 52_000_000_000 } }, text: "The evening is over." });
    await on.press("End it");
    expect(on.asked()).toContainEqual({ action: "end_evening", evening: EVENING.evening });
    expect(on.rows()).not.toContain("Sintel (2010)");
    expect(on.row("The last evening")).toHaveTextContent("3 people came, and 52.0 GB went out.");
    expect(within(on.row("The last evening")).getByRole("status")).toHaveTextContent("The evening is over.");
  });

  it("deletes a film that is cut, or says why not", async () => {
    const on = await mount({ says: { ...QUIET, films: [FILM] } });
    expect(on.row("Big Buck Bunny")).toHaveTextContent("43% so far");
    await on.press("Delete what is cut of Big Buck Bunny");
    Object.assign(on.at, { done: false, text: "That film is being shown, or is gone already." });
    await on.press("Delete it");
    expect(on.asked()).toContainEqual({ action: "drop_film", evening: FILM.evening });
    expect(on.view.getByRole("alert")).toHaveTextContent("That film is being shown, or is gone already.");
    on.at.fails = "He isn't connected.";
    await on.press("Delete what is cut of Big Buck Bunny");
    await on.press("Delete it");
    expect(on.view.getAllByRole("alert").at(-1)).toHaveTextContent("He isn't connected.");
  });

  it("isn't known of a brain from before it, which says so", async () => {
    const on = await mount();
    on.at.fails = "His brain couldn't read that request.";
    on.look();
    await settle();
    expect(on.row("How it goes there")).toHaveTextContent("His brain couldn't read that request.");
    on.at.fails = null;
    on.look();
    await settle();
    expect(on.rows()).not.toContain("How it goes there");
  });

  it("is said in a line", () => {
    expect(eveningLine(EVENING)).toMatch(/^An evening is on, until .+ at the latest\. Nobody has come yet\.$/);
    expect(eveningLine({ ...EVENING, came: 1, served: 340_000_000 })).toContain("1 person has come, and 340 MB went out.");
    expect(filmLine({ ...FILM, done: 0.999 })).toBe("It is being made ready: 99% so far.");
    expect(filmLine({ ...FILM, done: 1 })).toBe("It is ready to be shown, and takes 4.2 GB of the disk.");
    expect(filmLine({ ...FILM, broken: true })).toContain("couldn't be cut");
    expect(lastEveningLine({ at: 1, came: 0, served: 0 })).toContain("Nobody came.");
    expect(lastEveningLine({ at: 1, came: null, served: null })).toContain("isn't known");
  });
});

describe("what the owner says", () => {
  it("is kept as a whole number, or as none", async () => {
    const on = await mount();
    const field = () => on.view.getByRole<HTMLInputElement>("textbox", { name: "What your line sends, in Mbps" });
    const type = (value: string) => fireEvent.input(field(), { target: { value } });
    expect(on.row("What your line sends")).toHaveTextContent("until you say, he doesn't know");
    expect(on.view.queryByRole("button", { name: "Save" })).toBeNull();
    for (const bad of ["fast", "0", "-3", "4.5", "100001"]) {
      type(bad);
      await on.press("Save");
      fireEvent.keyDown(field(), { key: "Enter" });
      expect(field(), bad).toHaveAttribute("aria-invalid", "true");
    }
    expect(on.keep).not.toHaveBeenCalled();
    type(" 460 ");
    await on.press("Save");
    expect(on.keep).toHaveBeenLastCalledWith("line", 460);
    on.setLine(460);
    expect(field().value).toBe("460");
    expect(on.view.queryByRole("button", { name: "Save" })).toBeNull();
    expect(on.row("What your line sends")).not.toHaveTextContent("he doesn't know");
    on.keep.mockResolvedValueOnce(false);
    type("");
    fireEvent.keyDown(field(), { key: "Enter" });
    await settle();
    expect(on.keep).toHaveBeenLastCalledWith("line", null);
    expect(field().value, "what wasn't kept is still being typed").toBe("");
  });
});

describe("what cuts a film for it", () => {
  const TITLE = "What cuts a film for it";

  it("is fetched on a click, stopped, gone on with, and removed once asked", async () => {
    const on = await mount();
    on.setConverter(CUTS.none);
    expect(on.row(TITLE)).toHaveTextContent("about 119.5 MB from GitHub");
    await on.press("Fetch it");
    expect(on.cuts.fetch).toHaveBeenCalledTimes(1);
    on.setConverter(CUTS.fetching);
    expect(on.row(TITLE)).toHaveTextContent("34.6 MB of 119.5 MB");
    await on.press("Stop");
    expect(on.cuts.stop).toHaveBeenCalledTimes(1);
    expect(on.view.getByRole("button", { name: "Stopping…" })).toBeInTheDocument();
    on.setConverter(CUTS.failed);
    expect(within(on.row(TITLE)).getByRole("alert")).toHaveTextContent("The last fetch stopped: ffmpeg-9.1-essentials_build.zip: the connection was dropped");
    await on.press("Fetch again");
    expect(on.cuts.fetch).toHaveBeenCalledTimes(2);
    on.setConverter(CUTS.here);
    expect(within(on.row(TITLE)).queryByRole("button", { name: /Fetch/ })).toBeNull();
    await on.press("Remove");
    expect(on.view.getByText("Remove what cuts a film?")).toBeInTheDocument();
    await on.press("Keep it");
    expect(on.cuts.remove).not.toHaveBeenCalled();
    await on.press("Remove");
    await on.press("Remove");
    expect(on.cuts.remove).toHaveBeenCalledTimes(1);
  });
});

it("has the address for Discord from him, on the door's part", async () => {
  const back = "https://something.duckdns.org/back";
  const on = await mount({ door: DOORS.ready, says: { ...QUIET, back, known: false } });
  expect(on.view.getByRole<HTMLInputElement>("textbox", { name: "The address for Discord" }).value).toBe(back);
  expect(on.row("Discord's sign-in")).toHaveTextContent("switch Public Client on and add this one to the Redirects.");
  await on.press("Open the portal");
  expect(on.open).toHaveBeenCalledWith("discordApplications");
  on.at.says = { ...QUIET, back, known: true };
  on.look();
  await settle();
  expect(on.row("Discord's sign-in")).toHaveTextContent("Public Client has to be on there as well");
  expect(on.view.getByRole("button", { name: "Open the portal" })).toBeVisible();
  on.at.says = QUIET;
  on.look();
  await settle();
  expect(on.rows()).not.toContain("Discord's sign-in");
});
