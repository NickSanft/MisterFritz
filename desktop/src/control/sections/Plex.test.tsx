/** Settings › Plex (plan 29, C3): the server, his way in, the libraries and who may ask him, as his brain says they stand. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createSignal } from "solid-js";
import { fireEvent, render, within } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import type { LinkStatus, PlexAsked } from "../../shared/companion";
import { PLEX_ACTION_VALUES, type PlexLibrary, type PlexPlace, type PlexState } from "../../shared/protocol";
import type { BrainHost, ConverterStatus, PlexAnswer, PlexOffer, PlexServer } from "../api";
import { createFailures } from "../failures";
import { Failing } from "../layout";
import { fakeSetup, STATUS } from "../setupFake";
import { AFTER, AGAIN_MS, called, comes, doingLine, HOW_NAMED, LACKING, LET_HIM_IN, libraryLine, Plex, replaces, SERVER_ACT, SHOWN_WELL } from "./Plex";

const link = (name: "online" | "offline") => fixture.companionStatusSamples[name] as LinkStatus;
const HIS = { ...fixture.brainHostSamples.none, available: true, hosted: true, state: "running" } as BrainHost;
const THEIRS = { ...fixture.brainHostSamples.none, available: true, hosted: false } as BrainHost;

const FILMS: PlexLibrary = { key: "1", name: "Films", kind: "films", folders: ["D:\\Films"], titles: 1412, unmatched: 0, called: [], scanning: false, shown: false };
const OUT: PlexState = {
  enabled: true, beside: true, server: "up", version: "1.43.6.11212", why: "", sign_in: "out", page: "", account: "", plex_pass: false, open_outside: false,
  newer: "", watching: 0, libraries: [],
};
const AWAY: PlexState = { ...OUT, server: "away", version: "", why: "Plex isn't answering here. It may not be running." };
const NOBODYS: PlexState = { ...OUT, server: "unclaimed", why: "The Plex server here belongs to nobody yet." };
const PC = fixture.plexServerSamples as Record<keyof typeof fixture.plexServerSamples, PlexServer>;
const PAGE = "https://app.plex.tv/auth#?clientID=0f&code=abc";
const WAITING: PlexState = { ...OUT, sign_in: "waiting", page: PAGE };
const IN: PlexState = { ...OUT, sign_in: "in", account: "Zojja", libraries: [FILMS] };
const OFF: PlexState = { ...OUT, enabled: false, beside: false, server: "away", version: "" };
const RATA: PlexPlace = { place: "1088", name: "Rata Sum", who: "named", people: [{ person: "discord-200020", name: "Zojja", handle: "zojja" }] };
const GROVE: PlexPlace = { place: "999", name: "The Grove", who: "off", people: [] };

const settle = () => vi.advanceTimersByTimeAsync(0);
beforeEach(() => void vi.useFakeTimers());
afterEach(() => void vi.useRealTimers());

async function mount(more: { state?: PlexState; places?: PlexPlace[] | null; host?: BrainHost; here?: boolean; at?: "online" | "offline"; plex?: boolean; pc?: PlexServer | null; converter?: ConverterStatus | null } = {}) {
  const [now, setLink] = createSignal<LinkStatus | null>(link(more.at ?? "online"));
  const [looks, setLooks] = createSignal(0);
  const at = { state: more.state ?? IN, places: more.places === undefined ? [RATA, GROVE] : more.places, says: {} as Partial<Record<PlexAsked["action"], Partial<PlexAnswer> | string>> };
  const order: string[] = [];
  const ask = vi.fn(async (asked: PlexAsked): Promise<PlexAnswer> => {
    order.push(`> ${asked.action}`);
    await Promise.resolve();
    order.push(`< ${asked.action}`);
    const says = at.says[asked.action];
    if (typeof says === "string") throw says;
    const discords = PLEX_ACTION_VALUES.indexOf(asked.action) >= PLEX_ACTION_VALUES.indexOf("places");
    return { text: "", done: true, state: discords ? null : at.state, places: discords && asked.action !== "find" ? at.places : null, people: null, ...says };
  });
  const approve = vi.fn(async (_: string): Promise<void> => {});
  const chooseFolder = vi.fn(async (): Promise<string | null> => "D:\\Holidays");
  const { store } = fakeSetup({ status: { ...STATUS, choices: { ...STATUS.choices, plex: more.plex ?? true } } });
  const failures = createFailures();
  const [pc, setPc] = createSignal<PlexServer | null>(more.pc === undefined ? PC.here : more.pc);
  const [unread, setUnread] = createSignal<string | null>(null);
  const [converter, setConverter] = createSignal<ConverterStatus | null>(more.converter ?? null);
  const cuts = { fetch: vi.fn(), stop: vi.fn(async () => true), remove: vi.fn() };
  const shell = { look: vi.fn(async (): Promise<PlexOffer> => fixture.plexOffer), install: vi.fn(), stop: vi.fn(), start: vi.fn() };
  const view = render(() => (
    <Failing.Provider value={failures}>
      <Plex link={now()} here={more.here ?? true} setup={store} host={more.host ?? THEIRS} ask={ask} approve={approve} chooseFolder={chooseFolder} looks={looks()} pc={{ status: pc(), unread: unread(), ...shell }} converter={{ status: converter(), unread: null, act: "converter.fetch", ...cuts }} door={{ status: null, save: vi.fn(), rule: vi.fn(), tryIt: vi.fn(), server: { status: null, unread: null, act: "webServer.fetch", ...cuts } }} />
    </Failing.Provider>
  ));
  await settle();
  const asked = () => ask.mock.calls.map(([a]) => a);
  const press = async (name: string | RegExp) => {
    fireEvent.click(view.getByRole("button", { name }));
    await settle();
  };
  const row = (title: string) => view.getAllByText(title, { selector: ".row-title" })[0].closest<HTMLElement>(".row")!;
  const rows = () => [...view.container.querySelectorAll(".row-title")].map((t) => t.textContent);
  return { view, at, shell, setPc, setUnread, cuts, setConverter, ask, asked, order, approve, chooseFolder, store, failures, setLink, look: () => setLooks((n) => n + 1), press, row, rows };
}

describe("how it stands", () => {
  it("is asked as he connects and as the window is looked at again, never before", async () => {
    const on = await mount({ at: "offline" });
    expect(on.asked()).toEqual([]);
    expect(on.row("Plex Media Server")).toHaveTextContent("Once he's connected");
    on.setLink(link("online"));
    await settle();
    expect(on.asked()).toEqual([{ action: "status" }, { action: "places" }]);
    on.look();
    await settle();
    expect(on.asked()).toHaveLength(4);
    await vi.advanceTimersByTimeAsync(20 * AGAIN_MS);
    expect(on.asked(), "with nothing on its way it isn't asked by itself").toHaveLength(4);
    on.setLink(link("offline"));
    expect(on.rows(), "what he said then may no longer be so").toEqual(["Plex Media Server"]);
  });

  it("says whether the server answers, and where to have one", async () => {
    const on = await mount({ state: AWAY, pc: null });
    expect(on.asked(), "his servers are nobody's matter yet").toEqual([{ action: "status" }]);
    expect(on.row("Plex Media Server")).toHaveTextContent(/isn't answering here.*program of Plex's own/);
    await on.press("Plex's download page");
    expect(on.store.open).toHaveBeenCalledWith("plexDownload");
    expect(on.view.getByRole("button", { name: "Sign him in" })).toHaveAttribute("aria-disabled", "true");
    expect(on.row("Let him in")).toHaveTextContent("Once the server answers, you let him in.");
    on.at.state = OUT;
    await on.press("Look again");
    expect(on.row("Plex Media Server")).toHaveTextContent("Version 1.43.6.11212 answers him.");
    expect(on.view.queryByRole("button", { name: "Look again" })).toBeNull();
    expect(on.row("Let him in")).toHaveTextContent(LET_HIM_IN);
  });

  it("says of a newer version, and of a way in from outside", async () => {
    const on = await mount({ state: { ...IN, newer: "1.44.0.1", open_outside: true }, here: false });
    expect(on.row("Plex Media Server")).toHaveTextContent(/a newer one, 1\.44\.0\.1: it is installed from Plex's own page.*from outside your network/);
    expect(on.view.queryByRole("button", { name: "Update Plex…" }), "another PC's").toBeNull();
  });

  it("says why there is no answer, on its row, until there is one", async () => {
    const on = await mount({ at: "offline" });
    on.at.says.status = "His brain is from before this: update it.";
    on.setLink(link("online"));
    await settle();
    expect(on.rows()).toEqual(["Plex Media Server"]);
    expect(on.view.getByRole("alert")).toHaveTextContent("update it");
    delete on.at.says.status;
    on.look();
    await settle();
    expect(on.view.queryByRole("alert")).toBeNull();
  });
});

describe("the server itself, on this PC", () => {
  const its = (on: Awaited<ReturnType<typeof mount>>) => within(on.row("Plex Media Server"));
  const buttons = (on: Awaited<ReturnType<typeof mount>>) => its(on).queryAllByRole("button").map((b) => b.textContent);

  it("is fetched and put in once the owner has read what comes with it", async () => {
    const on = await mount({ state: AWAY, pc: PC.none });
    expect(buttons(on)).toEqual(["Install it…", "Look again"]);
    await on.press("Install it…");
    expect(on.shell.install, "nothing is fetched yet").not.toHaveBeenCalled();
    const asks = on.view.getByRole("group", { name: "Install Plex Media Server 1.43.6.11212?" });
    expect(asks).toHaveTextContent(comes(fixture.plexOffer.size));
    for (const told of [/^96 MB, fetched from Plex/, /start with Windows/, /updates it/, /firewall/, /remote access off/, /unless you had Plex on this PC before/, /Removing Fritz leaves Plex/]) expect(comes(96201688)).toMatch(told);
    expect(comes(0)).toMatch(/^Fetched from Plex/);
    await on.press("Not now");
    expect(on.shell.install).not.toHaveBeenCalled();
    expect(its(on).getByRole("button", { name: "Install it…" })).toHaveFocus();
    await on.press("Install it…");
    on.failures.clearAll();
    await settle();
    expect(on.view.queryByRole("button", { name: "Install it" }), "it was asked of a window since closed").toBeNull();
    await on.press("Install it…");
    vi.advanceTimersByTime(1000);
    await on.press("Install it");
    expect(on.shell.install).toHaveBeenCalledOnce();

    // What was pressed is gone: the focus stays on the row.
    on.setPc(PC.fetching);
    expect(its(on).getByRole("button", { name: "Stop" })).toHaveFocus();
    expect(on.row("Plex Media Server")).toHaveTextContent("Fetching it from Plex: 35 MB of 96 MB.");
    expect(buttons(on)).toEqual(["Stop"]);
    await on.press("Stop");
    expect(on.shell.stop).toHaveBeenCalledOnce();
    on.setPc(PC.installing);
    expect(on.row("Plex Media Server")).toHaveTextContent(/Windows asks.*say yes there/);
    expect(buttons(on), "half of it would be worse").toEqual([]);
    expect(on.row("Plex Media Server").parentElement).toHaveFocus();
    on.setPc(PC.starting);
    expect(on.row("Plex Media Server")).toHaveTextContent("It is starting");

    const before = on.asked().length;
    on.at.state = NOBODYS;
    on.setPc(PC.here);
    await settle();
    expect(on.asked().slice(before), "how it stands now is his brain's to say").toEqual([{ action: "status" }]);
    expect(buttons(on)).toEqual(["Open the page again", "Look again"]);
  });

  it("says why it didn't go in, and where to have it by hand", async () => {
    const on = await mount({ state: AWAY, pc: PC.failed });
    expect(its(on).getByRole("alert")).toHaveTextContent("Windows wasn't told yes");
    expect(buttons(on)).toEqual(["Install it…", "Plex's download page", "Look again"]);
    on.shell.look.mockRejectedValueOnce("Plex can't be reached. Is this PC online?");
    on.setPc(PC.none);
    expect(buttons(on)).toEqual(["Install it…", "Look again"]);
    await on.press("Install it…");
    expect(its(on).getByRole("alert")).toHaveTextContent("Plex can't be reached. Is this PC online?");
    await on.press("Plex's download page");
    expect(on.store.open).toHaveBeenCalledWith("plexDownload");
    expect(its(on).queryByRole("alert")).toBeNull();
    on.failures.fail(SERVER_ACT, "Couldn't install Plex: One moment.");
    expect(its(on).getByRole("alert")).toHaveTextContent("One moment");
  });

  it("doesn't say of a server that answers why it once didn't", async () => {
    // A no to Windows, and then put in by hand from Plex's page.
    const on = await mount({ state: AWAY, pc: PC.failed });
    on.at.state = NOBODYS;
    on.setPc({ ...PC.failed, installed: true });
    on.look();
    await settle();
    expect(its(on).queryByRole("alert")).toBeNull();
    // What fails from then on is told, though it is in the same words.
    on.setPc({ ...PC.starting });
    on.setPc({ ...PC.failed, installed: true });
    await settle();
    expect(its(on).getByRole("alert")).toHaveTextContent("Windows wasn't told yes");
    // An update that fails and leaves none running is no old matter.
    on.at.state = AWAY;
    on.look();
    await settle();
    expect(its(on).getByRole("alert")).toHaveTextContent("Windows wasn't told yes");
  });

  it("says why the shell can't tell, on its own PC alone", async () => {
    const on = await mount({ state: AWAY, pc: null });
    on.setUnread("Couldn't tell whether Plex Media Server is here: One moment.");
    expect(its(on).getByRole("alert")).toHaveTextContent("Couldn't tell whether");
    on.at.state = { ...AWAY, beside: false };
    on.look();
    await settle();
    expect(its(on).queryByRole("alert")).toBeNull();
  });

  it("is started where it is installed and doesn't answer", async () => {
    const on = await mount({ state: AWAY });
    expect(on.row("Plex Media Server")).not.toHaveTextContent("program of Plex's own");
    expect(buttons(on)).toEqual(["Start it", "Look again"]);
    on.view.getByRole("button", { name: "Start it" }).focus();
    await on.press("Start it");
    expect(on.shell.start).toHaveBeenCalledOnce();
    on.setPc(PC.starting);
    expect(on.row("Plex Media Server").parentElement).toHaveFocus();
    // Nor is it taken from anywhere else.
    on.view.getByRole("button", { name: "Sign him in" }).focus();
    on.setPc(PC.here);
    await settle();
    expect(its(on).queryAllByRole("button").some((b) => b === document.activeElement)).toBe(false);
  });

  it("opens the page to claim it on again, and sees that it was claimed", async () => {
    const on = await mount({ state: NOBODYS });
    await on.press("Open the page again");
    expect(on.shell.start).toHaveBeenCalledOnce();
    expect(doingLine({ ...PC.starting }, true)).toContain("Its page opens in your browser.");
    const before = on.asked().length;
    await vi.advanceTimersByTimeAsync(3 * AGAIN_MS);
    expect(on.asked()).toHaveLength(before + 3);
    on.at.state = OUT;
    await vi.advanceTimersByTimeAsync(AGAIN_MS);
    expect(on.row("Plex Media Server")).toHaveTextContent("Version 1.43.6.11212 answers him.");
    expect(on.row("Let him in")).toHaveTextContent(LET_HIM_IN);
    await vi.advanceTimersByTimeAsync(20 * AGAIN_MS);
    expect(on.asked()).toHaveLength(before + 4 + AFTER);
  });

  it("is updated when the owner says so, told who is watching", async () => {
    const on = await mount({ state: { ...IN, newer: "1.43.7.11300", watching: 0 } });
    expect(on.row("Plex Media Server")).toHaveTextContent("Plex has a newer one, 1.43.7.11300.");
    expect(buttons(on)).toEqual(["Update Plex…"]);
    on.shell.look.mockResolvedValueOnce({ version: "1.43.7.11300", size: 97_000_000 });
    // Somebody began since he was last asked.
    on.at.state = { ...IN, newer: "1.43.7.11300", watching: 1 };
    await on.press("Update Plex…");
    expect(on.view.getByRole("group", { name: "Update Plex to 1.43.7.11300?" })).toHaveTextContent(replaces(97_000_000, 1));
    expect(replaces(97_000_000, 1)).toMatch(/stops for a minute.*Somebody is watching something/);
    expect(replaces(97_000_000, 0)).not.toContain("watching");
    expect(replaces(97_000_000, null)).toContain("Plex didn't say whether somebody is watching");
    vi.advanceTimersByTime(1000);
    await on.press("Update it");
    expect(on.shell.install).toHaveBeenCalledOnce();
    // The last one's end is no more the row's once it is the newest.
    on.setPc({ ...PC.here, failed: "Couldn't install Plex: it was old." });
    expect(its(on).getByRole("alert")).toBeInTheDocument();
    on.at.state = IN;
    on.look();
    await settle();
    expect(its(on).queryByRole("alert")).toBeNull();
    expect(buttons(on)).toEqual([]);
  });

  it("is nobody's to put in from another PC, or for a server that is on one", async () => {
    for (const elsewhere of [{ here: false }, { state: { ...AWAY, beside: false } }]) {
      const on = await mount({ state: AWAY, pc: PC.none, ...elsewhere });
      expect(buttons(on)).toEqual(["Plex's download page", "Look again"]);
      on.view.unmount();
      const nobodys = await mount({ state: { ...NOBODYS, beside: elsewhere.here === false } , here: elsewhere.here });
      expect(buttons(nobodys)).toEqual(["Look again"]);
      await vi.advanceTimersByTimeAsync(10 * AGAIN_MS);
      expect(nobodys.asked(), "it is claimed somewhere else, whenever").toHaveLength(1);
      nobodys.view.unmount();
    }
  });
});

describe("the switch", () => {
  it("says it isn't for this desk, in his words, and what he couldn't say it goes on asking for a while", async () => {
    const NOT_YOURS = "The films are my owner's to see to, and I don't know this desk as theirs.";
    const on = await mount({ at: "offline" });
    on.at.says.status = { done: false, text: NOT_YOURS, state: null };
    on.setLink(link("online"));
    await settle();
    expect(on.view.getByRole("alert")).toHaveTextContent(NOT_YOURS);
    expect(on.row("Plex Media Server")).not.toHaveTextContent("Looking…");
    expect(on.asked(), "his servers are no more this desk's").toEqual([{ action: "status" }]);
    await vi.advanceTimersByTimeAsync(5 * AGAIN_MS);
    expect(on.asked()).toHaveLength(6);
    delete on.at.says.status;
    await vi.advanceTimersByTimeAsync(AGAIN_MS);
    expect(on.asked().slice(6)).toEqual([{ action: "status" }, { action: "places" }]);
    expect(on.view.queryByRole("alert")).toBeNull();
    expect(on.rows()).toContain("Rata Sum");
    await vi.advanceTimersByTimeAsync(9 * LACKING * AGAIN_MS);
    expect(on.asked()).toHaveLength(8 + LACKING - 6);
  });

  it("is a setting of the brain Fritz runs", async () => {
    const on = await mount({ host: HIS, state: OFF, plex: false });
    expect(on.rows()).toEqual(["He looks at Plex"]);
    fireEvent.click(on.view.getByRole("switch", { name: "He looks at Plex" }));
    await settle();
    expect(on.store.choose).toHaveBeenCalledWith({ plex: true });
  });

  it("is in the .env of one the owner runs", async () => {
    const on = await mount({ state: OFF });
    expect(on.rows()).toEqual(["He doesn't look at Plex"]);
    expect(on.view.getByText(/PLEX_ENABLED=true/)).toBeInTheDocument();
    expect(on.view.queryByRole("switch")).toBeNull();
  });
});

describe("letting him in", () => {
  it("opens Plex's page, and sees it was allowed", async () => {
    const on = await mount({ state: OUT });
    on.at.state = WAITING;
    await on.press("Sign him in");
    expect(on.asked().at(-1)).toEqual({ action: "sign_in" });
    expect(on.approve.mock.calls).toEqual([[PAGE]]);
    expect(on.row("Waiting for you, at Plex")).toHaveTextContent("Allow Mister Fritz on Plex's page");
    await on.press("Open it again");
    expect(on.approve).toHaveBeenCalledTimes(2);
    const before = on.asked().length;
    await vi.advanceTimersByTimeAsync(2 * AGAIN_MS);
    expect(on.asked().slice(before)).toEqual([{ action: "status" }, { action: "status" }]);
    on.at.state = IN;
    await vi.advanceTimersByTimeAsync(AGAIN_MS);
    expect(on.row("He is let in")).toHaveTextContent("On Zojja's Plex account, with a key of his own.");
    expect(on.asked().slice(-2), "and who may ask him is asked at once").toEqual([{ action: "status" }, { action: "places" }]);
    expect(on.rows()).toContain("Rata Sum");
    const inside = on.asked().length;
    await vi.advanceTimersByTimeAsync(20 * AGAIN_MS);
    expect(on.asked().length - inside, "a few times more, and no longer").toBe(AFTER);
  });

  it("is stopped, or isn't waited for by a window that was closed", async () => {
    const on = await mount({ state: WAITING });
    on.failures.clearAll();
    const before = on.asked().length;
    await vi.advanceTimersByTimeAsync(5 * AGAIN_MS);
    expect(on.asked()).toHaveLength(before);
    on.look();
    await vi.advanceTimersByTimeAsync(AGAIN_MS);
    expect(on.asked()).toHaveLength(before + 2);
    on.at.state = OUT;
    await on.press("Stop");
    expect(on.asked().at(-1)).toEqual({ action: "stop_sign_in" });
    expect(on.rows()).toContain("Let him in");
  });

  it("says why it wasn't begun, why it came to nothing, and why its page didn't open", async () => {
    const on = await mount({ state: { ...OUT, why: "Nobody allowed me on Plex's page in time." } });
    expect(on.row("Let him in")).toHaveTextContent("Nobody allowed me on Plex's page in time. Plex's page opens");
    on.at.says.sign_in = { done: false, text: "plex.tv isn't answering just now." };
    await on.press("Sign him in");
    expect(on.view.getByRole("alert")).toHaveTextContent("plex.tv isn't answering just now.");
    expect(on.approve).not.toHaveBeenCalled();
    delete on.at.says.sign_in;
    on.at.state = WAITING;
    on.approve.mockRejectedValueOnce("That isn't Plex's page for it, so it wasn't opened.");
    await on.press("Sign him in");
    expect(on.view.getByRole("alert")).toHaveTextContent("so it wasn't opened");
  });

  it("is undone only once that is said", async () => {
    const on = await mount();
    await on.press("Sign him out");
    expect(on.view.getByRole("button", { name: "Keep him in" })).toHaveFocus();
    await on.press("Keep him in");
    expect(on.asked()).toHaveLength(2);
    expect(on.view.getByRole("button", { name: "Sign him out" })).toHaveFocus();
    await on.press("Sign him out");
    on.failures.clearAll();
    await settle();
    expect(on.view.queryByRole("button", { name: "Keep him in" }), "a question isn't left standing in a closed window").toBeNull();
    await on.press("Sign him out");
    on.at.state = OUT;
    on.at.says.sign_out = { text: "I am signed out here. Take Mister Fritz off your devices too." };
    await on.press("Sign him out");
    expect(on.asked().at(-1)).toEqual({ action: "sign_out" });
    expect(on.row("Let him in")).toHaveTextContent("I am signed out here.");
    expect(on.view.getByRole("button", { name: "Sign him in" }), "where the button pressed was").toHaveFocus();
    expect(on.rows()).not.toContain("Rata Sum");
  });
});

describe("the libraries", () => {
  it("say what is in them and what Plex couldn't match", () => {
    expect(libraryLine(FILMS)).toBe("1,412 titles.");
    expect(libraryLine({ ...FILMS, name: "Ours", titles: 1, scanning: true })).toBe("Films: 1 title. Plex is looking through it.");
    expect(libraryLine({ ...FILMS, titles: null })).toBe("Plex didn't say how much is in it.");
    expect(libraryLine({ ...FILMS, titles: 3, unmatched: 1, called: ["a.mkv"] })).toBe("3 titles. Plex couldn't tell what this is: a.mkv.");
    expect(libraryLine({ ...FILMS, titles: 90, unmatched: 7, called: ["a.mkv", "b.mkv"] })).toBe("90 titles. Plex couldn't tell what these are: a.mkv, b.mkv, 5 more.");
  });

  it("are his to show or not, and are looked through again", async () => {
    const on = await mount();
    on.at.state = { ...IN, libraries: [{ ...FILMS, shown: true }] };
    fireEvent.click(on.view.getByRole("switch", { name: "He may show Films" }));
    await settle();
    expect(on.asked().at(-1)).toEqual({ action: "show", library: "1" });
    expect(on.view.getByRole("switch", { name: "He may show Films" })).toBeChecked();
    fireEvent.click(on.view.getByRole("switch", { name: "He may show Films" }));
    await settle();
    expect(on.asked().at(-1)).toEqual({ action: "hide", library: "1" });
    await on.press("Look again");
    expect(on.asked().at(-1)).toEqual({ action: "scan", library: "1" });
    const before = on.asked().length;
    await vi.advanceTimersByTimeAsync(20 * AGAIN_MS);
    expect(on.asked().length - before, "Plex may only have begun it").toBe(AFTER);
    on.at.state = { ...IN, libraries: [{ ...FILMS, scanning: true }] };
    on.look();
    await settle();
    expect(on.view.getByRole("button", { name: "Look again" }), "it is at it already").toHaveAttribute("aria-disabled", "true");
  });

  it("are added by a folder of this PC's", async () => {
    const on = await mount();
    expect(on.row("Add a folder")).toHaveTextContent(HOW_NAMED);
    on.at.says.add_library = { text: "Plex has it as “Shows”." };
    await on.press("Add a folder of shows");
    expect(on.asked().at(-1)).toEqual({ action: "add_library", kind: "shows", folder: "D:\\Holidays" });
    expect(on.row("Add a folder")).toHaveTextContent("Plex has it as “Shows”.");
    on.chooseFolder.mockResolvedValueOnce(null);
    const before = on.asked().length;
    await on.press("Add a folder of films");
    expect(on.asked(), "none was chosen").toHaveLength(before);
    on.chooseFolder.mockRejectedValueOnce("The window to choose it in didn't open.");
    await on.press("Add a folder of films");
    expect(on.view.getByRole("alert")).toHaveTextContent("didn't open");
  });

  it("aren't added from another PC, nor to one", async () => {
    for (const [more, says] of [[{ here: false }, /from the PC his brain and your films are on/], [{ state: { ...IN, beside: false } }, /in Plex itself/]] as const) {
      const on = await mount(more);
      expect(on.row("Add a folder")).toHaveTextContent(says);
      expect(on.view.queryByRole("button", { name: /Add a folder/ })).toBeNull();
      on.view.unmount();
    }
  });
});

describe("who may ask him", () => {
  it("is chosen server by server", async () => {
    const on = await mount();
    const who = (server: string) => on.view.getByRole("radiogroup", { name: `Who may ask him in ${server}` });
    expect(within(who("Rata Sum")).getByRole("radio", { name: "Those I name" })).toBeChecked();
    expect(within(who("The Grove")).getByRole("radio", { name: "Nobody" })).toBeChecked();
    on.at.places = [RATA, { ...GROVE, who: "everyone" }];
    fireEvent.click(within(who("The Grove")).getByRole("radio", { name: "Everyone" }));
    await settle();
    expect(on.asked().at(-1)).toEqual({ action: "place", place: "999", who: "everyone" });
    expect(on.row("The Grove")).toHaveTextContent("Whoever is in this server.");
    expect(on.view.getAllByText("Name somebody"), "only where it is those named").toHaveLength(1);
  });

  it("is somebody found by name, and struck again", async () => {
    const on = await mount();
    const field = on.view.getByRole("textbox", { name: "Somebody in Rata Sum" });
    expect(on.view.getByRole("button", { name: "Find" })).toHaveAttribute("aria-disabled", "true");
    fireEvent.input(field, { target: { value: " fao " } });
    on.at.says.find = { people: [RATA.people[0], { person: "discord-21", name: "Faolain", handle: "duchess" }] };
    fireEvent.keyDown(field, { key: "Enter" });
    await settle();
    expect(on.asked().at(-1)).toEqual({ action: "find", place: "1088", words: "fao" });
    expect(on.view.queryByRole("button", { name: /This one: Zojja/ }), "named already").toBeNull();
    expect(on.view.getByRole("group", { name: "Which of them?" })).toHaveFocus();
    on.at.places = [{ ...RATA, people: [...RATA.people, { person: "discord-21", name: "", handle: "" }] }, GROVE];
    await on.press("This one: Faolain, @duchess");
    expect(on.asked().at(-1)).toEqual({ action: "allow", place: "1088", person: "discord-21" });
    expect(field).toHaveValue("");
    expect(field).toHaveFocus();
    expect(on.view.queryByRole("group", { name: "Which of them?" })).toBeNull();
    expect(on.view.queryByRole("button", { name: /This one/ })).toBeNull();
    expect(called({ person: "discord-200020", name: "", handle: "" })).toBe("Account ending in 0020");
    await on.press("Remove Zojja");
    expect(on.asked().at(-1)).toEqual({ action: "remove", place: "1088", person: "discord-200020" });
  });

  it("keeps who was found while they can't be named", async () => {
    const on = await mount();
    const field = on.view.getByRole("textbox", { name: "Somebody in Rata Sum" });
    fireEvent.input(field, { target: { value: "fao" } });
    on.at.says.find = { people: [{ person: "discord-21", name: "Faolain", handle: "duchess" }] };
    await on.press("Find");
    on.at.says.allow = { done: false, text: "I am not in that server any more." };
    await on.press("This one: Faolain, @duchess");
    expect(on.view.getByRole("alert")).toHaveTextContent("I am not in that server any more.");
    expect(field).toHaveValue("fao");
    expect(on.view.getByRole("button", { name: "This one: Faolain, @duchess" })).toBeInTheDocument();
  });

  it("forgets what it found once something else is typed", async () => {
    const on = await mount();
    const field = on.view.getByRole("textbox");
    fireEvent.input(field, { target: { value: "q" } });
    on.at.says.find = { people: [] };
    field.focus();
    fireEvent.keyDown(field, { key: "Enter" });
    await settle();
    expect(within(on.row("Name somebody")).getByRole("status")).toHaveTextContent("Nobody else there is called that.");
    expect(field, "to try another").toHaveFocus();
    fireEvent.input(field, { target: { value: "qu" } });
    expect(within(on.row("Name somebody")).getByRole("status")).toBeEmptyDOMElement();
    expect(on.row("Name somebody")).toHaveTextContent("Type how their name begins.");
    on.at.says.find = { done: false, text: "Discord didn't tell me who is there. Try again shortly." };
    await on.press("Find");
    expect(on.view.getByRole("alert")).toHaveTextContent("Discord didn't tell me who is there.");
    // An answer that comes after another letter is an old one.
    on.at.says.find = { people: [{ person: "discord-21", name: "Quaggan", handle: "quaggan" }] };
    fireEvent.click(on.view.getByRole("button", { name: "Find" }));
    fireEvent.input(field, { target: { value: "quo" } });
    await settle();
    expect(on.view.queryByRole("button", { name: /This one/ })).toBeNull();
  });

  it("keeps the focus where it is as the list is told anew", async () => {
    const on = await mount();
    const remove = on.view.getByRole("button", { name: "Remove Zojja" });
    remove.focus();
    on.at.places = [{ ...RATA, people: [{ ...RATA.people[0], name: "Zojja the Wise" }] }];
    on.look();
    await settle();
    expect(remove).toHaveFocus();
    expect(remove).toHaveAccessibleName(/^Remove Zojja the Wise/);
    expect(on.rows()).not.toContain("The Grove");
    on.at.places = [{ ...RATA, people: [] }];
    fireEvent.click(remove);
    await settle();
    expect(on.view.getByRole("textbox", { name: "Somebody in Rata Sum" }), "that row is gone").toHaveFocus();
  });

  it("is done in the order it was chosen, with the focus left on it", async () => {
    const on = await mount();
    const grove = within(on.view.getByRole("radiogroup", { name: "Who may ask him in The Grove" }));
    grove.getByRole("radio", { name: "Nobody" }).focus();
    fireEvent.keyDown(grove.getByRole("radio", { name: "Nobody" }), { key: "ArrowRight" });
    fireEvent.keyDown(grove.getByRole("radio", { name: "Those I name" }), { key: "ArrowRight" });
    expect(grove.getByRole("radio", { name: "Everyone" })).toBeEnabled();
    expect(on.view.getByRole("button", { name: "Look again" }), "a button waits").toHaveAttribute("aria-disabled", "true");
    on.at.places = [RATA, { ...GROVE, who: "everyone" }];
    await settle();
    expect(on.asked().slice(-2)).toEqual([{ action: "place", place: "999", who: "named" }, { action: "place", place: "999", who: "everyone" }]);
    expect(grove.getByRole("radio", { name: "Everyone" })).toHaveFocus();
    expect(grove.getByRole("radio", { name: "Everyone" })).toBeChecked();
    expect(on.view.getByRole("button", { name: "Look again" }), "and then no more").not.toHaveAttribute("aria-disabled", "true");
  });

  it("is asked again after a change he couldn't show, for a minute at most, and what was there stays", async () => {
    const on = await mount();
    on.at.places = null;
    fireEvent.click(within(on.view.getByRole("radiogroup", { name: "Who may ask him in The Grove" })).getByRole("radio", { name: "Everyone" }));
    await settle();
    expect(on.view.queryByRole("alert")).toBeNull();
    expect(on.rows()).toContain("The Grove");
    on.at.places = [RATA, { ...GROVE, who: "everyone" }];
    await vi.advanceTimersByTimeAsync(AGAIN_MS);
    expect(on.view.getByRole("radiogroup", { name: "Who may ask him in The Grove" }).querySelector("[aria-checked=true]")).toHaveTextContent("Everyone");
    on.at.places = null;
    on.look();
    await settle();
    const before = on.asked().length;
    await vi.advanceTimersByTimeAsync(9 * LACKING * AGAIN_MS);
    expect(on.asked().length - before).toBe(2 * LACKING);
    fireEvent.click(within(on.view.getByRole("radiogroup", { name: "Who may ask him in The Grove" })).getByRole("radio", { name: "Nobody" }));
    await vi.advanceTimersByTimeAsync(9 * LACKING * AGAIN_MS);
    expect(on.asked().length - before, "another change, another minute").toBe(4 * LACKING + 1);
    on.at.says.status = { done: false, text: "One moment: I am still at it.", state: null };
    on.look();
    await settle();
    expect(on.asked().at(-1), "busy, he isn't asked the other thing").toEqual({ action: "status" });
    expect(on.view.getByRole("alert")).toHaveTextContent("I am still at it.");
    expect(on.rows()).toContain("The Grove");
  });

  it("says why he names no server", async () => {
    const on = await mount({ places: null });
    on.at.says.places = { done: false, text: "I am not on Discord just now." };
    on.look();
    await settle();
    expect(on.row("His servers")).toHaveTextContent("I am not on Discord just now.");
    on.at.says.places = { places: [] };
    on.look();
    await settle();
    expect(on.row("His servers")).toHaveTextContent("He is in none.");
  });
});

it("tells how a film is shown well, folded away, once he is let in", async () => {
  const on = await mount();
  const fold = on.view.getByText("Showing a film well").closest("details")!;
  expect(fold.open).toBe(false);
  for (const [title, desc] of SHOWN_WELL) expect(within(fold).getByText(title).closest(".row")).toHaveTextContent(desc);
  on.at.state = { ...on.at.state, sign_in: "out" };
  on.look();
  await settle();
  expect(on.view.queryByText("Showing a film well")).toBeNull();
});

describe("what cuts a film for the cinema", () => {
  const { unwanted, none, fetching, failed, here } = fixture.converterSamples as Record<keyof typeof fixture.converterSamples, ConverterStatus>;
  const TITLE = "What cuts a film for it";

  it("has a row only where the cinema is on, whoever he is let in by", async () => {
    const on = await mount({ converter: unwanted, state: OUT });
    expect(on.view.queryByText("The cinema")).toBeNull();
    on.setConverter(none);
    expect(on.view.getByRole("heading", { name: "The cinema" })).toBeInTheDocument();
    expect(on.row(TITLE)).toHaveTextContent("about 119.5 MB from GitHub");
    on.setConverter(null);
    expect(on.view.queryByText("The cinema")).toBeNull();
  });

  it("is fetched on a click, stopped, gone on with, and removed once asked", async () => {
    const on = await mount({ converter: none });
    await on.press("Fetch it");
    expect(on.cuts.fetch).toHaveBeenCalledTimes(1);
    on.setConverter(fetching);
    expect(on.row(TITLE)).toHaveTextContent("34.6 MB of 119.5 MB");
    await on.press("Stop");
    expect(on.cuts.stop).toHaveBeenCalledTimes(1);
    expect(on.view.getByRole("button", { name: "Stopping…" })).toBeInTheDocument();
    on.setConverter(failed);
    expect(within(on.row(TITLE)).getByRole("alert")).toHaveTextContent("The last fetch stopped: ffmpeg-9.1-essentials_build.zip: the connection was dropped");
    await on.press("Fetch again");
    expect(on.cuts.fetch).toHaveBeenCalledTimes(2);
    on.setConverter(here);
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

it("asks one thing at a time", async () => {
  const on = await mount();
  on.look();
  fireEvent.click(on.view.getByRole("switch", { name: "He may show Films" }));
  await settle();
  expect(on.order).toHaveLength(10);
  on.order.forEach((said, i) => expect(said[0], on.order.join(" ")).toBe(i % 2 ? "<" : ">"));
  on.look();
  on.look();
  on.look();
  await settle();
  expect(on.asked().slice(5), "looked at while he is asked, it isn't asked again").toEqual([{ action: "status" }, { action: "places" }]);
});
