/** Settings › Plex (plan 29, C3): the server, his way in, the libraries and who may ask him, as his brain says they stand. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createSignal } from "solid-js";
import { fireEvent, render, within } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import type { LinkStatus, PlexAsked } from "../../shared/companion";
import { PLEX_ACTION_VALUES, type PlexLibrary, type PlexPlace, type PlexState } from "../../shared/protocol";
import type { BrainHost, PlexAnswer } from "../api";
import { createFailures } from "../failures";
import { Failing } from "../layout";
import { fakeSetup, STATUS } from "../setupFake";
import { AFTER, AGAIN_MS, called, HOW_NAMED, LACKING, LET_HIM_IN, libraryLine, Plex } from "./Plex";

const link = (name: "online" | "offline") => fixture.companionStatusSamples[name] as LinkStatus;
const HIS = { ...fixture.brainHostSamples.none, available: true, hosted: true, state: "running" } as BrainHost;
const THEIRS = { ...fixture.brainHostSamples.none, available: true, hosted: false } as BrainHost;

const FILMS: PlexLibrary = { key: "1", name: "Films", kind: "films", folders: ["D:\\Films"], titles: 1412, unmatched: 0, called: [], scanning: false, shown: false };
const OUT: PlexState = {
  enabled: true, beside: true, server: "up", version: "1.43.6.11212", why: "", sign_in: "out", page: "", account: "", plex_pass: false, open_outside: false,
  newer: "", watching: 0, libraries: [],
};
const PAGE = "https://app.plex.tv/auth#?clientID=0f&code=abc";
const WAITING: PlexState = { ...OUT, sign_in: "waiting", page: PAGE };
const IN: PlexState = { ...OUT, sign_in: "in", account: "Zojja", libraries: [FILMS] };
const OFF: PlexState = { ...OUT, enabled: false, beside: false, server: "away", version: "" };
const RATA: PlexPlace = { place: "1088", name: "Rata Sum", who: "named", people: [{ person: "discord-200020", name: "Zojja", handle: "zojja" }] };
const GROVE: PlexPlace = { place: "999", name: "The Grove", who: "off", people: [] };

const settle = () => vi.advanceTimersByTimeAsync(0);
beforeEach(() => void vi.useFakeTimers());
afterEach(() => void vi.useRealTimers());

async function mount(more: { state?: PlexState; places?: PlexPlace[] | null; host?: BrainHost; here?: boolean; at?: "online" | "offline"; plex?: boolean } = {}) {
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
  const view = render(() => (
    <Failing.Provider value={failures}>
      <Plex link={now()} here={more.here ?? true} setup={store} host={more.host ?? THEIRS} ask={ask} approve={approve} chooseFolder={chooseFolder} looks={looks()} />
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
  return { view, at, ask, asked, order, approve, chooseFolder, store, failures, setLink, look: () => setLooks((n) => n + 1), press, row, rows };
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
    const on = await mount({ state: { ...OUT, server: "away", version: "", why: "Plex isn't answering here. It may not be running." } });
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

  it("opens the server's own page for it to be claimed, on its own PC alone", async () => {
    const nobodys: PlexState = { ...OUT, server: "unclaimed", why: "The Plex server here belongs to nobody yet." };
    const on = await mount({ state: nobodys });
    on.store.open.mockResolvedValueOnce("Windows couldn't open it.");
    await on.press("Open its page");
    expect(on.store.open).toHaveBeenCalledWith("plexHere");
    expect(within(on.row("Plex Media Server")).getByRole("alert")).toHaveTextContent("Windows couldn't open it.");
    on.view.unmount();
    for (const elsewhere of [{ here: false }, { state: { ...nobodys, beside: false } }]) {
      const other = await mount({ state: nobodys, ...elsewhere });
      expect(other.view.queryByRole("button", { name: "Open its page" })).toBeNull();
      other.view.unmount();
    }
  });

  it("says of a newer version, and of a way in from outside", async () => {
    const on = await mount({ state: { ...IN, newer: "1.44.0.1", open_outside: true } });
    expect(on.row("Plex Media Server")).toHaveTextContent(/a newer one, 1\.44\.0\.1.*from outside your network/);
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
