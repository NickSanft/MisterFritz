import { describe, expect, it, vi } from "vitest";
import { createSignal } from "solid-js";
import { fireEvent, render } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import { parseStatus } from "../../avatar/status";
import type { LinkStatus } from "../../shared/companion";
import { parseBrainHost } from "../api";
import { Goes } from "../layout";
import { BRING, DONE, fakeSetup, STATUS } from "../setupFake";
import type { BrainProps } from "./Brain";
import { HisData, HisDiscord, HisModels, readsHim } from "./HisSetup";

const settle = () => new Promise((r) => setTimeout(r, 0));
const { none, running, failed } = fixture.brainHostSamples;
const HIS = parseBrainHost(running)!;
const DOWN = parseBrainHost(failed)!;
const MINE = parseBrainHost({ ...none, available: true })!;

/** His parts, as Settings has them, but for what is between them. */
function mount(first: typeof HIS | null = HIS, more: Parameters<typeof fakeSetup>[0] = {}) {
  const setup = fakeSetup(more);
  const [host, setHost] = createSignal(first);
  const brain: BrainProps = {
    url: "ws://127.0.0.1:8001/companion",
    link: fixture.companionStatusSamples.online as LinkStatus,
    avatar: parseStatus(fixture.statusSamples.arranging),
    tokenPresent: true,
    get host() { return host(); },
    setUrl: vi.fn(async () => true),
    saveToken: vi.fn(async () => true),
    reconnect: vi.fn(),
    ask: vi.fn(async () => true),
    restart: vi.fn(),
  };
  const openDocuments = vi.fn();
  const go = vi.fn();
  const view = render(() => {
    readsHim(setup.store, host);
    return (
      <Goes.Provider value={go}>
        <HisModels setup={setup.store} />
        <HisData setup={setup.store} host={host()} openDocuments={openDocuments} />
        <HisDiscord here={host()?.hosted === true} setup={setup.store} brain={brain} banner={async () => ({ text: "", up: null, picture: "" })} />
      </Goes.Provider>
    );
  });
  const button = (name: string) => view.getByRole("button", { name }) as HTMLButtonElement;
  return { view, ...setup, setHost, openDocuments, go, button };
}

describe("reading how the brain Fritz runs is set up", () => {
  it("reads nothing for a brain of the owner's", async () => {
    for (const host of [null, MINE, parseBrainHost(none)!]) {
      const { view, store } = mount(host);
      await settle();
      expect(store.read).not.toHaveBeenCalled();
      expect(store.readBring).not.toHaveBeenCalled();
      view.unmount();
    }
  });

  it("reads it once he is run here, and not at each thing he says", async () => {
    const { store, setHost } = mount(MINE);
    setHost(HIS);
    expect(store.read).toHaveBeenCalledTimes(1);
    setHost({ ...HIS, lines: ["said"] });
    setHost(DOWN);
    expect(store.read).toHaveBeenCalledTimes(1);
    expect(store.look).not.toHaveBeenCalled();
    expect(store.check).not.toHaveBeenCalled();
  });

  it("reads it again once he has started with what was brought over", () => {
    const { view, store, setHost, setBring } = mount();
    expect(store.readBring).toHaveBeenCalledTimes(1);
    expect(view.getByText("Bring over what he knows")).toBeInTheDocument();
    setHost(DOWN);
    setHost(HIS);
    expect(store.read).toHaveBeenCalledTimes(1);
    setBring(BRING.brought);
    expect(store.read).toHaveBeenCalledTimes(1);
    setHost(DOWN);
    expect(store.read).toHaveBeenCalledTimes(1);
    setHost(HIS);
    expect(store.read).toHaveBeenCalledTimes(2);
  });

  it("says why when that can't be read, on each row that waits for it", () => {
    const { view, setUnread } = mount(HIS, { status: null });
    expect(view.getAllByText("Looking…").map((d) => d.closest(".row")!.querySelector(".row-title")!.textContent)).toEqual(["His models", "His bot"]);
    setUnread("His settings can't be read.");
    expect(view.getAllByRole("alert").map((a) => a.textContent)).toEqual(["His settings can't be read.", "His settings can't be read."]);
  });
});

describe("his models and his bot, in Settings", () => {
  it("opens each on a press, and looks around only then", async () => {
    const { view, store, button } = mount(HIS, { status: DONE });
    expect(view.getByText("He thinks with gpt-oss.")).toBeInTheDocument();
    expect(view.getByText(`His bot there is ${DONE.bot!.bot}.`)).toBeInTheDocument();
    const models = () => button("Change his models");
    const discord = () => button("Change how he is on Discord");
    expect([models(), discord()].map((b) => [b.textContent, b.getAttribute("aria-expanded")])).toEqual([["Change", "false"], ["Change", "false"]]);
    expect(store.look).not.toHaveBeenCalled();
    fireEvent.click(models());
    await settle();
    expect(store.look).toHaveBeenCalledTimes(1);
    expect(view.getByText("Ollama is running")).toBeInTheDocument();
    expect([models().textContent, models().getAttribute("aria-expanded")]).toEqual(["Done", "true"]);
    // In a section of its own now, his bot leaves them open.
    fireEvent.click(discord());
    await settle();
    expect(view.getByText("Add him to a server").closest("section")!.id).toBe("discord");
    expect(view.getByText("Ollama is running")).toBeInTheDocument();
    fireEvent.click(models());
    fireEvent.click(discord());
    expect(view.queryByText("Ollama is running")).toBeNull();
    expect(view.queryByText("Add him to a server")).toBeNull();
    // A panel stands in none.
    expect(view.container.querySelector(".panel .panel")).toBeNull();
  });
});

describe("Settings › Discord", () => {
  const rows = (view: ReturnType<typeof mount>["view"]) =>
    [...view.container.querySelectorAll("section#discord .row-title")].map((r) => r.textContent);

  it("has his banner once he has a bot, and always for a brain of the owner's own", () => {
    const { view } = mount(HIS, { status: { ...DONE, token: "no" } });
    expect(rows(view)).toEqual(["His bot"]);
    view.unmount();
    const has = mount(HIS, { status: DONE });
    expect(rows(has.view)).toEqual(["His bot", "His banner"]);
    has.view.unmount();
    const mine = mount(MINE, { status: null });
    expect(rows(mine.view)).toEqual(["His banner"]);
    expect(mine.view.getByText(/DISCORD_BOT_TOKEN, in its \.env file/)).toBeInTheDocument();
  });
});

describe("Settings › Documents & data", () => {
  it("opens his documents, his settings file and his panel, each saying its own refusal", async () => {
    const { view, store, openDocuments, button } = mount(HIS, { status: STATUS });
    const alerts = () => view.queryAllByRole("alert").map((a) => [a.closest(".row")!.querySelector(".row-title")!.textContent, a.textContent]);
    fireEvent.click(button("Open his documents"));
    expect(openDocuments).toHaveBeenCalledTimes(1);
    store.openSettings.mockResolvedValueOnce("Notepad didn't start.");
    fireEvent.click(button("Open his settings file"));
    await settle();
    expect(alerts()).toEqual([["His settings file", "Notepad didn't start."]]);
    store.openPanel.mockResolvedValueOnce("He isn't running.");
    fireEvent.click(button("Open his panel"));
    await settle();
    // Each stays on its own row until that is tried again, under its line.
    const file = ["His settings file", "Notepad didn't start."];
    expect(alerts()).toEqual([["His panel", "He isn't running."], file]);
    expect(view.getByText(/^His documents, his schedules and the people he knows/)).toBeInTheDocument();
    fireEvent.click(button("Open his panel"));
    await settle();
    expect(alerts()).toEqual([file]);
    expect([store.openSettings.mock.calls.length, store.openPanel.mock.calls.length]).toEqual([1, 2]);
  });

  it("keeps his documents for the owner until they are shared, and says he starts again for it", async () => {
    const his = (documents: boolean) => ({ ...STATUS, choices: { ...STATUS.choices, documents } });
    const { view, store, setStatus, setHost } = mount(HIS, { status: his(false) });
    const box = () => view.getByRole("switch", { name: "Others may ask about them" });
    expect(box()).not.toBeChecked();
    expect(view.getByText(/for you alone\. On, whoever can talk to him may be told what is in them, on Discord too\.$/)).toBeInTheDocument();
    fireEvent.click(box());
    expect(store.choose.mock.calls).toEqual([[{ documents: true }]]);
    setStatus(his(true));
    await settle();
    expect(box()).toBeChecked();
    setHost(DOWN);
    setHost(HIS);
    expect(view.getByText("He's back").closest("section")).toHaveAttribute("id", "data");
    store.choose.mockResolvedValueOnce("His settings can't be written.");
    fireEvent.click(box());
    await settle();
    expect(store.choose).toHaveBeenLastCalledWith({ documents: false });
    expect(view.getByRole("alert").closest(".row")!.querySelector(".row-title")).toHaveTextContent("Others may ask about them");
  });

  it("turns the web chat on, and opens it once he runs with it", async () => {
    const his = (chat: boolean) => ({ ...STATUS, choices: { ...STATUS.choices, chat } });
    const { view, store, setStatus, setHost, button } = mount(HIS, { status: his(false) });
    const box = () => view.getByRole("switch", { name: "The web chat" });
    const row = () => box().closest(".row")!;
    expect(box()).not.toBeChecked();
    expect(view.getByText(/^Off\. On, you can talk to him in your browser/)).toBeInTheDocument();
    expect(view.queryByRole("button", { name: "Open the web chat" })).toBeNull();
    fireEvent.click(box());
    expect(store.choose.mock.calls).toEqual([[{ chat: true }]]);
    // Starting again, he has none to open yet.
    setStatus(his(true));
    setHost(DOWN);
    await settle();
    expect(box()).toBeChecked();
    expect(button("Open the web chat")).toHaveAttribute("aria-disabled", "true");
    fireEvent.click(button("Open the web chat"));
    expect(store.openChat).not.toHaveBeenCalled();
    setHost(HIS);
    expect(view.getByText(/Fritz copies it, so paste it there\. Give the same name each time/)).toBeInTheDocument();
    store.openChat.mockResolvedValueOnce("The clipboard is in use.");
    fireEvent.click(button("Open the web chat"));
    await settle();
    expect(row()).toContainElement(view.getByRole("alert"));
    expect(view.getByRole("alert")).toHaveTextContent("The clipboard is in use.");
    // Turned off, what didn't open is no matter any more.
    fireEvent.click(box());
    await settle();
    expect(store.choose).toHaveBeenLastCalledWith({ chat: false });
    expect(view.queryByRole("alert")).toBeNull();
    store.choose.mockResolvedValueOnce("His settings can't be written.");
    fireEvent.click(box());
    await settle();
    expect(row()).toContainElement(view.getByRole("alert"));
  });

  it("has a way to the Restart that has him read his settings file", () => {
    const { button, go } = mount();
    const way = button("Settings › Brain");
    expect(way.closest(".row")!.querySelector(".row-title")).toHaveTextContent("His settings file");
    // It is for whoever looks after him: under Advanced (plan 22, R21).
    expect(way.closest("details")!.querySelector("summary")).toHaveAccessibleName("Advanced, Documents & data");
    expect(button("Open his panel").closest("details")).toBeNull();
    fireEvent.click(way);
    expect(go.mock.calls).toEqual([["brain"]]);
  });

  it("opens his panel only while he runs, for there is none otherwise", async () => {
    const { store, setHost, button } = mount(DOWN);
    expect(button("Open his panel")).toHaveAttribute("aria-disabled", "true");
    expect(button("Open his panel")).toHaveAccessibleDescription(/^Once his brain is running: /);
    fireEvent.click(button("Open his panel"));
    await settle();
    expect(store.openPanel).not.toHaveBeenCalled();
    // His file is there whether he runs or not: it may be why he doesn't.
    fireEvent.click(button("Open his settings file"));
    expect(store.openSettings).toHaveBeenCalledTimes(1);
    setHost(HIS);
    expect(button("Open his panel")).not.toHaveAttribute("aria-disabled");
  });
});
