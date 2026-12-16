import { describe, expect, it, vi } from "vitest";
import { createSignal } from "solid-js";
import { fireEvent, render } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import { parseStatus } from "../../avatar/status";
import type { LinkStatus } from "../../shared/companion";
import { parseBrainHost } from "../api";
import { BRING, DONE, fakeSetup, STATUS } from "../setupFake";
import type { BrainProps } from "./Brain";
import { HisSetup } from "./HisSetup";

const settle = () => new Promise((r) => setTimeout(r, 0));
const { none, running, failed } = fixture.brainHostSamples;
const HIS = parseBrainHost(running)!;
const DOWN = parseBrainHost(failed)!;
const MINE = parseBrainHost({ ...none, available: true })!;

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
  const view = render(() => <HisSetup setup={setup.store} brain={brain} openDocuments={openDocuments} />);
  const button = (name: string) => view.getByRole("button", { name }) as HTMLButtonElement;
  return { view, ...setup, setHost, openDocuments, button };
}

describe("Settings › Brain, for the one Fritz runs", () => {
  it("shows nothing for a brain of the owner's, and reads nothing", async () => {
    for (const host of [null, MINE, parseBrainHost(none)!]) {
      const { view, store } = mount(host);
      expect(view.container).toBeEmptyDOMElement();
      await settle();
      expect(store.read).not.toHaveBeenCalled();
      view.unmount();
    }
  });

  it("reads how he is set up once he is run here, and not at each thing he says", async () => {
    const { view, store, setHost } = mount(MINE);
    setHost(HIS);
    expect(view.getByText("What he knows of you")).toBeInTheDocument();
    expect(store.read).toHaveBeenCalledTimes(1);
    setHost({ ...HIS, lines: ["said"] });
    setHost(DOWN);
    expect(store.read).toHaveBeenCalledTimes(1);
    expect(store.look).not.toHaveBeenCalled();
    expect(store.check).not.toHaveBeenCalled();
  });

  it("reads how he is set up again once he has started with what was brought over", () => {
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

  it("says why when that can't be read", () => {
    const { view, setUnread } = mount(HIS, { status: null });
    expect(view.getByText("Looking…")).toBeInTheDocument();
    setUnread("His settings can't be read.");
    expect(view.getAllByRole("alert")[0]).toHaveTextContent("His settings can't be read.");
  });

  it("opens his models and his bot one at a time, and looks around only then", async () => {
    const { view, store, button } = mount(HIS, { status: DONE });
    expect(view.getByText("He thinks with gpt-oss.")).toBeInTheDocument();
    expect(view.getByText(`His bot there is ${DONE.bot!.bot}.`)).toBeInTheDocument();
    const models = () => button("Change his models");
    const discord = () => button("Change how he is on Discord");
    expect([models(), discord()].map((b) => [b.textContent, b.getAttribute("aria-expanded")])).toEqual([["Change", "false"], ["Change", "false"]]);
    fireEvent.click(models());
    await settle();
    expect(store.look).toHaveBeenCalledTimes(1);
    expect(view.getByText("Ollama is running")).toBeInTheDocument();
    expect([models().textContent, models().getAttribute("aria-expanded")]).toEqual(["Done", "true"]);
    fireEvent.click(discord());
    await settle();
    expect(view.queryByText("Ollama is running")).toBeNull();
    expect(view.getByText("Add him to a server")).toBeInTheDocument();
    expect([models().textContent, discord().textContent]).toEqual(["Change", "Done"]);
    fireEvent.click(discord());
    expect(view.queryByText("Add him to a server")).toBeNull();
  });

  it("has his owner's rows, with the key's own section named", () => {
    const { view, store } = mount();
    expect(view.getByText(/Settings › Guild Wars 2 takes it\./)).toBeInTheDocument();
    fireEvent.click(view.getByRole("switch", { name: "You play Guild Wars 2" }));
    expect(store.choose.mock.calls).toEqual([[{ gw2: true }]]);
  });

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
    expect(alerts()).toEqual([["His panel", "He isn't running."]]);
    fireEvent.click(button("Open his panel"));
    await settle();
    expect(alerts()).toEqual([]);
    expect([store.openSettings.mock.calls.length, store.openPanel.mock.calls.length]).toEqual([1, 2]);
  });

  it("opens his panel only while he runs, for there is none otherwise", async () => {
    const { store, setHost, button } = mount(DOWN);
    expect(button("Open his panel")).toHaveAttribute("aria-disabled", "true");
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
