import { describe, expect, it, vi } from "vitest";
import { createSignal } from "solid-js";
import { fireEvent, render } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import type { LinkStatus } from "../../shared/companion";
import { parseBrainHost } from "../api";
import { DONE, fakeSetup, STATUS } from "../setupFake";
import { AboutYou } from "./AboutYou";
import type { Gw2Props, Gw2Result } from "./Gw2";

const settle = () => new Promise((r) => setTimeout(r, 0));
const { none, running } = fixture.brainHostSamples;
const HIS = parseBrainHost(running)!;
const MINE = parseBrainHost({ ...none, available: true })!;
const PLAYS = { ...STATUS, choices: { ...STATUS.choices, gw2: true } };
const DOESNT = { ...STATUS, choices: { ...STATUS.choices, gw2: false } };
const link = (name: "online" | "offline") => fixture.companionStatusSamples[name] as LinkStatus;

function mount(first: typeof HIS | null, more: Parameters<typeof fakeSetup>[0] = {}) {
  const setup = fakeSetup(more);
  const [host, setHost] = createSignal(first);
  const [now, setLink] = createSignal<LinkStatus>(link("online"));
  const afresh = vi.fn(async (): Promise<string> => "A new conversation, then.");
  const ask = vi.fn(async (..._a: Parameters<Gw2Props["ask"]>): Promise<Gw2Result> => ({ ok: { text: "I hold none.", enabled: true, held: false } }));
  const view = render(() => (
    <AboutYou
      setup={setup.store}
      host={host()}
      gw2={{ url: "ws://127.0.0.1:8001/companion", link: now(), hosted: host()?.hosted === true, ask }}
      afresh={afresh}
    />
  ));
  /** The rows, but for the one that says he is starting again. */
  const rows = () => [...view.container.querySelectorAll("section#you .row-title")].filter((r) => !r.closest(".row-said")).map((r) => r.textContent);
  return { view, ...setup, setHost, setLink, ask, afresh, rows };
}

const HIS_ROWS = ["Time zone", "His weather", "Units", "You play Guild Wars 2"];
const KEY_ROWS = ["What he holds", "Give him a key", "Forget it"];
const NEW = "Start a new conversation";

describe("Settings › About you", () => {
  it("has what the brain Fritz runs knows of them, and the key only for those who play", async () => {
    const off = mount(HIS, { status: DOESNT });
    await settle();
    expect(off.rows()).toEqual([...HIS_ROWS, NEW]);
    expect(off.ask).not.toHaveBeenCalled();
    expect(off.view.container.querySelector(".section-desc")).toHaveTextContent("he starts again with it");
    off.view.unmount();
    const on = mount(HIS, { status: PLAYS });
    await settle();
    expect(on.rows()).toEqual([...HIS_ROWS, ...KEY_ROWS, NEW]);
    expect(on.view.getByRole("heading", { level: 3, name: "Your Guild Wars 2 account" })).toBeInTheDocument();
    // His answer keeps its lines (control.css).
    expect(on.view.getByText("What he holds").closest(".gw2-rows")).not.toBeNull();
    expect(on.ask.mock.calls).toEqual([["status", undefined]]);
  });

  it("shows the key's rows once they say they play, and asks him again once he is back", async () => {
    const { view, rows, ask, store, setStatus, setLink } = mount(HIS, { status: DOESNT });
    expect(view.getByText(/Once this is on, you give it to him below\./)).toBeInTheDocument();
    fireEvent.click(view.getByRole("switch", { name: "You play Guild Wars 2" }));
    expect(store.choose.mock.calls).toEqual([[{ gw2: true }]]);
    expect(rows(), "not before it is kept").toEqual([...HIS_ROWS, NEW]);
    setStatus(PLAYS);
    await settle();
    expect(rows()).toEqual([...HIS_ROWS, ...KEY_ROWS, NEW]);
    expect(ask).toHaveBeenCalledTimes(1);
    // His settings, read again meanwhile, draw nothing anew.
    const field = view.getByLabelText("Your Guild Wars 2 API key");
    setStatus({ ...PLAYS });
    expect(view.getByLabelText("Your Guild Wars 2 API key")).toBe(field);
    setLink(link("offline"));
    setLink(link("online"));
    await settle();
    expect(ask.mock.calls).toEqual([["status", undefined], ["status", undefined]]);
    setStatus(DOESNT);
    expect(rows()).toEqual([...HIS_ROWS, NEW]);
  });

  it("has the key alone for a brain of the owner's, and says where the rest is", async () => {
    // Set to be run here, but not there to be: the one that answers is theirs.
    const gone = mount({ ...HIS, available: false }, { status: DONE });
    expect(gone.rows()).toEqual(["Time zone, weather and units", ...KEY_ROWS, NEW]);
    gone.view.unmount();
    const { view, rows, ask } = mount(MINE, { status: DONE });
    await settle();
    expect(rows()).toEqual(["Time zone, weather and units", ...KEY_ROWS, NEW]);
    expect(view.getByText(/has these in its own settings file: the README says how/)).toBeInTheDocument();
    expect(view.container.querySelector(".section-desc")).not.toHaveTextContent("starts again");
    expect(ask).toHaveBeenCalledTimes(1);
  });

  it("offers neither before it is known whose brain it is, nor the key before what is set is read", async () => {
    const { view, rows, ask, setHost, setStatus } = mount(null, { status: null });
    await settle();
    expect(rows()).toEqual(["Time zone, weather and units", NEW]);
    expect(view.getByText("Looking…")).toBeInTheDocument();
    setHost(HIS);
    expect(rows()).toEqual(["His settings", NEW]);
    expect(ask).not.toHaveBeenCalled();
    setStatus(PLAYS);
    await settle();
    expect(rows()).toEqual([...HIS_ROWS, ...KEY_ROWS, NEW]);
    expect(ask).toHaveBeenCalledTimes(1);
  });

  it("begins a new conversation, whoever runs his brain", async () => {
    for (const whose of [HIS, MINE]) {
      const { view, afresh } = mount(whose, { status: DONE });
      fireEvent.click(view.getByRole("button", { name: "Start" }));
      fireEvent.click(view.getByRole("button", { name: "Start anew" }));
      await settle();
      expect(afresh).toHaveBeenCalledTimes(1);
      expect(view.getByText("A new conversation, then.")).toBeInTheDocument();
      view.unmount();
    }
  });
});
