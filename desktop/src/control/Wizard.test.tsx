import { afterEach, describe, expect, it, vi } from "vitest";
import { createSignal } from "solid-js";
import { fireEvent, render } from "@solidjs/testing-library";
import fixture from "../avatar/wire.fixture.json";
import { parseStatus } from "../avatar/status";
import type { LinkStatus } from "../shared/companion";
import { HOTKEY_DEFAULTS, parseBrainHost } from "./api";
import { DONE, fakeSetup, STATUS } from "./setupFake";
import { Wizard, type WizardProps } from "./Wizard";

const settle = () => new Promise((r) => setTimeout(r, 0));

function mount(more: Partial<WizardProps> = {}) {
  const props: WizardProps = {
    brain: {
      url: "ws://127.0.0.1:8001/companion",
      link: fixture.companionStatusSamples.online as LinkStatus,
      avatar: parseStatus(fixture.statusSamples.arranging),
      tokenPresent: true,
      promptKey: "Ctrl+Alt+F",
      setUrl: vi.fn(async () => true),
      saveToken: vi.fn(async () => true),
      reconnect: vi.fn(),
      ask: vi.fn(async () => true),
    },
    setup: fakeSetup().store,
    model: { model: null, openFolder: vi.fn(), reload: vi.fn() },
    hotkeys: { keys: { ...HOTKEY_DEFAULTS }, bound: { ...HOTKEY_DEFAULTS }, muted: false, set: vi.fn(async () => null) },
    autostart: { status: { state: "off", target: null }, set: vi.fn() },
    link: fixture.companionStatusSamples.online as LinkStatus,
    modelInfo: null,
    bound: { ...HOTKEY_DEFAULTS },
    tokenPresent: true,
    skip: vi.fn(),
    summon: vi.fn(async () => {}),
    ...more,
  };
  const view = render(() => <Wizard {...props} />);
  const button = (name: string) => view.getByRole("button", { name }) as HTMLButtonElement;
  const heading = () => view.container.querySelector("h2.wizard-title") as HTMLHeadingElement;
  const current = () => view.container.querySelector("[aria-current=step]")?.textContent;
  return { view, props, button, heading, current };
}

afterEach(() => vi.restoreAllMocks());

describe("the first run", () => {
  it("opens at his brain, with its rows, the heading focused", () => {
    const { view, heading, current } = mount();
    expect(view.container.querySelector("[data-view=wizard]")).not.toBeNull();
    expect(heading()).toHaveTextContent("Connect his brain");
    expect(document.activeElement).toBe(heading());
    expect(current()).toContain("Connect his brain");
    expect(view.getByLabelText("His token")).toBeInTheDocument();
    expect(view.getByText("Step 1 of 4: Connect his brain")).toHaveAttribute("aria-live", "polite");
    expect(view.queryByRole("button", { name: "Back" })).toBeNull();
  });

  /** Plan 19: a Fritz who came with a brain to run. */
  describe("with a brain to run", () => {
    const { none, running } = fixture.brainHostSamples;
    const READY = parseBrainHost({ ...none, available: true })!;
    const HIS = parseBrainHost(running)!;

    function offer(more: Parameters<typeof fakeSetup>[0] & { token?: boolean | null; host?: typeof READY; refused?: boolean } = {}) {
      const setup = fakeSetup(more);
      const [host, setHost] = createSignal(more.host ?? READY);
      const [token, setToken] = createSignal(more.token === undefined ? false : more.token);
      const setHosted = vi.fn(async (on: boolean) => {
        if (more.refused) return false;
        setHost(on ? HIS : READY);
        return true;
      });
      const plain = mount();
      plain.view.unmount();
      const brain = { ...plain.props.brain, setHosted, get tokenPresent() { return token(); }, get host() { return host(); } };
      const shown = mount({ brain, setup: setup.store });
      const runs = (name: string) => shown.view.getByRole("radio", { name }) as HTMLButtonElement;
      const on = () => ["Here, run by Fritz", "One I run myself"].find((n) => runs(n).getAttribute("aria-checked") === "true");
      return { ...shown, ...setup, setHost, setToken, setHosted, runs, on, steps: () => shown.view.container.querySelectorAll("li").length };
    }

    it("has Fritz run it once the owner goes on, when none is here and nobody has said", async () => {
      const { view, store, setHosted, button, heading, on, steps } = offer();
      expect([on(), steps()]).toEqual(["Here, run by Fritz", 6]);
      expect(view.getByText(/Press Continue, and Fritz starts it/)).toBeInTheDocument();
      // Nobody is told to paste a token with nowhere to paste it.
      expect(view.queryByLabelText("His token")).toBeNull();
      expect(view.container.textContent).not.toMatch(/COMPANION_TOKEN/);
      expect(store.lookForAnother).toHaveBeenCalledTimes(1);
      expect(store.read).not.toHaveBeenCalled();
      expect(setHosted).not.toHaveBeenCalled();
      fireEvent.click(button("Continue"));
      await settle();
      expect(setHosted.mock.calls).toEqual([[true]]);
      expect(heading()).toHaveTextContent("Fetch his models");
      expect(store.read).toHaveBeenCalled();
    });

    it("leaves it to the owner when one of theirs is here", async () => {
      const { view, setAnother, setHosted, button, heading, on, steps } = offer({ another: null });
      expect(on()).toBe("Here, run by Fritz");
      setAnother(true);
      expect([on(), steps()]).toEqual(["One I run myself", 4]);
      expect(view.getByText(/One is answering on this PC already/)).toBeInTheDocument();
      expect(view.getByLabelText("His token")).toBeInTheDocument();
      fireEvent.click(button("Continue"));
      await settle();
      expect(setHosted).not.toHaveBeenCalled();
      expect(heading()).toHaveTextContent("Choose his look");
      fireEvent.click(button("Continue"));
      await settle();
      fireEvent.click(button("Continue"));
      await settle();
      // Nothing there of a brain Fritz doesn't run.
      expect(view.container.querySelectorAll(".wizard-content .panel")[0].querySelectorAll(".row")).toHaveLength(3);
      expect(view.container.querySelector(".wizard-intro")).toHaveTextContent(/can be seen to in Settings\.$/);
    });

    it("goes on to the next of the six, though the shell says so before its brain does", async () => {
      const { setHosted, setToken, button, heading, steps } = offer();
      // Run by Fritz he needs no token, and that is said first.
      setHosted.mockImplementationOnce(async () => {
        setToken(true);
        return true;
      });
      fireEvent.click(button("Continue"));
      await settle();
      expect(heading()).toHaveTextContent("Fetch his models");
      expect(steps()).toBe(6);
    });

    it("doesn't go on before it is known whether one is here", async () => {
      const { store, setAnother, setHosted, runs, button, heading, on } = offer({ another: null });
      store.lookForAnother.mockImplementationOnce(async () => void setAnother(true));
      button("Continue").focus();
      fireEvent.click(button("Continue"));
      await settle();
      expect(setHosted).not.toHaveBeenCalled();
      expect(on()).toBe("One I run myself");
      expect(heading()).toHaveTextContent("Connect his brain");
      // Read from the top again: what is below it has changed.
      expect(document.activeElement).toBe(heading());
      // Chosen all the same, it is the owner's word that counts.
      fireEvent.click(runs("Here, run by Fritz"));
      await settle();
      expect(setHosted.mock.calls).toEqual([[true]]);
    });

    it("is the owner's where they have a token already, and looks for none", () => {
      const { view, store, on, steps } = offer({ token: true });
      expect([on(), steps()]).toEqual(["One I run myself", 4]);
      expect(store.lookForAnother).not.toHaveBeenCalled();
      expect(view.getByText(/^Paste the COMPANION_TOKEN from its .env below/)).toBeInTheDocument();
      // Before the shell has said, nothing is offered for them.
      view.unmount();
      expect(offer({ token: null }).on()).toBe("One I run myself");
    });

    it("changes at once on a click, and the steps with it", async () => {
      const { view, setHosted, runs, on, steps } = offer();
      fireEvent.click(runs("One I run myself"));
      expect([on(), steps()]).toEqual(["One I run myself", 4]);
      expect(view.getByLabelText("His token")).toBeInTheDocument();
      fireEvent.click(runs("Here, run by Fritz"));
      await settle();
      expect(setHosted.mock.calls).toEqual([[false], [true]]);
      expect([on(), steps()]).toEqual(["Here, run by Fritz", 6]);
      // How it stands, with its log; nothing to ask him here yet.
      expect(view.getByText("It starts with Fritz", { exact: false })).toBeInTheDocument();
      expect(view.getByRole("button", { name: "Open his log" })).toBeInTheDocument();
      expect(view.getAllByRole("radiogroup")).toHaveLength(1);
    });

    it("stays where it is when the shell won't have it", async () => {
      const { setHosted, button, heading } = offer({ refused: true });
      fireEvent.click(button("Continue"));
      await settle();
      expect(setHosted).toHaveBeenCalledTimes(1);
      expect(heading()).toHaveTextContent("Connect his brain");
      expect(button("Continue")).not.toHaveAttribute("aria-disabled");
      // A second click while the first is out is none.
      let answer: (v: boolean) => void = () => {};
      setHosted.mockImplementationOnce(() => new Promise((r) => (answer = r)));
      fireEvent.click(button("Continue"));
      await settle();
      expect(button("Continue")).toHaveAttribute("aria-disabled", "true");
      fireEvent.click(button("Continue"));
      await settle();
      expect(setHosted).toHaveBeenCalledTimes(2);
      answer(false);
      await settle();
      expect(button("Continue")).not.toHaveAttribute("aria-disabled");
    });

    it("asks how far he is set up once, however often his brain says something", () => {
      const { store, setHost } = offer({ host: HIS });
      expect(store.read).toHaveBeenCalledTimes(1);
      setHost({ ...HIS, lines: ["said"] });
      expect(store.read).toHaveBeenCalledTimes(1);
      expect(store.lookForAnother).not.toHaveBeenCalled();
    });

    it("walks the six, saying Discord can be gone without, and back", async () => {
      const { view, setStatus, setModels, button, heading } = offer({ host: HIS });
      const on = async (name = "Continue") => {
        fireEvent.click(button(name));
        await settle();
        return heading().textContent;
      };
      expect(await on()).toBe("Fetch his models");
      expect(view.getByText("Ollama is running")).toBeInTheDocument();
      expect(await on()).toBe("Put him on Discord");
      expect(view.getByText("Step 3 of 6: Put him on Discord")).toBeInTheDocument();
      expect(view.getByLabelText("His bot's token")).toBeInTheDocument();
      expect(view.queryByRole("button", { name: "Continue" })).toBeNull();
      expect(await on("Continue without it")).toBe("Choose his look");
      expect(await on("Back")).toBe("Put him on Discord");
      setStatus({ ...STATUS, token: "yes", bot: DONE.bot, owner: DONE.owner, mind: null });
      expect(await on()).toBe("Choose his look");
      expect(await on()).toBe("Learn his keys");
      expect(await on()).toBe("Summon him");
      const lines = () => [...view.container.querySelectorAll(".panel")][0].querySelectorAll(".row-title");
      expect([...lines()].map((l) => l.textContent)).toEqual([
        "He's connected to his brain.",
        expect.stringMatching(/^No models were fetched/),
        `His bot on Discord is ${DONE.bot!.bot}.`,
        expect.any(String),
        expect.any(String),
      ]);
      setModels({ ...STATUS.models, running: true });
      expect(view.getByText(/His models are still coming/)).toBeInTheDocument();
      // Settings has no rows for these yet.
      expect(view.container.querySelector(".wizard-intro")).toHaveTextContent(/Settings › About has these steps again/);
    });

    it("stops a download when his brain is left to the owner, and only then", async () => {
      const { store, setModels, runs } = offer({ host: HIS });
      fireEvent.click(runs("One I run myself"));
      await settle();
      expect(store.stop).not.toHaveBeenCalled();
      setModels({ ...STATUS.models, running: true });
      fireEvent.click(runs("Here, run by Fritz"));
      await settle();
      expect(store.stop).not.toHaveBeenCalled();
      fireEvent.click(runs("One I run myself"));
      await settle();
      expect(store.stop).toHaveBeenCalledTimes(1);
    });

    it("keeps to the steps it was left with, whatever is heard later", async () => {
      const { setHost, button, heading, steps } = offer({ host: parseBrainHost(none)! });
      expect(steps()).toBe(4);
      fireEvent.click(button("Continue"));
      await settle();
      expect(heading()).toHaveTextContent("Choose his look");
      setHost(READY);
      expect(steps()).toBe(4);
      expect(heading()).toHaveTextContent("Choose his look");
    });
  });

  it("walks forward and back, each step's heading taking the focus and the line saying where it is", () => {
    const { view, button, heading, current } = mount();
    // A press puts the focus on the button first, as a real one does.
    const pressed = (name: string) => {
      button(name).focus();
      expect(document.activeElement).toBe(button(name));
      fireEvent.click(button(name));
    };
    pressed("Continue");
    expect(heading()).toHaveTextContent("Choose his look");
    expect(document.activeElement).toBe(heading());
    expect(view.getByText("Step 2 of 4: Choose his look")).toBeInTheDocument();
    expect(view.getByRole("button", { name: "Open" })).toBeInTheDocument();
    fireEvent.click(button("Continue"));
    expect(heading()).toHaveTextContent("Learn his keys");
    expect(view.getByRole("button", { name: "Ask Fritz hotkey: Ctrl Alt F" })).toBeInTheDocument();
    expect(current()).toContain("Learn his keys");
    // The steps before are marked done.
    expect(view.container.querySelectorAll(".wizard-step.is-done")).toHaveLength(2);
    pressed("Back");
    expect(heading()).toHaveTextContent("Choose his look");
    expect(document.activeElement).toBe(heading());
    fireEvent.click(button("Continue"));
    fireEvent.click(button("Continue"));
    expect(heading()).toHaveTextContent("Summon him");
    expect(view.getByText("He's connected to his brain.")).toBeInTheDocument();
    expect(view.getByText("Press Ctrl+Alt+F in any app to ask him something.")).toBeInTheDocument();
    expect(view.queryByRole("button", { name: "Continue" })).toBeNull();
    expect(button("Summon Fritz")).toBeInTheDocument();
  });

  it("Summon Fritz, on the last step only, summons him once", async () => {
    let done: () => void = () => {};
    const summon = vi.fn(() => new Promise<void>((r) => { done = r; }));
    const { button, props } = mount({ summon });
    for (let i = 0; i < 3; i += 1) fireEvent.click(button("Continue"));
    expect(props.summon).not.toHaveBeenCalled();
    fireEvent.click(button("Summon Fritz"));
    // Unavailable, and not disabled, which would drop the focus.
    expect(button("Summon Fritz")).toHaveAttribute("aria-disabled", "true");
    fireEvent.click(button("Summon Fritz"));
    done();
    await settle();
    expect(summon).toHaveBeenCalledTimes(1);
    expect(button("Summon Fritz")).not.toHaveAttribute("aria-disabled");
  });

  it("offers Start with Windows on the last step only, off, and asks the shell to turn it on", () => {
    const { view, button, props } = mount();
    expect(view.queryByRole("switch", { name: "Start with Windows" })).toBeNull();
    for (let i = 0; i < 3; i += 1) fireEvent.click(button("Continue"));
    const toggle = view.getByRole("switch", { name: "Start with Windows" });
    expect(toggle).toHaveAttribute("aria-checked", "false");
    expect(toggle).toBeEnabled();
    fireEvent.click(toggle);
    expect(props.autostart.set).toHaveBeenCalledWith(true);
    // The switch waits for the shell's word.
    expect(toggle).toHaveAttribute("aria-checked", "false");
  });

  it("Skip setup leaves it, from any step", () => {
    const { button, props } = mount();
    fireEvent.click(button("Continue"));
    fireEvent.click(button("Skip setup"));
    expect(props.skip).toHaveBeenCalledTimes(1);
  });

  it("Esc does nothing here: Brain's field still has its own Esc", () => {
    const { view, props, heading } = mount();
    fireEvent.keyDown(heading(), { key: "Escape" });
    fireEvent.keyDown(window, { key: "Escape" });
    const address = view.getByLabelText("His brain's address") as HTMLInputElement;
    fireEvent.input(address, { target: { value: "ws://elsewhere/companion" } });
    fireEvent.keyDown(address, { key: "Escape" });
    expect(address.value).toBe("ws://127.0.0.1:8001/companion");
    expect(props.skip).not.toHaveBeenCalled();
    expect(heading()).toHaveTextContent("Connect his brain");
  });

  it("keeps nothing: the browser's storage is never written", () => {
    const write = vi.spyOn(Storage.prototype, "setItem");
    const { button, view } = mount();
    for (let i = 0; i < 3; i += 1) fireEvent.click(button("Continue"));
    fireEvent.click(button("Skip setup"));
    view.unmount();
    expect(write).not.toHaveBeenCalled();
  });
});
