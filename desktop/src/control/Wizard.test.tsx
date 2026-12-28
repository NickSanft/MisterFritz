import { afterEach, describe, expect, it, vi, type Mock, onTestFinished } from "vitest";
import { createSignal } from "solid-js";
import { fireEvent, render, within } from "@solidjs/testing-library";
import fixture from "../avatar/wire.fixture.json";
import { parseStatus } from "../avatar/status";
import type { LinkStatus } from "../shared/companion";
import type { Theme, WornTheme } from "../shared/settings";
import { HOTKEY_DEFAULTS, parseBrainHost } from "./api";
import { DONE, fakeSetup, OLLAMA, STATUS } from "./setupFake";
import { GOOGLE_LATER, GOOGLE_LATER_DESC, Wizard, type WizardProps } from "./Wizard";
import {
  SPOKEN_LABEL, STUDY_ABOUT, STUDY_CHOICE, STUDY_DESC, STUDY_KEEP, STUDY_MINE, STUDY_OFF, STUDY_OFF_DESC, STUDY_ON, TOUR_ASK, TOUR_LATER,
} from "./view";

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
    model: { model: null, changing: false, choose: vi.fn(async () => {}), takeOff: vi.fn(), openFolder: vi.fn(), reload: vi.fn() },
    look: { theme: { ...fixture.themeDefaults } as WornTheme, lessMotion: false, loads: 0, changed: false, away: false },
    colours: { theme: { ...fixture.themeDefaults } as Theme, windowsLight: false, set: vi.fn() },
    hotkeys: { keys: { ...HOTKEY_DEFAULTS }, bound: { ...HOTKEY_DEFAULTS }, typed: null, muted: false, set: vi.fn(async () => null) },
    gw2: {
      url: "ws://127.0.0.1:8001/companion",
      link: fixture.companionStatusSamples.online as LinkStatus,
      hosted: true,
      ask: vi.fn(async () => ({ ok: { text: "I hold no key of yours.", enabled: true, held: false } })),
    },
    autostart: { status: { state: "off", target: null }, set: vi.fn() },
    voice: { status: null, fetch: vi.fn() },
    hearing: null,
    link: fixture.companionStatusSamples.online as LinkStatus,
    modelInfo: null,
    bound: { ...HOTKEY_DEFAULTS },
    clicks: true,
    quiet: true,
    tokenPresent: true,
    keeps: true,
    later: vi.fn(async () => {}),
    summon: vi.fn(async () => {}),
    tour: { ask: true, spoken: true, setSpoken: vi.fn(), answered: vi.fn(), show: vi.fn(async () => {}) },
    study: { on: true, set: vi.fn() },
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
    expect(view.getByLabelText("His brain's access code")).toBeInTheDocument();
    expect(view.getByText("Step 1 of 4: Connect his brain")).toHaveAttribute("aria-live", "polite");
    expect(view.queryByRole("button", { name: "Back" })).toBeNull();
  });

  /** Plan 19: a Fritz who came with a brain to run. */
  describe("with a brain to run", () => {
    const { none, running } = fixture.brainHostSamples;
    const READY = parseBrainHost({ ...none, available: true })!;
    const HIS = parseBrainHost(running)!;

    function offer(more: Parameters<typeof fakeSetup>[0] & { token?: boolean | null; host?: typeof READY; refused?: boolean; props?: Partial<WizardProps> } = {}) {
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
      const shown = mount({ brain, setup: setup.store, ...more.props });
      const runs = (name: string) => shown.view.getByRole("radio", { name }) as HTMLButtonElement;
      const on = () => ["Here, run by Fritz", "One I run myself"].find((n) => runs(n).getAttribute("aria-checked") === "true");
      return { ...shown, ...setup, setHost, setToken, setHosted, runs, on, steps: () => shown.view.container.querySelectorAll("li").length };
    }

    it("promises that his mind is on this PC once that is known", () => {
      const { view, setOllama, store } = offer({ host: HIS, status: { ...DONE, mind: "gemma" }, ollama: null, props: { from: "ready" } });
      expect(store.look, "nothing else asks, for one who comes here straight").toHaveBeenCalledOnce();
      const first = () => view.container.querySelector(".promises strong")!.textContent;
      expect(first()).toBe("His mind is one you run");
      setOllama({ ...OLLAMA });
      expect(first()).toBe("His mind runs on this PC");
      setOllama({ ...OLLAMA, memory: null });
      expect(first(), "Ollama is on another PC").toBe("His mind is one you run");
      expect(offer({ host: HIS, props: { from: "ready" } }).store.look, "known already").not.toHaveBeenCalled();
    });

    it("has Fritz run it once the owner goes on, when none is here and nobody has said", async () => {
      const { view, store, setHosted, button, heading, on, steps } = offer();
      expect([on(), steps()]).toEqual(["Here, run by Fritz", 7]);
      expect(view.getByText(/Press Continue, and Fritz starts it/)).toBeInTheDocument();
      // Nobody is told to paste a token with nowhere to paste it.
      expect(view.queryByLabelText("His brain's access code")).toBeNull();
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
      expect(view.getByLabelText("His brain's access code")).toBeInTheDocument();
      fireEvent.click(button("Continue"));
      await settle();
      expect(setHosted).not.toHaveBeenCalled();
      expect(heading()).toHaveTextContent("Choose his look");
      fireEvent.click(button("Continue"));
      await settle();
      fireEvent.click(button("Continue"));
      await settle();
      // Nothing there of a brain Fritz doesn't run.
      expect(view.container.querySelectorAll(".wizard-content .panel")[0].querySelectorAll(".row")).toHaveLength(4);
      expect(view.container.querySelector(".wizard-intro")).toHaveTextContent(/can be seen to now, or later in Settings\.$/);
    });

    it("goes on to the next of the seven, though the shell says so before its brain does", async () => {
      const { setHosted, setToken, button, heading, steps } = offer();
      // Run by Fritz he needs no token, and that is said first.
      setHosted.mockImplementationOnce(async () => {
        setToken(true);
        return true;
      });
      fireEvent.click(button("Continue"));
      await settle();
      expect(heading()).toHaveTextContent("Fetch his models");
      expect(steps()).toBe(7);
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
      expect(view.getByText(/^Paste its access code below and press Connect/)).toBeInTheDocument();
      // Before the shell has said, nothing is offered for them.
      view.unmount();
      expect(offer({ token: null }).on()).toBe("One I run myself");
    });

    it("changes at once on a click, and the steps with it", async () => {
      const { view, setHosted, runs, on, steps } = offer();
      fireEvent.click(runs("One I run myself"));
      expect([on(), steps()]).toEqual(["One I run myself", 4]);
      expect(view.getByLabelText("His brain's access code")).toBeInTheDocument();
      fireEvent.click(runs("Here, run by Fritz"));
      await settle();
      expect(setHosted.mock.calls).toEqual([[false], [true]]);
      expect([on(), steps()]).toEqual(["Here, run by Fritz", 7]);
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

    it("walks the seven, saying Discord can be gone without, and back", async () => {
      const { view, setStatus, setModels, button, heading } = offer({ host: HIS });
      const on = async (name = "Continue") => {
        fireEvent.click(button(name));
        await settle();
        return heading().textContent;
      };
      expect(await on()).toBe("Fetch his models");
      expect(view.getByText("Ollama is running")).toBeInTheDocument();
      expect(await on()).toBe("Put him on Discord");
      expect(view.getByText("Step 3 of 7: Put him on Discord")).toBeInTheDocument();
      expect(view.getByLabelText("His bot's token")).toBeInTheDocument();
      expect(view.queryByRole("button", { name: "Continue" })).toBeNull();
      expect(await on("Continue without it")).toBe("Tell him about you");
      expect(await on("Back")).toBe("Put him on Discord");
      setStatus({ ...STATUS, token: "yes", bot: DONE.bot, owner: DONE.owner, mind: null });
      expect(await on()).toBe("Tell him about you");
      expect(view.getByRole("combobox", { name: "Time zone" })).toBeInTheDocument();
      // Each choice starts him anew: whether he's back is said here.
      expect(view.getByRole("button", { name: "Restart" })).toBeInTheDocument();
      expect(await on()).toBe("Choose his look");
      expect(await on()).toBe("Learn his keys");
      expect(await on()).toBe("Summon him");
      const lines = () => [...view.container.querySelectorAll(".panel")][0].querySelectorAll(".row-title");
      expect([...lines()].map((l) => l.textContent)).toEqual([
        "He's connected to his brain.",
        expect.stringMatching(/^No models were fetched/),
        `His bot on Discord is ${DONE.bot!.bot}.`,
        expect.any(String),
        expect.stringMatching(/^Press Ctrl\+Alt\+F in any app, or double-click him,/),
        "Right-click him, or his icon by the clock, for his menu.",
      ]);
      expect(view.getByText(/it is behind the \^ beside the clock/)).toBeInTheDocument();
      setModels({ ...STATUS.models, running: true });
      expect(view.getByText(/His models are still coming/)).toBeInTheDocument();
      // Both off until the owner says: starting with Windows, and his voice.
      expect(view.getByRole("switch", { name: "Start with Windows" })).toHaveAttribute("aria-checked", "false");
      expect(view.getByText("His voice", { selector: ".row-title" })).toBeInTheDocument();
      // Google is left to Settings, with a line to say so.
      expect(view.getByText(GOOGLE_LATER, { selector: ".row-title" }).closest(".row")).toHaveTextContent(GOOGLE_LATER_DESC);
      expect(GOOGLE_LATER_DESC).toBe("Settings › Google, when you have a quarter of an hour.");
    });

    it("offers his voice at the last, less loudly than Summon Fritz", async () => {
      const voice = { status: { installed: false, missing: ["onnxruntime.dll"], fetching: null, failed: null, size: 121_758_895 }, fetch: vi.fn() };
      const { button, heading } = offer({ host: HIS, props: { from: "ready", voice } });
      expect(heading()).toHaveTextContent("Summon him");
      expect(voice.fetch).not.toHaveBeenCalled();
      fireEvent.click(button("Fetch his voice"));
      expect(voice.fetch).toHaveBeenCalledTimes(1);
      expect(button("Fetch his voice").className).not.toMatch(/btn-primary/);
      expect(button("Summon Fritz").className).toMatch(/btn-primary/);
    });

    it("offers to let him hear at the last too, where Fritz runs his brain", () => {
      const hearing = { status: { here: false, fetching: null, failed: null, size: 535_064_783 }, fetch: vi.fn() };
      const { view, button } = offer({ host: HIS, props: { from: "ready", hearing } });
      fireEvent.click(button("Let him hear you"));
      expect(hearing.fetch).toHaveBeenCalledTimes(1);
      expect(button("Let him hear you").className).not.toMatch(/btn-primary/);
      view.unmount();
      expect(offer({ host: HIS, props: { from: "ready" } }).view.queryByText("His hearing")).toBeNull();
    });

    it("has a step more for one who plays Guild Wars 2", async () => {
      const ask = vi.fn(async () => ({ ok: { text: "I hold no key of yours.", enabled: true, held: false } }));
      const { view, store, setStatus, button, heading, steps } = offer({ host: HIS });
      for (const name of ["Continue", "Continue", "Continue without it"]) {
        fireEvent.click(button(name));
        await settle();
      }
      expect([heading().textContent, steps()]).toEqual(["Tell him about you", 7]);
      const plays = { ...STATUS, choices: { ...STATUS.choices, gw2: true } };
      setStatus(plays);
      expect([heading().textContent, steps()]).toEqual(["Tell him about you", 8]);
      fireEvent.click(button("Continue"));
      await settle();
      expect(heading()).toHaveTextContent("Let him see Guild Wars 2");
      fireEvent.click(view.getByRole("button", { name: "Open" }));
      expect(store.open.mock.calls).toEqual([["gw2Keys"]]);
      fireEvent.click(button("Continue"));
      await settle();
      expect(heading()).toHaveTextContent("Choose his look");
      fireEvent.click(button("Back"));
      await settle();
      expect(heading()).toHaveTextContent("Let him see Guild Wars 2");
      // Turned off in his settings file meanwhile, its step goes, and leaves
      // the one before.
      setStatus(STATUS);
      expect([heading().textContent, steps()]).toEqual(["Tell him about you", 7]);
      expect(ask).not.toHaveBeenCalled();
    });

    it("waits for what was chosen last before it goes on, as that says which step is next", async () => {
      const { store, setStatus, button, heading } = offer({ host: HIS, props: { from: "you" } });
      let kept: (v: unknown) => void = () => {};
      store.settled.mockReturnValueOnce(new Promise((r) => (kept = r)));
      fireEvent.click(button("Continue"));
      await settle();
      expect(heading()).toHaveTextContent("Tell him about you");
      // Nor by the rail (plan 22, R22).
      // Been to, and none fetched: not done.
      const back = button("Fetch his models");
      // Nor is there a bot, which he can do without.
      expect(button("Put him on Discord, done")).toBeInTheDocument();
      expect(back).toHaveAttribute("aria-disabled", "true");
      fireEvent.click(back);
      expect(heading()).toHaveTextContent("Tell him about you");
      setStatus({ ...STATUS, choices: { ...STATUS.choices, gw2: true } });
      kept(null);
      await settle();
      expect(heading()).toHaveTextContent("Let him see Guild Wars 2");
      expect(store.settled).toHaveBeenCalledTimes(1);
    });

    /** Plan 22, R35: an arrow key there chooses at once. */
    it("keeps a code pasted for the owner's own while it looks at the other", async () => {
      const draft = createSignal("");
      const saveToken = vi.fn(async () => true);
      const base = mount();
      base.view.unmount();
      const { runs, view, button } = offer({ token: false, props: { brain: { ...base.props.brain, tokenPresent: false, host: READY, saveToken, draft } } });
      const field = () => view.queryByLabelText("His brain's access code") as HTMLInputElement | null;
      fireEvent.click(runs("One I run myself"));
      fireEvent.input(field()!, { target: { value: "t0k-pasted" } });
      fireEvent.click(view.getByRole("button", { name: "Show what's typed" }));
      expect(field()!.type).toBe("text");
      fireEvent.click(runs("Here, run by Fritz"));
      expect(field()).toBeNull();
      fireEvent.click(runs("One I run myself"));
      expect([field()!.value, field()!.type]).toEqual(["t0k-pasted", "password"]);
      fireEvent.click(button("Continue"));
      await settle();
      expect(saveToken.mock.calls).toEqual([["t0k-pasted"]]);
      expect(draft[0]()).toBe("");
    });

    /** Plan 22, R22: only Continue has Fritz run his brain. */
    it("lets the rail past its first step only once Fritz runs his brain", async () => {
      const { runs, setHost, button, heading } = offer({ token: true });
      fireEvent.click(runs("One I run myself"));
      await settle();
      fireEvent.click(button("Continue"));
      await settle();
      fireEvent.click(button("Back"));
      const look = () => button("Choose his look");
      expect(look()).not.toHaveAttribute("aria-disabled");
      fireEvent.click(runs("Here, run by Fritz"));
      setHost(READY);
      await settle();
      expect(look()).toHaveAttribute("aria-disabled", "true");
      fireEvent.click(look());
      expect(heading()).toHaveTextContent("Connect his brain");
      setHost(HIS);
      expect(look()).not.toHaveAttribute("aria-disabled");
      fireEvent.click(look());
      expect(heading()).toHaveTextContent("Choose his look");
    });

    it("keeps that this step was reached once a choice is made in it, for he would pass for set up", async () => {
      const reached = vi.fn();
      const { runs } = offer({ props: { reached } });
      expect(reached).not.toHaveBeenCalled();
      fireEvent.click(runs("Here, run by Fritz"));
      fireEvent.click(runs("One I run myself"));
      await settle();
      expect(reached.mock.calls).toEqual([["brain"]]);
    });

    /** Plan 22, R22. */
    it("is over once his models come while its last step shows, and isn't once they are gone", async () => {
      const reached = vi.fn();
      const { view, setStatus, button } = offer({ host: HIS, props: { from: "keys", reached } });
      fireEvent.click(button("Continue"));
      await settle();
      expect(button("Finish later")).toBeInTheDocument();
      // On the line that goes, the focus goes to the heading.
      const line = view.getByText(/^No models were fetched/).closest(".row") as HTMLElement;
      within(line).getByRole("button").focus();
      setStatus({ ...STATUS, mind: "large" });
      expect(button("Go to Settings")).toBeInTheDocument();
      expect(document.activeElement).toBe(view.container.querySelector("h2.wizard-title"));
      setStatus({ ...STATUS, mind: "large", choices: { ...STATUS.choices } });
      setStatus(STATUS);
      expect(reached.mock.calls).toEqual([["ready"], [null], ["ready"]]);
      // Nor from another step.
      fireEvent.click(button("Back"));
      setStatus({ ...STATUS, mind: "large" });
      expect(reached.mock.calls.slice(3)).toEqual([["keys"]]);
    });

    it("is over at once, taken up at its last step with all there by now", () => {
      const at = (more: Partial<WizardProps>) => {
        const reached = vi.fn();
        mount({ from: "ready", reached, ...more }).view.unmount();
        return reached.mock.calls;
      };
      expect(at({})).toEqual([[null]]);
      expect(at({ tokenPresent: false })).toEqual([["ready"]]);
      expect(at({ from: "keys" })).toEqual([]);
    });

    it("comes to nothing more once it is left while something was waited for", async () => {
      const reached = vi.fn();
      const { view, store, button, heading } = offer({ host: HIS, props: { from: "you", reached, later: vi.fn(() => new Promise<void>(() => {})) } });
      let kept: (v: unknown) => void = () => {};
      store.settled.mockReturnValueOnce(new Promise((r) => (kept = r)));
      fireEvent.click(button("Continue"));
      fireEvent.click(button("Finish later"));
      kept(null);
      await settle();
      expect(heading()).toHaveTextContent("Tell him about you");
      expect(reached).not.toHaveBeenCalled();
      view.unmount();
      // Nor does Fritz run a brain for it.
      const first = offer({ another: null });
      let looked!: () => void;
      first.store.lookForAnother.mockReturnValueOnce(new Promise<void>((r) => (looked = r)));
      fireEvent.click(first.button("Continue"));
      first.view.unmount();
      looked();
      await settle();
      expect(first.setHosted).not.toHaveBeenCalled();
    });

    it("is over at its last step, unless he has nothing to think with", async () => {
      for (const [mind, last, own] of [[null, "ready", null], ["large", null, null], [null, null, "qwen3:30b"]] as const) {
        const reached = vi.fn();
        const { view, button, heading } = offer({ host: HIS, status: { ...STATUS, mind, own }, props: { from: "keys", reached } });
        fireEvent.click(button("Continue"));
        await settle();
        expect(heading()).toHaveTextContent("Summon him");
        expect(reached.mock.calls, `${mind}, ${own}`).toEqual([[last]]);
        view.unmount();
      }
    });

    it("goes on where it was left, once he is heard of", async () => {
      const reached = vi.fn();
      const { setHost, button, heading, steps } = offer({ host: parseBrainHost(none)!, token: true, props: { from: "you", reached } });
      // Not known yet to be run here: at the first of the steps there are.
      expect([heading().textContent, steps()]).toEqual(["Connect his brain", 4]);
      setHost(HIS);
      expect([heading().textContent, steps()]).toEqual(["Tell him about you", 7]);
      expect(reached).not.toHaveBeenCalled();
      fireEvent.click(button("Continue"));
      await settle();
      fireEvent.click(button("Back"));
      await settle();
      expect(reached.mock.calls).toEqual([["look"], ["you"]]);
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
    expect(view.getByRole("button", { name: "Choose…" })).toBeInTheDocument();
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
    expect(view.getByText("Press Ctrl+Alt+F in any app, or double-click him, to ask him something.")).toBeInTheDocument();
    expect(view.queryByRole("button", { name: "Continue" })).toBeNull();
    expect(button("Summon Fritz")).toBeInTheDocument();
  });

  it("names no click on him while clicks on him are off", () => {
    const { view } = mount({ clicks: false, from: "ready" });
    expect(view.getByText("Press Ctrl+Alt+F in any app to ask him something.")).toBeInTheDocument();
    expect(view.getByText("Right-click his icon by the clock for his menu.")).toBeInTheDocument();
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

  /** Plan 28, F19. */
  it("closes his ring before it summons him, by Show me too, and opens it again if it couldn't", async () => {
    let end: () => void = () => {};
    const asked = vi.fn(() => [{ animationName: "circle-closes", finished: new Promise<void>((r) => (end = r)) }]);
    Object.assign(Element.prototype, { getAnimations: asked });
    onTestFinished(() => void Reflect.deleteProperty(Element.prototype, "getAnimations"));
    for (const press of ["Summon Fritz", "Show me"] as const) {
      const summon = vi.fn(async () => {});
      const m = mount({ summon });
      const show = vi.spyOn(m.props.tour, "show").mockImplementation(async () => {});
      const ring = () => m.view.container.querySelector(".step-ring")!;
      const his = press === "Summon Fritz" ? summon : show;
      // Not for a step, nor for leaving it.
      for (let i = 0; i < 3; i += 1) fireEvent.click(m.button("Continue"));
      await settle();
      expect(asked).not.toHaveBeenCalled();
      expect(ring().querySelectorAll(".ring-mark.is-lit")).toHaveLength(3);
      fireEvent.click(m.button(press));
      await settle();
      expect(ring()).toHaveClass("is-closing");
      expect(his).not.toHaveBeenCalled();
      expect(m.button("Go to Settings")).toHaveAttribute("aria-disabled", "true");
      end();
      await settle();
      expect(his, press).toHaveBeenCalledOnce();
      expect(ring()).not.toHaveClass("is-closing");
      expect(m.button("Go to Settings")).not.toHaveAttribute("aria-disabled");
      asked.mockClear();
      fireEvent.click(m.button("Go to Settings"));
      await settle();
      expect(asked).not.toHaveBeenCalled();
      m.view.unmount();
    }
  });

  /** Plan 20, T5. */
  describe("the tour, offered at its end", () => {
    const toLast = (m: ReturnType<typeof mount>) => {
      for (let i = 0; i < 3; i += 1) fireEvent.click(m.button("Continue"));
      expect(m.heading()).toHaveTextContent("Summon him");
    };

    it("is asked on the last step alone, below the rest, with its tickbox", () => {
      const m = mount();
      expect(m.view.queryByRole("button", { name: "Show me" })).toBeNull();
      for (let i = 0; i < 3; i += 1) {
        expect(m.view.queryByText(TOUR_ASK)).toBeNull();
        fireEvent.click(m.button("Continue"));
      }
      const offer = m.view.container.querySelector("[data-part=tour-offer]")!;
      expect(offer).toHaveTextContent(TOUR_ASK);
      expect(offer.previousElementSibling).toContainElement(m.view.getByRole("switch", { name: "Start with Windows" }));
      expect(offer.nextElementSibling).toBeNull();
      const box = m.view.getByRole("checkbox", { name: SPOKEN_LABEL }) as HTMLInputElement;
      expect(box.checked).toBe(true);
      expect(offer).toContainElement(box);
    });

    it("Show me keeps the answer and asks for the tour, once however often it is pressed", async () => {
      let done: () => void = () => {};
      const show = vi.fn(() => new Promise<void>((r) => { done = r; }));
      const m = mount();
      m.props.tour.show = show;
      toLast(m);
      fireEvent.click(m.button("Show me"));
      expect(m.button("Show me")).toHaveAttribute("aria-disabled", "true");
      fireEvent.click(m.button("Show me"));
      // Nor Summon Fritz meanwhile.
      fireEvent.click(m.button("Summon Fritz"));
      done();
      await settle();
      expect([show.mock.calls.length, (m.props.tour.answered as Mock).mock.calls.length, (m.props.summon as Mock).mock.calls.length]).toEqual([1, 1, 0]);
      expect(m.button("Show me")).not.toHaveAttribute("aria-disabled");
    });

    it("Not now keeps the answer, says where the tour lives, and hands the focus to Summon Fritz", async () => {
      const m = mount();
      toLast(m);
      fireEvent.click(m.button("Not now"));
      expect(m.props.tour.answered).toHaveBeenCalledTimes(1);
      expect(m.view.queryByRole("button", { name: "Show me" })).toBeNull();
      expect(m.view.queryByRole("button", { name: "Not now" })).toBeNull();
      expect(m.view.getByText(TOUR_LATER)).toHaveAttribute("aria-live", "polite");
      expect(document.activeElement).toBe(m.button("Summon Fritz"));
      // Kept once: summoning him after says nothing more.
      fireEvent.click(m.button("Summon Fritz"));
      await settle();
      expect(m.props.summon).toHaveBeenCalledTimes(1);
      expect(m.props.tour.answered).toHaveBeenCalledTimes(1);
      expect(m.props.tour.show).not.toHaveBeenCalled();
    });

    it("does nothing else while he is being summoned, by Show me or Summon Fritz", async () => {
      for (const by of ["Show me", "Summon Fritz"]) {
        let done: () => void = () => {};
        const pending = () => new Promise<void>((r) => { done = r; });
        const m = mount({ summon: vi.fn(pending) });
        m.props.tour.show = vi.fn(pending);
        toLast(m);
        fireEvent.click(m.button(by));
        // With a brain to connect to, there is nothing left to finish.
        for (const name of ["Go to Settings", "Back", "Not now"]) {
          expect(m.button(name), `${by}: ${name}`).toHaveAttribute("aria-disabled", "true");
          fireEvent.click(m.button(name));
        }
        expect(m.props.later, by).not.toHaveBeenCalled();
        expect(m.heading(), by).toHaveTextContent("Summon him");
        expect(m.view.queryByText(TOUR_LATER), by).toBeNull();
        done();
        await settle();
        for (const name of ["Go to Settings", "Back", "Not now"]) expect(m.button(name), `${by}: ${name}`).not.toHaveAttribute("aria-disabled");
        m.view.unmount();
      }
    });

    it("is kept as answered when he is summoned past it", async () => {
      const m = mount();
      toLast(m);
      fireEvent.click(m.button("Summon Fritz"));
      await settle();
      expect(m.props.tour.answered).toHaveBeenCalledTimes(1);
      expect(m.props.summon).toHaveBeenCalledTimes(1);
    });

    it("isn't asked when it needn't be, as was said when the first run opened", async () => {
      const [ask, setAsk] = createSignal(false);
      const m = mount();
      Object.defineProperty(m.props.tour, "ask", { get: ask });
      // Asked or not as it opened: the answer kept meanwhile changes nothing.
      const asked = mount({ tour: { ...m.props.tour, ask: true } });
      toLast(asked);
      const later = mount({ tour: Object.defineProperty({ ...m.props.tour }, "ask", { get: ask }) });
      setAsk(true);
      for (let i = 0; i < 3; i += 1) fireEvent.click(later.button("Continue"));
      expect(later.view.queryByText(TOUR_ASK)).toBeNull();
      fireEvent.click(later.button("Summon Fritz"));
      await settle();
      expect(m.props.tour.answered).not.toHaveBeenCalled();
      fireEvent.click(asked.button("Not now"));
      expect(asked.view.getByText(TOUR_LATER)).toBeInTheDocument();
    });

    it("ticks He speaks his lines only as it is kept", () => {
      const [spoken, setSpoken] = createSignal(true);
      const tour = { ask: true, get spoken() { return spoken(); }, setSpoken: vi.fn(), answered: vi.fn(), show: vi.fn(async () => {}) };
      const m = mount({ tour });
      toLast(m);
      const box = m.view.getByRole("checkbox", { name: SPOKEN_LABEL }) as HTMLInputElement;
      fireEvent.click(box);
      expect(tour.setSpoken).toHaveBeenCalledWith(false);
      // It waits for the shell's word.
      expect(box.checked).toBe(true);
      setSpoken(false);
      expect(box.checked).toBe(false);
      fireEvent.click(box);
      expect(tour.setSpoken).toHaveBeenLastCalledWith(true);
      expect(box.checked).toBe(false);
    });
  });

  /** Plan 22, R35: nothing saves a pasted code but Connect, Enter, or
   * leaving the step whose field it is in. */
  describe("a code pasted at the first step and not saved yet", () => {
    const pasted = (took = true) => {
      const saveToken = vi.fn(async () => took);
      const m = mount();
      m.view.unmount();
      const shown = mount({ brain: { ...m.props.brain, saveToken } });
      const paste = () => fireEvent.input(shown.view.getByLabelText("His brain's access code"), { target: { value: "t0k" } });
      const look = () => shown.view.getByRole("button", { name: /^Choose his look/ });
      return { ...shown, saveToken, paste, look };
    };

    it("is saved by Continue, the list and Finish later, each once, before the step is left", async () => {
      const { button, heading, paste, look, saveToken, props } = pasted();
      fireEvent.click(button("Continue"));
      expect(heading(), "nothing pasted: nothing to wait for").toHaveTextContent("Choose his look");
      const back = () => fireEvent.click(button("Connect his brain, done"));
      back();
      expect(heading()).toHaveTextContent("Connect his brain");
      paste();
      fireEvent.click(look());
      expect(heading()).toHaveTextContent("Connect his brain");
      // A second press while it saves goes nowhere else.
      fireEvent.click(button("Continue"));
      await settle();
      expect(heading()).toHaveTextContent("Choose his look");
      expect(saveToken.mock.calls).toEqual([["t0k"]]);
      back();
      paste();
      fireEvent.click(button("Continue"));
      await settle();
      expect(heading()).toHaveTextContent("Choose his look");
      expect(saveToken).toHaveBeenCalledTimes(2);
      back();
      paste();
      fireEvent.click(button("Finish later"));
      expect(props.later).not.toHaveBeenCalled();
      await settle();
      expect(saveToken).toHaveBeenCalledTimes(3);
      expect(props.later).toHaveBeenCalledWith("brain");
    });

    it("refused, keeps the step, by whichever; then there is nothing left to save", async () => {
      const { button, heading, paste, look, saveToken, props } = pasted(false);
      fireEvent.click(button("Continue"));
      fireEvent.click(button("Connect his brain, done"));
      for (const go of [() => button("Continue"), look, () => button("Finish later")]) {
        paste();
        fireEvent.click(go());
        await settle();
        expect(heading()).toHaveTextContent("Connect his brain");
      }
      expect(saveToken).toHaveBeenCalledTimes(3);
      expect(props.later).not.toHaveBeenCalled();
      fireEvent.click(button("Continue"));
      expect(heading()).toHaveTextContent("Choose his look");
    });
  });

  /** Only gone to look: the code saved already isn't the one pasted. */
  it("leaves a pasted code as it was as a replay is left for Settings", async () => {
    const draft = createSignal("t0k-pasted");
    const plain = mount();
    plain.view.unmount();
    const { button, view, props } = mount({ keeps: false, brain: { ...plain.props.brain, draft } });
    expect((view.getByLabelText("His brain's access code") as HTMLInputElement).value).toBe("t0k-pasted");
    fireEvent.click(button("Go to Settings"));
    await settle();
    expect(props.later).toHaveBeenCalledOnce();
    expect(props.brain.saveToken).not.toHaveBeenCalled();
    expect(draft[0]()).toBe("t0k-pasted");
  });

  /** Plan 22, R11: something to choose, and him to see it on. */
  it("has his colours to choose on Choose his look, with him over them to turn round, and one of yours to dress him in", () => {
    const m = mount();
    fireEvent.click(m.button("Continue"));
    expect(m.heading()).toHaveTextContent("Choose his look");
    expect([...m.view.container.querySelectorAll("[data-part]")].map((p) => p.getAttribute("data-part"))).toEqual(["figure", "colours", "model", "study"]);
    // Only to turn him: what he does is Settings › Model's.
    expect(m.view.getByRole("slider", { name: "Turn him round" })).toHaveClass("is-brief");
    expect(m.view.queryByRole("radiogroup", { name: "What he does" })).toBeNull();
    const pick = (group: string, name: string) => fireEvent.click(within(m.view.getByRole("radiogroup", { name: group })).getByRole("radio", { name }));
    pick("Theme", "Light");
    pick("Colour mood", "Midnight");
    pick("Accent", "Ember");
    expect((m.props.colours.set as Mock).mock.calls).toEqual([["theme.theme", "light"], ["theme.mood", "midnight"], ["theme.accent", "ember"]]);
    expect(m.view.queryByRole("radiogroup", { name: "Motion" })).toBeNull();
    fireEvent.click(m.button("Choose…"));
    expect(m.props.model.choose).toHaveBeenCalledTimes(1);
    expect(m.view.queryByRole("button", { name: "Open" })).toBeNull();
  });

  /** Plan 22, R1: on from the start (PR 12), so the first run says so. */
  describe("the study scene, on Choose his look", () => {
    const toLook = (m: ReturnType<typeof mount>) => {
      fireEvent.click(m.button("Continue"));
      expect(m.heading()).toHaveTextContent("Choose his look");
      return m.view.getByRole("radiogroup", { name: STUDY_CHOICE });
    };

    it("says his study takes your wallpaper's place, his study chosen", () => {
      const m = mount();
      expect(m.view.queryByRole("radiogroup", { name: STUDY_CHOICE })).toBeNull();
      const group = toLook(m);
      expect(m.view.getByText(STUDY_ON)).toBeInTheDocument();
      expect(m.view.getByText(STUDY_DESC)).toBeInTheDocument();
      const radios = within(group).getAllByRole("radio");
      expect(radios.map((r) => [r.textContent, r.getAttribute("aria-checked")])).toEqual([[STUDY_KEEP, "true"], [STUDY_MINE, "false"]]);
      expect(group.closest("[data-part=study]")).not.toBeNull();
      // Said as it changes.
      expect(m.view.getByText(STUDY_ON)).toHaveAttribute("aria-live", "polite");
      // On no other step.
      fireEvent.click(m.button("Continue"));
      expect(m.heading()).toHaveTextContent("Learn his keys");
      expect(m.view.queryByRole("radiogroup", { name: STUDY_CHOICE })).toBeNull();
      fireEvent.click(m.button("Continue"));
      expect(m.view.queryByRole("radiogroup", { name: STUDY_CHOICE })).toBeNull();
    });

    it("gives your wallpaper back in one click, and says so; his study back the same way", () => {
      const [on, setOn] = createSignal<boolean | null>(true);
      const set = vi.fn((v: boolean) => setOn(v));
      const m = mount({ study: { get on() { return on(); }, set } });
      const group = toLook(m);
      fireEvent.click(within(group).getByRole("radio", { name: STUDY_MINE }));
      expect(set.mock.calls).toEqual([[false]]);
      expect(m.view.getByText(STUDY_OFF)).toBeInTheDocument();
      expect(m.view.queryByText(STUDY_ON)).toBeNull();
      // What it says of the study, not of your wallpaper.
      expect(m.view.getByText(STUDY_OFF_DESC)).toBeInTheDocument();
      expect(m.view.queryByText(STUDY_DESC)).toBeNull();
      // Pressed again, the one chosen is no change.
      fireEvent.click(within(group).getByRole("radio", { name: STUDY_MINE }));
      expect(set.mock.calls).toEqual([[false]]);
      expect(within(group).getByRole("radio", { name: STUDY_MINE })).toHaveAttribute("aria-checked", "true");
      fireEvent.click(within(group).getByRole("radio", { name: STUDY_KEEP }));
      expect(set.mock.calls).toEqual([[false], [true]]);
      expect(m.view.getByText(STUDY_ON)).toBeInTheDocument();
    });

    it("shows what is so where it is off already, and waits for the settings", () => {
      const off = mount({ study: { on: false, set: vi.fn() } });
      toLook(off);
      expect(off.view.getByText(STUDY_OFF)).toBeInTheDocument();
      expect(off.view.getByRole("radio", { name: STUDY_MINE })).toHaveAttribute("aria-checked", "true");
      off.view.unmount();
      // Unread, it says what the study is, not that it is on, and neither
      // is chosen.
      const unknown = mount({ study: { on: null, set: vi.fn() } });
      const group = toLook(unknown);
      for (const r of within(group).getAllByRole("radio")) {
        expect(r).toBeDisabled();
        expect(r).toHaveAttribute("aria-checked", "false");
      }
      expect(unknown.view.getByText(STUDY_ABOUT)).toBeInTheDocument();
      expect(unknown.view.queryByText(STUDY_ON)).toBeNull();
      expect(unknown.view.getByText(STUDY_DESC)).toBeInTheDocument();
    });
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

  /** Plan 22, R22. */
  it("Finish later leaves it at the step it is on, once; with nothing left to do, it goes to Settings", async () => {
    let gone!: () => void;
    const later = vi.fn(() => new Promise<void>((r) => (gone = r)));
    const { button, view } = mount({ later });
    fireEvent.click(button("Continue"));
    fireEvent.click(button("Finish later"));
    fireEvent.click(button("Finish later"));
    expect(later.mock.calls).toEqual([["look"]]);
    gone();
    await settle();
    fireEvent.click(button("Continue"));
    fireEvent.click(button("Continue"));
    expect(view.queryByRole("button", { name: "Finish later" })).toBeNull();
    fireEvent.click(button("Go to Settings"));
    expect(later.mock.calls).toEqual([["look"], [null]]);
    view.unmount();
    // No brain to connect to yet: not finished.
    const none = mount({ tokenPresent: false });
    for (let i = 0; i < 3; i += 1) fireEvent.click(none.button("Continue"));
    fireEvent.click(none.button("Finish later"));
    expect(none.props.later).toHaveBeenCalledWith("ready");
    none.view.unmount();
    // One replayed keeps no place to come back to.
    expect(mount({ keeps: false }).button("Go to Settings")).toBeInTheDocument();
  });

  /** Plan 22, R22. */
  describe("the steps it has been to", () => {
    const rail = (view: ReturnType<typeof mount>["view"]) => within(view.getByRole("navigation", { name: "First run" }));
    const names = (view: ReturnType<typeof mount>["view"]) => rail(view).queryAllByRole("button").map((b) => b.getAttribute("aria-label") ?? b.textContent);

    it("are buttons to go there, forward too, those before the furthest read out as done", () => {
      const reached = vi.fn();
      const { view, button, heading, current } = mount({ reached });
      expect(names(view)).toEqual([]);
      for (let i = 0; i < 3; i += 1) fireEvent.click(button("Continue"));
      expect(names(view)).toEqual(["Connect his brain, done", "Choose his look, done", "Learn his keys, done"]);
      reached.mockClear();
      fireEvent.click(button("Choose his look, done"));
      expect(heading()).toHaveTextContent("Choose his look");
      expect(document.activeElement).toBe(heading());
      expect(current()).toContain("Choose his look");
      expect(reached.mock.calls).toEqual([["look"]]);
      // The one furthest on was come to, not done; the one it is on is no way anywhere.
      expect(names(view)).toEqual(["Connect his brain, done", "Learn his keys, done", "4Summon him"]);
      expect(view.container.querySelectorAll(".wizard-step.is-done")).toHaveLength(2);
      fireEvent.click(rail(view).getByRole("button", { name: "Summon him" }));
      expect(heading()).toHaveTextContent("Summon him");
      expect(reached).toHaveBeenLastCalledWith(null);
    });

    it("are those up to where it was left, taken up again", () => {
      const { view, heading } = mount({ from: "keys" });
      expect(heading()).toHaveTextContent("Learn his keys");
      expect(names(view)).toEqual(["Connect his brain, done", "Choose his look, done"]);
    });

    it("can't be gone to while he is being summoned, by the rail or a line", async () => {
      let done!: () => void;
      const { view, button, heading } = mount({ summon: vi.fn(() => new Promise<void>((r) => (done = r))), bound: { ...HOTKEY_DEFAULTS, prompt: null } });
      for (let i = 0; i < 3; i += 1) fireEvent.click(button("Continue"));
      fireEvent.click(button("Summon Fritz"));
      const ways = [button("Choose his look, done"), ...view.getAllByRole("button", { name: "Learn his keys" })];
      expect(ways).toHaveLength(3);
      for (const way of ways) {
        expect(way).toHaveAttribute("aria-disabled", "true");
        fireEvent.click(way);
        expect(heading()).toHaveTextContent("Summon him");
      }
      done();
      await settle();
      for (const way of ways) expect(way).not.toHaveAttribute("aria-disabled");
    });

    it("has no tour shown while where it was left is being kept", async () => {
      const { button, props } = mount({ from: "ready", later: vi.fn(() => new Promise<void>(() => {})) });
      fireEvent.click(button("Go to Settings"));
      expect(button("Show me")).toHaveAttribute("aria-disabled", "true");
      fireEvent.click(button("Show me"));
      await settle();
      expect(props.tour.show).not.toHaveBeenCalled();
      expect(props.tour.answered).not.toHaveBeenCalled();
    });

    it("can't be gone to while where it was left is being kept", async () => {
      let gone!: () => void;
      const { button, heading } = mount({ later: vi.fn(() => new Promise<void>((r) => (gone = r))) });
      fireEvent.click(button("Continue"));
      fireEvent.click(button("Finish later"));
      const ways = [button("Connect his brain, done"), button("Continue")];
      for (const way of ways) {
        expect(way).toHaveAttribute("aria-disabled", "true");
        fireEvent.click(way);
        expect(heading()).toHaveTextContent("Choose his look");
      }
      gone();
      await settle();
      for (const way of ways) expect(way).not.toHaveAttribute("aria-disabled");
    });

    it("are where the last step's lines lead for what isn't ready, keeping the focus as they are said anew", () => {
      const [told, tell] = createSignal(fixture.companionStatusSamples.refused as LinkStatus);
      const props = mount();
      props.view.unmount();
      const view = render(() => <Wizard {...props.props} from="ready" link={told()} bound={{ ...HOTKEY_DEFAULTS, prompt: null }} />);
      const line = (text: string) => within(view.getByText(text, { selector: ".row-title" }).closest(".row") as HTMLElement);
      const brain = line("He isn't connected to his brain yet.").getByRole("button", { name: "Connect his brain" });
      expect(brain).toHaveAccessibleDescription("He isn't connected to his brain yet.");
      brain.focus();
      tell({ ...(fixture.companionStatusSamples.refused as LinkStatus) });
      expect(document.activeElement).toBe(brain);
      fireEvent.click(line("His prompt key isn't working: pick another.").getByRole("button", { name: "Learn his keys" }));
      expect(view.container.querySelector("h2.wizard-title")).toHaveTextContent("Learn his keys");
      fireEvent.click(view.getByRole("button", { name: "Continue" }));
      tell(fixture.companionStatusSamples.online as LinkStatus);
      expect(line("He's connected to his brain.").queryByRole("button")).toBeNull();
    });
  });

  /** Plan 28, F20. */
  it("ends on one page: what is ready, what he promises, and all that leaves this PC", () => {
    const { view } = mount({ from: "ready" });
    const page = view.container.querySelector<HTMLElement>("[data-part=page]")!;
    expect([...page.querySelectorAll("h3")].map((h) => h.textContent)).toEqual(["What is ready", "What he promises"]);
    expect(page.querySelector("details.leaves summary")).toHaveTextContent("What leaves this PC");
    // Nothing of where his mind is, for a brain that isn't Fritz's to run.
    expect([...page.querySelectorAll(".promises strong")].map((p) => p.textContent)).toEqual(
      ["His mind is one you run", "He never takes your keyboard", "He is quiet when you are busy"],
    );
    const replayed = mount({ from: "ready", quiet: false }).view;
    expect(replayed.container.querySelector(".promises")).toHaveTextContent("He is quiet when you say so");
  });

  it("Esc does nothing here: Brain's field still has its own Esc", () => {
    const { view, props, heading } = mount();
    fireEvent.keyDown(heading(), { key: "Escape" });
    fireEvent.keyDown(window, { key: "Escape" });
    const address = view.getByLabelText("His brain's address") as HTMLInputElement;
    fireEvent.input(address, { target: { value: "ws://elsewhere/companion" } });
    fireEvent.keyDown(address, { key: "Escape" });
    expect(address.value).toBe("ws://127.0.0.1:8001/companion");
    expect(props.later).not.toHaveBeenCalled();
    expect(heading()).toHaveTextContent("Connect his brain");
  });

  it("keeps nothing: the browser's storage is never written", () => {
    const write = vi.spyOn(Storage.prototype, "setItem");
    const { button, view } = mount();
    for (let i = 0; i < 3; i += 1) fireEvent.click(button("Continue"));
    fireEvent.click(button("Go to Settings"));
    view.unmount();
    expect(write).not.toHaveBeenCalled();
  });
});
