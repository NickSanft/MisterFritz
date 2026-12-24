import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import { needs, type OllamaMemory, type SetupModels, type SetupOllama, type SetupStatus } from "../setup";
import { fakeSetup, OLLAMA, STATUS } from "../setupFake";
import { SPARING } from "../setupView";
import { LOOK_AGAIN_MS, LOOKS, Models, WHILE_FETCHING } from "./Models";

const NONE: SetupOllama = {
  version: "0.40.22",
  models: ["gemma4-fritz", "gpt-oss", "llama3.2", "llava", "mxbai-embed-large"].map((name) => ({ name, ready: false, download: 1e9 })),
  memory: null,
};
const FRESH: SetupStatus = { ...STATUS, advised: "large", mind: null };
const GONE = { why: "no_ollama", say: "Ollama isn't answering at http://127.0.0.1:11434 (refused)." };
const at = (more: Partial<SetupModels>): SetupModels => ({ ...STATUS.models, names: needs("large", false), ...more });
const RUNNING = at({ running: true, model: "gpt-oss", doing: "downloading", done: 250, total: 1000 });

function mount(more: Parameters<typeof fakeSetup>[0] = {}) {
  const setup = fakeSetup({ status: FRESH, ollama: NONE, ...more });
  const view = render(() => <Models setup={setup.store} />);
  const button = (name: string) => view.getByRole("button", { name }) as HTMLButtonElement;
  const radio = (name: string) => view.getByRole("radio", { name }) as HTMLButtonElement;
  const eyes = () => view.getByRole("switch", { name: "Let him look at pictures" }) as HTMLButtonElement;
  return { view, ...setup, button, radio, eyes };
}
const settle = () => vi.advanceTimersByTimeAsync(0);

beforeEach(() => void vi.useFakeTimers());
afterEach(() => void vi.useRealTimers());

describe("the step his models are got at", () => {
  it("proposes what suits the card, and gets it on a click alone", async () => {
    const { store, button, radio, eyes, view } = mount();
    await settle();
    expect(store.read).toHaveBeenCalledTimes(1);
    expect(store.look).toHaveBeenCalledTimes(1);
    expect(view.getByText("Version 0.40.22. It runs his models.")).toBeInTheDocument();
    expect(radio("gpt-oss")).toHaveAttribute("aria-checked", "true");
    expect(eyes()).toHaveAttribute("aria-checked", "false");
    expect(store.get).not.toHaveBeenCalled();
    fireEvent.click(button("Download"));
    expect(store.get).toHaveBeenCalledWith("large", false);
  });

  it("proposes Gemma 4 where the card suits it, and offers gpt-oss beside it", async () => {
    const first = mount({ status: { ...FRESH, advised: "gemma" } });
    await settle();
    expect(first.radio("Gemma 4")).toHaveAttribute("aria-checked", "true");
    expect(first.radio("gpt-oss")).toHaveAttribute("aria-checked", "false");
    fireEvent.click(first.button("Download"));
    expect(first.store.get).toHaveBeenCalledWith("gemma", false);
    expect(first.view.getByText("2.0 GB to download.")).toBeInTheDocument();
    first.view.unmount();
    const { store, button, radio, view } = mount({ status: { ...FRESH, advised: "gemma" } });
    fireEvent.click(radio("gpt-oss"));
    expect(view.getByText(/slower than Gemma 4/)).toBeInTheDocument();
    fireEvent.click(button("Download"));
    expect(store.get).toHaveBeenCalledWith("large", false);
  });

  it("gets another choice, with pictures, if that is what is picked", () => {
    const { store, button, radio, eyes, view } = mount();
    fireEvent.click(radio("llama3.2"));
    expect(view.getByText(/noticeably less able/)).toBeInTheDocument();
    fireEvent.click(eyes());
    expect(view.getByText("3.0 GB to download.")).toBeInTheDocument();
    fireEvent.click(button("Download"));
    expect(store.get).toHaveBeenCalledWith("small", true);
  });

  it("has pictures with the rest when llava is here already", () => {
    const { store, button, view } = mount({ ollama: OLLAMA.models.some((m) => m.name === "llava" && m.ready) ? OLLAMA : {
      ...NONE, models: NONE.models.map((m) => (m.name === "llava" ? { ...m, ready: true, download: 0 } : m)),
    } });
    const row = view.getByText("He can look at pictures").closest(".row")!;
    expect(row).toHaveTextContent("With llava, which is here already.");
    expect(row.querySelector(".dot")).toHaveClass("tone-ok");
    expect(view.queryByRole("switch")).toBeNull();
    fireEvent.click(button("Download"));
    expect(store.get).toHaveBeenCalledWith("large", true);
  });

  it("asks nothing of pictures with Gemma 4, which sees them itself", () => {
    const { store, setOllama, button, radio, eyes, view } = mount({ status: { ...FRESH, advised: "gemma" }, ollama: {
      ...NONE, models: NONE.models.map((m) => (m.name === "mxbai-embed-large" ? { ...m, ready: true, download: 0 } : m)),
    } });
    const row = () => view.getByText("He can look at pictures").closest(".row")!;
    expect(row()).toHaveTextContent("Gemma 4 does that as well, with nothing more to download.");
    expect(view.queryByRole("switch")).toBeNull();
    // Not before Gemma 4 is there.
    expect(row().querySelector(".dot")).toHaveClass("tone-quiet");
    fireEvent.click(radio("gpt-oss"));
    fireEvent.click(eyes());
    expect(view.queryByText("He can look at pictures")).toBeNull();
    fireEvent.click(radio("Gemma 4"));
    expect(view.getByText("1.0 GB to download.")).toBeInTheDocument();
    setOllama({ ...NONE, models: NONE.models.map((m) => ({ ...m, ready: m.name !== "llava", download: 0 })) });
    expect(row()).toHaveTextContent("Gemma 4 does that as well");
    expect(row().querySelector(".dot")).toHaveClass("tone-ok");
    fireEvent.click(button("Use these"));
    expect(store.get).toHaveBeenCalledTimes(1);
  });

  it("asks nothing where his settings name another to look", () => {
    const { view } = mount({ status: { ...FRESH, eyes: "qwen3-vl" } });
    const row = view.getByText("He can look at pictures").closest(".row")!;
    expect(row).toHaveTextContent("With qwen3-vl, as his settings say.");
    expect(row.querySelector(".dot")).toHaveClass("tone-quiet");
    expect(view.queryByRole("switch")).toBeNull();
  });

  it("has Gemma 4 look where his settings still say llava, though all is here", () => {
    const { store, setStatus, setModels, button, radio, view } = mount({ status: { ...FRESH, mind: "gemma", eyes: "llava" }, ollama: {
      ...NONE, models: NONE.models.map((m) => ({ ...m, ready: true, download: 0 })),
    } });
    const row = () => view.getByText("He can look at pictures").closest(".row")!;
    expect(row()).toHaveTextContent(/still have llava do it.*The button below has Gemma 4 do it/);
    expect(row().querySelector(".dot")).toHaveClass("tone-quiet");
    expect(row().querySelector(".dot")).not.toHaveClass("tone-ok");
    // Of another choice it says nothing.
    fireEvent.click(radio("gpt-oss"));
    expect(row()).toHaveTextContent("With llava, which is here already.");
    expect(row().querySelector(".dot")).toHaveClass("tone-ok");
    fireEvent.click(radio("Gemma 4"));
    fireEvent.click(button("Use these"));
    expect(store.get).toHaveBeenCalledWith("gemma", true);
    setModels({ ...RUNNING, names: needs("gemma", false), model: "gemma4-fritz" });
    expect(row()).toHaveTextContent("Gemma 4 will, once these are ready.");
    setModels({ ...STATUS.models, names: needs("gemma", false), finished: true });
    setStatus({ ...FRESH, mind: "gemma" });
    expect(row()).toHaveTextContent("Gemma 4 does that as well");
    expect(row().querySelector(".dot")).toHaveClass("tone-ok");
    expect(button("Ready")).toHaveAttribute("aria-disabled", "true");
  });

  it("shows how far it is, lets nothing be changed meanwhile, and stops on a click", async () => {
    const { store, setModels, button, radio, eyes, view } = mount();
    setModels(RUNNING);
    const bar = view.getByRole("progressbar", { name: "Fetching gpt-oss, 2 of 2" });
    expect(bar).toHaveAttribute("aria-valuenow", "25");
    expect(bar.style.getPropertyValue("--share")).toBe("25%");
    expect(view.getByText("Fetching gpt-oss, 2 of 2")).toHaveAttribute("aria-live", "polite");
    expect([radio("gpt-oss + llama3.2").disabled, eyes().disabled]).toEqual([true, true]);
    expect(radio("gpt-oss + llama3.2").closest(".row")).toHaveTextContent(WHILE_FETCHING);
    const stop = button("Stop");
    fireEvent.click(stop);
    expect(store.stop).toHaveBeenCalledTimes(1);
    expect(store.get).not.toHaveBeenCalled();
    setModels(at({}));
    // The same button, so what had the focus has it still.
    expect(button("Go on")).toBe(stop);
    expect(view.queryByRole("progressbar")).toBeNull();
  });

  it("shows what is being got, not what would suit", () => {
    const { setModels, radio, eyes } = mount();
    setModels({ ...RUNNING, names: needs("small", true) });
    expect(radio("llama3.2")).toHaveAttribute("aria-checked", "true");
    expect(eyes()).toHaveAttribute("aria-checked", "true");
  });

  it("shows what he thinks with, though another would suit", () => {
    expect(mount({ status: { ...FRESH, mind: "small" } }).radio("llama3.2")).toHaveAttribute("aria-checked", "true");
  });

  it("says why it failed, or wouldn't begin, and tries again", async () => {
    const { store, setModels, button, view } = mount();
    setModels(at({ failed: { why: "cut_off", say: "Ollama stopped answering." } }));
    expect(view.getByRole("alert")).toHaveTextContent("Ollama stopped answering.");
    store.get.mockResolvedValueOnce("He is getting them already.");
    fireEvent.click(button("Try again"));
    // A second press, before the first is answered.
    fireEvent.click(button("Try again"));
    await settle();
    expect(store.get).toHaveBeenCalledTimes(1);
    expect(view.getAllByRole("alert").map((a) => a.textContent)).toEqual(["Ollama stopped answering.", "He is getting them already."]);
    fireEvent.click(button("Try again"));
    // Asked again, what was said of the last time is gone at once.
    expect(view.getByRole("alert")).toHaveTextContent("Ollama stopped answering.");
    await settle();
    expect(store.get).toHaveBeenCalledTimes(2);
    expect(view.getByRole("alert")).toHaveTextContent("Ollama stopped answering.");
  });

  it("has nothing to press once he has them", () => {
    const { store, setStatus, setModels, button } = mount();
    setModels(at({ finished: true }));
    setStatus({ ...FRESH, mind: "large" });
    expect(button("Ready")).toHaveAttribute("aria-disabled", "true");
    fireEvent.click(button("Ready"));
    expect(store.get).not.toHaveBeenCalled();
    expect(store.stop).not.toHaveBeenCalled();
  });

  describe("without Ollama", () => {
    it("says where to get it, and looks again by itself until it's there", async () => {
      const { store, setOllama, button, view } = mount({ ollama: null, noOllama: GONE });
      expect(view.getByText("Ollama isn't here yet")).toBeInTheDocument();
      expect(view.getByText(/Install it from its page.*refused/)).toBeInTheDocument();
      expect(view.queryByRole("radio")).toBeNull();
      await settle();
      expect(store.look).toHaveBeenCalledTimes(1);
      await vi.advanceTimersByTimeAsync(LOOK_AGAIN_MS);
      expect(store.look).toHaveBeenCalledTimes(2);
      fireEvent.click(button("Get Ollama"));
      expect(store.open).toHaveBeenCalledWith("ollama");
      await settle();
      expect(store.look).toHaveBeenCalledTimes(3);
      setOllama(NONE);
      await vi.advanceTimersByTimeAsync(LOOK_AGAIN_MS);
      expect(store.look).toHaveBeenCalledTimes(4);
      await vi.advanceTimersByTimeAsync(LOOK_AGAIN_MS * 5);
      expect(store.look).toHaveBeenCalledTimes(4);
      expect(view.getByText("Ollama is running")).toHaveAttribute("aria-live", "polite");
      expect(view.getByRole("button", { name: "Download" })).toBeInTheDocument();
    });

    it("gives up after a while, until somebody comes back to it", async () => {
      const { store, button } = mount({ ollama: null, noOllama: GONE });
      await vi.advanceTimersByTimeAsync(LOOK_AGAIN_MS * (LOOKS + 10));
      expect(store.look).toHaveBeenCalledTimes(1 + LOOKS);
      // Two at once are one round of looking, not two.
      window.dispatchEvent(new Event("focus"));
      fireEvent.click(button("Look again"));
      await settle();
      store.look.mockClear();
      await vi.advanceTimersByTimeAsync(LOOK_AGAIN_MS * 3);
      expect(store.look).toHaveBeenCalledTimes(3);
    });

    it("stops looking once the step is left", async () => {
      const { store, view } = mount({ ollama: null, noOllama: GONE });
      await settle();
      // Left while a look is out, as well.
      let found: () => void = () => {};
      store.look.mockImplementationOnce(() => new Promise<void>((r) => (found = r)));
      window.dispatchEvent(new Event("focus"));
      view.unmount();
      found();
      store.look.mockClear();
      window.dispatchEvent(new Event("focus"));
      await vi.advanceTimersByTimeAsync(LOOK_AGAIN_MS * 3);
      expect(store.look).not.toHaveBeenCalled();
    });

    it("says it is looking before it knows, and what else went wrong as an alert", async () => {
      const { store, setNoOllama, button, view } = mount({ ollama: null });
      expect(view.getByText("Looking for it. It runs his models.")).toBeInTheDocument();
      expect(view.queryByRole("button")).toBeNull();
      setNoOllama({ why: "bad_input", say: "That isn't an address for Ollama." });
      expect(view.getByRole("alert")).toHaveTextContent("That isn't an address for Ollama.");
      expect(view.queryByRole("button", { name: "Get Ollama" })).toBeNull();
      await settle();
      store.look.mockClear();
      fireEvent.click(button("Look again"));
      expect(store.look).toHaveBeenCalledTimes(1);
    });

    it("says when its page didn't open", async () => {
      const { store, setOllama, button, view } = mount({ ollama: null, noOllama: GONE });
      store.open.mockResolvedValueOnce("Windows has no browser.");
      fireEvent.click(button("Get Ollama"));
      await settle();
      expect(view.getByRole("alert")).toHaveTextContent("Windows has no browser.");
      // Found all the same, it says nothing of the rows that come.
      setOllama(NONE);
      expect(view.queryByRole("alert")).toBeNull();
    });

    it("hands the focus on when the button that had it goes", async () => {
      const { setOllama, setNoOllama, button, radio } = mount({ ollama: null, noOllama: GONE });
      button("Look again").focus();
      setOllama(NONE);
      expect(document.activeElement).toBe(radio("gpt-oss"));
      button("Download").focus();
      setOllama(null);
      setNoOllama(GONE);
      expect(document.activeElement).toBe(button("Look again"));
      // And takes it from nothing else.
      const other = document.body.appendChild(document.createElement("button"));
      other.focus();
      setOllama(NONE);
      expect(document.activeElement).toBe(other);
      other.remove();
    });

    it("looks for it again when it goes in the middle of a download", async () => {
      const { store, setModels, setOllama, setNoOllama } = mount();
      setModels(RUNNING);
      await settle();
      setOllama(null);
      setNoOllama(GONE);
      store.look.mockClear();
      setModels(at({ failed: { why: "cut_off", say: "Ollama stopped answering." } }));
      await vi.advanceTimersByTimeAsync(LOOK_AGAIN_MS * 2);
      expect(store.look).toHaveBeenCalledTimes(3);
    });

    it("takes it as there while a download runs, and doesn't ask", async () => {
      const { store, setModels, view } = mount({ ollama: null });
      await settle();
      setModels(RUNNING);
      store.look.mockClear();
      window.dispatchEvent(new Event("focus"));
      await settle();
      expect(store.look).not.toHaveBeenCalled();
      expect(view.getByText("Ollama is running")).toBeInTheDocument();
      expect(view.getByRole("button", { name: "Stop" })).toBeInTheDocument();
    });
  });

  describe("what Ollama may hold of this PC's memory", () => {
    const [none, theirs, his] = fixture.ollamaMemorySamples;
    const at = (memory: OllamaMemory | null, more: Parameters<typeof mount>[0] = {}) => {
      const it = mount({ ollama: { ...NONE, memory }, ...more });
      const spare = () => it.view.queryByRole("switch", { name: SPARING }) as HTMLButtonElement | null;
      return { ...it, spare };
    };

    it("is off until the owner turns it on, and follows the shell's word", async () => {
      const { store, setOllama, spare, view } = at(none);
      expect(spare()).toHaveAttribute("aria-checked", "false");
      expect(store.sparing).not.toHaveBeenCalled();
      let answer: (why: string | null) => void = () => {};
      store.sparing.mockImplementationOnce(() => new Promise((r) => (answer = r)));
      fireEvent.click(spare()!);
      // Pressed again before it is so, it asks once.
      fireEvent.click(spare()!);
      expect(store.sparing.mock.calls).toEqual([[true]]);
      expect(spare()).toHaveAttribute("aria-checked", "false");
      setOllama({ ...NONE, memory: his });
      answer(null);
      await settle();
      expect(spare()).toHaveAttribute("aria-checked", "true");
      store.sparing.mockResolvedValueOnce("Windows didn't let Fritz take that away.");
      fireEvent.click(spare()!);
      await settle();
      expect(store.sparing).toHaveBeenLastCalledWith(false);
      expect(view.getByRole("alert")).toHaveTextContent("Windows didn't let Fritz take that away.");
      // Said until it is tried again.
      fireEvent.click(spare()!);
      expect(view.queryByRole("alert")).toBeNull();
    });

    it("has no switch where somebody else set both, and no row for an Ollama elsewhere", () => {
      const { setOllama, spare, view } = at(theirs);
      const row = view.getByText("Ollama's memory use is set already").closest(".row")!;
      expect(row).toHaveTextContent("LLAMA_ARG_CACHE_RAM is 4096");
      expect(row.querySelector(".dot")).toHaveClass("tone-ok");
      expect(spare()).toBeNull();
      setOllama({ ...NONE, memory: null });
      expect(view.queryByText(/memory use/)).toBeNull();
      setOllama({ ...NONE, memory: none });
      expect(spare()).not.toBeNull();
      setOllama(null);
      expect(spare()).toBeNull();
    });
  });

  it("says when this PC couldn't be looked at", () => {
    const { setUnread, view } = mount({ status: null });
    expect(view.getByText("Looking at this PC…")).toBeInTheDocument();
    setUnread("His settings can't be read.");
    expect(view.getByRole("alert")).toHaveTextContent("His settings can't be read.");
  });
});
