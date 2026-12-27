import { describe, expect, it, vi } from "vitest";
import { createSignal } from "solid-js";
import { fireEvent, render } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import { HOTKEY_DEFAULTS, type HotkeyAction, type HotkeysBound, type HotkeysTyped } from "../api";
import { HOTKEY_DOES, PTT_MUTED_LINE, typedLine } from "../view";
import { Hotkeys, HOTKEY_TITLES, type HotkeysProps } from "./Hotkeys";
import { waits } from "../waits";

const DEFAULTS = { ...HOTKEY_DEFAULTS };
const BOUND: HotkeysBound = { ...HOTKEY_DEFAULTS };
/** On a Polish keyboard, as the shell says it. */
const POLISH = fixture.hotkeysTypedSample as HotkeysTyped;

/** The section over settings the test can change, as the shell's answers
 * and settings:changed would. */
function mount(more: Partial<HotkeysProps> = {}, keys: Record<HotkeyAction, string> | null = DEFAULTS) {
  const [k, setKeys] = createSignal(keys);
  const [b, setBound] = createSignal<HotkeysBound | null>(more.bound === undefined ? BOUND : more.bound);
  const [t, setTyped] = createSignal<HotkeysTyped | null>(more.typed ?? null);
  const [m, setMuted] = createSignal(more.muted ?? false);
  const set = vi.fn(more.set ?? (async (_a: HotkeyAction, _k: string): Promise<string | null> => null));
  const view = render(() => <Hotkeys keys={k()} bound={b()} typed={t()} muted={m()} set={set} />);
  const capture = (action: HotkeyAction) =>
    view.getByRole("button", { name: new RegExp(`^${HOTKEY_TITLES[action]} hotkey:`) });
  const reset = (action: HotkeyAction) =>
    view.getByRole("button", { name: `${HOTKEY_TITLES[action]}: Default (${HOTKEY_DEFAULTS[action]})` }) as HTMLButtonElement;
  return { view, set, setKeys, setBound, setTyped, setMuted, capture, reset };
}

/** A key pressed anywhere in the window, as the capture listens for it. */
const press = (key: string, more: KeyboardEventInit = {}) =>
  window.dispatchEvent(new KeyboardEvent("keydown", { key, cancelable: true, bubbles: true, ...more }));

const settle = () => new Promise((r) => setTimeout(r, 0));

describe("Settings › Hotkeys", () => {
  it("is a section the shell may open at, under its sigil, after Fritz", () => {
    const { view } = mount();
    const section = view.container.querySelector("section#hotkeys");
    expect(section).not.toBeNull();
    expect(section!.querySelector("svg.section-sigil")).not.toBeNull();
    expect(fixture.controlSections.indexOf("hotkeys")).toBe(fixture.controlSections.indexOf("fritz") + 1);
    expect(view.getByText(/A key Fritz or another app already uses does its job rather than being captured/))
      .toBeInTheDocument();
  });

  it("has a row for each of his four keys, push-to-talk's among them", () => {
    const { view, capture } = mount();
    for (const [action, title] of Object.entries(HOTKEY_TITLES) as [HotkeyAction, string][]) {
      expect(view.getByText(title)).toBeInTheDocument();
      expect(capture(action)).toHaveAccessibleName(`${title} hotkey: ${HOTKEY_DEFAULTS[action].split("+").join(" ")}`);
      expect(view.getByText(HOTKEY_DOES[action])).toBeInTheDocument();
    }
    expect(view.getAllByRole("button", { name: / hotkey: / })).toHaveLength(4);
    expect(capture("ptt")).toHaveAccessibleName("Talk to him hotkey: Ctrl Alt V");
  });

  it("a captured key is bound to its row's action", async () => {
    const { set, capture } = mount();
    fireEvent.click(capture("prompt"), { detail: 1 });
    expect(capture("prompt")).toHaveAccessibleName("Ask Fritz hotkey: press a key, Esc to cancel");
    press("k", { ctrlKey: true, altKey: true });
    await settle();
    expect(set).toHaveBeenCalledTimes(1);
    expect(set).toHaveBeenCalledWith("prompt", "Ctrl+Alt+K");
  });

  it("the Windows key is saved as Super and shown as Win", async () => {
    const { set, capture, setKeys } = mount();
    fireEvent.click(capture("park"), { detail: 1 });
    press("p", { ctrlKey: true, metaKey: true });
    await settle();
    expect(set).toHaveBeenCalledWith("park", "Ctrl+Super+P");
    // The settings that come back hold it as the shell does.
    setKeys({ ...DEFAULTS, park: "Ctrl+Super+P" });
    expect(capture("park")).toHaveAccessibleName("Hide or show him hotkey: Ctrl Win P");
    expect(capture("park")).toHaveTextContent("CtrlWinP");
  });

  it("the number pad's key is bound, not the top row's that types the same", async () => {
    const { set, capture, setKeys } = mount();
    fireEvent.click(capture("park"), { detail: 1 });
    press("5", { keyCode: 0x65, ctrlKey: true, altKey: true } as KeyboardEventInit);
    fireEvent.click(capture("park"), { detail: 1 });
    press("+", { keyCode: 0x6b, ctrlKey: true, altKey: true } as KeyboardEventInit);
    fireEvent.click(capture("park"), { detail: 1 });
    press("%", { keyCode: 0x35, ctrlKey: true, shiftKey: true } as KeyboardEventInit);
    await settle();
    expect(set.mock.calls).toEqual([["park", "Ctrl+Alt+Num5"], ["park", "Ctrl+Alt+NumAdd"], ["park", "Ctrl+Shift+5"]]);
    for (const [, accel] of set.mock.calls) expect(fixture.hotkeyNames).toContain(accel.split("+").at(-1));
    setKeys({ ...DEFAULTS, park: "Ctrl+Alt+Num5" });
    expect(capture("park")).toHaveAccessibleName("Hide or show him hotkey: Ctrl Alt Num5");
  });

  it("a mark that is on another key here is refused, not bound to that one", async () => {
    const { view, set, capture } = mount();
    fireEvent.click(capture("park"), { detail: 1 });
    press("'", { keyCode: 0xc0, ctrlKey: true, altKey: true } as KeyboardEventInit);
    await settle();
    expect(set).not.toHaveBeenCalled();
    expect(view.getByRole("alert").closest(".row")).toHaveTextContent("Hide or show him");
    expect(view.getByRole("alert")).toHaveTextContent("Fritz can't use “'” in a key on this keyboard");
    // The next is tried as ever.
    fireEvent.click(capture("park"), { detail: 1 });
    press("j", { keyCode: 0x4a, ctrlKey: true, altKey: true } as KeyboardEventInit);
    await settle();
    expect(set.mock.calls).toEqual([["park", "Ctrl+Alt+J"]]);
    expect(view.queryByRole("alert")).toBeNull();
  });

  it("a refused key is said on its row, which keeps the old key", async () => {
    const why = "Another app already uses Ctrl+Alt+K: pick another.";
    const set = vi.fn(async () => why);
    const { view, capture } = mount({ set });
    fireEvent.click(capture("arrange"), { detail: 1 });
    press("k", { ctrlKey: true, altKey: true });
    await settle();
    expect(set).toHaveBeenCalledWith("arrange", "Ctrl+Alt+K");
    const alert = view.getByRole("alert");
    expect(alert).toHaveTextContent(why);
    expect(view.getAllByRole("alert")).toHaveLength(1);
    // On its own row: the row Arrange him, its line replaced by the words.
    expect(alert.closest(".row")).toHaveTextContent("Arrange him");
    expect(view.queryByText(HOTKEY_DOES.arrange)).toBeNull();
    expect(capture("arrange")).toHaveAccessibleName("Arrange him hotkey: Ctrl Alt A");
    // The next key tried clears it.
    set.mockResolvedValueOnce(null as unknown as string);
    fireEvent.click(capture("arrange"), { detail: 1 });
    press("j", { ctrlKey: true, altKey: true });
    await settle();
    expect(view.queryByRole("alert")).toBeNull();
    expect(view.getByText(HOTKEY_DOES.arrange)).toBeInTheDocument();
  });

  it("a key that types a character says which, with one beside it that doesn't", async () => {
    const { view, set, setKeys, setBound, setTyped, capture } = mount({ typed: POLISH });
    const said = "AltGr is Ctrl and Alt together, so AltGr+A no longer types “ą” on your Polish keyboard, in any app, while this key is his.";
    const line = view.getByText(`${HOTKEY_DOES.arrange} ${said}`);
    expect(line.closest(".row")).toHaveTextContent("Arrange him");
    expect(view.queryByRole("alert"), "its owner's call, not a fault").toBeNull();
    const use = view.getByRole("button", { name: /: Use / });
    expect(use).toHaveAccessibleName("Arrange him: Use Win+Alt+A");
    expect(use).toHaveTextContent("Use Win+Alt+A");
    expect(use, "why, read out with it").toHaveAccessibleDescription(said);
    // The rows whose keys type nothing are as they were.
    for (const a of ["prompt", "park", "ptt"] as const) expect(view.getByText(HOTKEY_DOES[a])).toBeInTheDocument();
    // Pressed: bound as any key is. It goes, and the focus stays on its row.
    use.focus();
    fireEvent.click(use);
    expect(set.mock.calls).toEqual([["arrange", "Super+Alt+A"]]);
    expect(view.queryByRole("button", { name: /: Use / })).toBeNull();
    expect(capture("arrange")).toHaveFocus();
    setKeys({ ...DEFAULTS, arrange: "Super+Alt+A" });
    setBound({ ...BOUND, arrange: "Super+Alt+A" });
    await settle();
    // What the old key typed is no longer told, though still the last answer.
    expect(view.getByText(HOTKEY_DOES.arrange)).toBeInTheDocument();
    setTyped({ ...POLISH, arrange: null });
    expect(view.getByText(HOTKEY_DOES.arrange)).toBeInTheDocument();
    expect(view.queryByRole("button", { name: /: Use / })).toBeNull();
  });

  it("the key offered is refused as any is, and the shell's next one offered", async () => {
    const why = "Another app already uses Super+Alt+A: pick another.";
    const { view, setTyped } = mount({ typed: POLISH, set: async () => why });
    fireEvent.click(view.getByRole("button", { name: /: Use / }));
    await settle();
    expect(view.getByRole("alert")).toHaveTextContent("Another app already uses Win+Alt+A: pick another.");
    expect(view.getByRole("alert")).not.toHaveTextContent("AltGr");
    // Asked again after a try, it has Windows' word on that one.
    setTyped({ ...POLISH, arrange: { ...POLISH.arrange!, instead: "Ctrl+Super+Alt+A" } });
    expect(view.getByRole("button", { name: "Arrange him: Use Ctrl+Win+Alt+A" })).toBeInTheDocument();
    expect(view.queryByRole("button", { name: "Arrange him: Use Win+Alt+A" })).toBeNull();
  });

  it("only the key held is told of, and none is offered where there is none", () => {
    const { view, setBound, setTyped } = mount({ typed: POLISH });
    setTyped({ ...POLISH, arrange: { ...POLISH.arrange!, instead: null } });
    expect(view.getByText(/no longer types “ą”/)).toBeInTheDocument();
    expect(view.queryByRole("button", { name: /: Use / })).toBeNull();
    for (const held of [null, "Ctrl+Alt+J"]) {
      setBound({ ...BOUND, arrange: held });
      expect(view.queryByText(/AltGr/), String(held)).toBeNull();
    }
  });

  it("what a key types is said by its AltGr name, whatever it types", () => {
    const line = (more: object) => typedLine({ ...POLISH.arrange!, ...more });
    expect(line({ key: "alt + Control+Shift+A", types: "Ą" })).toContain("so AltGr+Shift+A no longer types “Ą” on your Polish");
    expect(line({ key: "Ctrl+Alt+Space", types: "\u00a0" })).toContain("AltGr+Space no longer types an invisible character on");
    expect(line({ types: "\u200d" }), "Syriac's joiner").toContain("types an invisible character on");
    expect(line({ types: "\u05b0" }), "Hebrew's sheva").toContain("types “◌\u05b0” on");
    expect(line({ keyboard: "" })).toContain("types “ą” on your keyboard, in any app");
  });

  it("only the latest key tried on a row is answered there", async () => {
    // The first try is answered last, with a refusal; the second, at once.
    let answerFirst: (why: string | null) => void = () => {};
    const set = vi.fn<HotkeysProps["set"]>()
      .mockImplementationOnce(() => new Promise((r) => { answerFirst = r; }))
      .mockImplementationOnce(async () => null);
    const { view, capture } = mount({ set });
    fireEvent.click(capture("prompt"), { detail: 1 });
    press("k", { ctrlKey: true, altKey: true });
    fireEvent.click(capture("prompt"), { detail: 1 });
    press("j", { ctrlKey: true, altKey: true });
    await settle();
    answerFirst("Another app already uses Ctrl+Alt+K: pick another.");
    await settle();
    expect(set.mock.calls).toEqual([["prompt", "Ctrl+Alt+K"], ["prompt", "Ctrl+Alt+J"]]);
    expect(view.queryByRole("alert")).toBeNull();
  });

  it("a refusal goes once what is held is read again: it may no longer be true", async () => {
    const set = vi.fn<HotkeysProps["set"]>(async () => "Ctrl+Alt+A is already Fritz's key to arrange him.");
    const { view, capture, setBound } = mount({ set });
    fireEvent.click(capture("prompt"), { detail: 1 });
    press("a", { ctrlKey: true, altKey: true });
    await settle();
    expect(view.getByRole("alert")).toHaveTextContent("already Fritz's key to arrange him");
    // Arrange moved elsewhere, or the window came forward: asked again.
    setBound({ ...BOUND, arrange: "Ctrl+Alt+J" });
    expect(view.queryByRole("alert")).toBeNull();
    expect(view.getByText(HOTKEY_DOES.prompt)).toBeInTheDocument();
  });

  it("the same refusal again is said again, as a new alert", async () => {
    let answer: (why: string | null) => void = () => {};
    const set = vi.fn<HotkeysProps["set"]>(() => new Promise((r) => { answer = r; }));
    const { view, capture } = mount({ set });
    const why = "Ctrl or Alt by itself is what apps use for their own keys.";
    fireEvent.click(capture("park"), { detail: 1 });
    press("s", { ctrlKey: true });
    answer(why);
    await settle();
    const first = view.getByRole("alert");
    fireEvent.click(capture("park"), { detail: 1 });
    press("f", { altKey: true });
    await settle();
    expect(view.queryByRole("alert"), "gone while the shell decides").toBeNull();
    answer(why);
    await settle();
    const second = view.getByRole("alert");
    expect(second).toHaveTextContent(why);
    expect(second).not.toBe(first);
  });

  it("a row tried waits for what is held before saying its key isn't working", async () => {
    // The new setting arrives (settings:changed) before what is held.
    let answer: (why: string | null) => void = () => {};
    const set = vi.fn<HotkeysProps["set"]>(() => new Promise((r) => { answer = r; }));
    const { view, capture, setKeys, setBound } = mount({ set });
    fireEvent.click(capture("prompt"), { detail: 1 });
    press("k", { ctrlKey: true, altKey: true });
    setKeys({ ...DEFAULTS, prompt: "Ctrl+Alt+K" });
    await settle();
    expect(view.queryByText(/^Working on/)).toBeNull();
    expect(view.getByText(HOTKEY_DOES.prompt)).toBeInTheDocument();
    expect(waits(view.getByRole("button", { name: "Ask Fritz: Default (Ctrl+Alt+F)" }))).toBe(true);
    setBound({ ...BOUND, prompt: "Ctrl+Alt+K" });
    answer(null);
    await settle();
    expect(view.queryByText(/^Working on/)).toBeNull();
    expect(waits(view.getByRole("button", { name: "Ask Fritz: Default (Ctrl+Alt+F)" }))).toBe(false);
  });

  it("Default keeps the focus it was pressed with, and says why it waits then", async () => {
    const state = { setKeys: (_: Record<HotkeyAction, string>) => {} };
    const set = vi.fn<HotkeysProps["set"]>(async () => {
      state.setKeys({ ...DEFAULTS });
      return null;
    });
    const m = mount({ set }, { ...DEFAULTS, arrange: "Ctrl+Alt+J" });
    state.setKeys = m.setKeys;
    m.reset("arrange").focus();
    fireEvent.click(m.reset("arrange"), { detail: 0 });
    await settle();
    await settle();
    expect(waits(m.reset("arrange"))).toBe(true);
    expect(document.activeElement).toBe(m.reset("arrange"));
    // What the key does is no reason: a screen reader hears this alone.
    expect(m.reset("arrange")).toHaveAccessibleDescription("It has its default already");
  });

  it("a held Enter acts once in a row: its repeats click nothing", () => {
    const { capture, reset } = mount({}, { ...DEFAULTS, prompt: "Ctrl+Alt+K" });
    const field = capture("prompt");
    field.focus();
    // fireEvent answers false when the default was prevented.
    expect(fireEvent.keyDown(field, { key: "Enter", repeat: true })).toBe(false);
    expect(fireEvent.keyDown(reset("prompt"), { key: "Enter", repeat: true })).toBe(false);
    expect(fireEvent.keyDown(field, { key: "Enter" })).toBe(true);
    expect(fireEvent.keyDown(field, { key: " ", repeat: true })).toBe(true);
  });

  it("Default sends the default, and waits while the key is it", async () => {
    const { set, reset, setKeys } = mount({}, { ...DEFAULTS, prompt: "Ctrl+Alt+K" });
    expect(waits(reset("prompt"))).toBe(false);
    expect(reset("prompt")).not.toHaveAttribute("title");
    expect(waits(reset("arrange"))).toBe(true);
    expect(waits(reset("park"))).toBe(true);
    fireEvent.click(reset("prompt"));
    await settle();
    expect(set.mock.calls).toEqual([["prompt", "Ctrl+Alt+F"]]);
    setKeys({ ...DEFAULTS });
    expect(waits(reset("prompt"))).toBe(true);
  });

  it("says push-to-talk is muted on its row, and the shell's refusal of a key tried there", async () => {
    const why = "Push-to-talk is muted: unmute it from the tray first.";
    const { view, set, capture, setMuted, setBound } = mount({ muted: true, bound: { ...BOUND, ptt: null }, set: async () => why });
    expect(view.getByText(PTT_MUTED_LINE)).toBeInTheDocument();
    expect(view.queryByText(/^Not working/)).toBeNull();
    expect(view.getByText(HOTKEY_DOES.prompt)).toBeInTheDocument();
    fireEvent.click(capture("ptt"), { detail: 1 });
    press("j", { ctrlKey: true, altKey: true });
    await settle();
    expect(set.mock.calls).toEqual([["ptt", "Ctrl+Alt+J"]]);
    expect(view.getByRole("alert")).toHaveTextContent(why);
    expect(capture("ptt")).toHaveAccessibleName("Talk to him hotkey: Ctrl Alt V");
    setMuted(false);
    setBound({ ...BOUND });
    expect(view.getByText(HOTKEY_DOES.ptt)).toBeInTheDocument();
  });

  it("says when the key set isn't the one working", () => {
    const { view } = mount({ bound: { ...BOUND, prompt: null, park: "Ctrl+Alt+H" } }, { ...DEFAULTS, park: "Ctrl+Alt+Nope" });
    expect(view.getByText(/^Not working: he couldn't have Ctrl\+Alt\+F \(another app/)).toBeInTheDocument();
    expect(view.getByText(/^Working on Ctrl\+Alt\+H: Ctrl\+Alt\+Nope couldn't be used/)).toBeInTheDocument();
    expect(view.getByText(HOTKEY_DOES.arrange)).toBeInTheDocument();
  });

  it("waits for the settings, and for the shell to say what it holds", () => {
    const { view, capture, reset, setKeys, setBound } = mount({ bound: null }, null);
    expect(capture("prompt")).toHaveAccessibleName("Ask Fritz hotkey: not set");
    expect(waits(reset("prompt"))).toBe(true);
    expect(view.queryByText(HOTKEY_DOES.prompt)).toBeNull();
    setKeys({ ...DEFAULTS });
    // Until the shell says, the key set is taken to be the one working.
    expect(view.getByText(HOTKEY_DOES.prompt)).toBeInTheDocument();
    setBound({ ...BOUND, prompt: null });
    expect(view.getByText(/^Not working/)).toBeInTheDocument();
  });
});
