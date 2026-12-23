import { describe, expect, it, vi } from "vitest";
import { createSignal } from "solid-js";
import { fireEvent, render } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import { parseStatus, type AvatarStatus } from "../../avatar/status";
import type { LinkStatus } from "../../shared/companion";
import { parseBrainHost, type BrainHost } from "../api";
import { Brain, type BrainProps } from "./Brain";
import { waits } from "../waits";

const URL = "ws://127.0.0.1:8001/companion";
const SHOWN: AvatarStatus = { ...parseStatus(fixture.statusSamples.arranging)!, mode: "locked" };
const link = (name: keyof typeof fixture.companionStatusSamples): LinkStatus =>
  fixture.companionStatusSamples[name] as LinkStatus;

function mount(more: Partial<BrainProps> = {}) {
  const props: BrainProps = {
    url: URL,
    link: link("online"),
    avatar: SHOWN,
    tokenPresent: true,
    setUrl: vi.fn(async () => true),
    saveToken: vi.fn(async () => true),
    reconnect: vi.fn(),
    ask: vi.fn(async () => true),
    ...more,
  };
  const view = render(() => <Brain {...props} />);
  const address = () => view.getByLabelText("His brain's address") as HTMLInputElement;
  const token = () => view.getByLabelText("His brain's access code") as HTMLInputElement;
  const button = () => view.getByRole("button", { name: /connect/i }) as HTMLButtonElement;
  const question = () => view.getByLabelText("Ask him something") as HTMLInputElement;
  const askButton = () => view.getByRole("button", { name: "Ask" }) as HTMLButtonElement;
  return { view, props, address, token, button, question, askButton };
}

const settle = () => new Promise((r) => setTimeout(r, 0));

describe("Settings › Brain", () => {
  it("is a section of the window, after what is his, under its sigil", () => {
    const { view } = mount();
    const section = view.container.querySelector("section#brain");
    expect(section).not.toBeNull();
    expect(fixture.controlSections.indexOf("brain")).toBe(fixture.controlSections.indexOf("model") + 1);
    expect(section!.querySelector("svg.section-sigil")).not.toBeNull();
  });

  it("shows the link as the avatar's page reported it, and who he is to the brain", () => {
    const { view } = mount();
    expect(view.getByText("Connected")).toBeInTheDocument();
    expect(view.getByText(`To his brain at ${URL}.`)).toBeInTheDocument();
    expect(view.getByText("Who he is to it")).toBeInTheDocument();
    expect(view.getByText(/desktop-nick-pc, talking with Nick/)).toBeInTheDocument();
    expect(view.container.querySelector(".dot.tone-ok")).not.toBeNull();
  });

  it("says why he isn't connected, and who he is once he is", () => {
    const { view } = mount({ link: link("refused") });
    expect(view.getByText("His brain refused the access code")).toBeInTheDocument();
    expect(view.container.querySelector(".dot.tone-bad")).not.toBeNull();
    expect(view.getByText("Who he is to it").closest(".row")).toHaveTextContent("Once he's connected, it's said here.");
  });

  it("keeps who he is to it, and an own brain's names for things, under Advanced (plan 22, R21)", () => {
    const names = /COMPANION_TOKEN is the access code, COMPANION_ENABLED lets desks in, and COMPANION_MAX_CLIENTS/;
    const mine = mount();
    const fold = mine.view.container.querySelector("details.fold")!;
    expect(mine.view.getByText("Who he is to it").closest("details")).toBe(fold);
    expect(mine.view.getByText(names).closest("details")).toBe(fold);
    // With a code saved, nothing outside it says one of them.
    const outside = mine.view.container.cloneNode(true) as HTMLElement;
    outside.querySelector("details")!.remove();
    expect(outside.textContent).not.toMatch(/COMPANION_|\.env/);
    mine.view.unmount();
    // Without one, its row says where it is copied from.
    const none = mount({ tokenPresent: false });
    expect(none.view.getByText("His brain's access code").closest(".row")).toHaveTextContent(/that brain's \.env, where it is COMPANION_TOKEN/);
    none.view.unmount();
    const his = mount({ host: parseBrainHost(fixture.brainHostSamples.running) });
    expect(his.view.getByText("Who he is to it")).toBeInTheDocument();
    expect(his.view.queryByText(names)).toBeNull();
    his.view.unmount();
    // Out of reach, only the owner's brain has something there to look up.
    for (const [host, says] of [[null, true], [parseBrainHost(fixture.brainHostSamples.running), false]] as const) {
      const { view } = mount({ host, link: link("offline") });
      const row = view.getByText("Can't reach his brain").closest(".row")!;
      expect(/Advanced, below, says what lets them in/.test(row.textContent!), String(says)).toBe(says);
      view.unmount();
    }
  });

  it("says when the brain is on this PC", () => {
    const here = mount();
    expect(here.view.getByText("On-device")).toBeInTheDocument();
    expect(here.view.getByText("On this PC.")).toBeInTheDocument();
    here.view.unmount();
    const away = mount({ url: "ws://10.0.0.5:8001/companion" });
    expect(away.view.queryByText("On-device")).toBeNull();
    expect(away.view.getByText("On another machine.")).toBeInTheDocument();
  });

  it("saves the address on Enter, and only a changed one", async () => {
    const { props, address } = mount();
    expect(address().value).toBe(URL);
    fireEvent.keyDown(address(), { key: "Enter" });
    expect(props.setUrl).not.toHaveBeenCalled();
    fireEvent.input(address(), { target: { value: "ws://10.0.0.5:8001/companion" } });
    fireEvent.keyDown(address(), { key: "Enter" });
    await settle();
    expect(props.setUrl).toHaveBeenCalledWith("ws://10.0.0.5:8001/companion");
  });

  it("doesn't save the address it already has, typed again", async () => {
    const { props, address } = mount();
    fireEvent.input(address(), { target: { value: URL } });
    fireEvent.blur(address());
    await settle();
    expect(props.setUrl).not.toHaveBeenCalled();
  });

  it("saves the address on leaving the field; Escape puts it back", async () => {
    const { props, address } = mount();
    fireEvent.input(address(), { target: { value: "ws://elsewhere/companion" } });
    fireEvent.blur(address());
    await settle();
    expect(props.setUrl).toHaveBeenCalledWith("ws://elsewhere/companion");
    const other = mount();
    fireEvent.input(other.address(), { target: { value: "ws://typo" } });
    fireEvent.keyDown(other.address(), { key: "Escape" });
    expect(other.address().value).toBe(URL);
    fireEvent.blur(other.address());
    expect(other.props.setUrl).not.toHaveBeenCalled();
  });

  it("keeps an address the shell refused, to be mended", async () => {
    const { address } = mount({ setUrl: vi.fn(async () => false) });
    fireEvent.input(address(), { target: { value: "http://wrong" } });
    fireEvent.keyDown(address(), { key: "Enter" });
    await settle();
    expect(address().value).toBe("http://wrong");
  });

  it("saves a pasted token with Connect, then clears the field", async () => {
    const { props, token, button } = mount({ tokenPresent: false, link: link("unconfigured") });
    expect(token().type).toBe("password");
    expect(button()).toHaveTextContent("Connect");
    expect(waits(button())).toBe(true);
    fireEvent.input(token(), { target: { value: "t0k-pasted" } });
    expect(waits(button())).toBe(false);
    fireEvent.click(button());
    await settle();
    expect(props.saveToken).toHaveBeenCalledWith("t0k-pasted");
    expect(token().value).toBe("");
    expect(props.reconnect).not.toHaveBeenCalled();
  });

  it("clears the field even when the token is refused", async () => {
    const { token, button } = mount({ saveToken: vi.fn(async () => false) });
    fireEvent.input(token(), { target: { value: "a bad token" } });
    fireEvent.click(button());
    await settle();
    expect(token().value).toBe("");
  });

  it("saves with Enter in the token field too", async () => {
    const { props, token } = mount();
    fireEvent.input(token(), { target: { value: "t0k-new" } });
    fireEvent.keyDown(token(), { key: "Enter" });
    await settle();
    expect(props.saveToken).toHaveBeenCalledWith("t0k-new");
  });

  it("offers Reconnect with a token saved and the field empty", () => {
    const { props, button, token } = mount({ link: link("refused") });
    expect(button()).toHaveTextContent("Reconnect");
    fireEvent.click(button());
    expect(props.reconnect).toHaveBeenCalledOnce();
    expect(props.saveToken).not.toHaveBeenCalled();
    fireEvent.input(token(), { target: { value: "   " } });
    expect(button(), "blank is no token").toHaveTextContent("Reconnect");
  });

  it("asks him something while he's connected, then says where the answer is", async () => {
    const { props, question, askButton, view } = mount();
    expect(waits(askButton())).toBe(true);
    fireEvent.input(question(), { target: { value: "good evening" } });
    expect(waits(askButton())).toBe(false);
    fireEvent.click(askButton());
    await settle();
    expect(props.ask).toHaveBeenCalledWith("good evening");
    expect(question().value).toBe("");
    expect(view.getByText("He's answering on your desktop.")).toBeInTheDocument();
    // Typing again is a new question.
    fireEvent.input(question(), { target: { value: "and the weather?" } });
    expect(view.queryByText("He's answering on your desktop.")).toBeNull();
    fireEvent.keyDown(question(), { key: "Enter" });
    await settle();
    expect(props.ask).toHaveBeenLastCalledWith("and the weather?");
  });

  it("keeps a question the shell refused", async () => {
    const { question, askButton, view } = mount({ ask: vi.fn(async () => false) });
    fireEvent.input(question(), { target: { value: "good evening" } });
    fireEvent.click(askButton());
    await settle();
    expect(question().value).toBe("good evening");
    expect(view.queryByText("He's answering on your desktop.")).toBeNull();
  });

  it("asks nothing blank, and nothing until he's connected", async () => {
    const blank = mount();
    fireEvent.input(blank.question(), { target: { value: "   " } });
    expect(waits(blank.askButton())).toBe(true);
    fireEvent.keyDown(blank.question(), { key: "Enter" });
    await settle();
    expect(blank.props.ask).not.toHaveBeenCalled();
    blank.view.unmount();
    for (const name of ["offline", "refused", "connecting", "unconfigured"] as const) {
      const away = mount({ link: link(name) });
      // Unavailable, not disabled: a reconnect never drops the focus from it.
      expect(away.question(), name).toHaveAttribute("aria-disabled", "true");
      expect(away.question(), name).toBeEnabled();
      expect(waits(away.askButton()), name).toBe(true);
      expect(away.view.getByText("Once he's connected, you can try him from here.")).toBeInTheDocument();
      away.view.unmount();
    }
    const unknown = mount({ link: null });
    expect(unknown.question()).toHaveAttribute("aria-disabled", "true");
    expect(mount().question()).not.toHaveAttribute("aria-disabled");
  });

  /** A question typed while connected, then the link drops: it isn't sent
   * into a session that isn't there. */
  it("won't ask once the link has gone, even with a question typed", async () => {
    const [now, setNow] = createSignal<LinkStatus>(link("online"));
    const ask = vi.fn(async () => true);
    const props: BrainProps = {
      url: URL, avatar: SHOWN, tokenPresent: true, setUrl: vi.fn(async () => true), saveToken: vi.fn(async () => true),
      reconnect: vi.fn(), ask, get link() { return now(); },
    };
    const view = render(() => <Brain {...props} />);
    const question = view.getByLabelText("Ask him something") as HTMLInputElement;
    const askButton = view.getByRole("button", { name: "Ask" }) as HTMLButtonElement;
    fireEvent.input(question, { target: { value: "good evening" } });
    expect(waits(askButton)).toBe(false);
    question.focus();
    setNow(link("offline"));
    expect(waits(askButton)).toBe(true);
    expect(question).toHaveAttribute("aria-disabled", "true");
    expect(document.activeElement, "the focus stays in the field").toBe(question);
    fireEvent.keyDown(question, { key: "Enter" });
    fireEvent.click(askButton);
    await settle();
    expect(ask).not.toHaveBeenCalled();
    setNow(link("online"));
    expect(question.value, "kept for when he's back").toBe("good evening");
    fireEvent.keyDown(question, { key: "Enter" });
    await settle();
    expect(ask).toHaveBeenCalledWith("good evening");
  });

  it("asks once at a time", async () => {
    let answer: (ok: boolean) => void = () => {};
    const ask = vi.fn(() => new Promise<boolean>((r) => (answer = r)));
    const { question, askButton } = mount({ ask });
    fireEvent.input(question(), { target: { value: "good evening" } });
    fireEvent.click(askButton());
    fireEvent.keyDown(question(), { key: "Enter" });
    expect(waits(askButton())).toBe(true);
    answer(true);
    await settle();
    expect(ask).toHaveBeenCalledOnce();
  });

  /** Plan 22, R35: seen to be right first, then saved by Connect or Enter. */
  it("keeps a pasted token to itself until Connect or Enter, and says so", async () => {
    const { token, button, props, view } = mount({ tokenPresent: false });
    const row = () => token().closest(".row")!.querySelector(".row-desc")!;
    expect(row()).toHaveTextContent(/^It lets this desk in/);
    fireEvent.input(token(), { target: { value: "  " } });
    expect(row()).toHaveTextContent(/^It lets this desk in/);
    fireEvent.input(token(), { target: { value: "t0k-pasted" } });
    expect(row()).toHaveTextContent(/^Not saved yet: press Connect, or Enter/);
    // The button says so too, to whoever comes to it.
    expect(button()).toHaveAccessibleDescription(/Not saved yet/);
    fireEvent.blur(token());
    fireEvent.blur(token(), { relatedTarget: button() });
    fireEvent.blur(button(), { relatedTarget: null });
    await settle();
    expect(props.saveToken).not.toHaveBeenCalled();
    expect(token().value).toBe("t0k-pasted");
    fireEvent.click(view.getByRole("button", { name: "Show what's typed" }));
    expect(token().type).toBe("text");
    fireEvent.keyDown(token(), { key: "Enter" });
    await settle();
    expect(props.saveToken).toHaveBeenCalledWith("t0k-pasted");
    expect([token().value, token().type]).toEqual(["", "password"]);
    expect(row()).toHaveTextContent(/^It lets this desk in/);
  });

  /** The first run's steps take the field away: they save it first. */
  it("says how to save what is pasted, once for all who ask, and that there is none", async () => {
    let done: (ok: boolean) => void = () => {};
    const saveToken = vi.fn(() => new Promise<boolean>((r) => { done = r; }));
    let how: (() => Promise<boolean>) | null = null;
    const { token, button, view } = mount({ tokenPresent: false, saveToken, unsaved: (save) => (how = save) });
    expect(how).toBeNull();
    fireEvent.input(token(), { target: { value: " " } });
    expect(how).toBeNull();
    fireEvent.input(token(), { target: { value: "t0k-pasted" } });
    fireEvent.click(button());
    const [one, two] = [how!(), how!()] as Promise<boolean>[];
    done(true);
    expect(await Promise.all([one, two])).toEqual([true, true]);
    expect(saveToken).toHaveBeenCalledTimes(1);
    expect(how).toBeNull();
    fireEvent.input(token(), { target: { value: "another" } });
    const again = how!() as Promise<boolean>;
    done(false);
    expect(await again).toBe(false);
    expect(saveToken).toHaveBeenLastCalledWith("another");
    fireEvent.input(token(), { target: { value: "a third" } });
    expect(how).not.toBeNull();
    view.unmount();
    expect(how).toBeNull();
  });

  /** Once, so a refusal stays said and nothing reconnects after it. */
  it("a press on Connect saves a pasted token once, and a refusal stays", async () => {
    const saveToken = vi.fn(async () => false);
    const { token, button, props } = mount({ tokenPresent: true, saveToken });
    fireEvent.input(token(), { target: { value: "abc 123" } });
    fireEvent.click(button());
    await settle();
    expect(saveToken).toHaveBeenCalledTimes(1);
    expect(props.reconnect).not.toHaveBeenCalled();
  });

  /** Busy, not disabled, while it saves: a disabled button under the focus
   * drops it to the page. A second press meanwhile does nothing. */
  it("Connect stays where the focus can be while it saves, and saves once", async () => {
    let done: (ok: boolean) => void = () => {};
    const saveToken = vi.fn(() => new Promise<boolean>((r) => { done = r; }));
    const { token, button } = mount({ tokenPresent: false, saveToken });
    fireEvent.input(token(), { target: { value: "t0k-pasted" } });
    fireEvent.click(button());
    expect(waits(button())).toBe(false);
    expect(button()).toHaveAttribute("aria-busy", "true");
    fireEvent.click(button());
    done(true);
    await settle();
    expect(saveToken).toHaveBeenCalledTimes(1);
    expect(button()).not.toHaveAttribute("aria-busy");
  });

  /** Refused with no token saved, Connect has nothing left to do: the
   * focus it had goes to the emptied field, not to the page. */
  it("a refused token pressed from Connect gives the focus back to the field", async () => {
    const saveToken = vi.fn(async () => false);
    const { token, button } = mount({ tokenPresent: false, saveToken });
    fireEvent.input(token(), { target: { value: "abc 123" } });
    button().focus();
    fireEvent.click(button());
    await settle();
    expect(saveToken).toHaveBeenCalledTimes(1);
    expect(waits(button())).toBe(true);
    expect(document.activeElement).toBe(token());
    // Taken, the button stays where the focus is, as Reconnect.
    const ok = mount({ tokenPresent: true, saveToken: vi.fn(async () => true) });
    fireEvent.input(ok.token(), { target: { value: "t0k-pasted" } });
    ok.button().focus();
    fireEvent.click(ok.button());
    await settle();
    expect(document.activeElement).toBe(ok.button());
  });

  /** D32: Ask stays, and says the prompt's key for anywhere else, by its
   * keycap's name; with no key held, it says nothing of one. */
  it("names the prompt's key for anywhere else", () => {
    const { view } = mount({ promptKey: "Ctrl+Alt+F" });
    expect(view.getByText("Type something to ask him: his answer shows over his head. Anywhere else, press Ctrl+Alt+F.")).toBeInTheDocument();
    view.unmount();
    const win = mount({ promptKey: "Ctrl+Super+F", link: link("offline") });
    expect(win.view.getByText(/^Once he's connected, you can try him from here\. Anywhere else, press Ctrl\+Win\+F\.$/))
      .toBeInTheDocument();
    win.view.unmount();
    const none = mount({ promptKey: null });
    expect(none.view.getByText("Type something to ask him: his answer shows over his head.")).toBeInTheDocument();
    expect(none.view.queryByText(/Anywhere else/)).toBeNull();
  });

  /** Plan 19, I3: a Fritz who came with a brain offers to run it. */
  describe("where his brain runs", () => {
    const host = (name: keyof typeof fixture.brainHostSamples): BrainHost => parseBrainHost(fixture.brainHostSamples[name])!;
    const choice = (view: ReturnType<typeof mount>["view"], name: string) => view.getByRole("radio", { name });

    it("isn't asked of a Fritz with no brain to run, nor before the shell has said", () => {
      for (const none of [undefined, null, host("none")]) {
        const { view, address } = mount({ host: none });
        expect(view.queryByRole("radiogroup")).toBeNull();
        expect(address()).toBeInTheDocument();
        view.unmount();
      }
    });

    it("is the owner's choice, and run by Fritz there is no address or token to give", () => {
      const setHosted = vi.fn();
      const mine = mount({ host: { ...host("running"), hosted: false, state: "off", url: null }, setHosted });
      expect(choice(mine.view, "One I run myself")).toHaveAttribute("aria-checked", "true");
      expect(mine.address()).toBeInTheDocument();
      expect(mine.view.queryByRole("button", { name: "Restart" })).toBeNull();
      fireEvent.click(choice(mine.view, "Here, run by Fritz"));
      expect(setHosted.mock.calls).toEqual([[true]]);
      mine.view.unmount();
      const his = mount({ host: host("running"), setHosted });
      expect(choice(his.view, "Here, run by Fritz")).toHaveAttribute("aria-checked", "true");
      expect(his.view.queryByLabelText("His brain's address")).toBeNull();
      expect(his.view.queryByLabelText("His brain's access code")).toBeNull();
      expect(his.view.getByText("Connected")).toBeInTheDocument();
      // Stopping his brain is asked first (plan 22, R8): Keep it, or Esc,
      // leaves him run by Fritz, the focus back on the choice.
      fireEvent.click(choice(his.view, "One I run myself"));
      expect(setHosted.mock.calls).toEqual([[true]]);
      const asked = his.view.getByRole("group", { name: "Leave his brain to you?" });
      expect(asked).toHaveAccessibleDescription(/stops, and his Discord bot with it/);
      expect(document.activeElement).toBe(his.view.getByRole("button", { name: "Keep it" }));
      fireEvent.click(his.view.getByRole("button", { name: "Keep it" }));
      expect(his.view.queryByRole("group", { name: "Leave his brain to you?" })).toBeNull();
      expect(document.activeElement).toBe(choice(his.view, "Here, run by Fritz"));
      fireEvent.keyDown(choice(his.view, "Here, run by Fritz"), { key: "ArrowRight" });
      expect(setHosted.mock.calls).toEqual([[true]]);
      fireEvent.keyDown(his.view.getByRole("button", { name: "Keep it" }), { key: "Escape" });
      expect(his.view.queryByRole("group", { name: "Leave his brain to you?" })).toBeNull();
      expect(document.activeElement).toBe(choice(his.view, "Here, run by Fritz"));
      expect(setHosted.mock.calls).toEqual([[true]]);
      // Switch does it, the focus back on the choice.
      fireEvent.click(choice(his.view, "One I run myself"));
      fireEvent.click(his.view.getByRole("button", { name: "Switch" }));
      expect(setHosted.mock.calls).toEqual([[true], [false]]);
      expect(his.view.queryByRole("group", { name: "Leave his brain to you?" })).toBeNull();
      expect(document.activeElement).toBe(choice(his.view, "Here, run by Fritz"));
    });

    it("asked while Fritz ran it, isn't asked again once it was the owner's since", () => {
      const [now, setNow] = createSignal<BrainHost>(host("running"));
      const view = render(() => (
        <Brain url={URL} link={link("online")} avatar={SHOWN} tokenPresent setUrl={vi.fn()} saveToken={vi.fn()}
          reconnect={vi.fn()} ask={vi.fn()} host={now()} setHosted={vi.fn()} />
      ));
      fireEvent.click(view.getByRole("radio", { name: "One I run myself" }));
      expect(view.getByRole("group", { name: "Leave his brain to you?" })).toBeInTheDocument();
      setNow({ ...host("running"), hosted: false, state: "off", url: null });
      setNow(host("running"));
      expect(view.queryByRole("group", { name: "Leave his brain to you?" })).toBeNull();
    });

    it("says how the brain Fritz runs stands, and offers its log and a restart", () => {
      const restart = vi.fn();
      const openLog = vi.fn();
      const { view } = mount({ host: host("failed"), link: link("offline"), restart, openLog });
      expect(view.getByText("His brain isn't running")).toBeInTheDocument();
      expect(view.getByText("Discord refused his bot's token.")).toBeInTheDocument();
      expect(view.container.querySelector(".dot.tone-bad")).not.toBeNull();
      expect(view.getByLabelText("The last his brain printed")).toHaveTextContent("Improper token");
      fireEvent.click(view.getByRole("button", { name: "Restart" }));
      expect(restart).toHaveBeenCalledTimes(1);
      fireEvent.click(view.getByRole("button", { name: "Open his log" }));
      expect(openLog).toHaveBeenCalledTimes(1);
    });

    it("doesn't restart one that is starting or stopping", () => {
      for (const [state, may] of [
        ["off", false], ["starting", false], ["stopping", false], ["running", true], ["waiting", true], ["failed", true],
      ] as const) {
        const restart = vi.fn();
        const { view } = mount({ host: { ...host("waiting"), state }, restart });
        const button = view.getByRole("button", { name: "Restart" });
        expect(button.getAttribute("aria-disabled"), state).toBe(may ? null : "true");
        fireEvent.click(button);
        expect(restart, state).toHaveBeenCalledTimes(may ? 1 : 0);
        expect(view.queryByLabelText("The last his brain printed"), state).toBeNull();
        view.unmount();
      }
    });
  });

  it("waits for the settings before the address can be changed", () => {
    const { address, view } = mount({ url: null, tokenPresent: null, link: null });
    expect(address()).toBeDisabled();
    expect(view.getByText("Asking how he's connected…")).toBeInTheDocument();
    expect(view.queryByText("On-device")).toBeNull();
  });
});
