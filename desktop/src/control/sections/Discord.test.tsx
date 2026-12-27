import { afterEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import { parseStatus } from "../../avatar/status";
import type { LinkStatus } from "../../shared/companion";
import { parseBrainHost } from "../api";
import type { Bot, SetupStatus } from "../setup";
import { fakeSetup, STATUS } from "../setupFake";
import type { BrainProps } from "./Brain";
import { Discord } from "./Discord";
import { NOW, press } from "../press";
import { waits } from "../waits";

const NICK = "223456789012345678";
const OTHER = "323456789012345678";
const BOT: Bot = { bot: "Fritz", applicationId: "123456789012345678", owner: { id: NICK, name: "Nick" }, public: false };
const NO: SetupStatus = { ...STATUS, token: "no", bot: null, owner: null };
const YES: SetupStatus = { ...STATUS, token: "yes", bot: BOT, owner: NICK };
const settle = () => new Promise((r) => setTimeout(r, 0));

function mount(status: SetupStatus | null = NO, host: unknown = fixture.brainHostSamples.running) {
  const setup = fakeSetup({ status });
  const brain: BrainProps = {
    url: "ws://127.0.0.1:8001/companion",
    link: fixture.companionStatusSamples.online as LinkStatus,
    avatar: parseStatus(fixture.statusSamples.arranging),
    tokenPresent: true,
    host: parseBrainHost(host),
    setUrl: vi.fn(async () => true),
    saveToken: vi.fn(async () => true),
    reconnect: vi.fn(),
    ask: vi.fn(async () => true),
    restart: vi.fn(),
  };
  const view = render(() => <Discord setup={setup.store} brain={brain} />);
  const button = (name: string) => view.getByRole("button", { name }) as HTMLButtonElement;
  const token = () => view.getByLabelText("His bot's token") as HTMLInputElement;
  const number = () => view.getByRole("textbox", { name: "Your number on Discord" }) as HTMLInputElement;
  const paste = async (value: string, said?: Bot) => {
    if (said) setup.store.check.mockResolvedValueOnce({ bot: said });
    fireEvent.input(token(), { target: { value } });
    fireEvent.click(button("Check"));
    await settle();
  };
  return { view, brain, ...setup, button, token, number, paste };
}

afterEach(() => vi.restoreAllMocks());

describe("the step his bot is made at", () => {
  it("opens Discord's page, and checks nothing by itself", async () => {
    const { store, button, token, view } = mount();
    await settle();
    expect(store.read).toHaveBeenCalledTimes(1);
    expect(store.check).not.toHaveBeenCalled();
    expect(view.getByRole("list", { name: "What to do there" }).children).toHaveLength(2);
    fireEvent.click(button("Open"));
    expect(store.open).toHaveBeenCalledWith("discordApplications");
    await settle();
    // A secret: not shown, not remembered by the browser.
    expect(token().type).toBe("password");
    expect(token().autocomplete).toBe("off");
    expect(waits(button("Check"))).toBe(true);
    fireEvent.input(token(), { target: { value: "  " } });
    expect(waits(button("Check"))).toBe(true);
    fireEvent.keyDown(token(), { key: "Enter" });
    expect(store.check).not.toHaveBeenCalled();
    fireEvent.input(token(), { target: { value: "a-token" } });
    fireEvent.keyDown(token(), { key: "v", ctrlKey: true });
    expect(store.check).not.toHaveBeenCalled();
    fireEvent.keyDown(token(), { key: "Enter" });
    expect(store.check).toHaveBeenCalledWith("a-token");
  });

  it("keeps it for the owner Discord names, once they say it is them", async () => {
    const { store, setStatus, button, token, paste, view } = mount();
    await paste("a-token", BOT);
    expect(store.check).toHaveBeenCalledWith("a-token");
    expect(view.getByRole("group", { name: "Fritz is Nick's. Is that you?" })).toContainElement(button("No"));
    // On the answer that changes nothing: an Enter too many doesn't say yes.
    expect(document.activeElement).toBe(button("No"));
    expect(store.keep).not.toHaveBeenCalled();
    expect(token().value).toBe("a-token");
    store.keep.mockImplementationOnce(async () => {
      setStatus(YES);
      return null;
    });
    fireEvent.click(button("Yes, that's me"));
    await settle();
    expect(store.keep).toHaveBeenCalledWith(null);
    expect(view.queryByLabelText("His bot's token")).toBeNull();
    expect(document.activeElement).toBe(button("Invite him"));
    expect(view.getByText(/^Nick\. He knows you/)).toBeInTheDocument();
    // Gone from the page: forgotten, its field is empty.
    setStatus(NO);
    expect(token().value).toBe("");
  });

  it("asks about a number typed by hand once more before it keeps it", async () => {
    const { store, button, number, paste, view } = mount();
    await paste("a-token", BOT);
    fireEvent.click(button("No"));
    expect(document.activeElement).toBe(number());
    fireEvent.input(number(), { target: { value: "nick" } });
    expect(waits(button("Go on"))).toBe(true);
    fireEvent.keyDown(number(), { key: "Enter" });
    expect(view.queryByRole("button", { name: "Yes, that's me" })).toBeNull();
    fireEvent.input(number(), { target: { value: ` ${OTHER} ` } });
    fireEvent.keyDown(number(), { key: "Enter" });
    expect(store.keep).not.toHaveBeenCalled();
    expect(view.getByRole("group", { name: `Are you ${OTHER}?` })).toBeInTheDocument();
    expect(view.getByText(/What he learned of you at this desk goes to that account/)).toBeInTheDocument();
    expect(document.activeElement).toBe(button("Change it"));
    fireEvent.click(button("Change it"));
    expect(document.activeElement).toBe(number());
    expect(number().value).toBe(` ${OTHER} `);
    fireEvent.click(button("Go on"));
    fireEvent.click(button("Yes, that's me"));
    expect(store.keep).toHaveBeenCalledTimes(1);
    expect(store.keep).toHaveBeenCalledWith(OTHER);
  });

  it("doesn't take a double-click on Go on for the second look", async () => {
    const { store, button, number, paste } = mount();
    await paste("a-token", BOT);
    fireEvent.click(button("No"));
    fireEvent.input(number(), { target: { value: OTHER } });
    vi.spyOn(performance, "now").mockReturnValue(NOW);
    press(button("Go on"), 1, 0);
    press(button("Yes, that's me"), 2, 90);
    press(button("Yes, that's me"), 1, 90);
    expect(store.keep).not.toHaveBeenCalled();
    press(button("Yes, that's me"), 1, 900);
    expect(store.keep).toHaveBeenCalledTimes(1);
    expect(store.keep).toHaveBeenCalledWith(OTHER);
  });

  it("says that what he learned stays behind when the desk was somebody's before", async () => {
    const { button, number, paste, view } = mount({ ...NO, owner: OTHER });
    await paste("a-token", BOT);
    expect(view.getByText(new RegExp(`stays with the account before it, ${OTHER}`))).toBeInTheDocument();
    fireEvent.click(button("No"));
    fireEvent.input(number(), { target: { value: NICK } });
    fireEvent.click(button("Go on"));
    expect(view.getByText(new RegExp(`stays with the account before it, ${OTHER}`))).toBeInTheDocument();
    expect(view.queryByText(/goes to that account/)).toBeNull();
  });

  it("asks for the number when Discord names nobody, as for some teams' bots", async () => {
    const { number, paste, view } = mount();
    await paste("a-token", { ...BOT, owner: null });
    expect(document.activeElement).toBe(number());
    expect(view.queryByRole("button", { name: "Yes, that's me" })).toBeNull();
  });

  it("says that it is asking, and is on the answer once it has one", async () => {
    const { store, button, token, view } = mount();
    store.check.mockResolvedValueOnce({ bot: BOT });
    fireEvent.input(token(), { target: { value: "a-token" } });
    button("Check").focus();
    fireEvent.click(button("Check"));
    expect(document.activeElement).toBe(button("Check"));
    expect(view.getByText("Asking Discord about it…")).toBeInTheDocument();
    await settle();
    expect(view.queryByText("Asking Discord about it…")).toBeNull();
    expect(document.activeElement).toBe(button("No"));
  });

  it("says why a token is no good, and forgets that with another", async () => {
    const { token, paste, view } = mount();
    await paste("bad");
    expect(view.getByRole("alert")).toHaveTextContent("No.");
    expect(document.activeElement).toBe(token());
    expect(token().value).toBe("bad");
    fireEvent.input(token(), { target: { value: "bad2" } });
    expect(view.queryByRole("alert")).toBeNull();
  });

  it("forgets the bot it checked once the field says another", async () => {
    const { store, button, token, paste, view } = mount();
    await paste("a-token", BOT);
    fireEvent.input(token(), { target: { value: "b-token" } });
    expect(view.queryByRole("button", { name: "Yes, that's me" })).toBeNull();
    // Nor is an answer about the one before taken for it.
    let answer: (v: { bot: Bot }) => void = () => {};
    store.check.mockImplementationOnce(() => new Promise((r) => (answer = r)));
    fireEvent.click(button("Check"));
    expect(button("Check")).toHaveAttribute("aria-busy", "true");
    fireEvent.click(button("Check"));
    expect(store.check).toHaveBeenCalledTimes(2);
    fireEvent.input(token(), { target: { value: "c-token" } });
    answer({ bot: BOT });
    await settle();
    expect(view.queryByRole("button", { name: "Yes, that's me" })).toBeNull();
    expect(button("Check")).not.toHaveAttribute("aria-busy");
    expect(store.check).toHaveBeenCalledTimes(2);
  });

  it("asks about the one in the field, if Check was pressed for it meanwhile", async () => {
    const { store, token, paste, view } = mount();
    let answer: (v: { bot: Bot }) => void = () => {};
    store.check.mockImplementationOnce(() => new Promise((r) => (answer = r)));
    await paste("b-token");
    store.check.mockResolvedValueOnce({ bot: { ...BOT, bot: "Right" } });
    await paste("c-token");
    expect(store.check).toHaveBeenCalledTimes(1);
    answer({ bot: { ...BOT, bot: "Wrong" } });
    await settle();
    expect(store.check.mock.calls).toEqual([["b-token"], ["c-token"]]);
    expect(view.getByRole("group", { name: "Right is Nick's. Is that you?" })).toBeInTheDocument();
    // Pressed for one that is there no more, it is nobody's.
    store.check.mockImplementationOnce(() => new Promise((r) => (answer = r)));
    await paste("d-token");
    await paste("e-token");
    fireEvent.input(token(), { target: { value: "e-tok" } });
    answer({ bot: BOT });
    await settle();
    expect(store.check).toHaveBeenCalledTimes(3);
    // Nor later on, when it is typed again and not pressed for.
    store.check.mockImplementationOnce(() => new Promise((r) => (answer = r)));
    await paste("f-token");
    fireEvent.input(token(), { target: { value: "e-token" } });
    answer({ bot: BOT });
    await settle();
    expect(store.check).toHaveBeenCalledTimes(4);
    // Pressed twice for the same one, it is asked about once.
    store.check.mockImplementationOnce(() => new Promise((r) => (answer = r)));
    await paste("g-token");
    await paste("g-token");
    answer({ bot: BOT });
    await settle();
    expect(store.check).toHaveBeenCalledTimes(5);
  });

  it("takes back what it said of a bot that Discord doesn't know any more", async () => {
    const { button, token, paste, view } = mount();
    await paste("a-token", BOT);
    expect(button("Yes, that's me")).toBeInTheDocument();
    fireEvent.click(button("Check"));
    await settle();
    expect(view.getByRole("alert")).toHaveTextContent("No.");
    expect(view.queryByRole("button", { name: "Yes, that's me" })).toBeNull();
    expect(document.activeElement).toBe(token());
  });

  it("says when Discord's page didn't open, until it does", async () => {
    const { store, button, view } = mount();
    store.open.mockResolvedValueOnce("Windows has no browser.");
    fireEvent.click(button("Open"));
    await settle();
    expect(view.getByRole("alert")).toHaveTextContent("Windows has no browser.");
    fireEvent.click(button("Open"));
    await settle();
    expect(view.queryByRole("alert")).toBeNull();
  });

  it("says when the page didn't open though a bot was checked, and forgets a number that wasn't kept with another", async () => {
    const { store, button, paste, view } = mount();
    await paste("a-token", { ...BOT, owner: null });
    store.open.mockResolvedValueOnce("Windows has no browser.");
    fireEvent.click(button("Open"));
    await settle();
    expect(view.getByRole("alert").closest(".row")).toBe(button("Open").closest(".row"));
    fireEvent.click(button("Open"));
    await settle();
    fireEvent.input(view.getByRole("textbox", { name: "Your number on Discord" }), { target: { value: "123456789012345678" } });
    fireEvent.click(button("Go on"));
    store.keep.mockResolvedValueOnce("Windows wouldn't seal it.");
    fireEvent.click(button("Yes, that's me"));
    await settle();
    expect(view.getByRole("alert")).toHaveTextContent("Windows wouldn't seal it.");
    fireEvent.click(button("Change it"));
    fireEvent.click(button("Go on"));
    expect(button("Yes, that's me")).toBeInTheDocument();
    expect(view.queryByRole("alert")).toBeNull();
  });

  it("says why it wasn't kept, with everything still there", async () => {
    const { store, button, token, paste, view } = mount();
    await paste("a-token", BOT);
    store.keep.mockResolvedValueOnce("Windows wouldn't seal it.");
    fireEvent.click(button("Yes, that's me"));
    await settle();
    expect(view.getByRole("alert")).toHaveTextContent("Windows wouldn't seal it.");
    expect(token().value).toBe("a-token");
    expect(button("Yes, that's me")).toBeInTheDocument();
  });

  it("asks for it again when Windows can't open the one he had", () => {
    const { token, view } = mount({ ...NO, token: "unreadable" });
    expect(view.getByRole("alert")).toHaveTextContent(/has to be pasted again/);
    expect(token()).toBeInTheDocument();
  });

  it("says when it can't tell how he is set up, and offers nothing before it can", () => {
    const { setUnread, view } = mount(null);
    expect(view.container).toBeEmptyDOMElement();
    setUnread("His settings can't be read.");
    expect(view.getByRole("alert")).toHaveTextContent("His settings can't be read.");
  });
});

describe("the step, once he has a bot", () => {
  it("asks Discord whose it is when it isn't known, and invites him only then", async () => {
    const { store, setStatus, button, view } = mount({ ...YES, bot: null });
    store.read.mockImplementation(async () => void setStatus(YES));
    let answer: (v: { bot: Bot }) => void = () => {};
    store.check.mockImplementationOnce(() => new Promise((r) => (answer = r)));
    await settle();
    expect(store.check).toHaveBeenCalledWith(null);
    expect(view.getByText("Asking Discord which…")).toBeInTheDocument();
    expect(button("Invite him")).toHaveAttribute("aria-disabled", "true");
    expect(button("Invite him")).toHaveAccessibleDescription(/^Add him to a server Once Discord has said which bot is his\./);
    fireEvent.click(button("Invite him"));
    expect(store.open).not.toHaveBeenCalled();
    answer({ bot: BOT });
    await settle();
    expect(view.getByText("Fritz is his bot")).toBeInTheDocument();
    expect(button("Invite him")).not.toHaveAttribute("aria-disabled");
    expect(view.getByText(/^Discord asks you which\./)).toBeInTheDocument();
    fireEvent.click(button("Invite him"));
    expect(store.open).toHaveBeenCalledWith("discordInvite");
  });

  it("says on its own row when the page to invite him from didn't open", async () => {
    const { store, button, view } = mount(YES);
    await settle();
    store.open.mockResolvedValueOnce("Windows has no browser.");
    fireEvent.click(button("Invite him"));
    await settle();
    expect(view.getByRole("alert")).toHaveTextContent("Windows has no browser.");
    expect(view.getByRole("alert").closest(".row")).toBe(button("Invite him").closest(".row"));
  });

  it("doesn't ask again when it is known", async () => {
    const { store } = mount(YES);
    await settle();
    expect(store.check).not.toHaveBeenCalled();
  });

  it("says when Discord refuses it since, and checks again", async () => {
    const { store, setStatus, button, view } = mount({ ...YES, bot: null });
    await settle();
    expect(view.getByRole("alert")).toHaveTextContent("No.");
    // Whose it is isn't known, so nor is whom to invite.
    fireEvent.click(button("Invite him"));
    expect(store.open).not.toHaveBeenCalled();
    // What was said of his is nothing to do with another.
    fireEvent.click(button("Use another"));
    expect(view.queryByRole("alert")).toBeNull();
    store.check.mockClear();
    fireEvent.click(button("Keep his bot"));
    await settle();
    store.check.mockClear();
    // Refused again: it stays, and so does the focus.
    button("Check again").focus();
    fireEvent.click(button("Check again"));
    await settle();
    expect(store.check).toHaveBeenCalledTimes(1);
    expect(view.getByRole("alert")).toHaveTextContent("No.");
    expect(document.activeElement).toBe(button("Check again"));
    // And once more, his bot known by now: it isn't lost with the button.
    setStatus(YES);
    fireEvent.click(button("Check again"));
    await settle();
    expect(view.getByRole("alert")).toHaveTextContent("No.");
    expect(button("Check again")).toBeInTheDocument();
    expect(document.activeElement).toBe(button("Invite him"));
    store.check.mockResolvedValueOnce({ bot: BOT });
    fireEvent.click(button("Check again"));
    await settle();
    expect(view.queryByRole("alert")).toBeNull();
    expect(view.queryByRole("button", { name: "Check again" })).toBeNull();
    expect(document.activeElement).toBe(button("Invite him"));
  });

  it("says that anyone can add him while his bot is public, and stops once it isn't", async () => {
    const { store, setStatus, button, view } = mount({ ...YES, bot: { ...BOT, public: true } });
    await settle();
    const row = () => view.queryByText("Anyone can add him to a server");
    expect(row()).toBeInTheDocument();
    expect(view.queryByRole("alert")).toBeNull();
    fireEvent.click(button("Open"));
    expect(store.open).toHaveBeenCalledWith("discordApplications");
    // Still public: it stays, and so does the focus.
    store.check.mockResolvedValue({ bot: { ...BOT, public: true } });
    button("Check again").focus();
    fireEvent.click(button("Check again"));
    await settle();
    expect(store.check).toHaveBeenLastCalledWith(null);
    expect(document.activeElement).toBe(button("Check again"));
    store.check.mockImplementationOnce(async () => (setStatus(YES), { bot: BOT }));
    fireEvent.click(button("Check again"));
    await settle();
    expect(row()).toBeNull();
    expect(document.activeElement).toBe(button("Invite him"));
  });

  it("gives way to what Discord says when it is asked again", async () => {
    const { store, button, view } = mount({ ...YES, bot: { ...BOT, public: true } });
    await settle();
    store.check.mockResolvedValueOnce({ failed: { why: "refused", say: "Refused." } });
    fireEvent.click(button("Check again"));
    await settle();
    expect(view.queryByText("Anyone can add him to a server")).toBeNull();
    expect(view.getByRole("alert")).toHaveTextContent("Refused.");
    expect(document.activeElement).toBe(button("Invite him"));
  });

  it("takes another token, or leaves it as it was", async () => {
    const { store, button, token, paste, view } = mount(YES);
    await settle();
    expect(view.queryByRole("button", { name: "Keep his bot" })).toBeNull();
    fireEvent.click(button("Use another"));
    expect(document.activeElement).toBe(token());
    await paste("b-token", { ...BOT, bot: "Impostor" });
    expect(view.getByRole("group", { name: "Impostor is Nick's. Is that you?" })).toBeInTheDocument();
    store.check.mockResolvedValueOnce({ bot: BOT });
    fireEvent.click(button("Keep his bot"));
    // The shell would invite the bot checked last: his is checked again first.
    expect(store.check).toHaveBeenLastCalledWith(null);
    fireEvent.click(button("Invite him"));
    expect(store.open).not.toHaveBeenCalled();
    await settle();
    expect(store.keep).not.toHaveBeenCalled();
    fireEvent.click(button("Use another"));
    expect(token().value).toBe("");
    expect(view.queryByRole("button", { name: "Yes, that's me" })).toBeNull();
    await paste("c-token", BOT);
    fireEvent.click(button("Yes, that's me"));
    await settle();
    expect(button("Invite him")).toBeInTheDocument();
  });

  it("forgets it once asked again, and says if it can't", async () => {
    const { store, setStatus, button, token, view } = mount(YES);
    await settle();
    expect(view.getByText(/until you press Reset Token/)).toBeInTheDocument();
    // On a row of its own, away from Use another, and asked first (plan
    // 22, R8): Keep it, or Esc, forgets nothing.
    expect(button("Forget it").closest(".row")).not.toBe(button("Use another").closest(".row"));
    fireEvent.click(button("Forget it"));
    const asked = () => view.queryByRole("group", { name: /^Forget .+\?$/ });
    expect(asked()).toHaveAccessibleDescription(/He leaves Discord at once/);
    expect(document.activeElement).toBe(button("Keep it"));
    fireEvent.click(button("Keep it"));
    expect(asked()).toBeNull();
    expect(document.activeElement).toBe(button("Forget it"));
    fireEvent.click(button("Forget it"));
    fireEvent.keyDown(button("Keep it"), { key: "Escape" });
    expect(asked()).toBeNull();
    expect(store.forget).not.toHaveBeenCalled();
    store.forget.mockResolvedValueOnce("It can't be deleted.");
    fireEvent.click(button("Forget it"));
    fireEvent.click(button("Forget it"));
    // The focus on Forget meanwhile, and after, as it can't be.
    expect(document.activeElement).toBe(button("Forget it"));
    await settle();
    expect(view.getByRole("alert")).toHaveTextContent("It can't be deleted.");
    expect(view.getByRole("alert").closest(".row")).toBe(button("Forget it").closest(".row"));
    expect(document.activeElement).toBe(button("Forget it"));
    // Asked of the bot he had, it isn't asked again after Use another.
    fireEvent.click(button("Forget it"));
    fireEvent.click(button("Use another"));
    fireEvent.click(button("Keep his bot"));
    await settle();
    expect(asked()).toBeNull();
    expect(button("Forget it")).toBeInTheDocument();
    store.forget.mockImplementationOnce(async () => {
      setStatus(NO);
      return null;
    });
    fireEvent.click(button("Forget it"));
    fireEvent.click(button("Forget it"));
    await settle();
    expect(document.activeElement).toBe(token());
  });

  it("shows how his brain stands, as it starts again with the token", () => {
    const { brain, button, view } = mount(YES, fixture.brainHostSamples.failed);
    expect(view.getByText("His brain isn't running")).toBeInTheDocument();
    fireEvent.click(button("Restart"));
    expect(brain.restart).toHaveBeenCalledTimes(1);
  });
});
