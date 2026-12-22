import { describe, expect, it, vi } from "vitest";
import { createSignal } from "solid-js";
import { fireEvent, render } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import type { LinkStatus } from "../../shared/companion";
import { GW2_KEY_MAX } from "../../shared/protocol";
import type { Gw2Answer } from "../api";
import { Gw2Rows, Gw2Step, GW2_KEY_SHAPE, looksLikeAKey, type Gw2Props, type Gw2Result } from "./Gw2";
import { waits } from "../waits";

const HERE = "ws://127.0.0.1:8001/companion";
const KEY = "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9";
const NONE: Gw2Answer = { text: "I hold no Guild Wars 2 key of yours. Settings › About you gives me one.", enabled: true, held: false };
const HELD: Gw2Answer = {
  text: "Your key for Example.1234, ending in E8F9, registered 2026-12-12. It allows account and wallet.\nOnly deleting it at account.arena.net/applications revokes it.",
  enabled: true,
  held: true,
};
const OFF: Gw2Answer = { text: "Guild Wars 2 is off on my side (GW2_ENABLED), so I keep no key here.", enabled: false, held: null };
const link = (name: keyof typeof fixture.companionStatusSamples): LinkStatus =>
  fixture.companionStatusSamples[name] as LinkStatus;
const settle = () => new Promise((r) => setTimeout(r, 0));

function mount(more: Partial<Gw2Props> = {}, answer: Gw2Result = { ok: NONE }) {
  const ask = vi.fn(async (..._a: Parameters<Gw2Props["ask"]>) => answer);
  const props: Gw2Props = { url: HERE, link: link("online"), ask, ...more };
  const view = render(() => <Gw2Rows {...props} />);
  const field = () => view.getByLabelText("Your Guild Wars 2 API key") as HTMLInputElement;
  const button = (name: string) => view.getByRole("button", { name }) as HTMLButtonElement;
  return { view, props, ask: (more.ask as typeof ask | undefined) ?? ask, field, button };
}

describe("a key's shape", () => {
  it("is the brain's: 8-4-4-4-20-4-4-4-12 hex digits, a paste's white space aside", () => {
    expect(looksLikeAKey(KEY)).toBe(true);
    expect(looksLikeAKey(KEY.toLowerCase())).toBe(true);
    expect(looksLikeAKey(` ${KEY}\n`)).toBe(true);
    expect(looksLikeAKey(KEY.replace(/-/g, "- "))).toBe(true);
    for (const bad of ["", KEY.slice(1), `${KEY}0`, KEY.replace("0A1B", "0G1B"), KEY.replace(/-/g, ""), KEY.slice(0, 36)]) {
      expect(looksLikeAKey(bad), bad).toBe(false);
    }
    expect(looksLikeAKey(KEY + " ".repeat(GW2_KEY_MAX - KEY.length))).toBe(true);
    expect(looksLikeAKey(KEY + " ".repeat(GW2_KEY_MAX - KEY.length + 1)), "past the protocol's bound").toBe(false);
    expect(GW2_KEY_SHAPE.source.match(/\{\d+\}/g)).toEqual(["{8}", "{4}", "{4}", "{4}", "{20}", "{4}", "{4}", "{4}", "{12}"]);
  });
});

describe("the Guild Wars 2 rows in Settings › About you", () => {
  it("asks what he holds once he's connected, and says it, lines and all", async () => {
    const { view, ask } = mount({}, { ok: HELD });
    await settle();
    expect(ask).toHaveBeenCalledWith("status", undefined);
    const desc = view.getByText(/Your key for Example\.1234/);
    expect(desc.textContent).toBe(HELD.text);
  });

  it("asks nothing while he isn't connected, and asks once he is", async () => {
    const [now, setNow] = createSignal<LinkStatus>(link("offline"));
    const ask = vi.fn(async () => ({ ok: NONE }) as Gw2Result);
    const view = render(() => <Gw2Rows url={HERE} link={now()} ask={ask} />);
    await settle();
    expect(ask).not.toHaveBeenCalled();
    expect(view.getByText("Once he's connected, he'll say.")).toBeInTheDocument();
    expect(waits(view.getByRole("button", { name: "Check" }))).toBe(true);
    setNow(link("online"));
    await settle();
    expect(ask).toHaveBeenCalledTimes(1);
    expect(view.getByText(NONE.text)).toBeInTheDocument();
  });

  it("asks again only when he connects again, not on each report while connected", async () => {
    const [now, setNow] = createSignal<LinkStatus>({ ...link("online") });
    const ask = vi.fn(async () => ({ ok: NONE }) as Gw2Result);
    render(() => <Gw2Rows url={HERE} link={now()} ask={ask} />);
    await settle();
    expect(ask).toHaveBeenCalledTimes(1);
    // Settings reads the link afresh on each focus: a new object, still online.
    setNow({ ...link("online") });
    setNow({ ...link("online") });
    await settle();
    expect(ask).toHaveBeenCalledTimes(1);
    setNow({ ...link("offline") });
    setNow({ ...link("online") });
    await settle();
    expect(ask).toHaveBeenCalledTimes(2);
  });

  it("registers a key, and clears the field before the answer comes", async () => {
    let release!: (r: Gw2Result) => void;
    const ask = vi.fn((action: string) => (action === "register" ? new Promise<Gw2Result>((r) => (release = r)) : Promise.resolve({ ok: NONE } as Gw2Result)));
    const { field, button } = mount({ ask });
    await settle();
    expect(waits(button("Register"))).toBe(true);
    fireEvent.input(field(), { target: { value: `  ${KEY} ` } });
    expect(waits(button("Register"))).toBe(false);
    fireEvent.click(button("Register"));
    expect(ask).toHaveBeenLastCalledWith("register", `  ${KEY} `);
    expect(field().value, "cleared at once").toBe("");
    release({ ok: HELD });
    await settle();
    expect(waits(button("Forget"))).toBe(false);
  });

  it("registers on Enter, and clears the field even when refused", async () => {
    const ask = vi.fn(async (action: string) => (action === "register" ? { why: "He isn't connected to his brain just now." } : { ok: NONE }) as Gw2Result);
    const { view, field } = mount({ ask });
    await settle();
    fireEvent.input(field(), { target: { value: KEY } });
    fireEvent.keyDown(field(), { key: "Enter" });
    await settle();
    expect(ask).toHaveBeenLastCalledWith("register", KEY);
    expect(field().value).toBe("");
    // On its own row; what he holds has nothing to do with it.
    const why = view.getByRole("alert");
    expect(why).toHaveTextContent("He isn't connected to his brain just now.");
    expect(why.closest(".row")!.querySelector(".row-title")).toHaveTextContent("Give him a key");
  });

  it("says each refusal on its own row until that is asked again, and what he holds from any answer", async () => {
    const refuse: Record<string, boolean> = { status: true, register: true, forget: true };
    const ask = vi.fn(async (action: string) => (refuse[action] ? { why: `No ${action}.` } : { ok: HELD }) as Gw2Result);
    const { view, field, button } = mount({ ask });
    const said = () => view.queryAllByRole("alert").map((a) => [a.closest(".row")!.querySelector(".row-title")!.textContent, a.textContent]);
    const register = async () => {
      fireEvent.input(field(), { target: { value: KEY } });
      fireEvent.click(button("Register"));
      await settle();
    };
    await settle();
    await register();
    fireEvent.click(button("Forget"));
    fireEvent.click(button("Forget"));
    await settle();
    const [held, key, forget] = [["What he holds", "No status."], ["Give him a key", "No register."], ["Forget it", "No forget."]];
    expect(said()).toEqual([held, key, forget]);
    refuse.register = false;
    await register();
    expect(said()).toEqual([forget]);
  });

  it("never offers to send something that isn't a key", async () => {
    const { field, button, ask } = mount();
    await settle();
    for (const typed of ["hello", KEY.slice(0, 36), `${KEY}0`]) {
      fireEvent.input(field(), { target: { value: typed } });
      expect(waits(button("Register")), typed).toBe(true);
      fireEvent.keyDown(field(), { key: "Enter" });
    }
    expect(ask.mock.calls.filter(([action]) => action === "register")).toEqual([]);
    expect(field().maxLength).toBe(GW2_KEY_MAX);
    expect(field().type).toBe("password");
  });

  it("never offers to send a key across a network in the clear", async () => {
    const { view, field, button } = mount({ url: "ws://192.168.1.20:8001/companion" });
    await settle();
    expect(field().disabled).toBe(true);
    expect(waits(button("Register"))).toBe(true);
    expect(view.getByText(/the link isn't encrypted \(wss:\/\/\), so a key isn't sent from here/)).toBeInTheDocument();
    // Over TLS it may.
    const tls = mount({ url: "wss://brain.example.net/companion" });
    await settle();
    fireEvent.input(tls.field(), { target: { value: KEY } });
    expect(waits(tls.button("Register"))).toBe(false);
  });

  it("won't send a key typed before the link stopped being private", async () => {
    const [url, setUrl] = createSignal<string | null>(HERE);
    const ask = vi.fn(async (..._a: Parameters<Gw2Props["ask"]>) => ({ ok: NONE }) as Gw2Result);
    const view = render(() => <Gw2Rows url={url()} link={link("online")} ask={ask} />);
    await settle();
    const field = view.getByLabelText("Your Guild Wars 2 API key") as HTMLInputElement;
    const register = view.getByRole("button", { name: "Register" }) as HTMLButtonElement;
    fireEvent.input(field, { target: { value: KEY } });
    expect(waits(register)).toBe(false);
    setUrl("ws://192.168.1.20:8001/companion");
    expect(waits(register)).toBe(true);
    expect(field.value, "a disabled field can't be cleared by hand, so it is cleared").toBe("");
    fireEvent.keyDown(field, { key: "Enter" });
    setUrl(HERE);
    expect(field.disabled).toBe(false);
    fireEvent.keyDown(field, { key: "Enter" });
    expect(waits(register), "nothing kept to send").toBe(true);
    expect(ask.mock.calls.filter(([action]) => action === "register")).toEqual([]);
  });

  it("forgets the key, and offers no Forget once he holds none", async () => {
    const ask = vi.fn(async (action: string) => ({ ok: action === "forget" ? { ...NONE, text: "I have deleted your Guild Wars 2 key." } : HELD }) as Gw2Result);
    const { view, button } = mount({ ask });
    await settle();
    expect(waits(button("Forget"))).toBe(false);
    // Asked first (plan 22, R8): Keep it, or Esc, forgets nothing.
    fireEvent.click(button("Forget"));
    expect(view.getByRole("group", { name: "Forget your key?" })).toHaveAccessibleDescription(/can't look at your account/);
    expect(document.activeElement).toBe(button("Keep it"));
    fireEvent.click(button("Keep it"));
    expect(view.queryByRole("group", { name: "Forget your key?" })).toBeNull();
    expect(document.activeElement).toBe(button("Forget"));
    fireEvent.click(button("Forget"));
    fireEvent.keyDown(button("Keep it"), { key: "Escape" });
    expect(view.queryByRole("group", { name: "Forget your key?" })).toBeNull();
    expect(ask).not.toHaveBeenCalledWith("forget", undefined);
    fireEvent.click(button("Forget"));
    fireEvent.click(button("Forget"));
    await settle();
    expect(ask).toHaveBeenLastCalledWith("forget", undefined);
    expect(view.getByText("I have deleted your Guild Wars 2 key.")).toBeInTheDocument();
    expect(waits(button("Forget"))).toBe(true);
  });

  it("with Guild Wars 2 off on a brain of the owner's, says so and asks for nothing", async () => {
    let next: Gw2Result = { ok: OFF };
    const { view, field, button } = mount({ ask: vi.fn(async () => next) });
    await settle();
    expect(view.getByText(OFF.text)).toBeInTheDocument();
    expect(view.container.querySelectorAll(".row")).toHaveLength(1);
    expect(view.queryByLabelText("Your Guild Wars 2 API key")).toBeNull();
    expect(view.queryByRole("button", { name: "Forget" })).toBeNull();
    // On again, and he is asked: there it all is.
    next = { ok: NONE };
    fireEvent.click(button("Check"));
    await settle();
    expect(field().disabled).toBe(false);
    expect(view.container.querySelectorAll(".row")).toHaveLength(3);
  });

  it("with it off on the brain Fritz runs, waits for him to start again with it", async () => {
    const { view, field, button } = mount({ hosted: true }, { ok: OFF });
    await settle();
    expect(view.getByText("He takes one once he has started again with Guild Wars 2 on.")).toBeInTheDocument();
    expect(field().disabled).toBe(true);
    expect(waits(button("Register"))).toBe(true);
    expect(waits(button("Forget"))).toBe(true);
    expect(waits(button("Check"))).toBe(false);
  });

  it("turned on just now, sends nothing before he has said he is on, and calls it no failure that he goes", async () => {
    const [now, setNow] = createSignal<LinkStatus>(link("online"));
    let answer!: (r: Gw2Result) => void;
    const ask = vi.fn((..._a: Parameters<Gw2Props["ask"]>) => new Promise<Gw2Result>((r) => (answer = r)));
    const view = render(() => <Gw2Rows url={HERE} link={now()} hosted ask={ask} />);
    const field = () => view.getByLabelText("Your Guild Wars 2 API key") as HTMLInputElement;
    // Pasted at once: the one about to go is asked first, and says no.
    fireEvent.input(field(), { target: { value: KEY } });
    fireEvent.keyDown(field(), { key: "Enter" });
    expect(ask.mock.calls).toEqual([["status", undefined]]);
    answer({ ok: OFF });
    await settle();
    expect(field()).toBeDisabled();
    expect(view.getByText("Once he has started again with Guild Wars 2 on, he'll say.")).toBeInTheDocument();
    // Asked again as he goes, by nobody's press.
    setNow(link("offline"));
    setNow(link("online"));
    expect(ask).toHaveBeenCalledTimes(2);
    setNow(link("offline"));
    answer({ why: "He isn't connected to his brain just now." });
    await settle();
    expect(view.queryByRole("alert")).toBeNull();
    // Back, and on.
    setNow(link("online"));
    answer({ ok: NONE });
    await settle();
    expect(ask).toHaveBeenCalledTimes(3);
    expect(view.getByText(NONE.text)).toBeInTheDocument();
    expect(field()).toBeEnabled();
    // The owner's own press says why, whether he is there or not.
    fireEvent.click(view.getByRole("button", { name: "Check" }));
    setNow(link("offline"));
    answer({ why: "He isn't connected to his brain just now." });
    await settle();
    expect(view.getByRole("alert")).toHaveTextContent("He isn't connected");
  });

  it("asks no more whether to forget the key once its row has gone", async () => {
    let next: Gw2Result = { ok: HELD };
    const { view, button } = mount({ ask: vi.fn(async () => next) });
    await settle();
    fireEvent.click(button("Forget"));
    expect(view.getByRole("group", { name: "Forget your key?" })).toBeInTheDocument();
    next = { ok: OFF };
    fireEvent.click(button("Check"));
    await settle();
    next = { ok: HELD };
    button("Check").focus();
    fireEvent.click(button("Check"));
    await settle();
    expect(view.queryByRole("group", { name: "Forget your key?" })).toBeNull();
    expect(waits(button("Forget"))).toBe(false);
  });

  it("won't send a key typed before the brain said Guild Wars 2 is off", async () => {
    for (const hosted of [true, false]) {
      let next: Gw2Result = { ok: NONE };
      const ask = vi.fn(async (..._a: Parameters<Gw2Props["ask"]>) => next);
      const { view, field, button } = mount({ ask, hosted });
      await settle();
      fireEvent.input(field(), { target: { value: KEY } });
      expect(waits(button("Register"))).toBe(false);
      next = { ok: OFF };
      fireEvent.click(button("Check"));
      await settle();
      if (hosted) {
        expect(waits(button("Register"))).toBe(true);
        expect(field().value).toBe("");
        fireEvent.keyDown(field(), { key: "Enter" });
      }
      // On again, it isn't there to be sent by the next Enter either.
      next = { ok: NONE };
      fireEvent.click(button("Check"));
      await settle();
      expect(field().value, String(hosted)).toBe("");
      expect(ask.mock.calls.filter(([action]) => action === "register")).toEqual([]);
      view.unmount();
    }
  });

  it("doesn't ask again while the first is unanswered, if the link comes and goes", async () => {
    const [now, setNow] = createSignal<LinkStatus>(link("online"));
    let release!: (r: Gw2Result) => void;
    const ask = vi.fn(() => new Promise<Gw2Result>((r) => (release = r)));
    render(() => <Gw2Rows url={HERE} link={now()} ask={ask} />);
    await settle();
    setNow(link("offline"));
    setNow(link("online"));
    await settle();
    expect(ask).toHaveBeenCalledTimes(1);
    release({ ok: NONE });
    await settle();
  });

  it("says on each row what its button waits for (plan 22, R23)", async () => {
    const [now, setNow] = createSignal<LinkStatus>(link("offline"));
    let answer: Gw2Result = { ok: HELD };
    const view = render(() => <Gw2Rows url={HERE} link={now()} ask={async () => answer} />);
    const field = () => view.getByLabelText("Your Guild Wars 2 API key");
    const line = (name: string) => view.getByRole("button", { name }).closest(".row")!.querySelector(".row-desc")!.textContent!;
    const waiting = () => ["Check", "Register", "Forget"].map((name) => waits(view.getByRole("button", { name })));
    expect(waiting()).toEqual([true, true, true]);
    expect(line("Check")).toBe("Once he's connected, he'll say.");
    expect(line("Register")).toMatch(/^Once he's connected, he takes one\. Make one at account\.arena\.net/);
    expect(line("Forget")).toBe("Once he's connected, he can delete the key he holds.");
    setNow(link("online"));
    await settle();
    expect(waiting()).toEqual([false, true, false]);
    expect(line("Register")).toMatch(/^Make one at/);
    expect(line("Forget")).toMatch(/^He deletes the key he holds\./);
    fireEvent.input(field(), { target: { value: KEY.slice(0, 36) } });
    expect(line("Register")).toBe("That isn't a whole key: copy all of it, from account.arena.net/applications.");
    fireEvent.input(field(), { target: { value: KEY } });
    expect(line("Register")).toMatch(/^Make one at/);
    // Gone again, what he said stands, and who can say more.
    setNow(link("offline"));
    expect(line("Check")).toBe(`${HELD.text}\nOnce he's connected, he can say again.`);
    answer = { ok: NONE };
    setNow(link("online"));
    await settle();
    expect(waiting()).toEqual([false, false, true]);
    expect(line("Forget")).toBe("He holds none.");
    answer = { ok: OFF };
    view.unmount();
    const hosted = mount({ hosted: true }, answer);
    await settle();
    expect(hosted.button("Forget")).toHaveAccessibleDescription("Forget it Once he has started again with Guild Wars 2 on.");
  });

  it("asks one thing at a time", async () => {
    let release!: (r: Gw2Result) => void;
    const ask = vi.fn(() => new Promise<Gw2Result>((r) => (release = r)));
    const { button } = mount({ ask });
    await settle();
    expect(ask).toHaveBeenCalledTimes(1);
    expect(waits(button("Check"))).toBe(true);
    expect(waits(button("Forget"))).toBe(true);
    fireEvent.click(button("Check"));
    expect(ask).toHaveBeenCalledTimes(1);
    release({ ok: HELD });
    await settle();
    fireEvent.click(button("Check"));
    expect(ask).toHaveBeenCalledTimes(2);
  });

  it("says the shell's refusal on its row, and clears it with the next answer", async () => {
    let next: Gw2Result = { why: "His brain didn't answer in time. Press Check to see what he holds before registering again." };
    const ask = vi.fn(async () => next);
    const { view, button } = mount({ ask });
    await settle();
    expect(view.getByRole("alert")).toHaveTextContent("His brain didn't answer in time.");
    next = { ok: NONE };
    fireEvent.click(button("Check"));
    await settle();
    expect(view.queryByRole("alert")).toBeNull();
    expect(view.getByText(NONE.text)).toBeInTheDocument();
  });
});

/** Plan 19, I5. */
describe("the first run's Guild Wars 2", () => {
  function step(more: Partial<Gw2Props> = {}, answer: Gw2Result = { ok: NONE }) {
    const ask = vi.fn(async (..._a: Parameters<Gw2Props["ask"]>) => answer);
    const openPage = vi.fn(async (): Promise<string | null> => null);
    const view = render(() => <Gw2Step url={HERE} link={link("online")} hosted ask={ask} openPage={openPage} {...more} />);
    return { view, ask, openPage };
  }

  it("says how a key is made, with all that he needs of it", async () => {
    const { view, openPage } = step();
    const list = view.getByRole("list", { name: "What to do there" });
    for (const p of fixture.gw2Permissions) expect(list).toHaveTextContent(new RegExp(`\\b${p}\\b`));
    expect(list).toHaveTextContent(/unlocks, wallet and tradingpost\. A key can only read/);
    expect(openPage).not.toHaveBeenCalled();
    openPage.mockResolvedValueOnce("No browser.");
    fireEvent.click(view.getByRole("button", { name: "Open" }));
    await settle();
    expect(view.getByRole("alert")).toHaveTextContent("No browser.");
    fireEvent.click(view.getByRole("button", { name: "Open" }));
    await settle();
    expect(view.queryByRole("alert")).toBeNull();
  });

  it("takes the key by the same rows", async () => {
    const { view, ask } = step();
    await settle();
    expect(ask).toHaveBeenCalledWith("status", undefined);
    fireEvent.input(view.getByLabelText("Your Guild Wars 2 API key"), { target: { value: KEY } });
    fireEvent.click(view.getByRole("button", { name: "Register" }));
    await settle();
    expect(ask).toHaveBeenLastCalledWith("register", KEY);
    expect((view.getByLabelText("Your Guild Wars 2 API key") as HTMLInputElement).value).toBe("");
  });
});
