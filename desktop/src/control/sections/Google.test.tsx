import { describe, expect, it, vi } from "vitest";
import { createSignal } from "solid-js";
import { fireEvent, render, waitFor } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import type { GoogleAccount, GoogleClient, GooglePartsStatus } from "../api";
import { A_WEB_CLIENT } from "../google";
import {
  FORGET_DESC, FORGET_EARLIER, Google, IF_GOOGLE_REFUSES, LET_HIM_READ, OWN_BRAIN, SIGN_IN_ENDED, SIGN_IN_STARTING, SIGN_IN_WAITING, WHAT_HE_READS,
  type GoogleProps,
} from "./Google";
import { waits } from "../waits";

const parts = (name: keyof typeof fixture.googlePartsSamples): GooglePartsStatus =>
  fixture.googlePartsSamples[name] as GooglePartsStatus;
const NO_CLIENT = fixture.googleClientSamples.none as GoogleClient;
const KEPT = fixture.googleClientSamples.set as GoogleClient;
const AN_ID = KEPT.id!;
const A_SECRET = "GOCSPX-abcdefghijklmnopqrstu-wxYz";
const settle = () => new Promise((r) => setTimeout(r, 0));
const account = (name: keyof typeof fixture.googleAccountSamples, more: Partial<GoogleAccount> = {}): GoogleAccount => ({
  ...(fixture.googleAccountSamples[name] as GoogleAccount),
  ...more,
});
/** A row's alert, by its title. */
const alertOf = (view: ReturnType<typeof render>, title: string) =>
  view.getByText(title, { selector: ".row-title" }).closest(".row")!.querySelector("[role=alert]")?.textContent ?? null;

/** Forget's row greyed, with nothing to press, and why. */
function forgetWaits(view: ReturnType<typeof render>, why: string): void {
  const row = view.getByText("Forget", { selector: ".row-title" }).closest(".row")!;
  expect(row).toHaveClass("waiting");
  expect(row.querySelector(".row-desc")).toHaveTextContent(why);
  expect(view.queryByRole("button", { name: "Forget" })).toBeNull();
}

/** The account's rows, for a render that has nothing to do with them. */
const NO_ACCOUNT = {
  account: null, accountUnread: null, signIn() {}, openAgain() {}, stopSignIn() {}, setEnabled() {}, async forget() {}, restart() {},
} satisfies Partial<GoogleProps>;

function mount(more: Partial<GoogleProps> = {}, status: GooglePartsStatus | null = parts("here")) {
  const fetch = vi.fn();
  const stop = vi.fn(async () => true);
  const remove = vi.fn();
  const saveClient = vi.fn(async (..._a: Parameters<GoogleProps["saveClient"]>): Promise<string | null> => null);
  const open = vi.fn(async (..._a: Parameters<GoogleProps["open"]>): Promise<string | null> => null);
  const [signIn, openAgain, stopSignIn, setEnabled, forget, restart] = [vi.fn(), vi.fn(), vi.fn(), vi.fn(), vi.fn(), vi.fn()];
  const props: GoogleProps = {
    hosted: true,
    parts: { status, unread: null, fetch, stop, remove },
    client: NO_CLIENT,
    clientUnread: null,
    saveClient,
    open,
    account: null,
    accountUnread: null,
    signIn,
    openAgain,
    stopSignIn,
    setEnabled,
    forget,
    restart,
    ...more,
  };
  const view = render(() => <Google {...props} />);
  const button = (name: string | RegExp) => view.getByRole("button", { name }) as HTMLButtonElement;
  const field = (name: string) => view.getByLabelText(name) as HTMLInputElement;
  const type = (name: string, value: string) => fireEvent.input(field(name), { target: { value } });
  const saved = (more.saveClient as typeof saveClient | undefined) ?? saveClient;
  return { view, fetch, stop, remove, saveClient: saved, open, button, field, type, signIn, openAgain, stopSignIn, setEnabled, forget, restart };
}

describe("Settings › Google", () => {
  it("is a section of the window, after Guild Wars 2's and before diagnostics", () => {
    const { view } = mount();
    expect(view.container.querySelector("section#google")).not.toBeNull();
    expect(fixture.controlSections.indexOf("google")).toBe(fixture.controlSections.indexOf("diagnostics") - 1);
  });

  it("says what he'd read, and opens the README's guards", async () => {
    const { view, button, open } = mount({ hosted: null });
    expect(view.getByText(WHAT_HE_READS)).toBeTruthy();
    fireEvent.click(button("How it's guarded"));
    expect(open).toHaveBeenCalledWith("googleGuards");
    // Not known yet: nothing else.
    expect(view.queryByText("His Google parts")).toBeNull();
    expect(view.getByText("Not known yet.")).toBeTruthy();
  });

  it("leaves a brain the owner runs to its own computer, as the README says", async () => {
    const open = vi.fn(async () => "there is no browser");
    const { view, button } = mount({ hosted: false, open });
    expect(view.getByText(OWN_BRAIN)).toBeTruthy();
    expect(view.queryByText("His Google parts")).toBeNull();
    expect(view.queryByText("Your Google client")).toBeNull();
    fireEvent.click(button("Open the README"));
    expect(open).toHaveBeenCalledWith("googleOwnBrain");
    await settle();
    expect(view.getByRole("alert").textContent).toBe("there is no browser");
  });

  it("fetches his parts, stops a fetch, and fetches again after a failure", () => {
    for (const [name, label, act, removable] of [
      ["none", "Fetch them", "fetch", false],
      ["fetching", "Stop", "stop", false],
      ["failed", "Fetch again", "fetch", true],
    ] as const) {
      const m = mount({}, parts(name));
      fireEvent.click(m.button(label));
      expect(m[act], name).toHaveBeenCalledTimes(1);
      expect(m.view.queryByRole("button", { name: "Remove" }) !== null, name).toBe(removable);
      m.view.unmount();
    }
    const { view } = mount({}, parts("failed"));
    expect(view.getByRole("alert").textContent).toBe(`The last fetch stopped: ${parts("failed").failed}`);
    view.unmount();
    // Not known yet: no button.
    const unknown = mount({}, null);
    expect(unknown.view.queryAllByRole("button").map((b) => b.textContent)).toEqual(["How it's guarded"]);
  });

  it("says it is stopping until the fetch ends, or the stop is refused", async () => {
    const [status, setStatus] = createSignal<GooglePartsStatus | null>(parts("fetching"));
    const stop = vi.fn(async () => true);
    stop.mockResolvedValueOnce(false);
    const view = render(() => (
      <Google
        hosted
        parts={{ status: status(), unread: null, fetch() {}, stop, remove() {} }}
        client={NO_CLIENT}
        clientUnread={null}
        saveClient={async () => null}
        open={async () => null}
        {...NO_ACCOUNT}
      />
    ));
    const stopButton = () => view.getByRole("button", { name: /^Stop/ }) as HTMLButtonElement;
    fireEvent.click(stopButton());
    expect(stop).toHaveBeenCalledTimes(1);
    expect(stopButton().textContent).toBe("Stopping…");
    expect(waits(stopButton())).toBe(true);
    // Still under way, a moment later: still stopping.
    setStatus({ ...parts("fetching"), fetching: { file: "x", got: 2, of: 3 } });
    expect(stopButton().textContent).toBe("Stopping…");
    // Refused.
    await settle();
    expect(stopButton().textContent).toBe("Stop");
    expect(waits(stopButton())).toBe(false);
    fireEvent.click(stopButton());
    await settle();
    expect(stopButton().textContent, "taken, it is still stopping").toBe("Stopping…");
    setStatus(parts("failed"));
    setStatus(parts("fetching"));
    expect(stopButton().textContent, "a new fetch can be stopped").toBe("Stop");
  });

  it("removes what a fetch left, as it says", () => {
    const { view, button, remove } = mount({}, parts("failed"));
    fireEvent.click(button("Remove"));
    expect(view.getByText("What fetches left is deleted, and the next fetch starts from nothing. Your client and address stay as they are.")).toBeTruthy();
    fireEvent.click(view.getAllByRole("button", { name: "Remove" }).at(-1)!);
    expect(remove).toHaveBeenCalledTimes(1);
  });

  it("removes his parts only once asked whether to", () => {
    const { view, button, remove } = mount();
    expect(view.queryByRole("button", { name: /^Fetch/ }), "all here: nothing to fetch").toBeNull();
    fireEvent.click(button("Remove"));
    expect(remove).not.toHaveBeenCalled();
    expect(view.getByText("Remove his Google parts?")).toBeTruthy();
    expect(view.getByText(/^He can't read Google without them until they are fetched again\./)).toBeTruthy();
    fireEvent.click(button("Keep them"));
    expect(remove).not.toHaveBeenCalled();
    expect(document.activeElement).toBe(button("Remove"));
    fireEvent.click(button("Remove"));
    fireEvent.click(view.getAllByRole("button", { name: "Remove" }).at(-1)!);
    expect(remove).toHaveBeenCalledTimes(1);
    expect(view.queryByText("Remove his Google parts?")).toBeNull();
  });

  it("keeps the client waiting, greyed, until his parts are here", () => {
    for (const name of ["none", "fetching", "failed"] as const) {
      const { view } = mount({}, parts(name));
      const row = view.getByText("Your Google client").closest(".row")!;
      expect(row.classList.contains("waiting"), name).toBe(true);
      expect(view.queryByLabelText("Your Google client's ID"), name).toBeNull();
      view.unmount();
    }
  });

  it("opens Google's pages for a personal client, its APIs, and the other way, folded away", () => {
    const { view, button, open } = mount();
    expect(view.queryByText("Once his Google parts are here."), "the client waits for nothing").toBeNull();
    fireEvent.click(button("Open Google's page for a personal app"));
    fireEvent.click(button("Turn on the Gmail API"));
    fireEvent.click(button("Turn on the Google Calendar API"));
    fireEvent.click(button("Turn on the Google Drive API"));
    const fold = view.container.querySelector("details.fold")!;
    expect(fold.hasAttribute("open")).toBe(false);
    expect(fold.querySelector("summary")?.textContent).toBe("If Google says your account can't make a personal app");
    fireEvent.click(button("Open Google Auth Platform"));
    fireEvent.click(button("Open its audience"));
    fireEvent.click(button("Open its clients"));
    expect(open.mock.calls.map(([p]) => p)).toEqual([
      "googlePersonal", "gmailApi", "calendarApi", "driveApi", "googleStart", "googleAudience", "googleClients",
    ]);
  });

  it("sends a client once, however often Save is pressed meanwhile", async () => {
    let answer!: (why: string | null) => void;
    const saveClient = vi.fn(() => new Promise<string | null>((r) => (answer = r)));
    const { button, type } = mount({ saveClient });
    type("Your Google client's ID", AN_ID);
    type("Your Google client's secret", A_SECRET);
    type("Your Google address", "owner@example.com");
    fireEvent.click(button("Save"));
    expect(waits(button("Save"))).toBe(true);
    fireEvent.click(button("Save"));
    expect(saveClient).toHaveBeenCalledTimes(1);
    answer("No.");
    await settle();
    expect(waits(button("Save")), "to try again").toBe(false);
  });

  it("keeps a client pasted only once it looks like Google's, and clears its secret", async () => {
    const { button, type, field, saveClient, view } = mount();
    const save = button("Save");
    const line = () => save.closest(".row")!.querySelector(".row-desc")!.textContent;
    expect(waits(save)).toBe(true);
    expect(line()).toBe("Still to give: the client's ID, its secret and your Google address.");
    type("Your Google client's ID", `  ${AN_ID} `);
    type("Your Google client's secret", A_SECRET);
    expect(waits(save), "no address").toBe(true);
    expect(line()).toBe("Still to give: your Google address.");
    type("Your Google address", "owner");
    expect(waits(save), "not an address").toBe(true);
    expect(line()).toBe("Still to give: a whole address.");
    type("Your Google address", "owner@example.com");
    expect(waits(save)).toBe(false);
    expect(line()).toBe("They go into his settings, which he reads as he starts.");
    type("Your Google client's ID", "1234.example.com");
    expect(waits(save), "not Google's").toBe(true);
    type("Your Google client's ID", AN_ID);
    type("Your Google client's secret", "short");
    expect(waits(save), "no secret of Google's").toBe(true);
    expect(line()).toBe("Still to give: the secret as Google gives it.");
    type("Your Google client's ID", "1234.example.com");
    expect(line()).toBe("Still to give: an ID that ends .apps.googleusercontent.com and the secret as Google gives it.");
    type("Your Google client's ID", AN_ID);
    type("Your Google client's secret", A_SECRET);
    fireEvent.keyDown(field("Your Google address"), { key: "Enter" });
    expect(saveClient).toHaveBeenCalledWith(AN_ID, A_SECRET, "owner@example.com");
    await settle();
    // Done: the window has no copy of it now (and shows what the shell
    // kept, once it is told).
    expect(field("Your Google client's secret").value).toBe("");
    void view;
  });

  it("says why a client wasn't kept, and keeps what was typed", async () => {
    const saveClient = vi.fn(async () => "His settings file couldn't be changed: denied");
    const { button, type, field, view } = mount({ saveClient });
    type("Your Google client's ID", AN_ID);
    type("Your Google client's secret", A_SECRET);
    type("Your Google address", "owner@example.com");
    fireEvent.click(button("Save"));
    await settle();
    expect(view.getByRole("alert").textContent).toBe("His settings file couldn't be changed: denied");
    expect(field("Your Google client's secret").value).toBe(A_SECRET);
  });

  it("takes the client from Google's file, and says why when it can't", async () => {
    const { view, field, button } = mount();
    const input = view.container.querySelector("input[type=file]") as HTMLInputElement;
    const choose = async (name: string, text: string) => {
      const file = new File([text], name, { type: "application/json" });
      Object.defineProperty(input, "files", { value: [file], configurable: true });
      fireEvent.change(input);
      await settle();
      await settle();
    };
    await choose("client_secret_web.json", JSON.stringify({ web: { client_id: AN_ID, client_secret: A_SECRET } }));
    expect(view.getByRole("alert").textContent).toBe(A_WEB_CLIENT);
    expect(field("Your Google client's ID").value).toBe("");
    await choose("client_secret_1.json", JSON.stringify({ installed: { client_id: AN_ID, client_secret: A_SECRET, project_id: "p" } }));
    expect(view.queryByRole("alert")).toBeNull();
    expect(field("Your Google client's ID").value).toBe(AN_ID);
    expect(field("Your Google client's secret").value).toBe(A_SECRET);
    expect(waits(button("Save")), "the address is still wanted").toBe(true);
    // Too big to be Google's: not read.
    const big = JSON.stringify({ installed: { client_id: "9.apps.googleusercontent.com", client_secret: A_SECRET } });
    await choose("big.json", big + " ".repeat(64 * 1024 + 1 - big.length));
    expect(view.getByRole("alert").textContent).toMatch(/^That isn't the file Google offers/);
    expect(field("Your Google client's ID").value).toBe(AN_ID);
    await choose("just.json", big + " ".repeat(64 * 1024 - big.length));
    expect(field("Your Google client's ID").value, "its size is allowed").toBe("9.apps.googleusercontent.com");
  });

  it("shows a kept client by its ID and the end of its secret, and replaces it", async () => {
    const { view, button, field, type, saveClient } = mount({ client: KEPT });
    expect(view.getByText(`${AN_ID}. Its secret ends wxYz.`)).toBeTruthy();
    expect(view.getByText("owner@example.com")).toBeTruthy();
    expect(view.queryByLabelText("Your Google client's ID")).toBeNull();
    fireEvent.click(button("Change"));
    expect(field("Your Google client's ID").value).toBe(AN_ID);
    expect(field("Your Google address").value).toBe("owner@example.com");
    expect(field("Your Google client's secret").value).toBe("");
    expect(view.getByText("He has its secret, ending wxYz: leave this empty to keep it.")).toBeTruthy();
    type("Your Google address", "other@example.com");
    expect(waits(button("Save")), "the same client keeps its secret").toBe(false);
    type("Your Google client's ID", AN_ID.replace("1", "9"));
    expect(waits(button("Save")), "another client needs its own").toBe(true);
    type("Your Google client's ID", AN_ID);
    fireEvent.click(button("Save"));
    expect(saveClient).toHaveBeenCalledWith(AN_ID, null, "other@example.com");
    await settle();
    // Cancel goes back, and forgets what was typed.
    fireEvent.click(button("Replace"));
    type("Your Google client's secret", A_SECRET);
    fireEvent.click(button("Cancel"));
    expect(view.queryByLabelText("Your Google client's secret")).toBeNull();
    fireEvent.click(button("Replace"));
    expect(field("Your Google client's secret").value).toBe("");
  });

  it("fills in a client read after the form showed, unless something was typed", () => {
    const [client, setClient] = createSignal<GoogleClient | null>(null);
    const view = render(() => (
      <Google
        hosted
        parts={{ status: parts("here"), unread: null, fetch() {}, async stop() { return true; }, remove() {} }}
        client={client()}
        clientUnread={null}
        saveClient={async () => null}
        open={async () => null}
        {...NO_ACCOUNT}
      />
    ));
    const id = () => view.getByLabelText("Your Google client's ID") as HTMLInputElement;
    expect(id().value).toBe("");
    // With no secret, it isn't kept whole: the form stays, filled in.
    setClient({ id: AN_ID, secretEnds: null, address: "owner@example.com" });
    expect(id().value).toBe(AN_ID);
    expect((view.getByLabelText("Your Google address") as HTMLInputElement).value).toBe("owner@example.com");
    fireEvent.input(id(), { target: { value: "typed" } });
    setClient({ id: "9.apps.googleusercontent.com", secretEnds: null, address: "other@example.com" });
    expect(id().value).toBe("typed");
  });
});

describe("Settings › Google's sign-in, switch and Forget", () => {
  it("waits for the client, then signs in as the address kept, saying why the last didn't", () => {
    const none = mount({ account: account("out") });
    expect(none.view.getByText("Once your client is kept.", { selector: ".row-desc" }).closest(".row")).toHaveClass("waiting");
    const waits = none.view.getAllByText("Once he is signed in.", { selector: ".row-desc" }).map((d) => d.closest(".row")!);
    expect(waits.map((r) => r.querySelector(".row-title")?.textContent)).toEqual(["Let him read it", "Forget"]);
    for (const row of waits) expect(row).toHaveClass("waiting");
    forgetWaits(none.view, "Once he is signed in.");
    none.view.unmount();
    // Not known yet: nothing to press.
    const unknown = mount({ client: KEPT });
    expect(unknown.view.getByText("Not known yet.", { selector: ".row-desc" })).toBeTruthy();
    expect(unknown.view.queryByRole("button", { name: "Sign in" })).toBeNull();
    unknown.view.unmount();
    const m = mount({ client: KEPT, account: account("out") });
    expect(m.view.getByText("Google's page opens in your browser, for you to let him read as owner@example.com, read-only.")).toBeTruthy();
    fireEvent.click(m.button("Sign in"));
    expect(m.signIn).toHaveBeenCalledTimes(1);
    m.view.unmount();
    const failed = mount({ client: KEPT, account: account("failed") });
    expect(alertOf(failed.view, "Sign in")).toBe(fixture.googleAccountSamples.failed.failed.say);
    failed.view.unmount();
    // What couldn't be told is said, and Sign in is there all the same.
    const unread = mount({ client: KEPT, accountUnread: "Couldn't tell: no" });
    expect(alertOf(unread.view, "Sign in")).toBe("Couldn't tell: no");
    expect(unread.button("Sign in")).toBeTruthy();
  });

  it("while it signs in: Stop, then Open it again and what Google may refuse", () => {
    const starting = mount({ client: KEPT, account: account("starting") });
    expect(starting.view.getByText(SIGN_IN_STARTING)).toBeTruthy();
    expect(starting.view.queryByRole("button", { name: "Open it again" })).toBeNull();
    expect(starting.view.queryByText(IF_GOOGLE_REFUSES)).toBeNull();
    fireEvent.click(starting.button("Stop"));
    expect(starting.stopSignIn).toHaveBeenCalledTimes(1);
    starting.view.unmount();
    const waiting = mount({ client: KEPT, account: account("waiting") });
    expect(waiting.view.getByText(SIGN_IN_WAITING)).toBeTruthy();
    expect(waiting.view.getByText(IF_GOOGLE_REFUSES)).toBeTruthy();
    fireEvent.click(waiting.button("Open it again"));
    expect(waiting.openAgain).toHaveBeenCalledTimes(1);
    expect(waiting.signIn).not.toHaveBeenCalled();
    waiting.view.unmount();
    // Its page that couldn't be opened is said in its place.
    const unopened = mount({ client: KEPT, account: account("waiting", { failed: { why: "browser", say: "Couldn't open it." } }) });
    expect(alertOf(unopened.view, "Signing in")).toBe("Couldn't open it.");
    expect(unopened.button("Open it again")).toBeTruthy();
    unopened.view.unmount();
    // Signed in already, signing in again: no Forget meanwhile.
    const again = mount({ client: KEPT, account: account("in", { signingIn: true }) });
    expect(again.view.getByText("Signing in", { selector: ".row-title" })).toBeTruthy();
    forgetWaits(again.view, "Once the sign-in ends.");
  });

  it("signed in: the switch, the restart his settings wait for, and Forget, asked first", async () => {
    const m = mount({ client: KEPT, account: account("in") });
    expect(m.view.getByText(`As owner@example.com. ${SIGN_IN_ENDED}`)).toBeTruthy();
    expect(m.view.getByText(LET_HIM_READ)).toBeTruthy();
    const toggle = m.view.getByRole("switch", { name: "Let him read it" });
    expect(toggle).toHaveAttribute("aria-checked", "true");
    fireEvent.click(toggle);
    expect(m.setEnabled).toHaveBeenCalledWith(false);
    fireEvent.click(m.button("Restart his brain"));
    expect(m.restart).toHaveBeenCalledTimes(1);
    expect(m.view.getByText(FORGET_DESC)).toBeTruthy();
    fireEvent.click(m.button("Forget"));
    expect(m.view.getByText("Forget his Google sign-in?")).toBeTruthy();
    fireEvent.click(m.button("Keep it"));
    expect(m.forget).not.toHaveBeenCalled();
    expect(document.activeElement).toBe(m.button("Forget"));
    fireEvent.click(m.button("Forget"));
    fireEvent.click(m.view.getAllByRole("button", { name: "Forget" }).at(-1)!);
    expect(m.forget).toHaveBeenLastCalledWith(false);
    fireEvent.click(await waitFor(() => m.button("Forget")));
    expect(m.button("Forget the client too").className).toMatch(/btn-danger/);
    fireEvent.click(m.button("Forget the client too"));
    expect(m.forget).toHaveBeenLastCalledWith(true);
    expect(m.forget).toHaveBeenCalledTimes(2);
  });

  it("signs in again while signed in, as Google can have ended it", () => {
    const m = mount({ client: KEPT, account: account("in") });
    expect(m.view.queryByRole("button", { name: "Sign in" })).toBeNull();
    fireEvent.click(m.button("Sign in again"));
    expect(m.signIn).toHaveBeenCalledTimes(1);
    m.view.unmount();
    // Why the last one failed is said beside the one still there.
    const failed = mount({ client: KEPT, account: account("in", { failed: fixture.googleAccountSamples.failed.failed }) });
    expect(alertOf(failed.view, "Signed in")).toBe(fixture.googleAccountSamples.failed.failed.say);
    expect(failed.button("Sign in again")).toBeTruthy();
    failed.view.unmount();
    // With no client or parts to sign in with, there is nothing to press.
    for (const without of [mount({ account: account("in") }), mount({ client: KEPT, account: account("in") }, parts("none"))]) {
      expect(without.view.getByText("Signed in", { selector: ".row-title" })).toBeTruthy();
      expect(without.view.queryByRole("button", { name: "Sign in again" })).toBeNull();
      without.view.unmount();
    }
  });

  it("says what he wasn't allowed, and how to change it", () => {
    const m = mount({ client: KEPT, account: account("inPart") });
    const row = m.view.getByText("Signed in", { selector: ".row-title" }).closest(".row")!;
    expect(row.querySelector(".row-desc")).toHaveTextContent(
      "As owner@example.com. He wasn't allowed Gmail and Google Drive: to change that, sign in again and tick every box on Google's page.",
    );
    expect(m.button("Sign in again")).toBeTruthy();
  });

  it("forgets what an earlier client or address left, though he isn't signed in", () => {
    const m = mount({ client: KEPT, account: account("replaced") });
    expect(m.button("Sign in")).toBeTruthy();
    expect(m.view.getByText(FORGET_EARLIER)).toBeTruthy();
    fireEvent.click(m.button("Forget"));
    fireEvent.click(m.view.getAllByRole("button", { name: "Forget" }).at(-1)!);
    expect(m.forget).toHaveBeenLastCalledWith(false);
  });

  it("keeps the switch while it is on, signed in or not, and says what Forget said", () => {
    const m = mount({ client: KEPT, account: account("out", { enabled: true }) });
    expect(m.view.getByRole("switch", { name: "Let him read it" })).toHaveAttribute("aria-checked", "true");
    forgetWaits(m.view, "Once he is signed in.");
    m.view.unmount();
    const off = mount({ client: KEPT, account: account("in", { enabled: false }) });
    expect(off.view.getByRole("switch", { name: "Let him read it" })).toHaveAttribute("aria-checked", "false");
    fireEvent.click(off.view.getByRole("switch", { name: "Let him read it" }));
    expect(off.setEnabled).toHaveBeenCalledWith(true);
    off.view.unmount();
    // The client forgotten too: what Google didn't say is said still.
    const said = mount({ account: account("forgotten") });
    expect(alertOf(said.view, "Sign in")).toBe(fixture.googleAccountSamples.forgotten.said);
  });

  it("says Forget is under way until it is answered", async () => {
    let answered: () => void = () => {};
    const forget = vi.fn((_clientToo: boolean) => new Promise<void>((r) => (answered = r)));
    const m = mount({ client: KEPT, account: account("in"), forget });
    fireEvent.click(m.button("Forget"));
    fireEvent.click(m.view.getAllByRole("button", { name: "Forget" }).at(-1)!);
    expect(forget).toHaveBeenCalledWith(false);
    expect(waits(m.button("Forgetting…"))).toBe(true);
    expect(m.view.queryByRole("button", { name: "Forget" })).toBeNull();
    answered();
    await waitFor(() => expect(waits(m.button("Forget"))).toBe(false));
  });

  it("has none of it for a brain the owner runs", () => {
    const m = mount({ hosted: false, client: KEPT, account: account("in") });
    expect(m.view.queryByText("Signed in", { selector: ".row-title" })).toBeNull();
    expect(m.view.queryByRole("switch")).toBeNull();
    expect(m.view.queryByText("Forget", { selector: ".row-title" })).toBeNull();
  });
});
