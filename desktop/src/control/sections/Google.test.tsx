import { describe, expect, it, vi } from "vitest";
import { createSignal } from "solid-js";
import { fireEvent, render } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import type { GoogleClient, GooglePartsStatus } from "../api";
import { A_WEB_CLIENT } from "../google";
import { Google, OWN_BRAIN, WHAT_HE_READS, type GoogleProps } from "./Google";

const parts = (name: keyof typeof fixture.googlePartsSamples): GooglePartsStatus =>
  fixture.googlePartsSamples[name] as GooglePartsStatus;
const NO_CLIENT = fixture.googleClientSamples.none as GoogleClient;
const KEPT = fixture.googleClientSamples.set as GoogleClient;
const AN_ID = KEPT.id!;
const A_SECRET = "GOCSPX-abcdefghijklmnopqrstu-wxYz";
const settle = () => new Promise((r) => setTimeout(r, 0));

function mount(more: Partial<GoogleProps> = {}, status: GooglePartsStatus | null = parts("here")) {
  const fetch = vi.fn();
  const stop = vi.fn();
  const remove = vi.fn();
  const saveClient = vi.fn(async (..._a: Parameters<GoogleProps["saveClient"]>): Promise<string | null> => null);
  const open = vi.fn(async (..._a: Parameters<GoogleProps["open"]>): Promise<string | null> => null);
  const props: GoogleProps = {
    hosted: true,
    parts: { status, unread: null, fetch, stop, remove },
    client: NO_CLIENT,
    clientUnread: null,
    saveClient,
    open,
    ...more,
  };
  const view = render(() => <Google {...props} />);
  const button = (name: string | RegExp) => view.getByRole("button", { name }) as HTMLButtonElement;
  const field = (name: string) => view.getByLabelText(name) as HTMLInputElement;
  const type = (name: string, value: string) => fireEvent.input(field(name), { target: { value } });
  return { view, fetch, stop, remove, saveClient: (more.saveClient as typeof saveClient | undefined) ?? saveClient, open, button, field, type };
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

  it("says it is stopping until the fetch ends, or the stop is refused", () => {
    const [status, setStatus] = createSignal<GooglePartsStatus | null>(parts("fetching"));
    const [unread, setUnread] = createSignal<string | null>(null);
    const stop = vi.fn();
    const view = render(() => (
      <Google
        hosted
        parts={{ status: status(), unread: unread(), fetch() {}, stop, remove() {} }}
        client={NO_CLIENT}
        clientUnread={null}
        saveClient={async () => null}
        open={async () => null}
      />
    ));
    const stopButton = () => view.getByRole("button", { name: /^Stop/ }) as HTMLButtonElement;
    fireEvent.click(stopButton());
    expect(stop).toHaveBeenCalledTimes(1);
    expect(stopButton().textContent).toBe("Stopping…");
    expect(stopButton().disabled).toBe(true);
    // Still under way, a moment later: still stopping.
    setStatus({ ...parts("fetching"), fetching: { file: "x", got: 2, of: 3 } });
    expect(stopButton().textContent).toBe("Stopping…");
    setUnread("Couldn't stop the fetch: no");
    expect(stopButton().textContent).toBe("Stop");
    expect(stopButton().disabled).toBe(false);
    setUnread(null);
    fireEvent.click(stopButton());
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
    expect(view.container.querySelector(".row.waiting"), "nothing waits").toBeNull();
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

  it("keeps a client pasted only once it looks like Google's, and clears its secret", async () => {
    const { button, type, field, saveClient, view } = mount();
    const save = button("Save");
    expect(save.disabled).toBe(true);
    type("Your Google client's ID", `  ${AN_ID} `);
    type("Your Google client's secret", A_SECRET);
    expect(save.disabled, "no address").toBe(true);
    type("Your Google address", "owner");
    expect(save.disabled, "not an address").toBe(true);
    type("Your Google address", "owner@example.com");
    expect(save.disabled).toBe(false);
    type("Your Google client's ID", "1234.example.com");
    expect(save.disabled, "not Google's").toBe(true);
    type("Your Google client's ID", AN_ID);
    type("Your Google client's secret", "short");
    expect(save.disabled, "no secret of Google's").toBe(true);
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
    expect(button("Save").disabled, "the address is still wanted").toBe(true);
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
    expect(button("Save").disabled, "the same client keeps its secret").toBe(false);
    type("Your Google client's ID", AN_ID.replace("1", "9"));
    expect(button("Save").disabled, "another client needs its own").toBe(true);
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
        parts={{ status: parts("here"), unread: null, fetch() {}, stop() {}, remove() {} }}
        client={client()}
        clientUnread={null}
        saveClient={async () => null}
        open={async () => null}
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
