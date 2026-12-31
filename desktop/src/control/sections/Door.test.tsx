/** Settings › Plex › The cinema's door (Door.tsx). */
import { cleanup, fireEvent, render, waitFor, within } from "@solidjs/testing-library";
import { createSignal } from "solid-js";
import { afterEach, describe, expect, it, vi } from "vitest";
import fixture from "../../avatar/wire.fixture.json";
import type { DoorStatus, WebServerStatus } from "../api";
import { createFailures } from "../failures";
import { Failing } from "../layout";
import { doorLine, webServerLine } from "../view";
import { Door } from "./Door";

const AT = fixture.doorSamples as Record<keyof typeof fixture.doorSamples, DoorStatus>;
const CADDY = fixture.webServerSamples as Record<keyof typeof fixture.webServerSamples, WebServerStatus>;
const NAME = "something.duckdns.org";

afterEach(cleanup);

function mount(first: DoorStatus | null, caddy: WebServerStatus | null = CADDY.here) {
  const [status, setStatus] = createSignal(first);
  const [server, setServer] = createSignal(caddy);
  const shell = {
    save: vi.fn(async (_name: string, _key: string | null): Promise<void> => {}),
    rule: vi.fn(async (_there: boolean): Promise<void> => {}),
    tryIt: vi.fn(async (_on: boolean): Promise<void> => {}),
    open: vi.fn(async (): Promise<string | null> => null),
  };
  const fetches = { fetch: vi.fn(), stop: vi.fn(async () => true), remove: vi.fn() };
  const view = render(() => (
    <Failing.Provider value={createFailures()}>
      <Door status={status()} back={null} {...shell} server={{ status: server(), unread: null, act: "webServer.fetch", ...fetches }} />
    </Failing.Provider>
  ));
  const row = (title: string) => view.getByText(title, { selector: ".row-title" }).closest<HTMLElement>(".row")!;
  const button = (name: string | RegExp) => view.getByRole("button", { name });
  return { view, setStatus, setServer, shell, fetches, row, button };
}

describe("what is there", () => {
  it("is nothing where there is no cinema that is on", () => {
    const on = mount(null);
    expect(on.view.container).toBeEmptyDOMElement();
    on.setStatus(AT.unwanted);
    expect(on.view.container).toBeEmptyDOMElement();
    on.setStatus(AT.none);
    expect(on.view.getByRole("heading", { name: "The cinema's door" })).toBeInTheDocument();
  });

  it("says what is still to do, in the order of the rows, and waits for it", async () => {
    const on = mount(AT.none, CADDY.none);
    const last = () => on.row("Try it from outside");
    expect(last()).toHaveTextContent("First fetch the web server.");
    on.setServer(CADDY.here);
    expect(last()).toHaveTextContent("First give its links a name.");
    on.setStatus({ ...AT.none, name: NAME });
    expect(last()).toHaveTextContent("First let callers in through Windows' firewall.");
    on.setStatus({ ...AT.ready, rule: "blocked" });
    expect(last()).toHaveTextContent("First take away the rule of Windows");
    fireEvent.click(within(last()).getByRole("button", { name: "Open it" }));
    expect(on.shell.tryIt).not.toHaveBeenCalled();
    on.setStatus(AT.ready);
    expect(last()).toHaveTextContent("asks Let's Encrypt for a certificate, by that office's own terms");
    fireEvent.click(within(last()).getByRole("button", { name: "Open it" }));
    await waitFor(() => expect(on.shell.tryIt).toHaveBeenCalledWith(true));
  });

  it("gives the address the router is to forward to, which is nobody else's to know", () => {
    const on = mount(AT.ready);
    expect(on.row("Your router")).toHaveTextContent("forward port 443, TCP, to this PC, which is 192.0.2.7 at home.");
    expect(on.row("Your router")).toHaveTextContent("The links open at home as well where your router leads such a call back in");
    expect(within(on.row("Your router")).queryByRole("button")).toBeNull();
    on.setStatus({ ...AT.ready, address: null });
    expect(on.row("Your router")).toHaveTextContent("to this PC. Have the router");
  });
});

describe("the web server", () => {
  it("is fetched, and a newer one is, beside the one that is here", () => {
    const on = mount(AT.ready, CADDY.none);
    expect(on.row("What reads what comes in")).toHaveTextContent("about 18.4 MB from GitHub");
    fireEvent.click(on.button("Fetch it"));
    on.setServer(CADDY.here);
    expect(on.view.queryByRole("button", { name: /^Fetch/ })).toBeNull();
    on.setServer(CADDY.newer);
    expect(on.row("What reads what comes in")).toHaveTextContent("Caddy 2.11.9 is here, and 2.12.0 is out.");
    fireEvent.click(on.button("Fetch 2.12.0"));
    expect(on.fetches.fetch).toHaveBeenCalledTimes(2);
    expect(on.button("Remove")).toBeInTheDocument();
    on.setServer({ ...CADDY.newer, failed: "the connection was dropped" });
    expect(on.button("Fetch again")).toBeInTheDocument();
  });

  it("is told of in each state", () => {
    expect(webServerLine(null)).toBe("Not known yet.");
    expect(webServerLine(CADDY.fetching)).toContain("5.2 MB of 18.4 MB");
    expect(webServerLine(CADDY.here)).toContain("boxed in");
  });
});

describe("the name of its links", () => {
  it("is kept with its key, which a free one alone has", async () => {
    const on = mount(AT.none);
    fireEvent.click(on.button("Give it one"));
    const name = on.view.getByLabelText<HTMLInputElement>("The name of its links");
    expect(document.activeElement).toBe(name);
    expect(on.view.queryByLabelText("Your Duck DNS key")).toBeNull();
    expect(on.button("Save")).toHaveAttribute("aria-disabled", "true");
    fireEvent.click(on.button("Open Duck DNS"));
    expect(on.shell.open).toHaveBeenCalledWith("duckDns");
    fireEvent.input(name, { target: { value: ` https://Something.DuckDNS.org/` } });
    const key = on.view.getByLabelText<HTMLInputElement>("Your Duck DNS key");
    expect(key.type).toBe("password");
    expect(on.button("Save")).toHaveAttribute("aria-disabled", "true");
    fireEvent.input(key, { target: { value: " a-key " } });
    on.shell.save.mockRejectedValueOnce("That isn't a Duck DNS key.");
    fireEvent.click(on.button("Save"));
    await waitFor(() => expect(on.row("Keep it")).toHaveTextContent("That isn't a Duck DNS key."));
    expect(on.shell.save).toHaveBeenLastCalledWith("https://Something.DuckDNS.org/", "a-key");
    fireEvent.keyDown(name, { key: "Enter" });
    await waitFor(() => expect(on.view.queryByLabelText("The name of its links")).toBeNull());
    // One of their own has none, and the key that is kept isn't touched.
    fireEvent.click(on.button("Give it one"));
    fireEvent.input(on.view.getByLabelText("The name of its links"), { target: { value: "films.example.com" } });
    expect(on.view.queryByLabelText("Your Duck DNS key")).toBeNull();
    fireEvent.click(on.button("Save"));
    await waitFor(() => expect(on.shell.save).toHaveBeenLastCalledWith("films.example.com", null));
  });

  it("can be changed with the key that is kept, or left as it is", async () => {
    const on = mount(AT.ready);
    expect(on.row("The name of its links")).toHaveTextContent(`${NAME}. While the door is open, he has it lead to this home. It goes on leading here after that, where nothing answers.`);
    fireEvent.click(on.button("Change it"));
    expect(on.view.getByLabelText<HTMLInputElement>("The name of its links").value).toBe(NAME);
    fireEvent.click(on.button("Cancel"));
    expect(on.shell.save).not.toHaveBeenCalled();
    fireEvent.click(on.button("Change it"));
    fireEvent.click(on.button("Save"));
    await waitFor(() => expect(on.shell.save).toHaveBeenCalledWith(NAME, null));
  });

  it("says when it doesn't lead here", () => {
    const on = mount({ ...AT.ready, key: "unreadable" });
    const alert = () => within(on.row("The name of its links")).queryByRole("alert");
    expect(alert()).toHaveTextContent(`${NAME} needs its key`);
    on.setStatus({ ...AT.ready, led: { well: false, why: "Duck DNS turned it down." } });
    expect(alert()).toHaveTextContent("Duck DNS turned it down.");
    on.setStatus({ ...AT.ready, name: "films.example.com", key: "no" });
    expect(alert()).toBeNull();
    expect(on.row("The name of its links")).toHaveTextContent("It is yours to have lead to this home.");
  });
});

describe("Windows' firewall", () => {
  it("is asked for the one rule, and to take it away, while Windows asks the owner", async () => {
    const on = mount(AT.none);
    let answer!: () => void;
    on.shell.rule.mockImplementationOnce(() => new Promise((done) => (answer = done)));
    fireEvent.click(on.button("Let them in…"));
    expect(on.shell.rule).toHaveBeenCalledWith(true);
    fireEvent.click(on.button("Windows is asking…"));
    expect(on.shell.rule).toHaveBeenCalledTimes(1);
    // What Windows waits for is no reason to keep a door open.
    on.setStatus({ ...AT.trying, rule: "missing" });
    fireEvent.click(on.button("Close it"));
    expect(on.shell.tryIt).toHaveBeenCalledWith(false);
    answer();
    on.setStatus(AT.ready);
    on.shell.rule.mockRejectedValueOnce("Windows was told no, so nothing has changed.");
    fireEvent.click(await waitFor(() => on.button("Keep them out…")));
    expect(on.shell.rule).toHaveBeenLastCalledWith(false);
    await waitFor(() => expect(on.row("Windows' firewall")).toHaveTextContent("Windows was told no"));
    on.setStatus(AT.failed);
    expect(within(on.row("Windows' firewall")).queryByRole("button")).toBeNull();
    expect(on.row("Windows' firewall")).toHaveTextContent("delete that rule under Inbound Rules");
  });
});

describe("whether it is open", () => {
  it("is told, with what came to it", () => {
    const on = mount(AT.ready);
    expect(on.row("It is shut")).toHaveTextContent("Nothing listens there but while an evening is on.");
    on.setStatus(AT.trying);
    expect(on.row("It is open")).toHaveTextContent("For five minutes at most.");
    expect(on.row("Try it from outside")).toHaveTextContent(`https://${NAME}/hello says that the door is open.`);
    fireEvent.click(on.button("Close it"));
    expect(on.shell.tryIt).toHaveBeenCalledWith(false);
    on.setStatus(AT.refused);
    expect(on.row("It is opening")).toHaveTextContent("Nobody comes in before it has a certificate.");
    expect(within(on.row("Try it from outside")).getByRole("alert")).toHaveTextContent("the port isn't forwarded to this PC");
    on.setStatus(AT.evening);
    expect(on.row("It is open")).toHaveTextContent("For as long as the evening lasts. Plug this PC in: it stays awake for it, but on battery Windows lets it sleep all the same. So far 38 callers without a link were turned away.");
    on.setStatus(AT.failed);
    expect(within(on.row("It isn't open")).getByRole("alert")).toHaveTextContent("Windows has a rule that keeps everybody out.");
    on.setStatus({ ...AT.ready, turned: 1 });
    expect(on.row("It is shut")).toHaveTextContent("The last time it was open, one caller without a link was turned away.");
  });

  it("is the evening's while there is one, and is only opened again", async () => {
    const on = mount(AT.evening);
    const last = () => on.row("Try it from outside");
    expect(last()).toHaveTextContent("the evening's own link shows whether it can be reached");
    expect(within(last()).queryByRole("button")).toBeNull();
    on.setStatus({ ...AT.evening, opened: "failed", why: "Another program on this PC has port 443." });
    expect(last()).toHaveTextContent("Once you have seen to what keeps it shut");
    fireEvent.click(on.button("Open it again"));
    await waitFor(() => expect(on.shell.tryIt).toHaveBeenCalledWith(true));
    on.setStatus({ ...AT.evening, opened: "opening" });
    expect(within(last()).queryByRole("button")).toBeNull();
    // Once the port is forwarded there is no need to wait for the next asking.
    on.setStatus({ ...AT.refused, evening: true, trying: null });
    fireEvent.click(on.button("Open it again"));
    await waitFor(() => expect(on.shell.tryIt).toHaveBeenCalledTimes(2));
  });

  it("says so while it still waits for its certificate", () => {
    expect(doorLine({ ...AT.trying, opened: "opening", certificate: null })).toBe("Its certificate is fetched first, which can take a minute.");
    expect(doorLine({ ...AT.evening, turned: 0 })).toBe("For as long as the evening lasts. Plug this PC in: it stays awake for it, but on battery Windows lets it sleep all the same.");
    expect(doorLine({ ...AT.trying, opened: "opening" })).toBe("One moment…");
  });
});
