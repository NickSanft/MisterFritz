import { describe, expect, it } from "vitest";
import fixture from "./wire.fixture.json";
import protocolFixtures from "../shared/protocol.fixtures.json";
import { CompanionClient, subscribeFrame, type SocketLike } from "../shared/companion";
import { WIDGET_NAMES } from "../shared/protocol";
import { WIDGETS } from "../wallpaper/widgets/layout";
import { FED_CMD, WANTED, WIDGET_CMD, linkWidgets, sceneOnOf, wantedOf, type Handed } from "./widgetLink";

class FakeSocket implements SocketLike {
  sent: unknown[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((e: { data: unknown }) => void) | null = null;
  onclose: ((e: { code: number }) => void) | null = null;
  onerror: (() => void) | null = null;
  send(data: string | ArrayBuffer): void {
    if (typeof data === "string") this.sent.push(JSON.parse(data));
  }
  close(): void {}
  open(): void {
    this.onopen?.();
  }
  frame(f: unknown): void {
    this.onmessage?.({ data: JSON.stringify(f) });
  }
}

const sample = (type: string) => {
  const found = protocolFixtures.server.valid.find((e) => (e.frame as { type: string }).type === type);
  if (!found) throw new Error(`no ${type}`);
  return found.frame as Record<string, unknown>;
};

/** The settings as the shell sends them, with the scene on or off. */
const settings = (on: unknown, cards: object = {}, scene = "quiet") => ({ wallpaper: { on, scene }, cards: { ...fixture.cardsDefaults, ...cards }, audio: { muted: false } });
const settle = () => new Promise((r) => setTimeout(r, 0));

/** `answer` is what the settings asked for at start resolve to; never, by
 * default, so the scene is on (its default) until an event says. */
function harness(answer?: Promise<unknown>) {
  const sockets: FakeSocket[] = [];
  const client = new CompanionClient({
    socket: () => {
      const s = new FakeSocket();
      sockets.push(s);
      return s;
    },
    clock: { now: () => 0, setTimeout: () => 0, clearTimeout: () => {} },
    uuid: () => "7f3c2a10-0000-4000-8000-000000000001",
    wallNow: () => 0,
  });
  const handed: Handed[] = [];
  const fed: string[][] = [];
  let emit: (s: unknown) => void = () => {};
  const listening = { now: false, unlistened: 0 };
  const off = linkWidgets(client, {
    hand: async (w) => void handed.push(w),
    fed: async (names) => void fed.push(names),
    listen: async (cb) => {
      emit = cb;
      listening.now = true;
      return () => {
        listening.now = false;
        listening.unlistened += 1;
      };
    },
    ask: () => answer ?? new Promise(() => {}),
  });
  const connect = (caps: string[]) => {
    client.configure({ url: "ws://127.0.0.1:8001/companion", token: "t".repeat(43), client: { id: "desk", name: "Desk" } });
    const s = sockets[sockets.length - 1]!;
    s.open();
    s.frame({ ...sample("welcome"), server_caps: caps });
    return s;
  };
  const asked = (s: FakeSocket) =>
    s.sent.filter((f) => (f as { type: string }).type === "subscribe").map((f) => (f as { widgets: string[] }).widgets);
  return { asked, client, connect, emit: (s: unknown) => emit(s), fed, handed, listening, off, sockets };
}

describe("the widgets, for the study scene", () => {
  it("are the widgets the scene draws, asked for by name", () => {
    // Until the settings say, those there are at first: nobody's game is
    // looked at for a card they haven't asked for.
    expect([...WANTED]).toEqual(WIDGETS.filter((n) => fixture.cardsDefaults[n]));
    expect([...WANTED].sort()).toEqual(["agenda", "clock", "desk", "inbox", "weather"]);
    for (const name of WANTED) expect(WIDGET_NAMES).toContain(name);
    expect(WIDGET_CMD).toBe(fixture.commands.companionWidget.name);
    expect(fixture.commands.companionWidget.args).toEqual(["name", "ttlS", "payload"]);
    expect(FED_CMD).toBe(fixture.commands.companionWidgetsFed.name);
    expect(fixture.commands.companionWidgetsFed.args).toEqual(["names"]);
    const valid = protocolFixtures.client.valid.subscribe as { type: string; widgets: string[] };
    expect(subscribeFrame(valid.widgets)).toEqual(valid);
  });

  it("are asked for on every welcome whose brain offers them", () => {
    const h = harness();
    const s = h.connect(["text", "widgets"]);
    expect(s.sent.filter((f) => (f as { type: string }).type === "subscribe"))
      .toEqual([{ type: "subscribe", widgets: [...WANTED] }]);
    // Connected again: a new session asks again.
    h.client.reconnectNow();
    const again = h.sockets[h.sockets.length - 1]!;
    again.open();
    again.frame({ ...sample("welcome"), server_caps: ["text", "widgets"] });
    expect(again.sent.filter((f) => (f as { type: string }).type === "subscribe")).toHaveLength(1);
  });

  it("aren't asked while the link is down", () => {
    const h = harness();
    const s = h.connect(["text", "widgets"]);
    s.onclose?.({ code: 1006 });
    expect(h.client.status.link).not.toBe("online");
    const sent = s.sent.length;
    expect(h.client.subscribe(WANTED)).toBe(false);
    expect(s.sent).toHaveLength(sent);
  });

  it("aren't asked of a brain that doesn't offer them", () => {
    const h = harness();
    const s = h.connect(["text"]);
    expect(s.sent.some((f) => (f as { type: string }).type === "subscribe")).toBe(false);
    expect(h.client.subscribe(WANTED)).toBe(false);
  });

  it("are handed to the shell as they come, and no longer once unlinked", () => {
    const h = harness();
    const s = h.connect(["text", "widgets"]);
    s.frame({ type: "widget", name: "clock", payload: { time: "09:00" }, ttl_s: 120 });
    s.frame({ type: "widget", name: "desk", payload: {}, ttl_s: 0 });
    expect(h.handed).toEqual([
      { name: "clock", ttlS: 120, payload: { time: "09:00" } },
      { name: "desk", ttlS: 0, payload: {} },
    ]);
    h.off();
    s.frame({ type: "widget", name: "clock", payload: {}, ttl_s: 120 });
    expect(h.handed).toHaveLength(2);
  });

  it("are told to the shell as the brain answers which it feeds this desk", () => {
    const h = harness();
    const s = h.connect(["text", "widgets"]);
    // The brain's own sample, then an answer without the owner's.
    s.frame(sample("fed"));
    s.frame({ type: "fed", widgets: ["clock", "weather", "desk"] });
    s.frame({ type: "fed", widgets: [] });
    expect(h.fed).toEqual([sample("fed").widgets, ["clock", "weather", "desk"], []]);
    // One it can't read is let be.
    s.frame({ type: "fed", widgets: "clock" });
    s.frame({ type: "fed" });
    expect(h.fed).toHaveLength(3);
    h.off();
    s.frame({ type: "fed", widgets: ["clock"] });
    expect(h.fed).toHaveLength(3);
  });
});

describe("the widgets, only while the scene is on", () => {
  it("read whether it is on strictly from the settings", () => {
    expect(sceneOnOf(settings(true))).toBe(true);
    expect(sceneOnOf(settings(false))).toBe(false);
    for (const bad of [settings("no"), settings(undefined), { wallpaper: null }, {}, null, 3]) {
      expect(sceneOnOf(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  it("are asked for none while it is off, and anew as it is turned on and off", async () => {
    const h = harness();
    await settle();
    const s = h.connect(["text", "widgets"]);
    h.emit(settings(false));
    h.emit(settings(false));
    h.emit(settings(true));
    h.emit(settings(true));
    h.emit(settings("broken"));
    h.emit(settings(false));
    // One it can't read, while the scene is off, leaves it off.
    h.emit(settings("broken"));
    h.emit({});
    // Asked again only when what is wanted changes.
    expect(h.asked(s)).toEqual([[...WANTED], [], [...WANTED], []]);
  });

  it("aren't asked for a card the owner has hidden, but for what the rest go by", () => {
    const all = Object.fromEntries(WIDGETS.map((n) => [n, false]));
    expect(wantedOf(settings(true))).toEqual([...WANTED]);
    for (const n of ["desk", "agenda", "inbox"]) expect(wantedOf(settings(true, { [n]: false })), n).toEqual(WANTED.filter((w) => w !== n));
    // The clock's time and zone are the others'; the weather is his window's,
    // and its place the orrery's sun's.
    expect(wantedOf(settings(true, all))).toEqual(["clock"]);
    for (const scene of ["study", "orrery"]) expect(wantedOf(settings(true, all, scene)), scene).toEqual(["clock", "weather"]);
    expect(wantedOf(settings(true, { weather: false }))).not.toContain("weather");
    // One that says less is asked for as ever.
    expect(wantedOf(settings(true, { deskWords: false, agendaTitles: false, inboxSubjects: false }))).toEqual([...WANTED]);
    expect(wantedOf(settings(false, all, "study"))).toEqual([]);
    expect(wantedOf({ cards: all })).toBeNull();
    // Settings that name no cards hide none.
    expect(wantedOf({ wallpaper: { on: true } })).toEqual([...WANTED]);
  });

  it("are asked for anew as a card is hidden, and as it is shown", async () => {
    const h = harness();
    await settle();
    const s = h.connect(["text", "widgets"]);
    const less = WANTED.filter((w) => w !== "inbox");
    h.emit(settings(true, { inbox: false }));
    h.emit(settings(true, { inbox: false, deskWords: false }));
    h.emit(settings(true, { inbox: false, clock: false }));
    h.emit(settings(true));
    expect(h.asked(s)).toEqual([[...WANTED], less, [...WANTED]]);
    h.emit(settings(true, { inbox: false }));
    h.client.reconnectNow();
    const again = h.sockets[h.sockets.length - 1]!;
    again.open();
    again.frame({ ...sample("welcome"), server_caps: ["text", "widgets"] });
    expect(h.asked(again)).toEqual([less]);
  });

  it("are asked for none on a welcome while it is off", async () => {
    const h = harness();
    await settle();
    h.emit(settings(false));
    const s = h.connect(["text", "widgets"]);
    expect(h.asked(s)).toEqual([[]]);
    // Turned on while the link is down: the next welcome asks.
    s.onclose?.({ code: 1006 });
    h.emit(settings(true));
    expect(h.asked(s)).toEqual([[]]);
    h.client.reconnectNow();
    const again = h.sockets[h.sockets.length - 1]!;
    again.open();
    again.frame({ ...sample("welcome"), server_caps: ["text", "widgets"] });
    expect(h.asked(again)).toEqual([[...WANTED]]);
  });

  it("follow the settings asked for at start, unless an event came first", async () => {
    let answer: (s: unknown) => void = () => {};
    const h = harness(new Promise((ok) => (answer = ok)));
    await settle();
    const s = h.connect(["text", "widgets"]);
    answer(settings(false));
    await settle();
    expect(h.asked(s)).toEqual([[...WANTED], []]);

    let late: (s: unknown) => void = () => {};
    const k = harness(new Promise((ok) => (late = ok)));
    await settle();
    const t = k.connect(["text", "widgets"]);
    k.emit(settings(true));
    late(settings(false));
    await settle();
    expect(k.asked(t), "the event is newer than the answer").toEqual([[...WANTED]]);

    // Settings it can't read leave the scene on.
    const u = harness(Promise.resolve({ wallpaper: {} }));
    await settle();
    expect(u.asked(u.connect(["text", "widgets"]))).toEqual([[...WANTED]]);
  });

  it("no longer follow the settings once unlinked", async () => {
    const h = harness();
    await settle();
    const s = h.connect(["text", "widgets"]);
    h.off();
    expect(h.listening.unlistened).toBe(1);
    h.emit(settings(false));
    expect(h.asked(s)).toEqual([[...WANTED]]);
    // Unlinked while the question was out: its answer isn't heard.
    let answer: (s: unknown) => void = () => {};
    const k = harness(new Promise((ok) => (answer = ok)));
    await settle();
    const t = k.connect(["text", "widgets"]);
    k.off();
    answer(settings(false));
    await settle();
    expect(k.asked(t)).toEqual([[...WANTED]]);
    // Unlinked before it was listening: let go as soon as it is.
    let ready: () => void = () => {};
    const client = new CompanionClient({
      socket: () => new FakeSocket(),
      clock: { now: () => 0, setTimeout: () => 0, clearTimeout: () => {} },
      uuid: () => "7f3c2a10-0000-4000-8000-000000000002",
      wallNow: () => 0,
    });
    let unlistened = 0;
    let asked = 0;
    const off = linkWidgets(client, {
      hand: async () => {},
      fed: async () => {},
      listen: () => new Promise((ok) => (ready = () => ok(() => void (unlistened += 1)))),
      ask: async () => void (asked += 1),
    });
    off();
    ready();
    await settle();
    expect([unlistened, asked]).toEqual([1, 0]);
  });
});
