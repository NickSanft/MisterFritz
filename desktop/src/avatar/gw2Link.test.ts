/**
 * Settings › About you's Guild Wars 2, the page's part (gw2Link.ts): what the shell
 * hands over is sent on, and the shell is answered once, with the brain's
 * words or why there are none. The key is never logged.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it, vi } from "vitest";
import fixture from "./wire.fixture.json";
import type { Gw2Sent, LinkStatus, PlexAsked } from "../shared/companion";
import type { BannerAction, Gw2Action, ServerFrame } from "../shared/protocol";
import {
  AFRESH_EVENT,
  BANNER_EVENT,
  GW2_ANSWER_CMD,
  GW2_EVENT,
  GW2_PAGE_WAIT_MS,
  answerArgs,
  answerGw2,
  askIdOf,
  linkGw2,
  parseGw2Ask,
  parsePlexAsked,
  PLEX_EVENT,
  type Gw2Answer,
  type Gw2Timers,
} from "./gw2Link";

const KEY = "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9";

type Frame<K extends ServerFrame["type"]> = Extract<ServerFrame, { type: K }>;

class FakeClient {
  sent: { askId: string; action: Gw2Action | BannerAction | "afresh"; key?: string }[] = [];
  next: Gw2Sent = "sent";
  frames = new Map<string, Set<(f: never) => void>>();
  links = new Set<(s: LinkStatus) => void>();
  gw2(askId: string, action: Gw2Action, key?: string): Gw2Sent {
    if (this.next === "sent") this.sent.push(key === undefined ? { askId, action } : { askId, action, key });
    return this.next;
  }
  afresh(askId: string): Gw2Sent {
    if (this.next === "sent") this.sent.push({ askId, action: "afresh" });
    return this.next;
  }
  banner(askId: string, action: BannerAction): Gw2Sent {
    if (this.next === "sent") this.sent.push({ askId, action });
    return this.next;
  }
  plexes: [string, PlexAsked][] = [];
  plex(askId: string, asked: PlexAsked): Gw2Sent {
    if (this.next === "sent") this.plexes.push([askId, asked]);
    return this.next;
  }
  on<K extends ServerFrame["type"]>(type: K, cb: (f: Frame<K>) => void): () => void {
    const set = this.frames.get(type) ?? new Set();
    this.frames.set(type, set);
    set.add(cb as (f: never) => void);
    return () => void set.delete(cb as (f: never) => void);
  }
  onLink(cb: (s: LinkStatus) => void): () => void {
    this.links.add(cb);
    return () => void this.links.delete(cb);
  }
  // What the brain (or the link) does:
  frame<K extends ServerFrame["type"]>(f: Frame<K>): void {
    for (const cb of this.frames.get(f.type) ?? []) (cb as (f: Frame<K>) => void)(f);
  }
  link(link: LinkStatus["link"]): void {
    const s: LinkStatus = { link, reason: null, retryIn: null, identity: null, displayName: null, threadId: null, serverCaps: [] };
    for (const cb of this.links) cb(s);
  }
}

class FakeTimers implements Gw2Timers {
  pending = new Map<number, { cb: () => void; ms: number }>();
  private n = 0;
  set(cb: () => void, ms: number): unknown {
    this.pending.set(++this.n, { cb, ms });
    return this.n;
  }
  clear(handle: unknown): void {
    this.pending.delete(handle as number);
  }
  fire(): void {
    for (const [h, { cb }] of [...this.pending]) {
      this.pending.delete(h);
      cb();
    }
  }
}

function harness() {
  const client = new FakeClient();
  const timers = new FakeTimers();
  const answers: [number, Gw2Answer][] = [];
  const link = linkGw2(client, async (id, a) => void answers.push([id, a]), timers);
  return { client, timers, answers, link };
}

const said = (askId: string, text = "I hold no Guild Wars 2 key of yours.", held: boolean | null = false): Frame<"gw2_said"> => ({
  type: "gw2_said",
  ask_id: askId,
  text,
  enabled: true,
  held,
});

afterEach(() => vi.restoreAllMocks());

describe("what the shell hands over", () => {
  it("is the fixture's event, answered by the fixture's command", () => {
    expect(GW2_EVENT).toBe(fixture.events.companionGw2);
    expect(AFRESH_EVENT).toBe(fixture.events.companionAfresh);
    expect(BANNER_EVENT).toBe(fixture.events.companionBanner);
    expect(PLEX_EVENT).toBe(fixture.events.companionPlex);
    expect(GW2_ANSWER_CMD).toBe(fixture.commands.companionGw2Answer.name);
    expect(Object.keys(answerArgs(3, { refused: "silent" }))).toEqual(fixture.commands.companionGw2Answer.args);
  });

  it("is a numbered action of the protocol's, a key with register alone", () => {
    expect(parseGw2Ask({ id: 3, action: "status" })).toEqual({ id: 3, action: "status" });
    expect(parseGw2Ask({ id: 4, action: "register", key: KEY })).toEqual({ id: 4, action: "register", key: KEY });
    expect(parseGw2Ask({ id: 5, action: "forget", key: null })).toEqual({ id: 5, action: "forget" });
    for (const bad of [null, [], "x", { action: "status" }, { id: 0, action: "status" }, { id: 1.5, action: "status" },
      { id: -1, action: "status" }, { id: 1, action: "delete" }, { id: 1, action: "register" },
      { id: 1, action: "register", key: 7 }, { id: 1, action: "status", key: KEY }]) {
      expect(parseGw2Ask(bad), JSON.stringify(bad)).toBeNull();
    }
    expect(askIdOf(12)).toBe("gw2-12");
  });
});

describe("the page's part", () => {
  it("sends it on, and answers with the brain's words", () => {
    const h = harness();
    h.link.ask({ id: 7, action: "register", key: KEY });
    expect(h.client.sent).toEqual([{ askId: "gw2-7", action: "register", key: KEY }]);
    expect(h.answers).toEqual([]);
    h.client.frame(said("gw2-7", "I have your key for Example.1234, ending in E8F9.", true));
    expect(h.answers).toEqual([[7, { text: "I have your key for Example.1234, ending in E8F9.", enabled: true, held: true }]]);
    expect(h.timers.pending.size, "its wait is over").toBe(0);
  });

  it("answers once, and only what it asked", () => {
    const h = harness();
    h.link.ask({ id: 1, action: "status" });
    h.client.frame(said("gw2-99"));
    expect(h.answers).toEqual([]);
    h.client.frame(said("gw2-1"));
    h.client.frame(said("gw2-1"));
    h.timers.fire();
    expect(h.answers).toHaveLength(1);
  });

  it("asks the same request once", () => {
    const h = harness();
    h.link.ask({ id: 1, action: "status" });
    h.link.ask({ id: 1, action: "status" });
    expect(h.client.sent).toHaveLength(1);
  });

  it("says at once why the client didn't send it", () => {
    for (const why of ["offline", "not_private", "bad"] as const) {
      const h = harness();
      h.client.next = why;
      h.link.ask({ id: 2, action: "register", key: KEY });
      expect(h.answers, why).toEqual([[2, { refused: why }]]);
      expect(h.timers.pending.size).toBe(0);
    }
  });

  it("says when the brain refused the frame, under its id", () => {
    const h = harness();
    h.link.ask({ id: 3, action: "status" });
    h.link.ask({ id: 4, action: "forget" });
    h.client.frame({ type: "error", turn_id: "gw2-3", code: "bad_frame", text: "x" });
    expect(h.answers).toEqual([[3, { refused: "bad_frame" }]]);
    // A turn's error is no business of this.
    h.client.frame({ type: "error", turn_id: "gw2-4", code: "busy", text: "x" });
    h.client.frame({ type: "error", turn_id: "7f3c2a10-4b5e-4f6a-9c8d-0e1f2a3b4c5d", code: "bad_frame", text: "x" });
    expect(h.answers).toHaveLength(1);
  });

  it("takes a refusal naming no frame for a brain that doesn't know the form", () => {
    const h = harness();
    h.link.ask({ id: 5, action: "status" });
    h.link.ask({ id: 6, action: "forget" });
    h.client.frame({ type: "error", turn_id: null, code: "bad_frame", text: "x" });
    expect(h.answers).toEqual([[5, { refused: "unsupported" }], [6, { refused: "unsupported" }]]);
  });

  it("says when the link dropped first", () => {
    const h = harness();
    h.link.ask({ id: 8, action: "register", key: KEY });
    h.client.link("online");
    expect(h.answers).toEqual([]);
    h.client.link("offline");
    expect(h.answers).toEqual([[8, { refused: "dropped" }]]);
  });

  it("says when the brain never answered", () => {
    const h = harness();
    h.link.ask({ id: 9, action: "status" });
    expect([...h.timers.pending.values()].map((p) => p.ms)).toEqual([GW2_PAGE_WAIT_MS]);
    h.timers.fire();
    expect(h.answers).toEqual([[9, { refused: "silent" }]]);
    h.client.frame(said("gw2-9"));
    expect(h.answers, "a late answer is let be").toHaveLength(1);
  });

  it("lets go when stopped", () => {
    const h = harness();
    h.link.ask({ id: 10, action: "status" });
    h.link.stop();
    h.client.frame(said("gw2-10"));
    h.client.link("offline");
    expect(h.answers).toEqual([]);
    expect(h.timers.pending.size).toBe(0);
    expect([...h.client.frames.values()].every((s) => s.size === 0), "no frame listened for").toBe(true);
    expect(h.client.links.size, "nor the link").toBe(0);
  });

  it("never logs the key, whatever becomes of it", () => {
    const spies = (["log", "info", "debug", "warn", "error"] as const).map((m) => vi.spyOn(console, m).mockImplementation(() => {}));
    // Refused here, refused by the client, and each way an answer comes.
    let h = harness();
    h.link.ask({ id: 0, action: "register", key: KEY });
    h.link.ask({ action: "register", key: KEY });
    for (const why of ["offline", "not_private", "bad"] as const) {
      h = harness();
      h.client.next = why;
      h.link.ask({ id: 1, action: "register", key: KEY });
    }
    const outcomes: ((h: ReturnType<typeof harness>) => void)[] = [
      (h) => h.client.frame(said("gw2-2")),
      (h) => h.client.frame({ type: "error", turn_id: "gw2-2", code: "bad_frame", text: "x" }),
      (h) => h.client.frame({ type: "error", turn_id: null, code: "bad_frame", text: "x" }),
      (h) => h.client.link("offline"),
      (h) => h.timers.fire(),
    ];
    for (const end of outcomes) {
      h = harness();
      h.link.ask({ id: 2, action: "register", key: KEY });
      end(h);
      expect(h.answers).toHaveLength(1);
    }
    expect(spies.some((s) => s.mock.calls.length > 0), "something was logged").toBe(true);
    const logged = JSON.stringify(spies.flatMap((s) => s.mock.calls), (_k, v) => (v instanceof Error ? String(v) : v));
    for (let i = 0; i + 8 <= KEY.length; i++) expect(logged).not.toContain(KEY.slice(i, i + 8));
  });
});

describe("a new conversation", () => {
  const begun = (askId: string, done = true): Frame<"afresh_said"> => ({ type: "afresh_said", ask_id: askId, text: "A new one, then.", done });

  it("is sent on, and answered with the brain's words, done or not", () => {
    for (const done of [true, false]) {
      const h = harness();
      h.link.afresh({ id: 7 });
      expect(h.client.sent).toEqual([{ askId: "afresh-7", action: "afresh" }]);
      h.client.frame(begun("afresh-8"));
      expect(h.answers).toEqual([]);
      h.client.frame(begun("afresh-7", done));
      h.client.frame(begun("afresh-7", !done));
      expect(h.answers).toEqual([[7, { text: "A new one, then.", done }]]);
      expect(h.timers.pending.size).toBe(0);
    }
  });

  it("says why there is no answer, as the form does", () => {
    const ends: [string, (h: ReturnType<typeof harness>) => void][] = [
      ["unsupported", (h) => h.client.frame({ type: "error", turn_id: null, code: "bad_frame", text: "x" })],
      ["dropped", (h) => h.client.link("offline")],
      ["silent", (h) => h.timers.fire()],
    ];
    for (const [refused, end] of ends) {
      const h = harness();
      h.link.afresh({ id: 3 });
      end(h);
      expect(h.answers).toEqual([[3, { refused }]]);
    }
    const h = harness();
    h.client.next = "offline";
    h.link.afresh({ id: 3 });
    expect(h.answers).toEqual([[3, { refused: "offline" }]]);
  });

  it("is what an older brain doesn't know, and not the key it is at", () => {
    const h = harness();
    h.link.ask({ id: 1, action: "register", key: "k" });
    h.link.afresh({ id: 2 });
    h.client.frame({ type: "error", turn_id: null, code: "bad_frame", text: "x" });
    expect(h.answers).toEqual([[2, { refused: "unsupported" }]]);
    h.client.frame({ type: "gw2_said", ask_id: "gw2-1", text: "I have it.", enabled: true, held: true });
    expect(h.answers.at(-1)).toEqual([1, { text: "I have it.", enabled: true, held: true }]);
  });

  it("stops what he is saying aloud first", () => {
    const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
    expect(main).toMatch(/listen<unknown>\(AFRESH_EVENT, \(e\) => \{\n {4}neverMind\(\);\n {4}gw2\.afresh\(e\.payload\);\n {2}\}\);/);
  });

  it("is nothing without its number", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const h = harness();
    for (const bad of [null, {}, { id: 0 }, { id: "3" }]) h.link.afresh(bad);
    expect(h.client.sent).toEqual([]);
    expect(warn).toHaveBeenCalledTimes(4);
  });
});

describe("his banner on Discord", () => {
  it("is asked about, and answered with the brain's words and the picture", () => {
    const h = harness();
    h.link.banner({ id: 7, action: "put_up" });
    expect(h.client.sent).toEqual([{ askId: "banner-7", action: "put_up" }]);
    h.client.frame({ type: "banner_said", ask_id: "banner-7", text: "It is up.", up: true, picture: "iVBO" });
    expect(h.answers).toEqual([[7, { text: "It is up.", up: true, picture: "iVBO" }]]);
    h.client.next = "offline";
    h.link.banner({ id: 8, action: "status" });
    expect(h.answers.at(-1)).toEqual([8, { refused: "offline" }]);
  });

  it("is what an older brain doesn't know, before all it was asked besides", () => {
    const h = harness();
    h.link.ask({ id: 1, action: "status" });
    h.link.afresh({ id: 2 });
    h.link.banner({ id: 3, action: "status" });
    const refuse = () => h.client.frame({ type: "error", turn_id: null, code: "bad_frame", text: "x" });
    refuse();
    expect(h.answers).toEqual([[3, { refused: "unsupported" }]]);
    refuse();
    expect(h.answers.at(-1)).toEqual([2, { refused: "unsupported" }]);
    refuse();
    expect(h.answers.at(-1)).toEqual([1, { refused: "unsupported" }]);
  });

  it("is nothing without its number and what to do", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const h = harness();
    for (const bad of [null, {}, { id: 3 }, { action: "status" }, { id: 3, action: "burn" }]) h.link.banner(bad);
    expect(h.client.sent).toEqual([]);
    expect(warn).toHaveBeenCalledTimes(5);
  });
});

describe("the owner's films", () => {
  const SAID = { text: "", done: true, state: null, places: [], people: null, cinema: null };

  it("are asked about, and answered with all the brain says", () => {
    const h = harness();
    h.link.plex({ id: 7, ask: { action: "place", place: "1234567890123456789", who: "named", folder: null } });
    expect(h.client.plexes).toEqual([["plex-7", { action: "place", place: "1234567890123456789", who: "named" }]]);
    h.client.frame({ type: "plex_said", ask_id: "plex-7", ...SAID });
    expect(h.answers).toEqual([[7, SAID]]);
    h.client.next = "offline";
    h.link.plex({ id: 8, ask: { action: "status" } });
    expect(h.answers.at(-1)).toEqual([8, { refused: "offline" }]);
  });

  it("are the first an older brain doesn't know", () => {
    const h = harness();
    h.link.banner({ id: 1, action: "status" });
    h.link.plex({ id: 2, ask: { action: "status" } });
    h.client.frame({ type: "error", turn_id: null, code: "bad_frame", text: "x" });
    expect(h.answers).toEqual([[2, { refused: "unsupported" }]]);
  });

  it("are nothing without a number and an action, nor with more than words", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const h = harness();
    const bad = [null, {}, { id: 3 }, { ask: { action: "status" } }, { id: 3, ask: { action: "burn" } }, { id: 3, ask: "status" },
      { id: 3, ask: { action: "place", place: 1088, who: "off" } }];
    for (const one of bad) h.link.plex(one);
    expect(h.client.plexes).toEqual([]);
    expect(warn).toHaveBeenCalledTimes(bad.length);
    expect(parsePlexAsked({ action: "scan", library: "1", more: "x" }), "only what the protocol has").toEqual({ action: "scan", library: "1" });
    expect(parsePlexAsked({ action: "end_evening", evening: "0123456789abcdef" })).toEqual({ action: "end_evening", evening: "0123456789abcdef" });
  });
});

describe("answering the shell", () => {
  it("calls its command with the request's number", async () => {
    const calls: [string, Record<string, unknown>][] = [];
    await answerGw2(3, { refused: "silent" }, async (cmd, args) => void calls.push([cmd, args]));
    expect(calls).toEqual([["companion_gw2_answer", { id: 3, answer: { refused: "silent" } }]]);
  });

  it("warns, and goes on, when the shell won't take it", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    await answerGw2(3, { refused: "silent" }, async () => {
      throw new Error("gone");
    });
    expect(warn).toHaveBeenCalledWith("avatar: companion_gw2_answer failed", expect.any(Error));
  });
});
