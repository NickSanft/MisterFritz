/** What the brain is told of the cinema on this PC (cinemaLink.ts). */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { CinemaSaid } from "../shared/companion";
import frames from "../shared/protocol.fixtures.json";
import { CINEMA_HERE_CMD, CINEMA_HERE_EVENT, linkCinema, parseCinemaSaid } from "./cinemaLink";
import fixture from "./wire.fixture.json";

const { type: _, ...HERE } = frames.client.valid.cinema as unknown as CinemaSaid & { type: string };

afterEach(() => vi.restoreAllMocks());

function harness(takes = true) {
  const heard: (() => void)[] = [];
  const reads: ((v: unknown) => void)[] = [];
  const client = {
    takesCinema: takes,
    cinema: vi.fn((_: CinemaSaid) => true),
    on: vi.fn((type: string, cb: () => void) => {
      expect(type).toBe("welcome");
      heard.push(cb);
      return () => void heard.splice(heard.indexOf(cb), 1);
    }),
  };
  const read = vi.fn(() => new Promise<unknown>((done) => void reads.push(done)));
  const link = linkCinema(client as never, read);
  const answer = async (v: unknown): Promise<void> => {
    reads.shift()!(v);
    for (let i = 0; i < 5; i++) await Promise.resolve();
  };
  return { client, read, link, answer, welcome: () => heard.forEach((cb) => cb()) };
}

describe("the shell's word", () => {
  it("is asked for by its name, and is read strictly", () => {
    expect(fixture.commands.cinemaHere).toEqual({ name: CINEMA_HERE_CMD, args: [] });
    expect(CINEMA_HERE_EVENT).toBe(fixture.events.cinemaHere);
    expect(parseCinemaSaid(HERE)).toEqual(HERE);
    expect(parseCinemaSaid({ ...HERE, line: null, disk: null })).not.toBeNull();
    const { word: __, ...wordless } = HERE;
    for (const bad of [null, "here", {}, wordless, { ...HERE, port: "1" }, { ...HERE, door: "ajar" }, { ...HERE, line: 1.5 }, { ...HERE, why: null }, { ...HERE, more: 1 }]) {
      expect(parseCinemaSaid(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  it("isn't kept, nor logged", () => {
    const src = readFileSync(fileURLToPath(new URL("./cinemaLink.ts", import.meta.url)), "utf8");
    for (const line of src.split("\n").filter((l) => l.includes("console."))) expect(line).not.toMatch(/said[,)]/);
  });
});

describe("telling him", () => {
  it("is done as he welcomes this desk, and as something of it changes", async () => {
    const on = harness();
    expect(on.read).not.toHaveBeenCalled();
    on.welcome();
    await on.answer(HERE);
    expect(on.client.cinema.mock.calls).toEqual([[HERE]]);
    void on.link.told();
    await on.answer({ ...HERE, door: "open" });
    expect(on.client.cinema).toHaveBeenLastCalledWith({ ...HERE, door: "open" });
    on.link.stop();
    on.welcome();
    expect(on.read).toHaveBeenCalledTimes(2);
  });

  it("isn't done where he doesn't take it: the shell isn't even asked", async () => {
    const on = harness(false);
    on.welcome();
    await on.link.told();
    expect(on.read).not.toHaveBeenCalled();
  });

  it("gives him the newest alone, however often it changes meanwhile", async () => {
    const on = harness();
    void on.link.told();
    void on.link.told();
    void on.link.told();
    expect(on.read).toHaveBeenCalledTimes(1);
    await on.answer({ ...HERE, wants: "old" });
    expect(on.client.cinema).not.toHaveBeenCalled();
    expect(on.read).toHaveBeenCalledTimes(2);
    await on.answer(HERE);
    expect(on.client.cinema.mock.calls).toEqual([[HERE]]);
  });

  it("goes on after a word that makes no sense, and after none", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const on = harness();
    void on.link.told();
    await on.answer({ port: 1 });
    on.read.mockRejectedValueOnce("not yet");
    await on.link.told();
    expect(warn).toHaveBeenCalledTimes(2);
    void on.link.told();
    await on.answer(HERE);
    expect(on.client.cinema).toHaveBeenCalledTimes(1);
    // What changes while it fails isn't lost.
    let fail!: (why: string) => void;
    on.read.mockReturnValueOnce(new Promise((_, no) => void (fail = no)));
    void on.link.told();
    void on.link.told();
    fail("not yet");
    await vi.waitFor(() => expect(on.read).toHaveBeenCalledTimes(5));
    await on.answer({ ...HERE, door: "open" });
    expect(on.client.cinema).toHaveBeenLastCalledWith({ ...HERE, door: "open" });
  });
});
