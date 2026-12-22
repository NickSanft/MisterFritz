/**
 * What he said's wire, words and colours (R3): the commands it calls, by
 * the names the shell has (wire.fixture.json), the entries it reads, how
 * each is shown and copied, and text that is AA on its window in every
 * mood and theme.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import { COMBOS, contrast, token } from "../shared/testContrast";
import { CMD, KEEP, KEPT_EVENT, args, close, merged, now, openLink, parseEntry, type Entry } from "./api";
import { asideOf, copyOf, kindOf, piecesOf, replyOf, timeOf } from "./view";

const CSS = readFileSync(fileURLToPath(new URL("./said.css", import.meta.url)), "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
const MAIN_TSX = readFileSync(fileURLToPath(new URL("./main.tsx", import.meta.url)), "utf8");
const SAID_RS = readFileSync(fileURLToPath(new URL("../../src-tauri/src/said.rs", import.meta.url)), "utf8");

const sample = fixture.saidSample as unknown as Entry;
const entry = (n: number, more: Partial<Entry> = {}): Entry => ({ ...sample, n, ...more });

describe("its wire", () => {
  it("calls the commands the shell registers, and hears the event it sends", () => {
    const c = fixture.commands;
    expect(CMD.now).toBe(c.saidNow.name);
    expect(c.saidNow.args).toEqual([]);
    expect(CMD.close).toBe(c.saidClose.name);
    expect(c.saidClose.args).toEqual([]);
    expect(CMD.open).toBe(c.saidOpen.name);
    expect(Object.keys(args.open("https://a.example"))).toEqual(c.saidOpen.args);
    expect(KEPT_EVENT).toBe(fixture.events.saidKept);
    expect(SAID_RS).toContain(`pub const KEEP: usize = ${KEEP};`);
  });

  it("reads the shell's entries strictly", () => {
    expect(parseEntry(sample)).toEqual(sample);
    for (const kind of fixture.saidKinds) expect(parseEntry({ ...sample, kind })?.kind).toBe(kind);
    expect(parseEntry({ ...sample, asked: null, apology: "Forgive me, sir." })).not.toBeNull();
    for (const bad of [
      null,
      [],
      "x",
      { ...sample, n: 0 },
      { ...sample, n: 1.5 },
      { ...sample, at: -1 },
      { ...sample, kind: "tour" },
      { ...sample, reply: null },
      { ...sample, asked: 3 },
      { ...sample, apology: false },
      { ...sample, notices: [1] },
      { ...sample, notices: "a" },
      { ...sample, cut: "no" },
      { ...sample, pictures: -2 },
    ]) {
      expect(parseEntry(bad), JSON.stringify(bad)).toBeNull();
    }
    // It keeps its own copy of the notices.
    const raw = { ...sample, notices: ["a"] };
    const read = parseEntry(raw)!;
    raw.notices.push("b");
    expect(read.notices).toEqual(["a"]);
  });

  it("keeps the last twenty, oldest first, each once", () => {
    expect(merged([entry(2), entry(1)], [entry(3)]).map((e) => e.n)).toEqual([1, 2, 3]);
    // The one held stays, the very same: asked again, nothing is drawn again.
    const held = [entry(1, { reply: "old" })];
    expect(merged(held, [entry(1, { reply: "new" })])).toBe(held);
    expect(merged(held, [])).toBe(held);
    const more = merged(held, [entry(1), entry(2)]);
    expect(more[0]).toBe(held[0]);
    expect(more.map((e) => e.n)).toEqual([1, 2]);
    const many = Array.from({ length: 30 }, (_, i) => entry(i + 1));
    expect(merged([], many).map((e) => e.n)).toEqual(Array.from({ length: KEEP }, (_, i) => i + 11));
  });

  it("asks for them all, leaving out what it can't read, and closes", async () => {
    const call = vi.fn(async (cmd: string) => (cmd === CMD.now ? [sample, { nope: 1 }] : undefined));
    expect(await now(call as never)).toEqual([sample]);
    expect(call).toHaveBeenCalledWith("said_now", {});
    expect(await now((async () => "x") as never)).toEqual([]);
    await close(call as never);
    expect(call).toHaveBeenLastCalledWith("said_close", {});
    await openLink("https://example.com/rain", call as never);
    expect(call).toHaveBeenLastCalledWith("said_open", { url: "https://example.com/rain" });
  });

  it("listens, then asks, and asks again with the keyboard", () => {
    const listening = MAIN_TSX.indexOf("await listen<unknown>(KEPT_EVENT, (e) => {");
    const asks = MAIN_TSX.indexOf("void ask();");
    expect(listening).toBeGreaterThan(0);
    expect(asks).toBeGreaterThan(listening);
    expect(MAIN_TSX).toContain('window.addEventListener("focus", () => void ask());');
    expect(MAIN_TSX).toContain('document.addEventListener("contextmenu", (e) => e.preventDefault());');
    // No click takes the window to a link: the shell opens it.
    expect(MAIN_TSX).toContain('for (const type of ["click", "auxclick"]) {\n    document.addEventListener(type, (e) => {\n      if (e.target instanceof Element && e.target.closest("a")) e.preventDefault();');
    expect(MAIN_TSX).toContain("open={(url) => void openLink(url).catch(() => undefined)}");
  });
});

describe("its words", () => {
  it("shows the time as the clock reads", () => {
    expect(timeOf(Date.UTC(2026, 11, 21, 15, 5), "en-US", "UTC")).toBe("3:05 PM");
    expect(timeOf(Date.UTC(2026, 11, 21, 9, 0), "en-US", "UTC")).toBe("9:00 AM");
  });

  it("names a reminder and a note, not a turn", () => {
    expect([kindOf(entry(1)), kindOf(entry(1, { kind: "reminder" })), kindOf(entry(1, { kind: "note" }))]).toEqual([null, "Reminder", "A note"]);
  });

  it("shows his reply as the bubble did, but with each link's whole address, and what his tools did and the pictures", () => {
    expect(replyOf(sample)).toBe("Two things, sir: the dentist at 3, and the forecast (https://example.com/rain) says rain.");
    expect(asideOf(sample)).toBe("Looking at your calendar");
    expect(asideOf(entry(1, { notices: ["a", "b"], pictures: 2 }))).toBe("a · b · 2 pictures");
    expect(asideOf(entry(1, { notices: [], pictures: 1 }))).toBe("1 picture");
    expect(asideOf(entry(1, { notices: [], pictures: 0 }))).toBeNull();
  });

  it("copies who said what, as text", () => {
    expect(copyOf(sample)).toBe("You: What's on today?\nFritz: Two things, sir: the dentist at 3, and the forecast (https://example.com/rain) says rain.");
    expect(copyOf(entry(1, { asked: null, reply: "Ow", cut: true, apology: "Forgive me, sir." }))).toBe("Fritz: Ow\n\nForgive me, sir. (cut off)");
    expect(copyOf(entry(1, { kind: "reminder", asked: null, reply: "Stretch, sir." }))).toBe("Reminder: Stretch, sir.");
    expect(copyOf(entry(1, { asked: "hello?", reply: "", apology: null }))).toBe("You: hello?");
  });
});

describe("its links", () => {
  it("are each web address in the text, without what the sentence put after it", () => {
    expect(piecesOf("no links here")).toEqual(["no links here"]);
    expect(piecesOf("")).toEqual([]);
    expect(piecesOf("the forecast (https://example.com/rain) says rain.")).toEqual(["the forecast (", { url: "https://example.com/rain" }, ") says rain."]);
    expect(piecesOf("See https://a.example/x.")).toEqual(["See ", { url: "https://a.example/x" }, "."]);
    expect(piecesOf("Mars (https://en.wikipedia.org/wiki/Mars_(planet))")).toEqual(["Mars (", { url: "https://en.wikipedia.org/wiki/Mars_(planet)" }, ")"]);
    expect(piecesOf("https://a.example, http://b.example:8001/p?q=1#f!")).toEqual([{ url: "https://a.example" }, ", ", { url: "http://b.example:8001/p?q=1#f" }, "!"]);
    expect(piecesOf('"https://a.example/q" and <https://b.example>')).toEqual(['"', { url: "https://a.example/q" }, '" and <', { url: "https://b.example" }, ">"]);
    expect(piecesOf("HTTPS://UP.EXAMPLE/x")).toEqual([{ url: "HTTPS://UP.EXAMPLE/x" }]);
    // A backslash ends it: what follows isn't the host a browser opens.
    expect(piecesOf("https://evil.example\\@weather.gov/")).toEqual([{ url: "https://evil.example" }, "\\@weather.gov/"]);
    // No host, no link; nor any other kind of address.
    expect(piecesOf("https:// and https:///x and ftp://f.example and javascript:alert(1)")).toEqual(["https:// and https:///x and ftp://f.example and javascript:alert(1)"]);
  });
});

describe("its colours", () => {
  it("are AA (4.5:1) on its window in every mood and theme", () => {
    expect(CSS).toMatch(/\.said \{[^}]*background:\s*var\(--surface-1\)/);
    expect(CSS).toMatch(/\.said button \{[^}]*background:\s*var\(--surface-2\)/);
    for (const [name, selectors] of Object.entries(COMBOS)) {
      const panel = token("--surface-1", selectors);
      const button = token("--surface-2", selectors);
      for (const text of ["--text-hi", "--text-mid"]) {
        expect(contrast(token(text, selectors), panel), `${text} on ${name}`).toBeGreaterThanOrEqual(4.5);
        expect(contrast(token(text, selectors), button), `${text} on a button, ${name}`).toBeGreaterThanOrEqual(4.5);
      }
    }
  });

  it("never use the dimmer text tokens, and ring the keyboard's place in the text's colour", () => {
    expect(CSS).not.toMatch(/--text-lo\b/);
    expect(CSS).not.toMatch(/--text-dim\b/);
    for (const used of CSS.matchAll(/(?<![-\w])color:\s*var\((--text-[\w-]+)\)/g)) {
      expect(["--text-hi", "--text-mid"], used[0]).toContain(used[1]);
    }
    expect(CSS).toMatch(/\.said button:focus-visible,\s*\.said-list:focus-visible,\s*\.said-link:focus-visible \{\s*outline: 2px solid var\(--text-hi\);/);
    expect(CSS).toMatch(/\.said-link \{\s*color: var\(--text-hi\);\s*text-decoration: underline;/);
    expect(CSS).toMatch(/@media \(forced-colors: active\)[\s\S]*\.said \{\s*border-color: CanvasText;/);
  });
});
