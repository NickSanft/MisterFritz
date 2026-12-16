/**
 * scripts/licences.mjs, which writes the licences the installer puts beside
 * the exe (plan 19, I6). CI runs it on what is really installed; here is
 * what it makes of packages made for it.
 */
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
// @ts-expect-error: a build script, with no types of its own
import { crates, gather, leftOut, packages } from "../scripts/licences.mjs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const OURS = path.join(root, "LICENSES");

let at: string;
beforeEach(() => {
  at = mkdtempSync(path.join(tmpdir(), "licences-"));
});
afterEach(() => rmSync(at, { recursive: true, force: true }));

/** A package's folder, with these files in it. */
function folder(name: string, files: Record<string, string>): string {
  const dir = path.join(at, name);
  mkdirSync(dir, { recursive: true });
  for (const [file, text] of Object.entries(files)) writeFileSync(path.join(dir, file), text);
  return dir;
}
const pkg = (name: string, more: object = {}) => ({
  name, version: "1.0.0", licence: "MIT", texts: ["MIT, by somebody"], source: `https://example.test/${name}`, ...more,
});

describe("what is in the app", () => {
  it("is every crate it needs to run, and those crates' own, and no test's or build's", () => {
    const crate = (name: string, files = { LICENSE: `${name}'s text` }) => ({
      id: name, name, version: "1.2.3", license: "MIT", manifest_path: path.join(folder(name, files), "Cargo.toml"),
    });
    const needs = (pkg: string, kind: string | null) => ({ pkg, dep_kinds: [{ kind }] });
    const found = crates({
      packages: ["app", "run", "deep", "tests", "builds"].map((n) => crate(n)),
      resolve: {
        root: "app",
        nodes: [
          { id: "app", deps: [needs("run", null), needs("tests", "dev"), needs("builds", "build")] },
          { id: "run", deps: [needs("deep", null), needs("app", null)] },
          { id: "deep", deps: [] }, { id: "tests", deps: [] }, { id: "builds", deps: [] },
        ],
      },
    });
    expect(found.map((c: { name: string }) => c.name)).toEqual(["run", "deep"]);
    expect(found[0]).toEqual({
      name: "run", version: "1.2.3", licence: "MIT", texts: ["run's text"], source: "https://crates.io/crates/run/1.2.3",
    });
  });

  it("is every package the pages need, and those packages' own, found as Node finds them", () => {
    const json = (more: object) => JSON.stringify({ version: "2.0.0", license: "ISC", ...more });
    folder("desk", { "package.json": json({ dependencies: { a: "*" }, devDependencies: { tool: "*" } }) });
    folder("desk/node_modules/a", { "package.json": json({ name: "a", dependencies: { "@b/c": "*" } }), LICENSE: "a's" });
    folder("desk/node_modules/@b/c", { "package.json": json({ name: "@b/c", dependencies: { a: "*" } }), "LICENCE.md": "c's" });
    const found = packages(path.join(at, "desk"));
    expect(found.map((p: { name: string }) => p.name)).toEqual(["a", "@b/c"]);
    expect(found[1]).toEqual({
      name: "@b/c", version: "2.0.0", licence: "ISC", texts: ["c's"], source: "https://www.npmjs.com/package/@b/c/v/2.0.0",
    });
    folder("desk", { "package.json": json({ dependencies: { gone: "*" } }) });
    expect(() => packages(path.join(at, "desk"))).toThrow("gone isn't installed");
  });

  it("comes with each text under any name one has, and not a .spdx, which is none", () => {
    const dir = folder("x", {
      "LICENSE-MIT": "1", "UNLICENSE": "2", "COPYING": "3", "NOTICE.txt": "4", "LICENSE.spdx": "no", "README.md": "no", "src-license.rs": "no",
    });
    folder("x/LICENSES", { MIT: "no" });
    const metadata = {
      packages: [{ id: "x", name: "x", version: "1", license: "MIT", manifest_path: path.join(dir, "Cargo.toml") }],
      resolve: { root: "app", nodes: [{ id: "app", deps: [{ pkg: "x", dep_kinds: [{ kind: null }] }] }, { id: "x", deps: [] }] },
    };
    expect(crates(metadata)[0].texts.sort()).toEqual(["1", "2", "3", "4"]);
  });
});

describe("the whole text", () => {
  it("names each with its licence and source, and gives each text once", () => {
    const text: string = gather(
      [
        pkg("b", { licence: "MIT/Apache-2.0", texts: ["MIT,  \r\nby somebody\r\n\r\n"] }),
        pkg("a", { licence: "(MIT OR Apache-2.0) AND Unicode-3.0", texts: ["MIT,\nby somebody"] }), pkg("c", { texts: ["its own"] }),
      ],
      {}, ["The typefaces\r\n"],
    );
    expect(text).toContain("a 1.0.0: (MIT OR Apache-2.0) AND Unicode-3.0, https://example.test/a\nb 1.0.0: MIT/Apache-2.0, https://example.test/b\n");
    expect(text).toContain("For a, b:\n\nMIT,\nby somebody\n");
    expect(text.split("by somebody")).toHaveLength(2);
    expect(text).toContain("For c:\n\nits own\n");
    expect(text).toContain("=\nThe typefaces\n");
    expect(text).toContain("brain\\LICENSES.txt");
    expect(text).not.toContain("\r");
  });

  it("isn't written for a licence nobody has looked at, or none, or one with no text", () => {
    for (const [licence, why] of [["GPL-3.0", "a 1.0.0 is under GPL-3.0, which nobody has looked at"], ["MIT/GPL-2.0", "under MIT/GPL-2.0"],
      ["Apache-2.0 WITH LLVM-exception", "nobody has looked at"], ["", "a 1.0.0 declares no licence"]]) {
      expect(() => gather([pkg("a", { licence })], {}, []), licence).toThrow(why);
    }
    expect(() => gather([pkg("a", { texts: [] }), pkg("b", { texts: [] })], {}, [])).toThrow(/a 1\.0\.0 carries no licence text.*\n.*b 1\.0\.0 carries/);
  });

  it("takes a text left out from ours, and the MPL's from where it is", () => {
    const text: string = gather(
      [pkg("a", { texts: [] }), pkg("selectors", { licence: "MPL-2.0", texts: [] }), pkg("cssparser", { licence: "MPL-2.0", texts: ["the MPL"] })],
      { a: "a's, from its repository" }, [],
    );
    expect(text).toContain("For a:\n\na's, from its repository\n");
    expect(text).toContain("For cssparser, selectors:\n\nthe MPL\n");
  });
});

describe("the texts of ours", () => {
  it("each say which packages they are for, all of them in the app", () => {
    const ours = leftOut(path.join(OURS, "left-out"));
    const lock = readFileSync(path.join(root, "src-tauri", "Cargo.lock"), "utf8");
    const pages = JSON.parse(readFileSync(path.join(root, "package.json"), "utf8")).dependencies;
    expect(Object.keys(ours).length).toBeGreaterThan(5);
    for (const [name, text] of Object.entries(ours)) {
      expect(lock.includes(`name = "${name}"`) || name in pages, `${name} isn't in the app any more`).toBe(true);
      expect(text, name).toMatch(/copyright/i);
    }
    folder("bad", { "x.txt": "MIT\n\nCopyright somebody" });
    expect(() => leftOut(path.join(at, "bad"))).toThrow("x.txt doesn't say which packages it is for");
  });

  it("are whole texts, beside what is no package", () => {
    const whole = readdirSync(OURS).filter((f) => f.endsWith(".txt"));
    expect(whole).toEqual(expect.arrayContaining(["DivoraVoiceMod.txt", "SpaceMono-OFL.txt", "WebView2Loader.txt", "fritz-model.txt"]));
    expect(readFileSync(path.join(OURS, "WebView2Loader.txt"), "utf8")).toMatch(/Copyright \(C\) Microsoft Corporation[^]*SUCH DAMAGE\.\s*$/);
  });
});
