/**
 * three-vrm and its animation package move in step (plans/18-fritz-model.md,
 * M2): both pinned exactly, to one version; the lockfile resolving each to
 * it; and every @pixiv VRM package there at that version, with exactly one
 * three-vrm-core, so the animation package never brings a second core whose
 * humanoid isn't the page's.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const read = (rel: string) => readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8");
const BOTH = ["@pixiv/three-vrm", "@pixiv/three-vrm-animation"];

/** What is out of step between `pkg` (package.json) and `lock`
 * (pnpm-lock.yaml); none when they agree. */
function pinProblems(pkg: { dependencies?: Record<string, string> }, lock: string): string[] {
  // pnpm writes its own lockfile first, as a YAML document of its own; the
  // project's is the last.
  const documents = lock.replace(/\r\n/g, "\n").split(/^---$/m);
  const text = documents[documents.length - 1];
  const deps = pkg.dependencies ?? {};
  const pin = deps[BOTH[0]];
  const problems: string[] = [];
  if (!pin || !/^\d+\.\d+\.\d+$/.test(pin)) problems.push(`${BOTH[0]} is not pinned exactly: ${pin}`);
  for (const name of BOTH) {
    if (deps[name] !== pin) problems.push(`${name} is ${deps[name]}, not ${pin}`);
    const at = new RegExp(`\\n {6}'${name}':\\n {8}specifier: ([^\\n]+)\\n {8}version: ([^\\n(]+)`).exec(text);
    if (!at) problems.push(`the lockfile doesn't resolve ${name}`);
    else if (at[1] !== pin || at[2] !== pin) problems.push(`the lockfile has ${name} as ${at[1]}, resolved ${at[2]}`);
  }
  // The packages section: one key per package and version, unquoted names
  // never, as every @pixiv name has an @ in it.
  const vrm = [...text.matchAll(/^ {2}'(@pixiv\/(?:three-vrm|types-vrm)[^@']*)@([^'(]+)':$/gm)];
  for (const [, name, version] of vrm) {
    if (version !== pin) problems.push(`the lockfile has ${name} at ${version}`);
  }
  const cores = vrm.filter(([, name]) => name === "@pixiv/three-vrm-core");
  if (cores.length !== 1) problems.push(`the lockfile has ${cores.length} three-vrm-core entries`);
  // And installed once: one version installed twice, for two versions of
  // three, is two snapshots, as much a second core as another version.
  const installed = (text.split("\nsnapshots:\n")[1] ?? "").match(/^ {2}'@pixiv\/three-vrm-core@/gm) ?? [];
  if (installed.length !== 1) problems.push(`the lockfile installs three-vrm-core ${installed.length} times`);
  return problems;
}

describe("three-vrm's pins", () => {
  const pkg = JSON.parse(read("../package.json"));
  const lock = read("../pnpm-lock.yaml");

  it("are in step: exact, one version, one core", () => {
    expect(pinProblems(pkg, lock)).toEqual([]);
    expect(pkg.dependencies["@pixiv/three-vrm"]).toBe("3.6.1");
  });

  describe("and would say so if they weren't", () => {
    const swap = (from: RegExp, to: string) => lock.replace(/\r\n/g, "\n").replace(from, to);

    it("a range, or the two apart", () => {
      const ranged = { dependencies: { ...pkg.dependencies, "@pixiv/three-vrm": "^3.6.1" } };
      expect(pinProblems(ranged, lock).join("\n")).toContain("not pinned exactly");
      const apart = { dependencies: { ...pkg.dependencies, "@pixiv/three-vrm-animation": "3.6.0" } };
      expect(pinProblems(apart, lock).join("\n")).toContain("@pixiv/three-vrm-animation is 3.6.0");
    });

    it("a lockfile with a range, or resolving another version", () => {
      const ranged = swap(/('@pixiv\/three-vrm':\n {8}specifier: )3\.6\.1/, "$1^3.6.1");
      expect(pinProblems(pkg, ranged)).toEqual(["the lockfile has @pixiv/three-vrm as ^3.6.1, resolved 3.6.1"]);
      const other = swap(/('@pixiv\/three-vrm-animation':\n {8}specifier: 3\.6\.1\n {8}version: )3\.6\.1/, "$13.6.0");
      expect(pinProblems(pkg, other)).toEqual(["the lockfile has @pixiv/three-vrm-animation as 3.6.1, resolved 3.6.0"]);
      const gone = swap(/\n {6}'@pixiv\/three-vrm':\n {8}specifier[^\n]+\n {8}version[^\n]+/, "");
      expect(pinProblems(pkg, gone)).toEqual(["the lockfile doesn't resolve @pixiv/three-vrm"]);
    });

    it("a second core, or a part left behind", () => {
      const twice = swap(/^ {2}'@pixiv\/three-vrm-core@3\.6\.1':$/m,
                         "  '@pixiv/three-vrm-core@3.5.5':\n    resolution: {}\n\n  '@pixiv/three-vrm-core@3.6.1':");
      expect(pinProblems(pkg, twice)).toEqual(["the lockfile has @pixiv/three-vrm-core at 3.5.5",
                                               "the lockfile has 2 three-vrm-core entries"]);
      const copies = swap(/^ {2}'@pixiv\/three-vrm-core@3\.6\.1\(three@([^)]+)\)':$/m,
                          "  '@pixiv/three-vrm-core@3.6.1(three@0.188.0)':\n    dependencies: {}\n\n  '@pixiv/three-vrm-core@3.6.1(three@$1)':");
      expect(pinProblems(pkg, copies)).toEqual(["the lockfile installs three-vrm-core 2 times"]);
      const behind = swap(/^ {2}'@pixiv\/three-vrm-springbone@3\.6\.1':$/m, "  '@pixiv/three-vrm-springbone@3.5.5':");
      expect(pinProblems(pkg, behind)).toEqual(["the lockfile has @pixiv/three-vrm-springbone at 3.5.5"]);
      const types = swap(/^ {2}'@pixiv\/types-vrm-0\.0@3\.6\.1':$/m, "  '@pixiv/types-vrm-0.0@3.5.5':");
      expect(pinProblems(pkg, types)).toEqual(["the lockfile has @pixiv/types-vrm-0.0 at 3.5.5"]);
    });
  });
});
