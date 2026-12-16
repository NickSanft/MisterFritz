// LICENSES.txt: what is other people's in the desktop app, and the licence
// of each, which the installer puts beside the exe. Tauri runs this as it
// builds one (beforeBundleCommand in tauri.conf.json), and CI on every push,
// so that a new package is looked at before a release needs it.
//
//   node scripts/licences.mjs [OUT]   # from desktop/; src-tauri/target/LICENSES.txt
//
// It reads what is installed: Cargo's crates for Windows on x64 (those that
// only help to build the app too, as nothing says which those are) and the
// packages the pages import. Their texts come from their own folders. A few
// leave theirs out, and LICENSES/left-out has it, from the project's own
// repository: the first line of each says which it is for. What is no
// package at all (the typefaces, what is lifted from DivoraVoiceMod, his
// model, Microsoft's WebView2 loader) is in LICENSES/, and goes in whole.
//
// A licence nobody has looked at, or a text that is nowhere, stops the build.
// Node ESM only.
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

/** The licences looked at so far: each lets a program carry the work for a
 * notice at most. The MPL's asks too for where the source is, which every
 * package's line has. */
const KNOWN = new Set([
  "0BSD", "Apache-2.0", "BSD-3-Clause", "CC0-1.0", "ISC", "MIT", "MIT-0", "MPL-2.0", "Unicode-3.0", "Unlicense", "Zlib",
]);
/** These leave their text out, and so does their repository: the MPL's is
 * the same wherever it is. */
const SAME_AS = { selectors: "cssparser" };

const A_LICENCE = /^(un)?licen[cs]e|^copying|^copyright|^notice/i;

/** The texts in a package's own folder. A .spdx says what the licence is,
 * and has no text. */
function texts(dir) {
  return fs
    .readdirSync(dir, { withFileTypes: true })
    .filter((f) => f.isFile() && A_LICENCE.test(f.name) && !f.name.endsWith(".spdx"))
    .map((f) => fs.readFileSync(path.join(dir, f.name), "utf8"));
}

/** The crates in the app, from `cargo metadata`: what the root needs to run,
 * and what each of those does. */
export function crates(metadata) {
  const packages = new Map(metadata.packages.map((p) => [p.id, p]));
  const needs = new Map(metadata.resolve.nodes.map((n) => [n.id, n.deps]));
  const found = new Set([metadata.resolve.root]);
  for (const id of found) {
    for (const dep of needs.get(id)) {
      if (dep.dep_kinds.some((k) => k.kind === null)) found.add(dep.pkg);
    }
  }
  found.delete(metadata.resolve.root);
  return [...found].map((id) => {
    const p = packages.get(id);
    return {
      name: p.name, version: p.version, licence: p.license ?? "", texts: texts(path.dirname(p.manifest_path)),
      source: `https://crates.io/crates/${p.name}/${p.version}`,
    };
  });
}

/** The packages the pages' own need, and what each of those does. */
export function packages(desktop) {
  const read = (dir) => JSON.parse(fs.readFileSync(path.join(dir, "package.json"), "utf8"));
  const find = (name, from) => {
    for (let dir = from; ; dir = path.dirname(dir)) {
      const there = path.join(dir, "node_modules", name);
      if (fs.existsSync(path.join(there, "package.json"))) return fs.realpathSync(there);
      if (path.dirname(dir) === dir) throw new Error(`${name} isn't installed: run pnpm install first.`);
    }
  };
  const found = new Set([desktop]);
  for (const dir of found) {
    for (const name of Object.keys(read(dir).dependencies ?? {})) found.add(find(name, dir));
  }
  found.delete(desktop);
  return [...found].map((dir) => {
    const { name, version, license } = read(dir);
    return { name, version, licence: license ?? "", texts: texts(dir), source: `https://www.npmjs.com/package/${name}/v/${version}` };
  });
}

/** The whole text, from what was `found`, the texts `leftOut` of them by
 * package, and what is `ours` to add, or why there can't be one. */
export function gather(found, leftOut, ours) {
  const all = [...found].sort((a, b) => (a.name + a.version < b.name + b.version ? -1 : 1));
  const stopped = [];
  const by = new Map();
  for (const p of all) {
    const unknown = p.licence.split(/[/()\s]+/).filter((l) => l && !["OR", "AND"].includes(l) && !KNOWN.has(l));
    if (!p.licence) stopped.push(`${p.name} ${p.version} declares no licence`);
    if (unknown.length) stopped.push(`${p.name} ${p.version} is under ${p.licence}, which nobody has looked at`);
    const own = p.texts.length ? p.texts : leftOut[p.name] ? [leftOut[p.name]] : [];
    const also = own.length ? own : (all.find((q) => q.name === SAME_AS[p.name])?.texts ?? []);
    if (!also.length) stopped.push(`${p.name} ${p.version} carries no licence text: put it in LICENSES/left-out`);
    for (const text of also) {
      const same = text.replace(/\r\n/g, "\n").replace(/[ \t]+$/gm, "").trim();
      by.set(same, [...(by.get(same) ?? []), p.name]);
    }
  }
  if (stopped.length) throw new Error(`These need a look before they are shipped:\n  ${stopped.join("\n  ")}`);
  const rule = "=".repeat(78);
  return [
    "What is other people's in Mister Fritz's desktop app, and the licence of each.",
    "His brain's are in brain\\LICENSES.txt.",
    "",
    ...ours.map((text) => `${rule}\n${text.replace(/\r\n/g, "\n").trim()}\n`),
    `${rule}\nRust's standard library, Copyright (c) The Rust Project Contributors, and the`,
    "packages here. A licence written \"A OR B\" is the choice of whoever uses it. The",
    "source of each is at its address, and the texts follow.",
    "",
    "Rust's standard library: MIT OR Apache-2.0, https://github.com/rust-lang/rust",
    ...all.map((p) => `${p.name} ${p.version}: ${p.licence}, ${p.source}`),
    "",
    ...[...by].map(([text, names]) => `${rule}\nFor ${[...new Set(names)].join(", ")}:\n\n${text}\n`),
  ].join("\n");
}

/** LICENSES/left-out's texts, by the packages each says it is for. */
export function leftOut(dir) {
  const out = {};
  for (const name of fs.readdirSync(dir)) {
    const [first, ...rest] = fs.readFileSync(path.join(dir, name), "utf8").split(/\r?\n/);
    const said = /^For (.+), from https:\/\/\S+$/.exec(first);
    if (!said) throw new Error(`${name} doesn't say which packages it is for.`);
    for (const p of said[1].split(", ")) out[p] = rest.join("\n");
  }
  return out;
}

function main(out) {
  const desktop = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
  const metadata = execFileSync(
    "cargo",
    ["metadata", "--locked", "--format-version", "1", "--features", "custom-protocol", "--filter-platform",
      "x86_64-pc-windows-msvc", "--manifest-path", path.join(desktop, "src-tauri", "Cargo.toml")],
    { encoding: "utf8", maxBuffer: 1 << 28, stdio: ["ignore", "pipe", "inherit"] },
  );
  const found = [...crates(JSON.parse(metadata)), ...packages(desktop)];
  const ours = path.join(desktop, "LICENSES");
  const whole = fs.readdirSync(ours).filter((f) => f.endsWith(".txt")).map((f) => fs.readFileSync(path.join(ours, f), "utf8"));
  const text = gather(found, leftOut(path.join(ours, "left-out")), whole);
  const to = path.resolve(out ?? path.join(desktop, "src-tauri", "target", "LICENSES.txt"));
  fs.mkdirSync(path.dirname(to), { recursive: true });
  fs.writeFileSync(to, text);
  console.log(`licences: ${found.length} packages' in ${to}`);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  try {
    main(process.argv[2]);
  } catch (e) {
    console.error(`licences: ${e.message}`);
    process.exit(1);
  }
}
