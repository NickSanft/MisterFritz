// Build-time gate for the stylesheets (plan 22, U1.6, R19): every
// `var(--name)` in them names a custom property something sets. An unset
// one is silently nothing: the first run's tick box drew its focus ring in
// `var(--accent)`, which nothing set, so it had none at all.
//
// Set means declared in any stylesheet under src/ (`--name: ...`), or
// written from a page's code, its comments blanked: a quoted name as a
// style object's key (after `{` or `,`, before `:`: `"--share": ...`) or
// as a setter's argument with a value after it (after `(` or `,`, before
// `,`: `style(root, "root", "--tail-x", ...)`, `setProperty("--x", ...)`),
// never a ternary's branch or a read. A `var(--name, fallback)` names its
// own way out and passes. CSS comments are blanked first. Node ESM only.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { blankComments } from "./reach.mjs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SRC = path.join(root, "src");

/** Every file under `dir` whose name ends in one of `exts`. */
export function filesUnder(dir, exts) {
  const out = [];
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) out.push(...filesUnder(p, exts));
    else if (exts.some((x) => e.name.endsWith(x))) out.push(p);
  }
  return out.sort();
}

/** `css` with its comments blanked, its lines kept. */
export function blankCss(css) {
  return css.replace(/\/\*[\s\S]*?\*\//g, (c) => c.replace(/[^\n]/g, " "));
}

/** The custom properties a stylesheet declares. */
export function declared(css) {
  return [...blankCss(css).matchAll(/(?<![\w(-])(--[\w-]+)\s*:/g)].map((m) => m[1]);
}

/** The custom properties a module writes; `jsx` reads it as a .tsx one. */
export function written(code, jsx = true) {
  const text = blankComments(code, jsx);
  const keys = text.matchAll(/(?<=[{,]\s*)["'`](--[\w-]+)["'`]\s*:/g);
  const args = text.matchAll(/(?<=[(,]\s*)["'`](--[\w-]+)["'`]\s*,/g);
  return [...keys, ...args].map((m) => m[1]);
}

/** Each `var(--name)` in `css` with no fallback, and its line. */
export function used(css) {
  const out = [];
  blankCss(css)
    .split("\n")
    .forEach((line, i) => {
      for (const m of line.matchAll(/var\(\s*(--[\w-]+)\s*([,)])/g)) if (m[2] === ")") out.push({ name: m[1], line: i + 1 });
    });
  return out;
}

/** Each use of a custom property nothing sets, as `file:line: --name`. */
export function unset(stylesheets, modules) {
  const set = new Set();
  for (const { text } of stylesheets) for (const n of declared(text)) set.add(n);
  for (const { file, text } of modules) for (const n of written(text, !file.endsWith(".ts"))) set.add(n);
  const out = [];
  for (const { file, text } of stylesheets) for (const u of used(text)) if (!set.has(u.name)) out.push(`${file}:${u.line}: ${u.name}`);
  return out;
}

function main() {
  const read = (exts) =>
    filesUnder(SRC, exts)
      .filter((f) => !/\.test\.[jt]sx?$/.test(f))
      .map((f) => ({ file: path.relative(root, f).replace(/\\/g, "/"), text: fs.readFileSync(f, "utf8") }));
  const stylesheets = read([".css"]);
  const found = unset(stylesheets, read([".ts", ".tsx"]));
  if (found.length) {
    console.error("\nThese name a custom property nothing sets, so they are silently nothing:\n");
    for (const f of found) console.error(f);
    process.exit(1);
  }
  console.log(`[ok] every var() in the ${stylesheets.length} stylesheets names something set.`);
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
