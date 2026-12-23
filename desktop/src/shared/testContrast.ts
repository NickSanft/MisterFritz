/**
 * The design tokens' colours, for tests: each mood, theme and accent's value
 * of a token, read from src/divora/tokens.css and Fritz's inks over it
 * (inks.css), and WCAG's contrast between two. Test-only (like
 * testClock.ts): no page imports it.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

/** What each rule of the two sheets sets, in the order a page has them. */
const SET = ["../divora/tokens.css", "./inks.css"]
  .map((f) => readFileSync(fileURLToPath(new URL(f, import.meta.url)), "utf8").replace(/\/\*[\s\S]*?\*\//g, ""))
  .flatMap((css) => [...css.matchAll(/([^{};]+)\{([^{}]*)\}/g)])
  .flatMap(([, sels, body]) =>
    [...body.matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)].map((m) => ({ sels: sels.split(",").map((s) => s.trim()), name: m[1], value: m[2].trim() })));

/** The value of `name` where `selectors` (in any order) match the page, as
 * the browser picks it: the most attributes first, then the later. */
export function token(name: string, selectors: string[]): string {
  let won: { weight: number; value: string } | null = null;
  for (const set of SET) {
    if (set.name !== name) continue;
    for (const s of set.sels) {
      const weight = s.split("[").length;
      if (selectors.includes(s) && (won === null || weight >= won.weight)) won = { weight, value: set.value };
    }
  }
  if (won === null) throw new Error(`${name} isn't set by ${selectors.join(", ")}`);
  // One that is another's: that one's, here.
  return won.value.replace(/^var\((--[\w-]+)\)$/, (_, other: string) => token(other, selectors));
}

export function luminance(hex: string): number {
  const m = /^#([0-9a-f]{6})$/i.exec(hex);
  if (!m) throw new Error(`not an opaque hex colour: ${hex}`);
  const [r, g, b] = [0, 2, 4].map((i) => {
    const c = parseInt(m[1].slice(i, i + 2), 16) / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

export function contrast(a: string, b: string): number {
  const [x, y] = [luminance(a), luminance(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
}

const parts = (hex: string) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
const between = (a: number[], b: number[], t: number) =>
  `#${a.map((v, i) => Math.round(v + (b[i] - v) * t).toString(16).padStart(2, "0")).join("")}`;

/** An `rgba(...)` tint over an opaque colour. */
export function over(tint: string, hex: string): string {
  const m = /^rgba\((\d+), (\d+), (\d+), ([\d.]+)\)$/.exec(tint);
  if (!m) throw new Error(`not an rgba tint: ${tint}`);
  return between(parts(hex), [m[1], m[2], m[3]].map(Number), Number(m[4]));
}

/** The colours all along a `linear-gradient`, its ends and its stops too. */
export function along(gradient: string): string[] {
  // Every stop, or none: one left out would be a colour never looked at.
  const stops = (/^linear-gradient\(\d+deg, (.*)\)$/.exec(gradient)?.[1] ?? "").split(", ").map((stop) => {
    const m = /^(#[0-9a-f]{6}) (\d+)%$/i.exec(stop);
    if (!m) throw new Error(`can't read the stop "${stop}" of ${gradient}`);
    return { hex: m[1], at: Number(m[2]) };
  });
  if (stops.length < 2 || stops[0].at !== 0 || stops[stops.length - 1].at !== 100) throw new Error(`not end to end: ${gradient}`);
  return stops.slice(1).flatMap((to, i) => {
    const from = stops[i];
    return Array.from({ length: to.at - from.at + 1 }, (_, n) => between(parts(from.hex), parts(to.hex), n / (to.at - from.at)));
  });
}

/** Each mood and theme's blocks. */
export const COMBOS: Record<string, string[]> = {
  "dusk dark": [":root"],
  "ink dark": [':root[data-mood="ink"]', ":root"],
  "midnight dark": [':root[data-mood="midnight"]', ":root"],
  "dusk light": [':root[data-theme="light"]', ":root"],
  "ink light": [':root[data-theme="light"][data-mood="ink"]', ':root[data-theme="light"]', ':root[data-mood="ink"]', ":root"],
  "midnight light": [
    ':root[data-theme="light"][data-mood="midnight"]', ':root[data-theme="light"]', ':root[data-mood="midnight"]', ":root",
  ],
};

/** Each of those in each accent: every look the owner can choose. */
export const LOOKS: Record<string, string[]> = Object.fromEntries(
  Object.entries(COMBOS).flatMap(([name, selectors]): [string, string[]][] => [
    [`${name}, brand`, selectors],
    ...["abyssal", "ember"].map((accent): [string, string[]] => {
      const own = `[data-accent="${accent}"]`;
      return [`${name}, ${accent}`, [...selectors, `:root${own}`, ...(name.endsWith("light") ? [`:root[data-theme="light"]${own}`] : [])]];
    }),
  ]),
);
