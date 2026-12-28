import { readFileSync } from "node:fs";
import path from "node:path";
import { render } from "solid-js/web";
import { afterEach, describe, expect, it } from "vitest";
import { FMark, type Stands } from "./FMark";

const root = path.resolve(__dirname, "../..");
const face = JSON.parse(readFileSync(path.join(root, "model/design/face.json"), "utf8")) as {
  marks: { bow: [{ arc: number[] }, { points: [number, number][] }] };
};

describe("his mark", () => {
  let away: (() => void) | undefined;
  afterEach(() => away?.());
  const shown = (size: number, as: "tile" | "disc"): SVGSVGElement => {
    const at = document.createElement("div");
    away = render(() => <FMark size={size} as={as} />, at);
    return at.querySelector("svg")!;
  };

  it("is his face's own bow tie in its ring", () => {
    const [ring, tie] = face.marks.bow;
    const svg = shown(32, "tile");
    const circle = svg.querySelector("g circle")!;
    expect(["cx", "cy", "r"].map((a) => Number(circle.getAttribute(a)))).toEqual(ring.arc.slice(0, 3));
    // The path's corners, its V and Z written out; y up there, down here.
    const corners: [number, number][] = [];
    for (const [, c, n] of svg.querySelector("path")!.getAttribute("d")!.matchAll(/([MLV])([\d. ]+)/g)) {
      const v = n.trim().split(" ").map(Number);
      corners.push(c === "V" ? [corners.at(-1)![0], v[0]] : [v[0], v[1]]);
    }
    const all = (p: [number, number][]) => new Set(p.map(String));
    expect(all(corners)).toEqual(all(tie.points.map(([x, y]) => [x, 24 - y])));
  });

  it("is the tie alone where the ring would be mush, as the icon is", () => {
    expect(shown(16, "tile").querySelector("circle")).toBeNull();
    expect(shown(20, "tile").querySelector("path")).not.toBeNull();
    away?.();
    expect(shown(24, "tile").querySelector("g circle")).not.toBeNull();
  });

  it("is the brand's colours as a tile, whatever the accent, and the accent's as a disc", () => {
    const tokens = readFileSync(path.join(root, "src/divora/tokens.css"), "utf8");
    const brand = /--grad: linear-gradient\(120deg, (.*)\);/.exec(tokens)![1];
    const svg = shown(20, "tile");
    const stops = [...svg.querySelectorAll("stop")].map((s) => `${s.getAttribute("stop-color")} ${Number(s.getAttribute("offset")) * 100}%`);
    expect(stops.join(", ")).toBe(brand);
    expect(svg.outerHTML).not.toContain("var(");
    // The gradient's line: 120deg, long enough to reach the corners.
    const [x1, y1, x2, y2] = ["x1", "y1", "x2", "y2"].map((a) => Number(svg.querySelector("linearGradient")!.getAttribute(a)));
    const [turn, long] = [(120 * Math.PI) / 180, 30 * (Math.sin((120 * Math.PI) / 180) + Math.abs(Math.cos((120 * Math.PI) / 180)))];
    [x2 - x1, y2 - y1].forEach((v, i) => expect(v).toBeCloseTo([Math.sin(turn), -Math.cos(turn)][i] * long, 1));
    [x1 + x2, y1 + y2].forEach((v) => expect(v / 2).toBeCloseTo(15));
    away?.();
    const disc = shown(20, "disc").outerHTML;
    expect(disc).toContain("var(--mark-ink)");
    expect(disc).toContain("var(--core-ink)");
    expect(disc).not.toContain("#4F46E5");
  });

  it("says how he stands as the tray's icon does (plan 28, F18)", () => {
    const at = document.createElement("div");
    const drawn = (stands: Stands): SVGSVGElement => {
      away?.();
      away = render(() => <FMark size={28} as="disc" stands={stands} />, at);
      return at.querySelector("svg")!;
    };
    const ring = (svg: SVGSVGElement) => svg.querySelector("g circle")!;
    const tie = (svg: SVGSVGElement) => svg.querySelector("g path");
    const well = drawn({ ring: "whole", hidden: false, muted: false });
    expect([ring(well).getAttribute("stroke-dasharray"), tie(well)!.getAttribute("opacity")]).toEqual([null, "1"]);
    expect(well.querySelectorAll(".fmark-adrift, .fmark-muted")).toHaveLength(0);
    const starting = drawn({ ring: "dotted", hidden: false, muted: false });
    // Dots, then: strokes of no length with round ends.
    expect(["stroke-dasharray", "stroke-linecap"].map((a) => ring(starting).getAttribute(a))).toEqual(["0 1", "round"]);
    expect(Number(tie(starting)!.getAttribute("opacity"))).toBeLessThan(0.5);
    expect(starting.querySelector(".fmark-adrift")).toBeNull();
    const lost = drawn({ ring: "broken", hidden: true, muted: true });
    const [arc, gap] = ring(lost).getAttribute("stroke-dasharray")!.split(" ").map(Number);
    expect(Number(ring(lost).getAttribute("pathLength")) % (arc + gap), "a whole number of arcs").toBe(0);
    expect(tie(lost)).toBeNull();
    expect(lost.querySelectorAll(".fmark-muted")).toHaveLength(2);
    // The very amber the tray's dot is, on the ink about it.
    const rust = readFileSync(path.join(root, "src-tauri/src/tray.rs"), "utf8");
    const dot = /const DOT: \[u8; 3\] = \[0x(\w\w), 0x(\w\w), 0x(\w\w)\];/.exec(rust)!.slice(1).join("");
    expect([...lost.querySelectorAll(".fmark-adrift")].at(-1)!.getAttribute("fill")!.toLowerCase()).toBe(`#${dot}`);
  });

  it("each has its own colours to point at, and is told to no screen reader", () => {
    const at = document.createElement("div");
    away = render(() => <><FMark size={20} as="tile" /><FMark size={20} as="tile" /></>, at);
    const [a, b] = [...at.querySelectorAll("linearGradient")].map((g) => g.id);
    expect(a).not.toBe(b);
    expect([...at.querySelectorAll("rect")].map((r) => r.getAttribute("fill"))).toEqual([`url(#${a})`, `url(#${b})`]);
    expect([...at.querySelectorAll("svg")].every((s) => s.getAttribute("aria-hidden") === "true")).toBe(true);
  });
});
