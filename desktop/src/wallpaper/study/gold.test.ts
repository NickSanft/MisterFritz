import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { HIGH, LEFT, WALL, at, sheetOn, toSheet } from "./camera";
import { KINDS, MOST, PLACES, SHAPES, sameGold, stand, type Stood } from "./gold";
import { CANDLES } from "./hour";
import { TAU, type Point } from "./pen";
import { SHELVES } from "./shelves";
import { stubCanvases } from "./testPen";
import { cssPlace, firstPlaces, type WidgetName } from "../widgets/layout";
import { LARGE_PX, USUAL_PX, largeOnes, sizeOf } from "../widgets/measure";

beforeEach(() => void stubCanvases());
afterEach(() => void vi.unstubAllGlobals());

const PAGE = sheetOn(1886, 1103, 1);
const kindsOf = (gold: readonly Stood[]): string[] => gold.map((g) => g.kind);
const placesOf = (gold: readonly Stood[]): number[] => gold.map((g) => PLACES.indexOf(g.place));
const put = (kinds: readonly string[], was: readonly Stood[] = [], cards: Parameters<typeof stand>[3] = []): Stood[] => stand(kinds, was, PAGE, cards);

/** A round arc's own points, from one of its ends to the other. */
function round([x0, y0]: Point, [r, , , large, sweep, x1, y1]: number[]): Point[] {
  const [dx, dy] = [(x1! - x0) / 2, (y1! - y0) / 2];
  const half = Math.hypot(dx, dy);
  const off = (Math.sqrt(Math.max(0, r! ** 2 - half ** 2)) / half) * (large === sweep ? 1 : -1);
  const [cx, cy] = [x0 + dx + off * dy, y0 + dy - off * dx];
  const from = Math.atan2(y0 - cy, x0 - cx);
  const turn = Math.atan2(y1! - cy, x1! - cx) - from;
  const by = sweep ? (turn + 2 * TAU) % TAU : -((2 * TAU - turn) % TAU);
  return Array.from({ length: 24 }, (_, i) => [cx + r! * Math.cos(from + (by * (i + 1)) / 24), cy + r! * Math.sin(from + (by * (i + 1)) / 24)]);
}

/** Where a shape's lines go, on its grid: each one's ends, what bends it, and
 * the way round an arc. */
function corners(d: string): Point[] {
  const out: Point[] = [];
  let [x, y] = [0, 0];
  for (const [, c, rest] of d.matchAll(/([A-Z])([^A-Z]*)/g)) {
    const n = (rest!.match(/-?(?:\d+\.?\d*|\.\d+)/g) ?? []).map(Number);
    const each = { M: 2, L: 2, H: 1, V: 1, C: 6, S: 4, A: 7, Z: 0 }[c!];
    expect(each, `${c} in ${d}`).toBeDefined();
    expect(each ? n.length % each : n.length, `${c}${rest} in ${d}`).toBe(0);
    expect(n.length > 0, `${c}${rest} in ${d}`).toBe(c !== "Z");
    for (let i = 0; i < n.length; i += each!) {
      const p = n.slice(i, i + each!);
      if (c === "A") out.push(...round([x, y], p));
      else if (c === "H") out.push([p[0]!, y]);
      else if (c === "V") out.push([x, p[0]!]);
      else for (let j = 0; j < p.length; j += 2) out.push([p[j]!, p[j + 1]!]);
      [x, y] = out.at(-1)!;
    }
  }
  return out;
}

describe("the gold marks' shapes", () => {
  it("keep to their grid, stand on its foot or a stand's, and are closed", () => {
    for (const [kind, d] of Object.entries(SHAPES)) {
      const all = corners(d);
      const [xs, ys] = [all.map(([x]) => x), all.map(([, y]) => y)];
      expect(Math.min(...xs), kind).toBeGreaterThan(-0.01);
      expect(Math.max(...xs), kind).toBeLessThan(24.01);
      expect(Math.min(...ys), kind).toBeGreaterThan(-0.01);
      expect(Math.max(...ys), kind).toBeLessThanOrEqual(31.2);
      expect(Math.max(...ys), `${kind} hangs in the air`).toBeGreaterThanOrEqual(28);
      expect(d.match(/M/g)!.length, kind).toBe(d.match(/Z/g)!.length);
      expect(d.endsWith("Z"), kind).toBe(true);
    }
  });

  it("are one for each kind ArenaNet has a legendary of", () => {
    const theirs = ["axe", "dagger", "focus", "greatsword", "hammer", "harpoon", "longbow", "mace", "pistol", "rifle", "scepter", "shield", "shortbow", "speargun", "staff", "sword", "torch", "trident", "warhorn",
      "boots", "coat", "gloves", "helm", "helmaquatic", "leggings", "shoulders", "back", "relic", "accessory", "amulet", "ring", "rune", "sigil"];
    expect([...KINDS].sort()).toEqual([...theirs, "legendary"].sort());
    expect(MOST).toBeGreaterThanOrEqual(KINDS.length);
  });
});

describe("where they stand", () => {
  it("is each its own place on a board of the far shelves, between the uprights", () => {
    expect(PLACES.length).toBeGreaterThan(MOST);
    const boards = Array.from({ length: SHELVES.rows }, (_, i) => at(0, SHELVES.foot + i * SHELVES.pitch + SHELVES.board, WALL)[1]);
    const [from, post, to] = [0, 1, 2].map((i) => at(LEFT + i * SHELVES.bay, 0, WALL)[0]);
    for (const [i, { box }] of PLACES.entries()) {
      expect(boards.some((y) => Math.abs(y - box.bottom) < 1e-6)).toBe(true);
      // Under the board above it, and on the sheet.
      expect(box.bottom - box.top).toBeLessThan(boards[0]! - boards[1]! - 6);
      expect(box.top).toBeGreaterThan(0);
      expect(box.bottom).toBeLessThan(HIGH);
      expect(box.left > from! + 5 && box.right < to! - 5 && (box.right < post! - 5 || box.left > post! + 5), `${box.left}`).toBe(true);
      // The icons' side is left alone (hour.test.ts).
      expect(box.left).toBeGreaterThan(420);
      for (const other of PLACES.slice(i + 1)) expect(box.left > other.box.right - 1e-6 || box.right < other.box.left + 1e-6 || box.top > other.box.bottom || box.bottom < other.box.top).toBe(true);
    }
  });

  it("is never behind the candlestick or its flames, and the first is by them", () => {
    const flames = CANDLES.flames.map(([dx, dy]) => [CANDLES.x + dx, CANDLES.y + dy - 24] as const);
    for (const { box } of PLACES) for (const [x, y] of flames) expect(x + 8 > box.left && x - 8 < box.right && box.bottom > y, `${x}`).toBe(false);
    const off = PLACES.map(({ box }) => Math.hypot((box.left + box.right) / 2 - CANDLES.x, (box.top + box.bottom) / 2 - 616));
    expect(off[0]).toBe(Math.min(...off));
    expect(PLACES[0]!.box.bottom).toBeGreaterThan(560);
    expect(PLACES.at(-1)!.box.top).toBeLessThan(40);
  });

  it("is by their kind, however they are told, with a star for one that has no shape", () => {
    expect(put([])).toEqual([]);
    const gold = put(["ring", "helm", "greatsword"]);
    expect([kindsOf(gold), placesOf(gold)]).toEqual([["greatsword", "helm", "ring"], [0, 1, 2]]);
    expect(kindsOf(put(["toString", "", "gizmo", "axe"]))).toEqual(["axe", "legendary", "legendary", "legendary"]);
  });

  it("is so many at the most, and no kind goes without for a second of another", () => {
    const all = KINDS.flatMap((k) => [k, k, k]);
    const gold = put(all);
    expect(gold).toHaveLength(MOST);
    expect(new Set(kindsOf(gold)).size).toBe(KINDS.length);
    expect(kindsOf(gold).slice(KINDS.length)).toEqual(KINDS.slice(0, MOST - KINDS.length));
    // Nor where there is less room than that, for one that stood there before.
    const rest = PLACES.slice(3).map((p) => p.box);
    const few = put(["axe", "axe", "axe"], [], rest);
    expect(kindsOf(few)).toEqual(["axe", "axe", "axe"]);
    expect(kindsOf(put(["axe", "axe", "axe", "ring", "helm"], few, rest)).sort()).toEqual(["axe", "helm", "ring"]);
  });

  it("stays where there is no room for more, whatever comes", () => {
    // A little card in the middle of every other place.
    const rest = PLACES.slice(4).map(({ box }) => ({ left: (box.left + box.right) / 2, right: (box.left + box.right) / 2 + 1, top: box.top + 10, bottom: box.bottom - 10 }));
    const full = put(["staff", "ring", "sigil", "sigil"], [], rest);
    expect(kindsOf(full)).toEqual(["staff", "ring", "sigil", "sigil"]);
    // A kind that has none takes a second one's, and then there is no more to give.
    const sword = put(["staff", "ring", "sigil", "sigil", "sword"], full, rest);
    expect(sword.slice(0, 3)).toEqual(full.slice(0, 3));
    expect([sword[3]!.kind, sword[3]!.place]).toEqual(["sword", full[3]!.place]);
    expect(put(["greatsword", "axe", "axe", "staff", "ring", "sigil", "sigil", "sword"], sword, rest)).toEqual(sword);
  });

  it("is beside the cards as they start, on as many places as the README says", () => {
    const room = (width: number, height: number, cards: readonly WidgetName[]): number => {
      const work = { x: 0, y: 0, width, height: height - 48 };
      const places = firstPlaces(work, 76, 1, height, 1, true);
      const large = largeOnes(cards, places, work, 1, height, 1);
      const sheet = sheetOn(width, height, 1);
      const boxes = cards.map((name) => {
        const [size, p] = [sizeOf((large.has(name) ? LARGE_PX : USUAL_PX)[name], work, 1, height, 1)!, places[name]];
        const [left, top] = toSheet(sheet, (p.x * width) / 100, (p.y * work.height) / 100);
        const [right, bottom] = toSheet(sheet, ((p.x + size.w) * width) / 100, ((p.y + size.h) * work.height) / 100);
        return { left, top, right, bottom };
      });
      return stand([...KINDS, ...KINDS], [], sheet, boxes).length;
    };
    const five = ["clock", "weather", "desk", "agenda", "inbox", "tyria"] as const;
    const at_ = [[1920, 1080], [1366, 768], [1280, 720]] as const;
    expect(at_.map(([w, h]) => room(w, h, five))).toEqual([13, 4, 0]);
    // Without his owner's Google there is neither the agenda nor the inbox.
    expect(at_.map(([w, h]) => room(w, h, ["clock", "weather", "desk", "tyria"]))).toEqual([MOST, MOST, MOST]);
  });

  it("stays, as others come and go", () => {
    const three = put(["ring", "helm", "greatsword"]);
    const five = put(["ring", "helm", "greatsword", "axe", "axe"], three);
    expect(five.slice(0, 3)).toEqual(three);
    expect([kindsOf(five.slice(3)), placesOf(five)]).toEqual([["axe", "axe"], [0, 1, 2, 3, 4]]);
    const four = put(["ring", "greatsword", "axe", "axe"], five);
    expect(placesOf(four)).toEqual([0, 2, 3, 4]);
    expect(placesOf(put(["ring", "greatsword", "axe", "axe", "back"], four)).sort()).toEqual([0, 1, 2, 3, 4]);
  });

  it("is clear of every card, by a little; only one that a card comes over goes elsewhere", () => {
    const three = put(["ring", "helm", "greatsword"]);
    const { left, top } = PLACES[1]!.box;
    const card = (gap: number): Parameters<typeof stand>[3] => [{ left: left - 300, top: top - 300, right: left - gap, bottom: top - gap }];
    expect(sameGold(put(["ring", "helm", "greatsword"], three, card(8)), three)).toBe(true);
    const moved = put(["ring", "helm", "greatsword"], three, card(7));
    expect(placesOf(moved)[0]).toBe(0);
    expect(placesOf(moved)).not.toContain(1);
    expect(sameGold(moved, three)).toBe(false);
    expect(put(["ring"], [], [{ left: -500, top: -10, right: 3000, bottom: 1300 }])).toEqual([]);
  });

  it("is on what the page shows of them: some of them on one that is cut off there, none on one that is upright", () => {
    const { left, right } = PLACES[0]!.box;
    const narrow = stand(KINDS, [], { left: left - 1, right: 3000 }, []);
    expect(narrow.length).toBeGreaterThan(0);
    for (const { place } of narrow) expect(place.box.left).toBeGreaterThanOrEqual(left - 1);
    expect(stand(["ring"], [], { left: 0, right: right - 1 }, []).every((g) => g.place.box.right < right)).toBe(true);
    expect(stand(KINDS, [], sheetOn(1080, 1920, 1), [])).toEqual([]);
  });

  it("is the same in whichever order", () => {
    const three = put(["ring", "helm", "greatsword"]);
    expect(sameGold(three, [...three].reverse())).toBe(true);
    expect(sameGold(three, three.slice(1))).toBe(false);
    expect(sameGold(three, [{ kind: "axe", place: three[0]!.place }, ...three.slice(1)])).toBe(false);
  });
});
