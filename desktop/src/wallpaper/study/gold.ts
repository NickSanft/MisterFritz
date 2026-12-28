/**
 * The gold marks on the study's far shelves (plan 28, F6): one for each
 * legendary in the owner's Guild Wars 2 armory, which his brain tells of by its
 * kind alone. Each stands on the board among the books, clear of the cards and
 * of the candlestick, the first of them nearest the candles; one that stands
 * stays where it is while others come. They are a still part of the picture,
 * drawn in the room's plain light and dimmed with it (plate.ts, bake.ts).
 */
import type { Box } from "../due";
import { HIGH, LEFT, ON_WALL, WALL, at } from "./camera";
import { CANDLES } from "./hour";
import { css, line, type Pen, type Rgb } from "./pen";
import { SHELVES } from "./shelves";

/** One of each, on a grid 24 wide and 32 high, whose foot is the board: first
 * what is held, then what is worn, then the small things. */
export const SHAPES = {
  greatsword: "M12 0 14.6 3.4V19.6H19.5V22.4H13.6V27H15V30H9V27H10.4V22.4H4.5V19.6H9.4V3.4Z",
  sword: "M12 4 13.9 7V20.6H17.6V23H13.3V27.4H14.4V30H9.6V27.4H10.7V23H6.4V20.6H10.1V7Z",
  dagger: "M12 10 14.8 15V21.6H18V24H13.5V27.6H14.6V30H9.4V27.6H10.5V24H6V21.6H9.2V15Z",
  axe: "M10.9 2H13.1V5C16.5 5 19.4 3.6 20.6 1.6 23 6 23 12 20.6 16.4 19.4 14.4 16.5 13 13.1 13V30H10.9V11.6L5.4 9 10.9 6.4Z",
  hammer: "M5.6 2H18.4L21 4.4V9.6L18.4 12H13.4V30H10.6V12H5.6L3 9.6V4.4Z",
  mace: "M12 0 14.6 3 18 3.4 17.6 7 20 10 16.8 11.6 15.6 15 13.4 14V30H10.6V14L8.4 15 7.2 11.6 4 10 6.4 7 6 3.4 9.4 3Z",
  scepter: "M12 0 15.4 5 12 10 8.6 5ZM5 5C5 11 8 13.6 11 14V30H13V14C16 13.6 19 11 19 5 17 9.4 14.8 11.4 12 11.4S7 9.4 5 5Z",
  staff: "M11 31H9V9C9 3.6 12 .6 15.6 .6 19 .6 21 3 21 6 21 8.8 19 10.4 16.8 10.4 15 10.4 13.6 9.2 13.6 7.4H15.4C15.6 8.2 16 8.6 16.8 8.6 18 8.6 19 7.6 19 6 19 4.2 17.6 2.6 15.6 2.6 13 2.6 11 5 11 9Z",
  torch: "M12.6 0C13 4.4 17.6 7 17 11.6 16.6 14.4 14.6 15.8 12 15.8S7.4 14.4 7 11.6C6.7 8.8 9 7.4 9.4 4.6 10.6 5.6 11.2 6.6 11.4 7.8 12.6 5.4 13 3 12.6 0ZM7 17.4H17L14 30H10Z",
  focus: "M12 3A6.6 6.6 0 1 1 12 16.2 6.6 6.6 0 1 1 12 3ZM12 6.6A3 3 0 1 0 12 12.6 3 3 0 1 0 12 6.6ZM5.4 17.6H18.6L15 22.4H13.4V27H17.4V30H6.6V27H10.6V22.4H9Z",
  shield: "M12 2C14.4 4 17.6 5 21 5V16C21 23 17 28 12 31 7 28 3 23 3 16V5C6.4 5 9.6 4 12 2ZM12 9 8 16 12 23 16 16Z",
  warhorn: "M21.6 3C23.6 7 24 11 23 15.6 15 16.4 8.6 20.6 4.6 30L1.6 28.4C4 16 10.6 6 21.6 3ZM12.4 12.2 11 14.8 14.6 17 16.4 15.8Z",
  longbow: "M8 0C17 5 20 11 20 15.5S17 26 8 31L7 29C14 25 16.8 20 16.8 15.5S14 6 7 2ZM6.4 1.4H7.6V29.6H6.4Z",
  shortbow: "M8.6 4.4C7.4 7 10 8.4 13 10 17.4 12.4 18.6 14.8 18.6 17S17.4 21.6 13 24C10 25.6 7.4 27 8.6 29.6L6.4 30.4C4.6 26.8 7 24.2 10.6 22.2 14.4 20 15.4 18.6 15.4 17S14.4 14 10.6 11.8C7 9.8 4.6 7.2 6.4 3.6ZM6.8 5H8V29H6.8Z",
  rifle: "M11 0H12.8V9.6H13.7V15L16 13.6 16.8 15.2 13.7 18.2C13.8 21 15.2 22.6 16.6 25L18.6 30.4H12L11.4 25.6C11 23 10 21.8 10 19.6V9.6H11Z",
  pistol: "M1 11.6H12.8L11.6 8.4 14 7.4 15.8 11.2C19.8 12.6 22.6 17 23.2 24 23.2 26.8 20.4 27.6 19 25.8 18.4 21.4 16.8 18.2 13.8 17H9.6V30.4H8V17H1.4L3 15.2 1 14.4ZM10.8 17V19.2C11.6 21.4 14.4 21.2 15 18.8L13.9 18.3C13.5 19.5 12.2 19.5 12 18.4V17Z",
  harpoon: "M12 0 15.4 7.4 13.2 11V12H16.6V14H13.2V31H10.8V14H7.4V12H10.8V11L8.6 7.4Z",
  speargun: "M12 0 14 4.4H13.2V8.6C17.6 9 21 11 22.6 15.4L20.4 16.4C19 13.4 16.8 12 13.8 11.8V22L16.4 30H9.6L10.2 22V11.8C7.2 12 5 13.4 3.6 16.4L1.4 15.4C3 11 6.4 9 10.8 8.6V4.4H10Z",
  trident: "M12 0 14 4.4 13.2 6V12H17V7L16.2 5.4 18.2 1.4 20.2 5.4 19.4 7V14.4H13.2V31H10.8V14.4H4.6V7L3.8 5.4 5.8 1.4 7.8 5.4 7 7V12H10.8V6L10 4.4Z",
  helm: "M10.8 1H13.2V5.2C18.4 5.8 20.6 10 20.6 15V27L14.4 30.4V21.4H17.4V18H6.6V21.4H9.6V30.4L3.4 27V15C3.4 10 5.6 5.8 10.8 5.2Z",
  helmaquatic: "M12 3.6A11 11 0 0 1 19.4 23V25.6H21V30.4H3V25.6H4.6V23A11 11 0 0 1 12 3.6ZM12 8.6A6.2 6.2 0 1 0 12 21 6.2 6.2 0 1 0 12 8.6ZM11.3 8.7H12.7V20.9H11.3ZM5.9 14.1H11.3V15.5H5.9ZM12.7 14.1H18.1V15.5H12.7Z",
  shoulders: "M2 2 5.2 3 6.6 8C9 5 12 4.2 14.6 4.4 20 5 23.2 10 23.4 17L4.4 17.6C3 12 2 7 2 2ZM4.8 19 23.2 18.4 22.4 22.6 6.4 23.2ZM7 24.6 21.8 24 20.2 28.2 9.6 28.8Z",
  coat: "M7 4C8 7.8 10 9 12 9S16 7.8 17 4L20.4 5.8C19.6 9.4 20 12 21.8 14.2 20.8 18.6 18.6 20.6 18.2 23.2L20.2 30.4H3.8L5.8 23.2C5.4 20.6 3.2 18.6 2.2 14.2 4 12 4.4 9.4 3.6 5.8ZM11.4 11.6V21.8H12.6V11.6ZM6.4 23.6V25.2H17.6V23.6Z",
  gloves: "M6.6 30V21L3.4 14.4 5.8 13 8 16.8V6H10.2V14.6H10.9V3.6H13.1V14.6H13.8V5H16V15.4H16.7V8.4H18.8V21L18 30ZM7.4 24.6V26H17.8V24.6Z",
  leggings: "M5.4 5H18.6L20.4 30H14L12.6 15H11.4L10 30H3.6ZM6.4 8V9.4H17.6V8Z",
  boots: "M7 6H15.6V21C19 22 22 24.4 22.6 30H7ZM7 10.4V12H15.6V10.4Z",
  back: "M12 12C10.4 7 6 2.6 0 2L3.2 10 .4 9.4 5 16.6 2.4 16.6 8 22.4 6 23 12 30.4 18 23 16 22.4 21.6 16.6 19 16.6 23.6 9.4 20.8 10 24 2C18 2.6 13.6 7 12 12Z",
  ring: "M8.4 4H15.6L18.4 8 14.6 12.6A9.2 9.2 0 1 1 9.4 12.6L5.6 8ZM12 15.6A5.8 5.8 0 1 0 12 27.2 5.8 5.8 0 1 0 12 15.6Z",
  amulet: "M2.4 2H4.6C5.2 9.6 8 13.4 12 14.4 16 13.4 18.8 9.6 19.4 2H21.6C21 11 17.6 15.4 13.6 16.8L18 23 12 31 6 23 10.4 16.8C6.4 15.4 3 11 2.4 2ZM12 19.4 9.4 23 12 26.6 14.6 23Z",
  accessory: "M12 6 14.4 13 21 10.6 17.6 17 24 20 17.4 21.8 19 29 12.8 25 12 31 11.2 25 5 29 6.6 21.8 0 20 6.4 17 3 10.6 9.6 13ZM12 16.6A3 3 0 1 0 12 22.6 3 3 0 1 0 12 16.6Z",
  relic: "M12 1 19.4 11.4 12 27 4.6 11.4ZM12 6.6 8.4 11.6 12 19.2 15.6 11.6ZM6 27.6H18V30H6Z",
  rune: "M12 7A11.6 11.6 0 1 1 12 30.2 11.6 11.6 0 1 1 12 7ZM11 11.6V25.6H13V20.4L17 23.4V20.8L13 17.8V15.4L17 18.4V15.8L13 12.8V11.6Z",
  sigil: "M12 5 24 18 12 31 0 18ZM12 10.4 5 18 12 25.6 19 18ZM12 14 15.6 18 12 22 8.4 18Z",
  legendary: "M12 4 15.2 13H24L17 18.8 19.6 28 12 22.6 4.4 28 7 18.8 0 13H8.8Z",
} as const;
type Kind = keyof typeof SHAPES;
export const KINDS = Object.keys(SHAPES) as readonly Kind[];

/** The shape for what the brain calls it: for one it has no shape of, the
 * star. */
const shapeFor = (kind: string): Kind => (Object.hasOwn(SHAPES, kind) ? (kind as Kind) : "legendary");

/** So many to a bay, and to the room at the most: one of each kind, and it is
 * a library still. */
const A_BAY = 4;
export const MOST = 36;
/** How high one is, and its place on the shelf: side by side they fill a bay
 * from one upright to the other. In metres. */
const TALL = 0.275;
const POST = 0.035;
const ROOM = { wide: (SHELVES.bay - 2 * POST) / A_BAY, high: 0.3 } as const;

export interface Place {
  /** Its middle along the wall, and its board over the floor, in metres. */
  u: number;
  y: number;
  /** All of it on the sheet. */
  box: Box;
}

/** What stands before the shelves on the desk, on the sheet: the candlestick
 * with its flames, and the quill. */
const BEFORE: readonly Box[] = [
  { left: CANDLES.x - 58, top: 572, right: CANDLES.x + 58, bottom: CANDLES.y },
  { left: 762, top: 690, right: 812, bottom: 784 },
];

const meet = (a: Box, b: Box, by = 0): boolean => a.left < b.right + by && a.right > b.left - by && a.top < b.bottom + by && a.bottom > b.top - by;

/** How far a place is from the candles' light: along the shelf counts for
 * less, so a shelf is filled before the next. */
const far = ({ left, right, top, bottom }: Box): number => Math.hypot((left + right) / 2 - CANDLES.x, ((top + bottom) / 2 - 616) * 2.2);

/** Every place there is on the far shelves, the best of them first. */
export const PLACES: readonly Place[] = Array.from({ length: SHELVES.rows }, (_, row) => SHELVES.foot + row * SHELVES.pitch + SHELVES.board)
  .flatMap((y) => Array.from({ length: 2 * A_BAY }, (_, i): Place => {
    const u = LEFT + Math.floor(i / A_BAY) * SHELVES.bay + POST + ((i % A_BAY) + 0.5) * ROOM.wide;
    const [left, top] = at(u - ROOM.wide / 2, y + ROOM.high, WALL);
    const [right, bottom] = at(u + ROOM.wide / 2, y, WALL);
    return { u, y, box: { left, top, right, bottom } };
  }))
  .filter(({ box }) => box.top > 0 && !BEFORE.some((b) => meet(box, b)))
  .sort((a, b) => far(a.box) - far(b.box));

/** One that stands on a shelf. */
export interface Stood {
  kind: Kind;
  place: Place;
}

/** One of each kind, by what it is, and then the second of each, and so on:
 * where there isn't room for all, no kind goes without for another's sake. */
function inOrder(kinds: readonly string[]): Kind[] {
  const all = kinds.map(shapeFor);
  const of = (k: Kind): number => all.filter((a) => a === k).length;
  return Array.from({ length: Math.max(0, ...KINDS.map(of)) }, (_, i) => KINDS.filter((k) => of(k) > i)).flat();
}

/** Where each of them stands, with a little room round the `cards` over the
 * sheet, of which the page `shows` that much. Of those that stood there, `was`,
 * who still can stays; where there is no more room, only a second of a kind
 * gives way, to a kind that has none. */
export function stand(kinds: readonly string[], was: readonly Stood[], shows: { left: number; right: number }, cards: readonly Box[]): Stood[] {
  const free = PLACES.filter(({ box }) => box.left >= shows.left && box.right <= shows.right && !cards.some((c) => meet(box, c, 8)));
  const wanted = inOrder(kinds);
  let room = Math.min(MOST, free.length);
  /** One of that kind is yet to have its place, and there is room for it. */
  const has = (kind: Kind): boolean => {
    const i = room > 0 ? wanted.indexOf(kind) : -1;
    if (i < 0) return false;
    wanted.splice(i, 1);
    room -= 1;
    return true;
  };
  const here = was.filter((s) => free.includes(s.place));
  const first = here.filter((s) => here.find((o) => o.kind === s.kind) === s);
  const stood = first.filter((s) => has(s.kind));
  const come = KINDS.filter((k) => !stood.some((s) => s.kind === k) && has(k));
  stood.push(...here.filter((s) => !first.includes(s) && has(s.kind)));
  come.push(...[...wanted].filter(has));
  const left = free.filter((p) => !stood.some((s) => s.place === p));
  return [...stood, ...come.map((kind, i) => ({ kind, place: left[i]! }))];
}

/** They are the same, each at its place. */
export const sameGold = (a: readonly Stood[], b: readonly Stood[]): boolean =>
  a.length === b.length && a.every((s) => b.some((t) => t.kind === s.kind && t.place === s.place));

const PALE: Rgb = [255, 230, 166];
const DEEP: Rgb = [222, 164, 82];
/** Its side away from the candles. */
const DARK: Rgb = [142, 92, 48];
const paths: Partial<Record<Kind, Path2D>> = {};

function within(pen: Pen, { kind, place: { u, y } }: Stood, draw: (shape: Path2D, k: number) => void): void {
  const k = (TALL * ON_WALL) / 32;
  const [x, foot] = at(u, y, WALL);
  pen.save();
  pen.translate(x - 12 * k, foot - 32 * k);
  pen.scale(k, k);
  draw((paths[kind] ??= new Path2D(SHAPES[kind])), k);
  pen.restore();
}

/** Them on their shelf, in plain light: the books stand aside, and each has a
 * foot of its own, and a side the light doesn't come to. */
export function drawGold(pen: Pen, gold: readonly Stood[], hair: number): void {
  for (const s of gold) {
    const { u, y, box } = s.place;
    pen.fillStyle = "#1b1419";
    // A little over its sides, or the books show between two.
    pen.fillRect(box.left - 0.5, box.top, box.right - box.left + 1, box.bottom - box.top);
    within(pen, s, (shape, k) => {
      const g = pen.createLinearGradient(24, 6, 0, 30);
      g.addColorStop(0, css(PALE));
      g.addColorStop(1, css(DEEP));
      pen.fillStyle = css(DARK);
      pen.fill(shape, "evenodd");
      pen.fillRect(5, 30.4, 14, 1.6);
      pen.save();
      pen.clip(shape, "evenodd");
      pen.translate(1.1, 0.7);
      pen.fillStyle = g;
      pen.fill(shape, "evenodd");
      pen.restore();
      pen.strokeStyle = css([70, 38, 22], 0.7);
      pen.lineWidth = hair / k;
      pen.stroke(shape);
    });
    line(pen, at(u - ROOM.wide / 2, y, WALL), at(u + ROOM.wide / 2, y, WALL), css([255, 226, 180], 0.6), hair);
  }
}

/** What of the light they throw back, over the light itself: gold shows in a
 * room where a book's back no longer does. */
export function gleam(pen: Pen, gold: readonly Stood[], strength: number): void {
  for (const s of gold) {
    within(pen, s, (shape) => {
      pen.fillStyle = css([244, 184, 88], strength);
      pen.fill(shape, "evenodd");
    });
  }
}
