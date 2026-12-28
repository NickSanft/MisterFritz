/**
 * The study as it would look in plain white light (plan 28, F3): the boards,
 * the paper and the panelling, the shelves and their books, the tall clock,
 * the hearth and the writing desk. bake.ts lays the hour's light over it. The
 * window is a hole in it, and nothing here moves: the clock's hands, its
 * pendulum and the flames are life.ts's.
 */
import {
  EYE, EYE_X, EYE_Y, FLOOR_Y, HIGH, LEFT, ON_WALL, REVEAL, RIGHT, WALL, at, metre, wallY, type Sheet,
} from "./camera";
import { drawGold, type Stood } from "./gold";
import { CANDLES } from "./hour";
import { mark } from "./marks";
import { TAU, css, disc, line, lit, mix, numbers, shape, type Pen, type Point, type Rgb } from "./pen";
import { SHELVES } from "./shelves";
import { WINDOW, arch, tracery } from "./tracery";

/** The clock: its middle and its foot, and its dial's height. */
export const CLOCK = { x: 1702, y: 912, dial: 474 } as const;
/** The glass in its case, that the pendulum is seen through. */
export const DOOR = { x: CLOCK.x - 25, width: 50, spring: 594, foot: 776 } as const;
export const doorOf = (): Path2D => arch(new Path2D(), DOOR.x, DOOR.width, DOOR.spring, DOOR.foot);

const GILT: Rgb = [233, 193, 120];
/** Where an edge takes the light, and where it keeps it off. */
const catching = (alpha: number): string => css([255, 226, 180], alpha);
const shading = (alpha: number): string => css([20, 12, 18], alpha);

export function drawRoom(pen: Pen, sheet: Sheet, gold: readonly Stood[] = []): void {
  // One of the page's own pixels, which most of its lines are.
  const hair = 1 / sheet.unit;
  pen.fillStyle = "#1a1518";
  pen.fillRect(sheet.left, 0, sheet.right - sheet.left, HIGH);
  boards(pen, hair);
  farWall(pen, sheet, hair);
  shelves(pen, sheet, hair);
  drawGold(pen, gold, hair);
  clock(pen, hair);
  desk(pen, hair);
}

function boards(pen: Pen, hair: number): void {
  const next = numbers(31);
  const wood: Rgb = [158, 126, 108];
  const wide = 0.165;
  const near = 2.6;
  for (let x = LEFT - 0.1; x < RIGHT + 0.1; x += wide) {
    let away = WALL;
    while (away > near) {
      const end = Math.max(near, away - 0.6 - next() * 1.7);
      shape(pen, [at(x, 0, away), at(x + wide, 0, away), at(x + wide, 0, end), at(x, 0, end)], css(lit(wood, 0.86 + next() * 0.24)));
      for (let g = 0; g < 3; g++) {
        const grain = x + 0.02 + next() * 0.12;
        line(pen, at(grain, 0, away - next() * 0.3), at(grain, 0, end + next() * 0.3), css([70, 48, 46], 0.16), hair);
      }
      line(pen, at(x, 0, end), at(x + wide, 0, end), css([24, 16, 20], 0.7), hair * 1.2);
      away = end;
    }
    const [a, b] = [at(x, 0, WALL), at(x, 0, near)];
    line(pen, a, b, css([22, 15, 20], 0.75), hair * 1.3);
    line(pen, [a[0] + 1, a[1]], [b[0] + 2, b[1]], css([255, 226, 190], 0.16), hair);
  }
}

/** A sunk panel: dark at its top and left, light at the others. */
function panel(pen: Pen, x: number, y: number, width: number, height: number, hair: number): void {
  pen.fillStyle = css([40, 26, 34], 0.28);
  pen.fillRect(x, y, width, height);
  line(pen, [x, y + height], [x, y], shading(0.6), hair);
  line(pen, [x, y], [x + width, y], shading(0.6), hair);
  line(pen, [x + width, y], [x + width, y + height], catching(0.42), hair);
  line(pen, [x + width, y + height], [x, y + height], catching(0.42), hair);
}

function farWall(pen: Pen, sheet: Sheet, hair: number): void {
  const [left, right] = [at(LEFT, 0, WALL)[0], at(RIGHT, 0, WALL)[0]];
  pen.fillStyle = css([104, 88, 118]);
  pen.fillRect(left, 0, right - left, FLOOR_Y);
  // The paper has his marks, very quietly.
  const rail = wallY(0.86);
  for (let y = 40, row = 0; y < rail - 14; y += 46, row++) {
    for (let x = 1604 + (row % 2) * 19, i = 0; x < right - 6; x += 38, i++) mark(pen, row * 2 + i, x, y, 13, 0, css([196, 176, 210], 0.34), 1.5);
  }
  pen.fillStyle = css([112, 84, 80]);
  pen.fillRect(900, rail, right - 900, FLOOR_Y - rail);
  for (let x = 1586; x < right; x += 62) panel(pen, x, wallY(0.76), 50, wallY(0.2) - wallY(0.76), hair);
  pen.fillStyle = css([150, 114, 98]);
  pen.fillRect(1560, wallY(0.88), right - 1560, 6);
  pen.fillRect(900, wallY(0.13), right - 900, 4);
  line(pen, [1560, wallY(0.88)], [right, wallY(0.88)], catching(0.7), hair);

  // The wall at the right, as much of it as the screen is wide for.
  const end = sheet.right + 10;
  const further = (end - EYE_X) / (right - EYE_X);
  const along = (m: number): [Point, Point] => [[right, wallY(m)], [end, EYE_Y - (m - EYE) * ON_WALL * further]];
  shape(pen, [[right, 0], [end, 0], [end, EYE_Y + (FLOOR_Y - EYE_Y) * further], [right, FLOOR_Y]], css([86, 70, 92]));
  const [dado, skirting] = [along(0.88), along(0)];
  shape(pen, [dado[0], dado[1], skirting[1], skirting[0]], css([104, 76, 72]));
  line(pen, ...dado, catching(0.6), hair);
  line(pen, ...along(0.13), catching(0.4), hair);
  line(pen, [right, 0], [right, FLOOR_Y], css([16, 10, 18], 0.6), hair * 2);
  if (sheet.right > 1900) hearth(pen, hair);

  // The window's casing stands out from the wall.
  pen.save();
  pen.translate(EYE_X, EYE_Y);
  pen.scale(REVEAL, REVEAL);
  pen.translate(-EYE_X, -EYE_Y);
  for (const [width, colour] of [[58, [124, 100, 104]], [44, [92, 72, 84]], [34, [142, 114, 112]], [14, [84, 66, 80]]] as const) {
    pen.lineWidth = width;
    pen.strokeStyle = css(colour);
    pen.stroke(tracery().whole);
  }
  pen.lineWidth = hair;
  pen.strokeStyle = catching(0.55);
  for (const out of [-29, -17]) pen.stroke(arch(new Path2D(), WINDOW.x, WINDOW.width, WINDOW.spring, WINDOW.sill, out));
  pen.restore();
}
/** Where the chimney breast's face is, and what is open in it. */
const BREAST = RIGHT - 0.12;
const OPENING = { near: 3.95, far: 4.9, high: 1.02 } as const;

function hearth(pen: Pen, hair: number): void {
  const box = (near: number, far: number, low: number, high: number, colour: string, x = BREAST): void =>
    shape(pen, [at(x, low, far), at(x, low, near), at(x, high, near), at(x, high, far)], colour);
  const edge = css([255, 214, 160], 0.6);
  box(3.55, 5.25, 0, 1.42, css([128, 112, 120]), RIGHT);
  shape(pen, [at(RIGHT, 0, 5.25), at(BREAST, 0, 5.25), at(BREAST, 1.42, 5.25), at(RIGHT, 1.42, 5.25)], css([96, 82, 92]));
  box(3.55, 5.25, 0, 1.42, css([142, 124, 128]));
  box(3.75, 5.05, 1.12, 1.34, css([112, 96, 106]));
  for (let i = 0; i < 5; i++) {
    const away = 4.9 - i * 0.26;
    const [x, y] = at(BREAST, 1.23, away);
    mark(pen, i, x, y, 20 * (4.4 / away), 0, css(GILT, 0.9), 1.8);
  }
  box(OPENING.near, OPENING.far, 0, OPENING.high, "#120b0e");
  const shelf = RIGHT - 0.22;
  shape(pen, [at(RIGHT, 1.42, 5.36), at(shelf, 1.42, 5.36), at(shelf, 1.42, 3.4), at(shelf, 1.5, 3.4), at(shelf, 1.5, 5.36), at(RIGHT, 1.5, 5.36)], css([170, 146, 142]));
  line(pen, at(shelf, 1.5, 5.36), at(shelf, 1.5, 3.4), edge, hair);
  line(pen, at(BREAST, 0, 5.25), at(BREAST, 1.42, 5.25), edge, hair);
  line(pen, at(BREAST, 0, OPENING.far), at(BREAST, OPENING.high, OPENING.far), edge, hair);
}

/** A banked fire: two logs, a bed of coals, and the light of them up the back
 * of the hearth. It lights the room, so it is drawn after the light is. */
export function coals(pen: Pen, sheet: Sheet, fire: number): void {
  if (sheet.right <= 1960) return;
  const on = (away: number, high: number): Point => at(BREAST, high, away);
  const [a, b, c, d] = [on(OPENING.far, 0), on(OPENING.near, 0), on(OPENING.near, OPENING.high), on(OPENING.far, OPENING.high)];
  const next = numbers(44);
  const burns = 0.3 + 0.7 * fire;
  pen.save();
  pen.beginPath();
  for (const [i, [x, y]] of [a, b, c, d].entries()) {
    if (i) pen.lineTo(x, y);
    else pen.moveTo(x, y);
  }
  pen.closePath();
  pen.clip();
  const [x, y] = [(a[0] + b[0]) / 2 + 6, (a[1] + b[1]) / 2 - 8];
  const g = pen.createRadialGradient(x, y, 0, x, y, (b[1] - c[1]) * 0.95);
  g.addColorStop(0, css([255, 158, 76], 0.95 * burns));
  g.addColorStop(0.28, css([224, 92, 44], 0.7 * burns));
  g.addColorStop(0.65, css([120, 40, 36], 0.4 * burns));
  g.addColorStop(1, css([40, 14, 20], 0));
  pen.fillStyle = g;
  pen.fillRect(a[0], c[1], b[0] - a[0], b[1] - c[1]);
  for (const [far, near, m0, m1, thick] of [[4.78, 4.1, 0.13, 0.15, 0.1], [4.66, 4.2, 0.3, 0.24, 0.085]] as const) {
    const [p, q] = [on(far, m0), on(near, m1)];
    pen.lineCap = "butt";
    line(pen, p, q, "#1a0d10", thick * 260);
    line(pen, [p[0], p[1] + thick * 100], [q[0], q[1] + thick * 100], css([255, 142, 62], 0.9 * burns), 2.4);
    for (let i = 0; i < 5; i++) {
      const along = next();
      const [cx, cy] = [p[0] + (q[0] - p[0]) * along, p[1] + (q[1] - p[1]) * along];
      line(pen, [cx, cy - 4 + next() * 8], [cx + 6 + next() * 12, cy - 2 + next() * 8], css([255, 170, 90], 0.55 * burns), 1.2);
    }
  }
  for (let i = 0; i < 34; i++) {
    const [cx, cy] = on(4.86 - next() * 0.86, 0.01 + next() * 0.05);
    pen.beginPath();
    pen.ellipse(cx, cy, 3 + next() * 6, 2 + next() * 2.4, 0, 0, TAU);
    pen.fillStyle = css(next() < 0.45 ? [255, 214, 140] : [240, 112, 48], 0.85 * burns);
    pen.fill();
  }
  pen.restore();
}

/** What books are bound in. */
const CLOTHS: readonly Rgb[] = [[104, 66, 104], [132, 62, 66], [74, 72, 122], [112, 96, 74], [150, 108, 78], [86, 60, 84], [66, 56, 80], [176, 152, 126]];
/** The lightest thing on the shelves, for what is read over them
 * (hour.test.ts). */
export const PALEST: Rgb = lit(CLOTHS[7]!, 1.1);

/** The shelves down the wall at the left and along the far one, to the
 * window: `u` is how far along them, whichever wall they are on. */
function shelves(pen: Pen, sheet: Sheet, hair: number): void {
  // As near as the page's left edge shows of the side wall.
  const near = Math.max(2, (-LEFT * metre(1)) / (EYE_X - sheet.left) - 0.4);
  run(pen, (u, y) => at(LEFT, y, u), near, WALL, 77, false, hair);
  run(pen, (u, y) => at(u, y, WALL), LEFT, -1.06, 1234, true, hair);
  const corner = at(LEFT, 0, WALL);
  line(pen, [corner[0], 0], corner, css([8, 5, 10], 0.8), 3);
}

type On = (u: number, y: number) => Point;

function run(pen: Pen, on: On, from: number, to: number, seed: number, facing: boolean, hair: number): void {
  const next = numbers(seed);
  const { foot, rows, pitch, board, bay } = SHELVES;
  const wood: Rgb = [138, 104, 88];
  const slab = (u0: number, u1: number, low: number, high: number, colour: string): void => shape(pen, [on(u0, low), on(u1, low), on(u1, high), on(u0, high)], colour);
  slab(from, to, foot, foot + rows * pitch, "#1b1419");
  for (let row = 0; row < rows; row++) {
    const y = foot + row * pitch + board;
    books(pen, on, from, to, y, row, next, facing, hair);
    // Dark under the board above; then the board they stand on.
    const above = y + pitch - board;
    slab(from, to, above - 0.055, above, css([10, 6, 12], 0.5));
    slab(from, to, y - 0.032, y, css(wood));
    line(pen, on(from, y), on(to, y), catching(0.6), hair);
  }
  for (let u = from; u < to + 0.02; u += bay) {
    const [a, b] = [Math.max(from, u - 0.035), Math.min(to, u + 0.035)];
    slab(a, b, foot, 5, css(lit(wood, 0.86)));
    line(pen, on(b, foot), on(b, 5), catching(0.42), hair);
  }
  // Cupboards below.
  slab(from, to, 0, foot, css([112, 82, 74]));
  for (let u = from + 0.06; u + 0.5 < to + 0.05; u += 0.55) {
    const [a, b, c, d] = [on(u, 0.17), on(u + 0.45, 0.17), on(u + 0.45, 0.72), on(u, 0.72)];
    shape(pen, [a, b, c, d], css([40, 26, 32], 0.3));
    line(pen, a, d, shading(0.6), hair);
    line(pen, d, c, shading(0.6), hair);
    line(pen, b, c, catching(0.4), hair);
    line(pen, a, b, catching(0.4), hair);
  }
  slab(from, to, foot - 0.05, foot, css([160, 122, 100]));
  line(pen, on(from, foot), on(to, foot), catching(0.75), hair);
  slab(from, to, 0, 0.1, css([86, 62, 60]));
}

/** One shelf's: sets of one binding, a few lying down, a gap here and there,
 * and now and then the last of a set leaning on its neighbours. */
function books(pen: Pen, on: On, from: number, to: number, y: number, row: number, next: () => number, facing: boolean, hair: number): void {
  let u = from + 0.05;
  while (u < to - 0.09) {
    const stop = Math.min(from + (Math.floor((u - from) / SHELVES.bay) + 1) * SHELVES.bay - 0.045, to - 0.05);
    const many = 2 + Math.floor(next() * next() * 11);
    const cloth = CLOTHS[Math.floor(next() ** 1.25 * CLOTHS.length)]!;
    const high = 0.2 + next() * 0.105;
    const thick = 0.024 + next() * 0.03;
    const [bands, kind] = [next(), next()];
    if (stop - u < 0.05) {
      u = stop + 0.1;
      continue;
    }
    if (kind < 0.07 && stop - u > 0.3) {
      pile(pen, on, u, y, next, hair);
      u += 0.3;
      continue;
    }
    if (kind < 0.13) {
      u += 0.05 + next() * 0.1;
      continue;
    }
    for (let i = 0; i < many && u + thick < stop; i++) {
      const wide = thick * (0.9 + next() * 0.2);
      const colour = lit(cloth, 0.84 + next() * 0.26);
      const lean = i === many - 1 && next() < 0.22 && u + wide + 0.09 < stop ? 0.075 : 0;
      const spine = (a: number, b: number): Point => on(u + a + lean * (1 - b / high), y + b);
      const [a, b, c, d] = [spine(0, 0), spine(wide, 0), spine(wide, high), spine(0, high)];
      shape(pen, [a, b, c, d], css(colour));
      line(pen, b, c, css(mix(colour, [255, 232, 196], 0.6), 0.85), hair);
      line(pen, a, d, css([14, 8, 14], 0.7), hair);
      if (bands > 0.35) for (const h of bands > 0.7 ? [0.16, 0.8, 0.86] : [0.12, 0.88]) line(pen, spine(0, high * h), spine(wide, high * h), css(GILT, 0.62), hair);
      if (bands > 0.86 && facing && i % 2 === 0) {
        const [mx, my] = spine(wide / 2, high * 0.5);
        mark(pen, row + i, mx, my, Math.min(9, wide * 200), 0, css(GILT, 0.9), 2.4);
      }
      u += wide + 0.001 + lean;
    }
    if (next() < 0.2) u += 0.02 + next() * 0.05;
  }
}

function pile(pen: Pen, on: On, u: number, y: number, next: () => number, hair: number): void {
  let low = y;
  for (let i = 0; i < 3 + next() * 2; i++) {
    const [thick, wide] = [0.028 + next() * 0.02, 0.2 + next() * 0.06];
    const colour = lit(CLOTHS[Math.floor(next() * 7)]!, 0.9);
    shape(pen, [on(u, low), on(u + wide, low), on(u + wide, low + thick), on(u, low + thick)], css(colour));
    line(pen, on(u, low + thick), on(u + wide, low + thick), css(mix(colour, [255, 236, 204], 0.55), 0.8), hair);
    low += thick + 0.002;
  }
}

function clock(pen: Pen, hair: number): void {
  const { x, y, dial } = CLOCK;
  const body: Rgb = [132, 88, 74];
  const gold = (alpha: number): string => css([255, 222, 160], alpha);
  const front = (half: number, top: number, foot: number, k = 1): void => {
    pen.fillStyle = css(lit(body, k));
    pen.fillRect(x - half, top, 2 * half, foot - top);
  };
  const side = (half: number, top: number, foot: number): void =>
    shape(pen, [[x - half, top], [x - half - 19, top + (top < EYE_Y ? 4 : -4)], [x - half - 19, foot + (foot < EYE_Y ? 4 : -9)], [x - half, foot]], css([92, 62, 62]));
  side(52, 800, y);
  side(39, 548, 800);
  side(53, 404, 548);
  front(52, 800, y);
  front(56, y - 12, y, 0.8);
  front(55, 796, 804, 1.25);
  panel(pen, x - 36, 818, 72, 66, hair);
  front(39, 548, 800, 0.92);
  front(53, 404, 548);
  front(57, 540, 550, 1.25);
  front(57, 400, 408, 1.25);
  // Its hood, and three finials.
  pen.beginPath();
  pen.moveTo(x - 57, 400);
  pen.quadraticCurveTo(x - 44, 398, x - 36, 380);
  pen.arc(x, 392, 38, Math.PI * 1.1, Math.PI * 1.9);
  pen.quadraticCurveTo(x + 44, 398, x + 57, 400);
  pen.closePath();
  pen.fillStyle = css(body);
  pen.fill();
  pen.strokeStyle = gold(0.7);
  pen.lineWidth = hair;
  pen.stroke();
  const brass = css([236, 196, 120]);
  for (const [dx, top] of [[-51, 400], [0, 354], [51, 400]] as const) {
    disc(pen, x + dx, top - 7, 5, brass);
    pen.fillRect(x + dx - 1, top - 18, 2, 8);
  }
  for (const [dx, top, foot, alpha] of [[-53, 408, 540, 0.5], [53, 408, 540, 0.8], [39, 550, 796, 0.7], [52, 804, y, 0.7]] as const) line(pen, [x + dx, top], [x + dx, foot], gold(alpha), hair);
  // His marks tell the hours.
  disc(pen, x, dial, 45, css([214, 172, 104]));
  disc(pen, x, dial, 41, css([232, 222, 206]));
  pen.strokeStyle = css([40, 26, 40], 0.8);
  pen.lineWidth = hair;
  pen.stroke();
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * TAU;
    mark(pen, i, x + Math.sin(a) * 33, dial - Math.cos(a) * 33, 9.5, a, css([44, 28, 58], 0.95), 2.6);
  }
  pen.beginPath();
  pen.arc(x, dial, 25, 0, TAU);
  pen.strokeStyle = css([44, 28, 58], 0.4);
  pen.stroke();
  const door = doorOf();
  pen.fillStyle = "#171018";
  pen.fill(door);
  pen.strokeStyle = gold(0.75);
  pen.lineWidth = hair;
  pen.stroke(door);
}

function desk(pen: Pen, hair: number): void {
  const { left, right, near, far, top } = { left: -1.55, right: -0.6, near: 4.1, far: 4.6, top: 0.76 };
  const wood: Rgb = [136, 88, 72];
  const leg = (metresX: number, away: number, colour: Rgb): void => {
    const [x, y] = at(metresX, 0, away);
    const m = metre(away);
    const head = at(metresX, top - 0.13, away)[1];
    pen.beginPath();
    pen.moveTo(x - 0.028 * m, head);
    pen.quadraticCurveTo(x - 0.036 * m, head + 0.3 * (y - head), x - 0.012 * m, y - 0.06 * m);
    pen.lineTo(x - 0.02 * m, y);
    pen.lineTo(x + 0.02 * m, y);
    pen.lineTo(x + 0.012 * m, y - 0.06 * m);
    pen.quadraticCurveTo(x + 0.036 * m, head + 0.3 * (y - head), x + 0.028 * m, head);
    pen.closePath();
    pen.fillStyle = css(colour);
    pen.fill();
    line(pen, [x + 0.024 * m, head + 8], [x + 0.013 * m, y - 0.07 * m], catching(0.55), hair);
  };
  for (const x of [left + 0.07, right - 0.07]) leg(x, far - 0.04, lit(wood, 0.6));
  shape(pen, [at(left + 0.05, top - 0.14, far), at(right - 0.05, top - 0.14, far), at(right - 0.05, top, far), at(left + 0.05, top, far)], css(lit(wood, 0.4)));
  const [a, b] = [at(left + 0.04, top - 0.03, near), at(right - 0.04, top - 0.15, near)];
  pen.fillStyle = css(lit(wood, 0.86));
  pen.fillRect(a[0], a[1], b[0] - a[0], b[1] - a[1]);
  const drawer = (b[0] - a[0]) / 2;
  for (const i of [0, 1]) {
    const x = a[0] + 10 + i * drawer;
    panel(pen, x, a[1] + 8, drawer - 20, 24, hair);
    disc(pen, x + drawer / 2 - 10, a[1] + 20, 3.2, css([240, 200, 124]));
  }
  for (const x of [left + 0.07, right - 0.07]) leg(x, near + 0.03, wood);
  const [front, end] = [at(left, top, near), at(right, top, near)];
  shape(pen, [front, end, at(right, top, far), at(left, top, far)], css([176, 122, 96]));
  pen.fillStyle = css([150, 98, 78]);
  pen.fillRect(front[0], front[1], end[0] - front[0], 8);
  line(pen, front, end, catching(0.9), hair * 1.2);

  // On it: three books, a letter sealed in red, ink and a quill.
  for (const [x, y, wide, high, colour] of [[664, 783, 92, 17, [120, 58, 66]], [672, 766, 78, 13, [74, 70, 124]], [668, 753, 70, 15, [104, 68, 104]]] as const) {
    pen.fillStyle = css(colour);
    pen.fillRect(x, y - high, wide, high);
    pen.fillStyle = css([226, 208, 176]);
    pen.fillRect(x + wide - 7, y - high + 2, 7, high - 4);
    line(pen, [x, y - high], [x + wide, y - high], catching(0.7), hair);
    for (const band of [9, 14]) line(pen, [x + band, y - high], [x + band, y], css(GILT, 0.7), hair);
  }
  shape(pen, [[914, 779], [942, 779], [937, 784], [905, 784]], css([240, 228, 206]));
  disc(pen, 924, 781.5, 2.4, css([224, 60, 110]));
  pen.fillStyle = css([70, 58, 96]);
  pen.beginPath();
  pen.moveTo(789, 783);
  pen.lineTo(785, 768);
  pen.quadraticCurveTo(797, 760, 809, 768);
  pen.lineTo(805, 783);
  pen.fill();
  line(pen, [787, 768], [807, 768], css(GILT, 0.9), hair * 1.4);
  pen.beginPath();
  pen.moveTo(798, 766);
  pen.quadraticCurveTo(792, 722, 766, 694);
  pen.quadraticCurveTo(764, 726, 789, 748);
  pen.quadraticCurveTo(795, 756, 798, 766);
  pen.fillStyle = css([226, 216, 236]);
  pen.fill();
  pen.strokeStyle = css([80, 60, 90], 0.6);
  pen.lineWidth = hair;
  pen.beginPath();
  pen.moveTo(798, 766);
  pen.quadraticCurveTo(790, 728, 768, 697);
  pen.stroke();
  candlestick(pen, hair);
}

function candlestick(pen: Pen, hair: number): void {
  const { x, y, flames } = CANDLES;
  const brass = css([222, 176, 96]);
  // The stem, one side of it and then the other.
  const side: readonly (readonly [number, number, number, number] | readonly [number, number])[] = [
    [-20, -8, -6, -13], [-4, -24], [-9, -32, -3, -42], [-2.5, -92], [-7, -100, -3, -108], [-3, -122],
  ];
  pen.fillStyle = brass;
  pen.lineCap = "round";
  pen.beginPath();
  pen.moveTo(x - 25, y);
  for (const p of side) {
    if (p.length === 4) pen.quadraticCurveTo(x + p[0], y + p[1], x + p[2], y + p[3]);
    else pen.lineTo(x + p[0], y + p[1]);
  }
  pen.lineTo(x + 3, y - 122);
  pen.lineTo(x + 3, y - 108);
  pen.quadraticCurveTo(x + 7, y - 100, x + 2.5, y - 92);
  pen.lineTo(x + 3, y - 42);
  pen.quadraticCurveTo(x + 9, y - 32, x + 4, y - 24);
  pen.lineTo(x + 6, y - 13);
  pen.quadraticCurveTo(x + 20, y - 8, x + 25, y);
  pen.fill();
  line(pen, [x - 24, y - 1], [x + 24, y - 1], css([128, 88, 52]), 2);
  pen.strokeStyle = brass;
  for (const s of [-1, 1]) {
    pen.lineWidth = 3.6;
    pen.beginPath();
    pen.moveTo(x, y - 72);
    pen.bezierCurveTo(x + s * 16, y - 50, x + s * 44, y - 56, x + s * 44, y - 98);
    pen.stroke();
    pen.lineWidth = 2;
    pen.beginPath();
    pen.moveTo(x + s * 27, y - 57.5);
    pen.bezierCurveTo(x + s * 25, y - 74, x + s * 13, y - 80, x + s * 9, y - 72);
    pen.bezierCurveTo(x + s * 7, y - 66, x + s * 14, y - 63, x + s * 15, y - 69);
    pen.stroke();
  }
  for (const [dx, tip] of flames) {
    const cx = x + dx;
    const cup = dx ? y - 98 : y - 122;
    const top = y + tip + 6;
    pen.fillStyle = brass;
    pen.beginPath();
    pen.moveTo(cx - 11, cup - 5);
    pen.quadraticCurveTo(cx, cup + 8, cx + 11, cup - 5);
    pen.fill();
    pen.fillStyle = css([246, 232, 206]);
    pen.fillRect(cx - 5, top, 10, cup - 5 - top);
    pen.fillStyle = css([120, 80, 70], 0.25);
    pen.fillRect(cx - 5, top, 3, cup - 5 - top);
    line(pen, [cx, top], [cx, top - 5], css([40, 26, 30]), Math.max(1.6, hair));
  }
}
