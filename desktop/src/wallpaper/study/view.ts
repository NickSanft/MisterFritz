/**
 * What is seen through the study's window (plan 28, F3): the hour's sky with
 * its clouds and stars, the sun or the moon where they stand, and three folds
 * of land with a copse, a spire, a drive and an elm. It is nowhere: the sky
 * alone is real.
 */
import { EYE_Y } from "./camera";
import type { Hour, Moon } from "./hour";
import type { Season } from "./moments";
import { TAU, clamp, css, disc, mix, numbers, shape, smooth, type Pen, type Rgb } from "./pen";
import { PANE, WINDOW } from "./tracery";

/** Smooth noise, for cloud and for where trees stand: 256 numbers each way,
 * going round. */
const NOISE = (() => {
  const next = numbers(99);
  return Float32Array.from({ length: 65536 }, next);
})();
function noise(x: number, y: number): number {
  const [i, j] = [Math.floor(x), Math.floor(y)];
  const [fx, fy] = [x - i, y - j];
  const u = fx * fx * (3 - 2 * fx);
  const v = fy * fy * (3 - 2 * fy);
  const [a, b] = [i & 255, (i + 1) & 255];
  const [c, d] = [(j & 255) << 8, ((j + 1) & 255) << 8];
  return (NOISE[a + c]! * (1 - u) + NOISE[b + c]! * u) * (1 - v) + (NOISE[a + d]! * (1 - u) + NOISE[b + d]! * u) * v;
}
const cloudy = (x: number, y: number): number =>
  noise(x, y) * 0.5 + noise(x * 2.03 + 11, y * 2.03 + 5) * 0.26 + noise(x * 4.1 + 3, y * 4.1 + 17) * 0.15 + noise(x * 8.3, y * 8.3 + 31) * 0.09;

/** A branch: how thick, and from where, bending by where, to where. */
type Branch = readonly [number, number, number, number, number, number, number];

/** The elm by the window and one further off, grown once. */
let grown: { near: Branch[]; far: Branch[] } | null = null;
function elms(): { near: Branch[]; far: Branch[] } {
  if (grown) return grown;
  const next = numbers(4021);
  const grow = (all: Branch[], x: number, y: number, turn: number, long: number, thick: number, depth: number): Branch[] => {
    if (thick < 0.42 || depth > 13) return all;
    const bend = turn + (next() - 0.5) * 0.34;
    const [x1, y1] = [x + Math.cos(turn) * long * 0.5, y + Math.sin(turn) * long * 0.5];
    const [x2, y2] = [x1 + Math.cos(bend) * long * 0.5, y1 + Math.sin(bend) * long * 0.5];
    all.push([thick, x, y, x1, y1, x2, y2]);
    // Each a little more upright than it would be.
    const up = (a: number): number => a + (-Math.PI / 2 - a) * 0.06;
    grow(all, x2, y2, up(bend + (next() - 0.5) * 0.3), long * (0.84 + next() * 0.1), thick * 0.8, depth + 1);
    const side = next() < 0.5 ? -1 : 1;
    grow(all, x2, y2, up(bend + side * (0.42 + next() * 0.5)), long * (0.66 + next() * 0.16), thick * 0.58, depth + 1);
    if (next() < 0.45) grow(all, x1, y1, up(turn - side * (0.5 + next() * 0.5)), long * 0.6, thick * 0.42, depth + 1);
    return all;
  };
  const near = grow([], 1012, 812, -Math.PI / 2 + 0.1, 84, 15, 0);
  const far = grow([], 1496, 742, -Math.PI / 2 - 0.12, 40, 6, 2);
  return (grown = { near, far });
}

/** How many of the sky's own dots go to one of the sheet's units: it is soft,
 * and worked out one by one. */
const FINE = 0.5;

/** `clouds`: how far they have drifted. */
export function drawView(pen: Pen, h: Hour, clouds: number): void {
  drawSky(pen, h, clouds);
  const next = numbers(17);
  if (h.night > 0.05 && !h.over) stars(pen, h, clouds, next);
  if (h.sun && !h.over) disc(pen, h.sun[0], h.sun[1], 27, "#fff0cf");
  if (h.moon && !h.over) drawMoon(pen, h.moon, 33, h);
  land(pen, h, next);
}

/** The sky goes away to the hills: how far off it is at `y`, how much of it is
 * cloud there, and how thick that is, 0 to 1. `edge`: how much of the sky is
 * clear of them. */
const depthAt = (y: number): number => 1 / (0.24 + clamp((EYE_Y - y) / (EYE_Y - PANE.y)));
const cloudAt = (x: number, depth: number, clouds: number): number => cloudy((x - 1186) * 0.0046 * depth + 40 + clouds, 9 + depth * 2.7);
const edgeOf = (h: Hour): number => (h.over ? 0.2 : 0.62 - h.cover * 0.34);
const thickOf = (f: number, edge: number): number => (smooth(edge, edge + 0.022, f) + smooth(edge + 0.075, edge + 0.097, f) + smooth(edge + 0.15, edge + 0.172, f)) / 3;
const hides = (thick: number): number => smooth(0, 0.34, thick);

function drawSky(pen: Pen, h: Hour, clouds: number): void {
  const [wide, high] = [Math.round(PANE.width * FINE), Math.round(PANE.height * FINE)];
  const picture = new ImageData(wide, high);
  const dots = picture.data;
  const next = numbers(18);
  const { colours: c, over } = h;
  // Round the sun or the moon the sky glows, and the clouds take it up.
  const from = h.moon?.at ?? h.sun;
  const shines = h.halo;
  const halo: Rgb = h.moon ? [196, 184, 250] : [255, 206, 140];
  const edge = edgeOf(h);
  for (let j = 0, n = 0; j < high; j++) {
    const y = PANE.y + j / FINE;
    const up = clamp((EYE_Y - y) / (EYE_Y - PANE.y));
    const depth = depthAt(y);
    const clear = up > 0.42 ? mix(c.mid, c.up, smooth(0.42, 1, up)) : mix(c.low, c.mid, smooth(0, 0.42, up));
    for (let i = 0; i < wide; i++, n += 4) {
      const x = PANE.x + i / FINE;
      const f = cloudAt(x, depth, clouds);
      const thick = thickOf(f, edge);
      let glow = 0;
      if (from && shines) {
        const off = Math.hypot(x - from[0], (y - from[1]) * 1.05);
        glow = shines * (0.62 * Math.exp(-off / 46) + 0.4 * Math.exp(-off / 170));
      }
      const bright = over ? 0.38 + 0.42 * smooth(0.3, 0.72, f) : clamp((1 - thick) * 0.75 + glow * 1.2);
      const cover = over ? 0.86 : hides(thick) * 0.88;
      const glows = clamp(glow * (over ? 0.45 : 1));
      const grain = (next() - 0.5) * 3;
      for (let k = 0; k < 3; k++) {
        const cloud = c.shade[k]! + (c.shine[k]! - c.shade[k]!) * bright;
        const v = clear[k]! + (cloud - clear[k]!) * cover;
        dots[n + k] = v + (halo[k]! - v) * glows + grain;
      }
      dots[n + 3] = 255;
    }
  }
  const sheet = new OffscreenCanvas(wide, high);
  sheet.getContext("2d")!.putImageData(picture, 0, 0);
  pen.imageSmoothingQuality = "high";
  pen.drawImage(sheet, PANE.x, PANE.y, PANE.width, PANE.height);
}

/** The same ones every night, and none in front of a cloud. */
function stars(pen: Pen, h: Hour, clouds: number, next: () => number): void {
  for (let i = 0; i < 150; i++) {
    const [x, y, size] = [PANE.x + next() * PANE.width, PANE.y + next() * (EYE_Y - PANE.y - 60), next()];
    const colour: Rgb = next() < 0.2 ? [233, 193, 120] : [236, 231, 248];
    const bright = h.night * (0.2 + next() * 0.65) * (1 - hides(thickOf(cloudAt(x, depthAt(y), clouds), edgeOf(h))));
    if (bright > 0.01) disc(pen, x, y, (0.8 + size ** 3 * 1.6) * 0.72, css(colour, bright));
  }
}

/** The moon as it is lit that night, its lit side the way it points there,
 * with the seas it always has. */
function drawMoon(pen: Pen, moon: Moon, r: number, h: Hour): void {
  const [x, y] = moon.at;
  pen.save();
  pen.globalAlpha = moon.clear;
  pen.translate(x, y);
  disc(pen, 0, 0, r, css(mix(h.colours.mid, h.colours.low, 0.55), 0.55));
  pen.save();
  // Drawn as lit from the right, and turned.
  pen.rotate(((moon.tilt - 90) * Math.PI) / 180);
  pen.beginPath();
  pen.arc(0, 0, r, -Math.PI / 2, Math.PI / 2);
  pen.ellipse(0, 0, Math.abs(1 - 2 * moon.lit) * r, r, 0, Math.PI / 2, -Math.PI / 2, moon.lit < 0.5);
  pen.fillStyle = "#f1ebfb";
  pen.fill();
  pen.restore();
  pen.beginPath();
  pen.arc(0, 0, r, 0, TAU);
  pen.clip();
  for (const [dx, dy, a, b, alpha] of [[-0.32, -0.3, 0.34, 0.26, 0.2], [0.14, -0.2, 0.26, 0.2, 0.16], [-0.42, 0.2, 0.24, 0.34, 0.16], [0.2, 0.36, 0.2, 0.14, 0.14]] as const) {
    pen.beginPath();
    pen.ellipse(dx * r, dy * r, a * r, b * r, 0.5, 0, TAU);
    pen.fillStyle = css([96, 80, 150], alpha);
    pen.fill();
  }
  pen.restore();
}

/** The top of a fold of land. */
const fold = (y: number, high: number, long: number, along: number) => (x: number): number => y - high * (Math.sin(x * long + along) + 0.45 * Math.sin(x * long * 2.3 + along * 2));
const folds = [fold(646, 9, 0.011, 1.2), fold(684, 12, 0.0085, 3.6), fold(758, 16, 0.0062, 0.4)] as const;
/** The nearest one's. */
export const hill = folds[2];

/** The elm's leaves by the season: how many of its twigs have any, how large
 * they are, and their colours by day. In winter it has none. */
const LEAVES: Record<Exclude<Season, "winter">, { share: number; size: number; colours: readonly Rgb[] }> = {
  spring: { share: 0.5, size: 3.1, colours: [[176, 190, 140], [206, 206, 168], [226, 196, 214]] },
  summer: { share: 1, size: 7, colours: [[70, 88, 74], [88, 108, 84], [58, 74, 68]] },
  autumn: { share: 0.6, size: 4.2, colours: [[176, 98, 48], [204, 136, 62], [140, 64, 48]] },
};

/** Three folds of land, each nearer and darker than the last, or paler under
 * snow; with fog, each less of itself. */
function land(pen: Pen, h: Hour, next: () => number): void {
  const snowy = h.weather === "snow";
  const { day } = h;
  const horizon = h.colours.low;
  const fog = h.weather === "fog" ? 0.75 : h.over ? 0.2 : 0;
  const near = snowy ? mix([70, 62, 104], [188, 182, 210], day) : mix([15, 12, 28], [64, 56, 74], day);
  const far = (k: number): Rgb => mix(mix(horizon, near, k), horizon, fog * (1 - k * 0.5));
  const end = PANE.x + PANE.width;
  const fill = (top: (x: number) => number, colour: Rgb): void => {
    pen.beginPath();
    pen.moveTo(PANE.x, 860);
    for (let x = PANE.x; x <= end; x += 6) pen.lineTo(x, top(x));
    pen.lineTo(end, 860);
    pen.fillStyle = css(colour);
    pen.fill();
  };
  const tree = (x: number, y: number, high: number, colour: string, width: number): void => {
    pen.beginPath();
    for (let i = -2; i <= 2; i++) {
      pen.moveTo(x, y - high * 0.2);
      pen.quadraticCurveTo(x + i * high * 0.1, y - high * 0.5, x + i * high * 0.17, y - high * (1 - Math.abs(i) * 0.14));
    }
    pen.moveTo(x, y + 2);
    pen.lineTo(x, y - high * 0.5);
    pen.strokeStyle = colour;
    pen.lineWidth = width;
    pen.stroke();
  };
  const dark = mix(near, mix([44, 36, 74], [108, 98, 140], day), 0.9);

  fill(folds[0], far(snowy ? 0.62 : 0.34));
  const copse = css(snowy ? mix(horizon, dark, 0.62) : far(0.6), 0.9);
  for (let x: number = PANE.x; x < end; x += 4 + next() * 9) {
    const k = noise(x * 0.013, 3.5);
    if (k > 0.42) tree(x, folds[0](x), 8 + k * 20 * (0.6 + next() * 0.6), copse, 1.1);
  }
  village(pen, folds[0], css(snowy ? mix(horizon, dark, 0.7) : far(0.62)), h.dusk);

  fill(folds[1], far(snowy ? 0.8 : 0.6));
  const hedge = css(snowy ? mix(horizon, dark, 0.85) : far(0.82), 0.9);
  for (let x: number = PANE.x; x < end; x += 5 + next() * 16) {
    const k = noise(x * 0.02, 8.5);
    if (k > 0.55) tree(x, folds[1](x), 14 + k * 26 * (0.5 + next() * 0.6), hedge, 1.2);
  }
  fill(folds[2], far(1));

  // The drive, pale, winding up from the gate.
  const gate = folds[1](1176) + 6;
  pen.beginPath();
  pen.moveTo(1176, gate);
  pen.bezierCurveTo(1250, 716, 1090, 742, 1150, 790);
  pen.bezierCurveTo(1180, 812, 1210, 830, 1200, 860);
  pen.lineTo(1290, 860);
  pen.bezierCurveTo(1270, 820, 1220, 800, 1186, 776);
  pen.bezierCurveTo(1140, 744, 1262, 716, 1180, gate);
  pen.fillStyle = css(mix(far(0.8), horizon, snowy ? 0.4 : 0.3), 0.55);
  pen.fill();

  const bark = mix(snowy ? mix([20, 16, 34], [84, 74, 104], day) : mix([9, 7, 17], [50, 42, 60], day), horizon, fog * 0.6);
  const trees = elms();
  branches(pen, trees.far, css(mix(bark, horizon, 0.3)));
  branches(pen, trees.near, css(bark));
  if (h.season && h.season !== "winter") {
    // As dark as the hour has the tree, and as far off in a fog.
    const seen = (c: Rgb): Rgb => mix(mix(mix(near, c, 0.16), c, day), horizon, fog * 0.6);
    leaves(pen, trees.far, h.season, (c) => mix(seen(c), horizon, 0.3), 0.6);
    leaves(pen, trees.near, h.season, seen, 1);
  }
  // Snow lies along what is thick and level enough.
  if (snowy) branches(pen, trees.near.filter((b) => b[0] > 1.2 && Math.abs(b[5] - b[1]) > Math.abs(b[6] - b[2]) * 0.5), css(mix([150, 140, 190], [250, 248, 255], day), 0.85), -1.6, 0.5);
}

/** On the thinnest of its twigs. */
function leaves(pen: Pen, all: readonly Branch[], season: Exclude<Season, "winter">, seen: (c: Rgb) => Rgb, scale: number): void {
  const { share, size, colours } = LEAVES[season];
  const next = numbers(233);
  const clumps = colours.map(() => new Path2D());
  for (const [w, , , x1, y1, x2, y2] of all) {
    const [has, which, wide, turn] = [next(), next(), next(), next()];
    if (w > 1.7 || has > share) continue;
    const p = clumps[Math.floor(which * clumps.length)]!;
    for (const [x, y, k] of [[x2, y2, 1], [x1, y1, 0.7]] as const) {
      const r = size * scale * k * (0.6 + 0.8 * wide);
      const a = turn * TAU;
      p.moveTo(x + r * Math.cos(a), y + r * Math.sin(a));
      p.ellipse(x, y, r, r * 0.62, a, 0, TAU);
    }
  }
  clumps.forEach((p, i) => {
    pen.fillStyle = css(seen(colours[i]!), season === "summer" ? 0.92 : 0.86);
    pen.fill(p);
  });
}

function village(pen: Pen, ground: (x: number) => number, colour: string, dusk: number): void {
  const x = 1168;
  const y = ground(x) + 1;
  shape(pen, [[x - 5, y], [x - 5, y - 20], [x, y - 46], [x + 5, y - 20], [x + 5, y]], colour);
  pen.fillRect(x + 4, y - 11, 20, 12);
  if (dusk < 0.05) return;
  pen.fillStyle = css([255, 206, 128], 0.95 * dusk);
  for (const [dx, dy] of [[10, -6], [17, -6], [-88, 4], [-79, 5], [44, 5], [56, 3]] as const) pen.fillRect(x + dx, y + dy, 2.4, 3);
}

function branches(pen: Pen, all: readonly Branch[], colour: string, up = 0, share = 1): void {
  // A stroke for each thickness, not for each twig.
  const thick = new Map<number, Path2D>();
  for (const [w, x, y, x1, y1, x2, y2] of all) {
    const width = Math.max(0.7, Math.round(w * 2) / 2);
    let p = thick.get(width);
    if (!p) thick.set(width, (p = new Path2D()));
    p.moveTo(x, y + up);
    p.quadraticCurveTo(x1, y1 + up, x2, y2 + up);
  }
  pen.lineCap = "round";
  pen.strokeStyle = colour;
  for (const [width, p] of thick) {
    pen.lineWidth = width * share;
    pen.stroke(p);
  }
}

/** Snow on the sill, and frost in the corners of the four lights. */
export function frost(pen: Pen, day: number): void {
  const sill = { x: WINDOW.x, y: WINDOW.sill, width: WINDOW.width };
  const next = numbers(61);
  const white = css(mix([150, 140, 200], [255, 255, 255], day), 0.6);
  const quarter = sill.width / 4;
  pen.save();
  pen.lineWidth = 0.9;
  for (let i = 0; i < 8; i++) {
    const right = i % 2 === 1;
    const x = sill.x + (Math.floor(i / 2) + (right ? 1 : 0)) * quarter;
    const way = right ? -1 : 1;
    const g = pen.createRadialGradient(x, sill.y, 0, x, sill.y, 74);
    g.addColorStop(0, white);
    g.addColorStop(1, css([255, 255, 255], 0));
    pen.fillStyle = g;
    pen.fillRect(x - 80, sill.y - 80, 160, 90);
    pen.beginPath();
    for (let n = 0; n < 9; n++) {
      const turn = -next() * 1.45;
      const long = 26 + next() * 40;
      for (let t = 0; t < 1; t += 0.2) {
        const [fx, fy, barb] = [x + way * Math.cos(turn) * long * t, sill.y + Math.sin(turn) * long * t, (1 - t) * 11];
        for (const off of [-0.7, 0.7]) {
          pen.moveTo(fx, fy);
          pen.lineTo(fx + way * Math.cos(turn + off) * barb, fy + Math.sin(turn + off) * barb);
        }
      }
      pen.moveTo(x, sill.y);
      pen.lineTo(x + way * Math.cos(turn) * long, sill.y + Math.sin(turn) * long);
    }
    pen.strokeStyle = css(mix([170, 160, 214], [255, 255, 255], day), 0.6);
    pen.stroke();
  }
  pen.beginPath();
  pen.moveTo(sill.x, sill.y + 5);
  for (let x = sill.x; x <= sill.x + sill.width; x += 8) pen.lineTo(x, sill.y - 19 - 5 * Math.sin(x * 0.045) - 3 * Math.sin(x * 0.11));
  pen.lineTo(sill.x + sill.width, sill.y + 5);
  pen.fillStyle = css(mix([120, 112, 168], [250, 248, 255], day));
  pen.fill();
  pen.restore();
}

/** Drops standing on the glass, each dark with a light on it. */
export function drops(pen: Pen, glass: Rgb): void {
  const next = numbers(8);
  const [dark, light] = [css(mix(glass, [8, 7, 11], 0.55), 0.4), css(mix(glass, [255, 255, 255], 0.55), 0.75)];
  for (let i = 0; i < 420; i++) {
    const [x, y] = [PANE.x + next() * PANE.width, PANE.y + 300 + next() * (PANE.height - 300)];
    const r = 0.7 + next() * next() * 2.1;
    pen.beginPath();
    pen.ellipse(x, y, r, r * 1.25, 0, 0, TAU);
    pen.fillStyle = dark;
    pen.fill();
    pen.fillStyle = light;
    pen.fillRect(x - r * 0.4, y - r * 0.7, Math.max(0.7, r * 0.6), 0.9);
  }
}
