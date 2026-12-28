/**
 * What moves in the study (plan 28, F3): the flames and the light round them,
 * the clock's hands and its pendulum, dust in the window's light, rain or snow
 * past the glass, and the hearth's glow. Each is drawn on a canvas of its own,
 * no larger than it needs, over the still picture (bake.ts); room.ts says
 * when. The same moment always draws the same, so held still each is a
 * picture too.
 */
import { CANDLES, falls, type Hour } from "./hour";
import { TAU, clamp, css, disc, line, lit, mix, numbers, smooth, type Pen, type Rgb } from "./pen";
import { CLOCK, doorOf } from "./plate";
import { throughLights } from "./tracery";

/** A part of the sheet. */
export interface Part {
  x: number;
  y: number;
  width: number;
  height: number;
}
export const LIVES = ["fall", "motes", "glow", "embers", "hands", "pendulum", "flames"] as const;
export type Life = (typeof LIVES)[number];

export const PARTS: Record<Life, Part> = {
  fall: { x: 982, y: 412, width: 536, height: 422 },
  motes: { x: 1010, y: 560, width: 420, height: 500 },
  glow: { x: CANDLES.x - 230, y: 400, width: 460, height: 460 },
  embers: { x: 1640, y: 700, width: 840, height: 500 },
  hands: { x: CLOCK.x - 32, y: CLOCK.dial - 32, width: 64, height: 64 },
  pendulum: { x: CLOCK.x - 26, y: 548, width: 52, height: 230 },
  flames: { x: CANDLES.x - 60, y: 576, width: 120, height: 60 },
};

/** Whether there is any of it, that hour. */
export function lives(name: Life, h: Hour): boolean {
  switch (name) {
    case "fall":
      return falls(h.weather) !== null;
    case "motes":
      return h.strength > 0.13;
    case "glow":
    case "flames":
      return h.candles > 0;
    default:
      return true;
  }
}

/** Draw one of them as it is at `t` seconds; the hands, by the clock, at
 * `now` (`Date.now()`); the flames, drawn to a side by `lean`, -1 to 1. `pen`
 * is in the sheet's units, and clear. */
export function draw(name: Life, pen: Pen, h: Hour, t: number, now: number, lean = 0): void {
  switch (name) {
    case "fall":
      return fall(pen, h, t);
    case "motes":
      return motes(pen, h, t);
    case "glow":
      return round(pen, PARTS.glow, CANDLES.x, 614, 228, [255, 168, 84], 0.2 * h.candles);
    case "embers":
      return round(pen, PARTS.embers, 2060, 1080, 380, [255, 112, 48], 0.17 * (1 - h.day * 0.8));
    case "hands":
      return hands(pen, now);
    case "pendulum":
      return pendulum(pen, h, t);
    case "flames":
      return flames(pen, h, t, lean);
  }
}

/** Numbers that wander, for a flame: a level it holds, then the next. */
const LEVELS = (() => {
  const next = numbers(4099);
  return Array.from({ length: 512 }, () => [0.62, 0.82, 1][Math.floor(next() * 3)]!);
})();
export function flicker(t: number, each: number): number {
  const i = Math.floor(t / each);
  const at = (n: number): number => LEVELS[((n % 512) + 512) % 512]!;
  return at(i) + (at(i + 1) - at(i)) * smooth(0.55, 1, t / each - i);
}

function round(pen: Pen, part: Part, x: number, y: number, r: number, colour: Rgb, strength: number): void {
  const g = pen.createRadialGradient(x, y, 0, x, y, r);
  g.addColorStop(0, css(colour, strength));
  g.addColorStop(0.35, css(colour, strength * 0.38));
  g.addColorStop(1, css(colour, 0));
  pen.fillStyle = g;
  pen.fillRect(part.x, part.y, part.width, part.height);
}

/** How far to a side a flame's tip is drawn at the most. */
const LEAN = 7;

function flames(pen: Pen, h: Hour, t: number, drawn: number): void {
  if (h.candles <= 0) return;
  CANDLES.flames.forEach(([dx, dy], i) => {
    const [x, y] = [CANDLES.x + dx, CANDLES.y + dy + 3];
    const lean = Math.sin(t * 1.7 + i * 2.1) * 1.3 + Math.sin(t * 3.1 + i) * 0.5 + drawn * LEAN;
    // They draw themselves up a little too.
    const high = 21 + 2.2 * flicker(t + i * 3, 0.9) + 2.5 * Math.abs(drawn);
    for (const [k, colour] of [[1, "rgba(255,168,72,.95)"], [0.66, "rgba(255,232,170,1)"]] as const) {
      pen.beginPath();
      pen.moveTo(x, y);
      pen.bezierCurveTo(x - 6.4 * k, y - 4, x - 4.4 * k, y - high * k * 0.55, x + lean * k, y - high * k);
      pen.bezierCurveTo(x + 4.6 * k, y - high * k * 0.5, x + 6.2 * k, y - 4, x, y);
      pen.fillStyle = colour;
      pen.fill();
    }
    pen.fillStyle = "rgba(120,96,220,.6)";
    pen.fillRect(x - 1.5, y - 3, 3, 3);
  });
}

function hands(pen: Pen, now: number): void {
  const { x, dial: y } = CLOCK;
  const date = new Date(now);
  const minutes = date.getMinutes() / 60;
  const ink = "rgba(28,17,38,.96)";
  pen.lineCap = "round";
  for (const [turn, long, thick] of [[((date.getHours() % 12) + minutes) / 12, 19, 3.2], [minutes, 29, 2]] as const) {
    const [s, c] = [Math.sin(turn * TAU), -Math.cos(turn * TAU)];
    line(pen, [x - s * 5, y - c * 5], [x + s * long, y + c * long], ink, thick);
  }
  disc(pen, x, y, 3, ink);
}

/** A second each way, as a clock of its height has it. */
function pendulum(pen: Pen, h: Hour, t: number): void {
  const { x } = CLOCK;
  // It hangs from above the glass, and its bob keeps clear of the frame.
  const from = 550;
  const long = 184;
  const swing = Math.sin(t * Math.PI) * 0.064;
  const [bx, by] = [x + Math.sin(swing) * long, from + Math.cos(swing) * long];
  const seen = 0.54 + 0.4 * h.day;
  pen.save();
  pen.clip(doorOf());
  line(pen, [x, from], [bx, by], css(lit([236, 190, 116], seen)), 1.8);
  disc(pen, bx, by, 12, css(lit([232, 176, 96], seen)));
  pen.beginPath();
  pen.arc(bx + 3, by - 1, 8, -1.2, 1.2);
  pen.strokeStyle = css([255, 196, 130], 0.85);
  pen.lineWidth = 1.2;
  pen.stroke();
  pen.restore();
}

/** Four numbers for each of `n`, always the same. */
const scatter = (n: number, seed: number): readonly (readonly [number, number, number, number])[] => {
  const next = numbers(seed);
  return Array.from({ length: n }, () => [next(), next(), next(), next()] as const);
};
const DUST = scatter(12, 71);
const DROPS = scatter(120, 23);

function motes(pen: Pen, h: Hour, t: number): void {
  const bright = clamp(h.strength) * 0.75;
  const colour = mix(h.beam, [255, 255, 255], 0.5);
  for (const [a, b, c, d] of DUST) {
    const down = (b + ((c + t / (26 + d * 20)) % 1) * 0.5) % 1;
    const alpha = bright * Math.sin(Math.PI * down) * (0.5 + 0.5 * Math.sin(t * 0.6 + d * 9));
    if (alpha <= 0.02) continue;
    disc(pen, 1030 + a * 370 + Math.sin(t * 0.22 + c * 9) * 14 - down * 10, 600 + down * 440, 0.9 + d * 1.1, css(colour, alpha));
  }
}

function fall(pen: Pen, h: Hour, t: number): void {
  const what = falls(h.weather);
  if (!what) return;
  pen.save();
  throughLights(pen);
  if (what === "snow") snow(pen, h, t);
  else rain(pen, h, t);
  pen.restore();
}

function snow(pen: Pen, h: Hour, t: number): void {
  const { x, y, width, height } = PARTS.fall;
  const colour = mix([190, 182, 230], [255, 255, 255], h.day);
  // Small and slow far off, large and quicker near the glass.
  [[1.2, 0.55], [1.9, 0.8], [3, 0.95]].forEach(([r, alpha], depth) => {
    pen.beginPath();
    DROPS.forEach(([a, b, c], i) => {
      if (i % 3 !== depth) return;
      const fx = x + ((((a * width + Math.sin(t * 0.5 + c * 9) * 10 + t * 4) % width) + width) % width);
      const fy = y + ((b * height + t * (14 + r! * 12)) % height);
      pen.moveTo(fx + r!, fy);
      pen.arc(fx, fy, r!, 0, TAU);
    });
    pen.fillStyle = css(colour, alpha);
    pen.fill();
  });
}

function rain(pen: Pen, h: Hour, t: number): void {
  const { x, y, width, height } = PARTS.fall;
  const colour = mix(h.colours.low, [255, 255, 255], 0.5);
  for (const near of [0, 1]) {
    pen.beginPath();
    DROPS.slice(0, 96).forEach(([a, b, c, d], i) => {
      if (i % 2 !== near) return;
      const long = (near ? 40 : 22) + d * 18;
      const fx = x + a * width;
      const fy = y - 40 + ((b * height + t * (520 + c * 240)) % (height + 60));
      pen.moveTo(fx, fy);
      pen.lineTo(fx - long * 0.09, fy + long);
    });
    pen.strokeStyle = css(colour, near ? 0.5 : 0.28);
    pen.lineWidth = near ? 1.1 : 0.8;
    pen.stroke();
  }
  // And water running down the glass itself, slowly, by fits and starts.
  const tips: [number, number][] = [];
  pen.beginPath();
  DROPS.slice(100, 109).forEach(([a, b, c, d], i) => {
    const down = (b + t * (0.02 + c * 0.025)) % 1;
    const fx = x + 8 + a * (width - 16);
    const fy = 440 + (down + 0.018 * Math.sin(down * 40)) * 420;
    const long = 40 + d * 70;
    const bend = (at: number): number => fx + Math.sin(at * 0.05 + i) * 1.6;
    for (let k = 0; k <= 4; k++) {
      const at = fy - long + (long * k) / 4;
      if (k) pen.lineTo(bend(at), Math.max(430, at));
      else pen.moveTo(bend(at), Math.max(430, at));
    }
    tips.push([bend(fy), fy]);
  });
  pen.strokeStyle = css(colour, 0.34);
  pen.lineWidth = 1.5;
  pen.stroke();
  pen.beginPath();
  for (const [fx, fy] of tips) {
    pen.moveTo(fx + 1.9, fy);
    pen.ellipse(fx, fy, 1.9, 2.8, 0, 0, TAU);
  }
  pen.fillStyle = css(colour, 0.8);
  pen.fill();
}
