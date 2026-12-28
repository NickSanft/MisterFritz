/**
 * What the hour and the weather make of the study (plan 28, F3 and F4): the
 * sky's colours, where the sun or the moon stands in the window, how strong
 * the light through it is, and what the candles and the hearth add. Pure: the
 * same time, place and weather are always the same room.
 *
 * The candles are his link to his brain: lit while he can think and out while
 * he can't, by day as by night, so that dark ones always mean the same. By day
 * they add less, as candles do.
 */
import type { WeatherPayload } from "../../shared/protocol";
import type { Sky } from "../../shared/sky";
import { EYE_Y, WINDOW_X } from "./camera";
import type { Season } from "./moments";
import { between, clamp, css, lit as dimmed, mix, smooth, type Point, type Rgb } from "./pen";

export type Weather = "fair" | "broken" | "grey" | "fog" | "rain" | "snow" | "storm";

/** What the weather does to the light: how much of the sky is cloud (1: all of
 * it, and neither sun nor moon is seen), how much of the light still comes in
 * as a beam, and how much darker the day is. */
const WEATHERS: Record<Weather, { cover: number; beam: number; gloom: number }> = {
  fair: { cover: 0.34, beam: 1, gloom: 0 },
  broken: { cover: 0.8, beam: 0.42, gloom: 0.18 },
  grey: { cover: 1, beam: 0.4, gloom: 0.22 },
  fog: { cover: 1, beam: 0.28, gloom: 0.14 },
  rain: { cover: 1, beam: 0.44, gloom: 0.34 },
  snow: { cover: 1, beam: 0.6, gloom: 0.08 },
  storm: { cover: 1, beam: 0.24, gloom: 0.5 },
};

/** What falls past the glass, if anything. */
export const falls = (w: Weather): "rain" | "snow" | null => (w === "rain" || w === "storm" ? "rain" : w === "snow" ? "snow" : null);

/** The weather card's code (WMO 4677, as Open-Meteo sends it) as the window
 * shows it; fair where there is none to go by, or one it doesn't know. */
export function weatherOf(card: Pick<WeatherPayload, "code"> | null): Weather {
  const code = card?.code ?? 0;
  if (code === 2) return "broken";
  if (code === 3) return "grey";
  if (code === 45 || code === 48) return "fog";
  if ((code >= 71 && code <= 77) || code === 85 || code === 86) return "snow";
  if (code >= 95 && code <= 99) return "storm";
  if (code >= 51 && code <= 82) return "rain";
  return "fair";
}

/** The sky's colours at a height of the sun's: straight up, halfway, at the
 * horizon, and a cloud's dark side and its lit one. */
interface Colours {
  up: Rgb;
  mid: Rgb;
  low: Rgb;
  shade: Rgb;
  shine: Rgb;
}
const SKIES: readonly (readonly [number, Colours])[] = [
  [-16, { up: [17, 14, 40], mid: [40, 32, 92], low: [92, 78, 168], shade: [30, 24, 66], shine: [134, 120, 204] }],
  [-8, { up: [28, 22, 60], mid: [70, 50, 120], low: [150, 88, 142], shade: [46, 34, 82], shine: [150, 104, 160] }],
  [-3, { up: [50, 40, 92], mid: [126, 76, 128], low: [226, 128, 96], shade: [82, 56, 100], shine: [236, 142, 116] }],
  [1, { up: [86, 72, 130], mid: [190, 120, 140], low: [252, 194, 120], shade: [132, 84, 122], shine: [255, 196, 148] }],
  [10, { up: [122, 114, 164], mid: [178, 166, 198], low: [238, 218, 206], shade: [152, 142, 176], shine: [246, 234, 228] }],
  [28, { up: [136, 130, 174], mid: [184, 178, 210], low: [222, 216, 234], shade: [150, 144, 178], shine: [238, 234, 246] }],
];
const PARTS = ["up", "mid", "low", "shade", "shine"] as const;

const recolour = (c: Colours, how: (v: Rgb) => Rgb): Colours => Object.fromEntries(PARTS.map((p) => [p, how(c[p])])) as unknown as Colours;

function coloursAt(sun: number): Colours {
  let i = 0;
  while (i < SKIES.length - 2 && sun > SKIES[i + 1]![0]) i++;
  const [[from, a], [to, b]] = [SKIES[i]!, SKIES[i + 1]!];
  const k = clamp((sun - from) / (to - from));
  return Object.fromEntries(PARTS.map((p) => [p, mix(a[p], b[p], k)])) as unknown as Colours;
}

/** The moon in the window. */
export interface Moon {
  at: Point;
  /** The lit part of its face, 0 to 1, and which way that points, clockwise
   * from straight up. */
  lit: number;
  tilt: number;
  /** How much of it shows, 0 to 1: it comes as the sky darkens. */
  clear: number;
}

export interface Hour {
  weather: Weather;
  /** What the elm outside is dressed for; null, bare the year round. */
  season: Season | null;
  /** No sky shows through the cloud. */
  over: boolean;
  cover: number;
  colours: Colours;
  /** Where the sun or the moon is in the window; null while neither is. */
  sun: Point | null;
  moon: Moon | null;
  /** How much the sky glows round it. */
  halo: number;
  /** How much of a day, and of a night, it is out there. */
  day: number;
  night: number;
  /** How dark it is for lamps to be lit in the village: 0 to 1. */
  dusk: number;
  /** How much the candles add; 0 while they are out. */
  candles: number;
  /** How much the hearth does. */
  fire: number;
  /** The window's own colour, and its light's as it falls, and how strong. */
  glass: Rgb;
  beam: Rgb;
  strength: number;
  gloom: number;
}

const SUNLIGHT: readonly [Rgb, Rgb] = [[255, 176, 104], [255, 246, 236]];
const MOONLIGHT: Rgb = [128, 138, 255];
const WHITE: Rgb = [255, 255, 255];

/** How far below the horizon the sun and the moon are when the hills hide the
 * last of them, and how high the sun is once the stone does. */
const SUNK = -3.5;
const SUN_OVER = 24;

/** How far to the west of overhead something in the sky stands, -1 to 1: it
 * goes by steadily, however high. */
const west = ({ azimuth, altitude }: { azimuth: number; altitude: number }): number => -Math.sin((azimuth * Math.PI) / 180) * Math.cos((altitude * Math.PI) / 180);

/** `south`: the house is on the south half of the earth. The window looks to
 * where the sun and the moon go by, south or, there, north: they go from its
 * left to its right, or the other way. */
export function hourOf(sky: Sky, weather: Weather, lit: boolean, south = false, season: Season | null = null): Hour {
  const { cover, beam, gloom } = WEATHERS[weather];
  const over = cover >= 1;
  const sun = sky.sun.altitude;
  const day = smooth(-5, 12, sun);
  const night = 1 - smooth(-13, -3, sun);
  let colours = coloursAt(sun);
  if (over) {
    // Grey, with as much of the hour's own colour as gets through.
    const through = day > 0.6 ? 0.24 : 0.12;
    colours = recolour(colours, (v) => {
      const g = (v[0] * 0.3 + v[1] * 0.5 + v[2] * 0.2) * (1 - gloom * 0.7);
      return mix([g * 0.93, g * 0.9, g * 1.26], dimmed(v, 1 - gloom * 0.6), through);
    });
  } else if (gloom > 0) colours = recolour(colours, (v) => dimmed(v, 1 - gloom * 0.5));

  // How light it is to someone indoors: a dark sky brings the lamps on early.
  const seen = sun - gloom * 22;
  const moonshine = (0.35 + 0.65 * sky.moon.lit) * smooth(-2, 8, sky.moon.altitude);
  const clear = smooth(-3, -9, sun);
  const way = south ? -1 : 1;
  // Up from behind the hills, and as high as the lancets let it be seen,
  // wherever it stands over the house.
  const moonIn: Point = [WINDOW_X + 205 * way * west(sky.moon), EYE_Y + 36 - 240 * (1 - Math.exp((SUNK - sky.moon.altitude) / 25))];
  const moon: Moon | null = sky.moon.altitude > SUNK && clear > 0 ? { at: moonIn, lit: sky.moon.lit, tilt: sky.moon.tilt, clear } : null;
  const beamed = over ? mix(MOONLIGHT, mix(colours.low, WHITE, 0.3), smooth(-10, 0, sun)) : mix(MOONLIGHT, mix(SUNLIGHT[0], SUNLIGHT[1], smooth(2, 26, sun)), smooth(-6, 0, sun));
  return {
    weather,
    season,
    over,
    cover,
    colours,
    sun: sun > SUNK && sun < SUN_OVER ? [WINDOW_X + 74 * way * west(sky.sun), EYE_Y - 20 - sun * 13] : null,
    moon,
    halo: moon ? 0.9 * moonshine * clear : smooth(SUNK, 2, sun) * (1 - smooth(SUN_OVER - 14, SUN_OVER, sun)),
    day,
    night,
    dusk: 1 - smooth(0, 5, seen),
    candles: lit ? between(1, 0.5, smooth(-2, 12, seen)) : 0,
    fire: 0.22 + 0.78 * (1 - smooth(-6, 9, sun)),
    glass: mix(colours.mid, colours.low, 0.6),
    beam: beamed,
    strength: beam * (0.34 + 0.5 * moonshine) * night + beam * (1 - night) * (0.5 + 0.5 * smooth(-3, 4, sun)),
    gloom,
  };
}

/** One soft light on the room: round (`x`, `y`) on the sheet, `r` out, wider
 * or flatter by `sx` and `sy`, and how it goes from its middle to its edge. */
export interface Pool {
  x: number;
  y: number;
  r: number;
  colour: Rgb;
  strength: number;
  sx: number;
  sy: number;
  ease: readonly (readonly [number, number])[];
}
const SOFT: Pool["ease"] = [[0, 1], [0.12, 0.74], [0.28, 0.4], [0.5, 0.17], [0.75, 0.05], [1, 0]];
const LEVEL: Pool["ease"] = [[0, 1], [0.4, 0.6], [0.75, 0.2], [1, 0]];

/** The candlestick's flames, and the light round them. */
export const CANDLES = { x: 868, y: 781, flames: [[-44, -152], [0, -178], [44, -152]] } as const;
const WAX: Rgb = [255, 178, 96];
const HOT: Rgb = [255, 196, 120];
const COALS: Rgb = [255, 112, 48];
const COPPER: Rgb = [255, 130, 62];
const PALE: Rgb = [236, 231, 248];

const pool = (x: number, y: number, r: number, colour: Rgb, strength: number, sx = 1, sy = 1, ease = SOFT): Pool => ({ x, y, r, colour, strength, sx, sy, ease });

/** What there is before any light falls: the room's own dusk. */
export const ambient = (h: Hour, sun: number): Rgb =>
  dimmed(mix(mix([25, 21, 36], [58, 46, 60], smooth(-9, 1, sun)), [104, 99, 122], smooth(1, 20, sun)), 1 - h.gloom * 0.4);

/** Every soft light on the room; the window's own picture on the floor comes
 * besides (bake.ts). */
export function poolsOf(h: Hour): Pool[] {
  const { candles: c, fire: f, strength: s } = h;
  return [
    pool(1250, 600, 1000, h.glass, 0.34 + 0.26 * h.day, 1, 0.9),
    pool(CANDLES.x, 616, 560, WAX, 0.92 * c, 1.05, 0.94),
    pool(CANDLES.x, 700, 200, HOT, 0.5 * c),
    pool(CANDLES.x + 20, 1075, 420, WAX, 0.3 * c, 1, 0.26),
    pool(2050, 1020, 780, COALS, 0.86 * f, 1, 0.72),
    pool(1960, 1080, 460, COPPER, 0.5 * f, 1, 0.35),
    pool(1800, 640, 420, COPPER, 0.3 * f, 0.8, 1),
    pool(2120, 860, 420, COPPER, 0.42 * f),
    pool(1690, 520, 260, h.beam, 0.12 + 0.2 * s),
    pool(300, 620, 640, mix(h.beam, PALE, 0.3), 0.15 + 0.27 * s, 0.8, 1, LEVEL),
  ].filter((p) => p.strength >= 0.004);
}

/** The calm at the left and at the top: what the light there is taken down
 * to, along the sheet and down it. */
export const CALM = {
  across: { to: 1000, ease: [[0, [120, 116, 130]], [0.45, [172, 168, 180]], [1, WHITE]] as readonly (readonly [number, Rgb])[] },
  down: { to: 520, ease: [[0, [120, 114, 130]], [1, WHITE]] as readonly (readonly [number, Rgb])[] },
};

function along<T>(ease: readonly (readonly [number, T])[], at: number, blend: (a: T, b: T, k: number) => T): T {
  const k = clamp(at);
  const i = Math.max(1, ease.findIndex(([p]) => p >= k));
  const [[a, from], [b, to]] = [ease[i - 1]!, ease[i]!];
  return blend(from, to, clamp((k - a) / (b - a)));
}

/** The light on the room at a point of the sheet, as the canvas adds it up:
 * what a white thing there would look like. But for the window's picture and
 * its glow, which are at the right (bake.ts). */
export function lightAt(h: Hour, sun: number, x: number, y: number): Rgb {
  const sum = [...ambient(h, sun)];
  for (const p of poolsOf(h)) {
    const out = Math.hypot((x - p.x) / p.sx, (y - p.y) / p.sy) / p.r;
    if (out >= 1) continue;
    const k = p.strength * along(p.ease, out, between);
    p.colour.forEach((v, i) => (sum[i] = Math.min(255, sum[i]! + v * k)));
  }
  const calm = [along(CALM.across.ease, x / CALM.across.to, mix), along(CALM.down.ease, y / CALM.down.to, mix)];
  return [0, 1, 2].map((i) => (sum[i]! * calm[0]![i]! * calm[1]![i]!) / 255 ** 2) as unknown as Rgb;
}

/** Until the light is next worth drawing again, in milliseconds: the sky
 * changes fastest as the sun comes and goes, which under cloud is while it is
 * higher. */
export const lightLasts = (sun: number): number => (sun > -14 && sun < 26 ? 2 : 5) * 60_000;

/** For a gradient, on the canvas. */
export const stops = (g: CanvasGradient, ease: Pool["ease"], colour: Rgb, strength: number): CanvasGradient => {
  for (const [p, k] of ease) g.addColorStop(p, css(colour, strength * k));
  return g;
};

