/**
 * The study as one still picture (plan 28, F3): the room in plain light
 * (plate.ts) times the light that is on it this hour (hour.ts), the window's
 * own picture among it, thrown along the floor to where Fritz stands; then
 * the window itself, and the light in the air. Everything it needs on the way
 * is made for it and let go of, so between two pictures a page holds no more
 * than the one it shows.
 */
import { EYE_X, EYE_Y, HIGH, REVEAL, WALL, at, swept, thrown, type Fall, type Sheet } from "./camera";
import { CALM, CANDLES, ambient, falls, poolsOf, stops, type Hour } from "./hour";
import { clamp, css, line, lit, mix, numbers, shape, smooth, type Pen, type Rgb } from "./pen";
import { coals, drawRoom } from "./plate";
import { PANE, WINDOW, roses, stone, tracery, type Accent } from "./tracery";
import { drawView, drops, frost } from "./view";

type Small = OffscreenCanvasRenderingContext2D;

export interface Picture {
  sheet: Sheet;
  hour: Hour;
  /** The sun's height, for the light it leaves indoors. */
  sun: number;
  fall: Fall;
  accent: Accent;
  /** The mood's own near-black, which the corners go down to. */
  dark: Rgb;
  /** How far the clouds have drifted. */
  clouds: number;
}

/** The light on the room is soft, and is worked out at half its size; what
 * hangs in the air is softer still. */
const LIGHT = 0.5;
const AIR = 0.25;

/** Each is this many of its own pixels larger than the page all round: laid on
 * it larger than it is, its own edge is smoothed with nothing beyond, and
 * that is not to be seen. As much in the sheet's units, at the least. */
const EDGE = 2;
const BEYOND = 24;

const LILAC: Rgb = [236, 231, 248];

/** A canvas of the whole page at a `share` of its size, in the sheet's
 * units. */
function whole(s: Sheet, share: number): Small {
  const k = s.dpr * share;
  const pen = new OffscreenCanvas(Math.ceil(s.width * k) + 2 * EDGE, Math.ceil(s.height * k) + 2 * EDGE).getContext("2d")!;
  pen.setTransform(s.unit * k, 0, 0, s.unit * k, s.x * k + EDGE, EDGE);
  return pen;
}

/** All of one, in what `pen` has to fill with. */
const flood = (pen: Pen, s: Sheet): void => pen.fillRect(s.left - BEYOND, -BEYOND, s.right - s.left + 2 * BEYOND, HIGH + 2 * BEYOND);

/** A canvas of the window alone. */
function pane(s: Sheet): Small {
  const k = s.unit * s.dpr;
  const pen = new OffscreenCanvas(Math.ceil(PANE.width * k), Math.ceil(PANE.height * k)).getContext("2d")!;
  pen.setTransform(k, 0, 0, k, -PANE.x * k, -PANE.y * k);
  return pen;
}

/** A finished one of either, laid where it belongs; the whole one is `share`
 * of the page's size. */
const lay = (pen: Pen, s: Sheet, from: Small, share: number): void => {
  const k = share * s.unit * s.dpr;
  pen.drawImage(from.canvas, s.left - EDGE / k, -EDGE / k, from.canvas.width / k, from.canvas.height / k);
};
const layPane = (pen: Pen, s: Sheet, from: Small): void => pen.drawImage(from.canvas, PANE.x, PANE.y, from.canvas.width / (s.unit * s.dpr), from.canvas.height / (s.unit * s.dpr));

/** Its memory is given back now, not when the page's is next tidied. */
const done = (...pens: Small[]): void => {
  for (const { canvas } of pens) canvas.width = canvas.height = 0;
};

/** Paint the study on `pen`, over all of the page, its own pixels one to
 * one. */
export function bake(pen: CanvasRenderingContext2D, p: Picture): void {
  const { sheet: s, hour: h } = p;
  const cast = thrownGlass(p);
  const light = lightOn(p, cast);
  pen.setTransform(s.unit * s.dpr, 0, 0, s.unit * s.dpr, s.x * s.dpr, 0);
  pen.globalAlpha = 1;
  pen.globalCompositeOperation = "source-over";
  drawRoom(pen, s);
  pen.globalCompositeOperation = "multiply";
  pen.imageSmoothingQuality = "high";
  lay(pen, s, light, LIGHT);
  pen.globalCompositeOperation = "source-over";
  done(light);
  coals(pen, s, h.fire);
  const glass = drawWindow(pen, p);
  drawAir(pen, p, cast, glass);
  done(cast, glass);

  // The corners go down, and a fine grain keeps the dark from banding.
  const g = pen.createRadialGradient(1240, 640, 520, 1100, 640, 1320);
  g.addColorStop(0, css(p.dark, 0));
  g.addColorStop(1, css(p.dark, 0.62));
  pen.fillStyle = g;
  pen.fillRect(s.left, 0, s.right - s.left, HIGH);
  pen.setTransform(1, 0, 0, 1, 0, 0);
  pen.fillStyle = pen.createPattern(grain(), "repeat")!;
  pen.fillRect(0, 0, Math.ceil(s.width * s.dpr), Math.ceil(s.height * s.dpr));
}

let tile: OffscreenCanvas | null = null;
function grain(): OffscreenCanvas {
  if (tile) return tile;
  const side = 256;
  tile = new OffscreenCanvas(side, side);
  const dots = new ImageData(side, side);
  const next = numbers(5);
  for (let i = 0; i < dots.data.length; i += 4) {
    dots.data.fill(next() < 0.5 ? 0 : 255, i, i + 3);
    dots.data[i + 3] = 2 + next() * 6;
  }
  tile.getContext("2d")!.putImageData(dots, 0, 0);
  return tile;
}

/** The window's picture as its light throws it: the glass in the light's own
 * colour, the stone black, and softer the more cloud there is. */
function thrownGlass(p: Picture): Small {
  const { sheet: s, hour: h } = p;
  const flat = pane(s);
  flat.fillStyle = "#cfcbe0";
  flat.fill(tracery().whole);
  roses(flat, p.accent, 1, null);
  stone(flat, "#000", 1);
  flat.globalCompositeOperation = "destination-in";
  flat.fill(tracery().whole);
  const cast = pane(s);
  cast.fillStyle = "#000";
  cast.fillRect(PANE.x, PANE.y, PANE.width, PANE.height);
  cast.filter = `blur(${(h.over ? 2 : h.cover > 0.5 ? 1.6 : 1.1) * s.unit * s.dpr}px)`;
  layPane(cast, s, flat);
  cast.filter = "none";
  cast.globalCompositeOperation = "multiply";
  cast.fillStyle = css(h.beam);
  cast.fillRect(PANE.x, PANE.y, PANE.width, PANE.height);
  done(flat);
  return cast;
}

/** All the light there is on the room, on grey. */
function lightOn(p: Picture, cast: Small): Small {
  const { sheet: s, hour: h, fall } = p;
  const k = s.unit * s.dpr * LIGHT;
  const pen = whole(s, LIGHT);
  pen.fillStyle = css(ambient(h, p.sun));
  flood(pen, s);
  pen.globalCompositeOperation = "lighter";
  for (const { x, y, r, colour, strength, sx, sy, ease } of poolsOf(h)) {
    pen.save();
    pen.translate(x, y);
    pen.scale(sx, sy);
    pen.fillStyle = stops(pen.createRadialGradient(0, 0, 0, 0, 0, r), ease, colour, strength);
    pen.fillRect(-r, -r, 2 * r, 2 * r);
    pen.restore();
  }

  // Wax on the boards: the window again, dimly, upside down.
  const wax = pen.createLinearGradient(0, 900, 0, 1180);
  wax.addColorStop(0, css(h.glass, 0.5));
  wax.addColorStop(1, css(h.glass, 0));
  pen.save();
  pen.filter = `blur(${10 * k}px)`;
  shape(pen, [at(-0.98, 0, WALL), at(1.98, 0, WALL), [1800, HIGH], [820, HIGH]], wax);
  pen.restore();

  // And its picture along the floor: each row of that is a row of the glass.
  const from = cast.canvas;
  const dots = s.unit * s.dpr;
  pen.globalAlpha = clamp(h.strength);
  for (let i = Math.floor(901 * k); i < HIGH * k; i++) {
    const y = i / k;
    const row = thrown(y + 0.5 / k, y + 1.5 / k, fall, PANE.x);
    if (row.glass < PANE.y || row.glass - row.high > PANE.y + PANE.height) continue;
    pen.drawImage(from, 0, Math.max(0, (row.glass - row.high - PANE.y) * dots), from.width, Math.max(1, row.high * dots), row.x, y, PANE.width * row.scale, 1 / k);
  }
  pen.globalAlpha = 1;

  pen.globalCompositeOperation = "multiply";
  // Under the desk no candle reaches.
  pen.save();
  pen.filter = `blur(${20 * k}px)`;
  shape(pen, [[672, 850], [940, 850], [930, 1010], [640, 1030]], css([40, 32, 48], 0.34 + 0.3 * h.candles));
  pen.restore();
  const across = pen.createLinearGradient(0, 0, CALM.across.to, 0);
  for (const [to, colour] of CALM.across.ease) across.addColorStop(to, css(colour));
  const down = pen.createLinearGradient(0, 0, 0, CALM.down.to);
  for (const [to, colour] of CALM.down.ease) down.addColorStop(to, css(colour));
  for (const calm of [across, down]) {
    pen.fillStyle = calm;
    flood(pen, s);
  }
  return pen;
}

/** The window: the wall's thickness round it, the sill, the stone, and the
 * view behind the glass. What is seen in it, for its glow. */
function drawWindow(pen: Pen, p: Picture): Small {
  const { sheet: s, hour: h } = p;
  const hair = 1 / s.unit;
  const { whole: opening } = tracery();
  const nearer = (k: number, draw: () => void): void => {
    pen.save();
    pen.translate(EYE_X, EYE_Y);
    pen.scale(k, k);
    pen.translate(-EYE_X, -EYE_Y);
    draw();
    pen.restore();
  };
  // Five steps in from the wall, lit from the glass.
  const jamb = lit(h.glass, 0.62);
  for (let i = 0; i <= 5; i++) {
    const k = i / 5;
    nearer(REVEAL + (1 - REVEAL) * k, () => {
      pen.fillStyle = css(lit(jamb, 0.3 + 0.55 * k * k + (i % 2 ? 0.1 : 0)));
      pen.fill(opening);
      if (i === 5) return;
      pen.lineWidth = hair;
      pen.strokeStyle = css(mix(h.glass, LILAC, 0.4), 0.16 + 0.2 * k);
      pen.stroke(opening);
    });
  }
  const forward = (x: number): readonly [number, number] => [EYE_X + (x - EYE_X) * REVEAL, EYE_Y + (WINDOW.sill - EYE_Y) * REVEAL];
  const [a, b] = [WINDOW.x, WINDOW.x + WINDOW.width];
  shape(pen, [[a, WINDOW.sill], [b, WINDOW.sill], forward(b), forward(a)], css(mix(lit(h.glass, 0.9), h.beam, 0.3 * clamp(h.strength))));
  line(pen, forward(a), forward(b), css(LILAC, 0.5), hair);

  // The stone is dark against the sky, with a hairline where the light turns
  // its edge.
  const rock = mix(lit(h.glass, 0.22), [8, 7, 11], 0.35);
  pen.fillStyle = css(rock);
  pen.fill(opening);
  pen.lineWidth = 1.6;
  pen.strokeStyle = css(rock);
  pen.stroke(opening);
  stone(pen, css(mix(rock, h.glass, 0.16)), 0.52);
  stone(pen, css(mix(h.glass, LILAC, 0.45), 0.34), 0.1);
  pen.lineWidth = hair * 1.6;
  pen.strokeStyle = css(mix(lit(h.glass, 0.8), LILAC, 0.25));
  pen.stroke(opening);

  const glass = pane(s);
  drawView(glass, h, p.clouds);
  // The roses glow by what is behind them: a day, or a moon.
  const moonlit = h.moon ? 0.35 + 0.65 * h.moon.lit : 0;
  const behind = 0.42 + 0.58 * Math.max(h.day, 0.55 * moonlit * (h.over ? 0.4 : 1) + 0.1);
  roses(glass, p.accent, clamp(behind * (0.75 + 0.35 * h.strength), 0.35, 1.05), { colour: h.glass, lead: css(rock) });
  leads(glass, rock, hair);
  if (falls(h.weather) === "snow") frost(glass, h.day);
  if (falls(h.weather) === "rain") drops(glass, h.glass);
  const open = pane(s);
  open.fillStyle = "#fff";
  open.fill(opening);
  open.globalCompositeOperation = "destination-out";
  stone(open, "#000", 1);
  glass.globalCompositeOperation = "destination-in";
  layPane(glass, s, open);
  glass.globalCompositeOperation = "source-over";
  done(open);
  layPane(pen, s, glass);
  return glass;
}

/** Leaded panes, and three bars across them. */
function leads(pen: Pen, rock: Rgb, hair: number): void {
  const { x, width } = WINDOW;
  const quarter = width / 4;
  pen.beginPath();
  for (let i = 0; i < 4; i++) {
    for (let y = 440; y < 900; y += 34) {
      pen.moveTo(x + i * quarter, y);
      pen.lineTo(x + (i + 1) * quarter, y + 68);
      pen.moveTo(x + (i + 1) * quarter, y);
      pen.lineTo(x + i * quarter, y + 68);
    }
  }
  pen.strokeStyle = css(mix(rock, [8, 7, 11], 0.3), 0.3);
  pen.lineWidth = hair;
  pen.stroke();
  for (const y of [560, 655, 750]) line(pen, [x, y], [x + width, y], css(rock, 0.75), 2);
}

/** The light in the air: the same picture swept along its way, thin; the
 * window's own glow; and the candles'. */
function drawAir(pen: Pen, p: Picture, cast: Small, glass: Small): void {
  const { sheet: s, hour: h, fall } = p;
  const dots = s.unit * s.dpr;
  const beams = whole(s, AIR);
  beams.globalCompositeOperation = "lighter";
  // Thickest while the sun is low.
  const thin = (0.028 + 0.03 * smooth(-3, 1, p.sun) * (1 - smooth(8, 20, p.sun))) * h.strength;
  for (let i = 0; i < 26; i++) {
    const w = swept(0.12 + i * 0.125, fall, PANE.x, PANE.y);
    const high = Math.min(PANE.height, w.foot - PANE.y);
    if (high <= 0) break;
    beams.globalAlpha = clamp(thin * (1 - i / 34));
    beams.drawImage(cast.canvas, 0, 0, cast.canvas.width, high * dots, w.x, w.y, PANE.width * w.scale, high * w.scale);
  }
  const air = whole(s, AIR);
  air.filter = `blur(${4 * dots}px)`;
  lay(air, s, beams, AIR);
  air.globalCompositeOperation = "lighter";
  air.filter = `blur(${9 * dots}px)`;
  air.globalAlpha = 0.2 + 0.16 * h.day;
  layPane(air, s, glass);
  pen.globalCompositeOperation = "screen";
  pen.imageSmoothingQuality = "high";
  lay(pen, s, air, AIR);
  done(beams, air);
  if (h.candles > 0) {
    const { x } = CANDLES;
    const g = pen.createRadialGradient(x, 612, 0, x, 612, 330);
    g.addColorStop(0, css([255, 176, 92], 0.4 * h.candles));
    g.addColorStop(0.3, css([240, 140, 70], 0.16 * h.candles));
    g.addColorStop(1, css([200, 90, 60], 0));
    pen.fillStyle = g;
    pen.fillRect(x - 330, 282, 660, 660);
  }
  pen.globalCompositeOperation = "source-over";
}
