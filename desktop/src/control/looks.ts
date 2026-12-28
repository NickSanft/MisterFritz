/**
 * The looks the window isn't wearing, for the small pictures they are chosen
 * from (plan 28, F17): each read off the page's own sheets, as the browser
 * would pick it were the page wearing that look, so a picture can't drift from
 * what choosing it brings. And what the pictures have behind them, drawn by
 * the scenes' own code (src/wallpaper/).
 */
import { applyTheme } from "../divora/theme";
import type { Scene, WornTheme } from "../shared/settings";
import type { Sky } from "../shared/sky";
import { paint, rampOf } from "../wallpaper/backdrop";
import { drawCircle, inkOf, makeGlyphs, nodeAngles, type Glyphs, type NodeName } from "../wallpaper/circle";
import { earthWay, type Dial } from "../wallpaper/orrery/dial";
import { bake as bakeOrrery, drawSun } from "../wallpaper/orrery/plate";
import { bake } from "../wallpaper/study/bake";
import { UNASKED, sheetOn } from "../wallpaper/study/camera";
import { hourOf } from "../wallpaper/study/hour";
import { DARKS } from "../wallpaper/study/room";

/** The part of a look that is chosen from a picture, or by the row above
 * them. */
export type Wearing = Pick<WornTheme, "theme" | "mood" | "accent">;

/** Every token `look` gives, by the page's sheets: of two rules the one that
 * asks more of the page's root wins, and of two that ask as much the later. A
 * rule inside an `@media` isn't read: none of a look's is. */
export function tokensOf(look: Wearing, sheets: Iterable<CSSStyleSheet> = document.styleSheets): Record<string, string> {
  // A root of its own, wearing it: the page's is never touched.
  const root = document.implementation.createHTMLDocument("").documentElement;
  applyTheme(root, { ...look, motion: 0, motionUser: false, grain: false } as WornTheme, false);
  const won = new Map<string, { asks: number; value: string }>();
  for (const sheet of sheets) {
    for (const rule of sheet.cssRules) {
      const { selectorText, style } = rule as CSSStyleRule;
      if (!selectorText?.includes(":root")) continue;
      const asks = Math.max(-1, ...selectorText.split(",").filter((s) => root.matches(s)).map((s) => s.split("[").length));
      if (asks < 0) continue;
      for (const name of Array.from(style)) {
        if (name.startsWith("--") && asks >= (won.get(name)?.asks ?? 0)) won.set(name, { asks, value: style.getPropertyValue(name).trim() });
      }
    }
  }
  // How much moves is the page's to say, whatever it wears.
  won.delete("--motion");
  return Object.fromEntries([...won].map(([name, { value }]) => [name, value]));
}

/** What is behind a picture: one of his scenes, or his circle seen closer. */
export type Behind = Scene | "circle";

/** The hour in the study's picture: dusk, a little after sunset, with the
 * moon up. */
const DUSK: Sky = {
  sun: { altitude: -1.5, azimuth: 262 },
  moon: { altitude: 16, azimuth: 165, at: 0.36, lit: 0.82, waxing: true, tilt: 62 },
};

/** The orrery's: an evening in June. */
const EVENING = new Date(2026, 5, 11, 20, 20).getTime();
/** It is drawn as on a page where it is this large, and then smaller. */
const ORRERY_R = 104;

const NODES: readonly NodeName[] = ["clock", "agenda", "weather", "desk"];
let glyphs: Glyphs | null = null;

/** The circle round (`x`, `y`), drawn as on a page where its ring is `r` and
 * then `by` as large. */
function circle(pen: CanvasRenderingContext2D, style: CSSStyleDeclaration, x: number, y: number, r: number, by: number): void {
  const ink = inkOf(style);
  if (!ink) return;
  const angles = nodeAngles(NODES.length, [-Math.PI, Math.PI], (2 * Math.PI) / NODES.length);
  pen.save();
  pen.translate(x, y);
  pen.scale(by, by);
  drawCircle(
    pen,
    {
      x: 0, y: 0, r, presence: 1, spin: 0,
      nodes: NODES.map((name, i) => ({ name, angle: angles[i]! + Math.PI * 0.35, lit: true, sigil: name === "weather" ? "skyNight" : name })),
    },
    ink,
    (glyphs ??= makeGlyphs()),
  );
  pen.restore();
}

/** Draw what is behind a picture on `canvas`, `width` by `height` CSS pixels,
 * in the look `style` has. Nothing while a token isn't there. */
export function drawBehind(canvas: HTMLCanvasElement, what: Behind, look: Wearing, style: CSSStyleDeclaration, width: number, height: number, dpr: number): void {
  const ramp = rampOf(style, look.theme === "light");
  const pen = ramp && canvas.getContext("2d");
  if (!pen) return;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  if (what === "study") {
    bake(pen, {
      sheet: sheetOn(width, height, dpr),
      hour: hourOf(DUSK, "fair", true),
      sun: DUSK.sun.altitude,
      fall: UNASKED,
      accent: look.accent,
      dark: DARKS[look.mood],
      clouds: 0,
      gold: [],
    });
    return;
  }
  if (what === "orrery") {
    const by = (height * 0.36) / ORRERY_R;
    const [w, h] = [width / by, height / by];
    const dial: Dial = { x: w * 0.6, y: h * 0.52, r: ORRERY_R };
    bakeOrrery(pen, {
      width: w, height: h, dpr: dpr * by, dial, way: earthWay(dial, w, h, []), ms: EVENING, place: null,
      accent: look.accent, dark: DARKS[look.mood], twelves: true,
    });
    pen.setTransform(dpr * by, 0, 0, dpr * by, 0, 0);
    drawSun(pen, dial, 1);
    return;
  }
  pen.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (what === "quiet") {
    paint(pen, width, height, ramp, { x: 0.5, y: 0.42 });
    circle(pen, style, width * 0.5, height * 0.52, 74, (height * 0.4) / 74);
  } else {
    paint(pen, width, height, ramp, { x: 0.3, y: 0.5 });
    circle(pen, style, width * 0.34, height * 0.5, 62, (height * 0.62) / 62);
  }
}
