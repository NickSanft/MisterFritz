/**
 * Where the study is looked at from: one camera in an armchair, so that the
 * floor, the shelves and the light through the window all agree. The room is
 * in metres; the picture is a sheet 1200 high, whatever the screen, and as
 * wide as the screen makes it. Everything here is pure.
 */
import { clamp, between, smooth, type Point } from "./pen";

/** How high the sheet is, in its own units: a 1920 by 1200 screen's pixels. */
export const HIGH = 1200;
/** What is straight ahead, on the sheet. */
export const EYE_X = 1152;
export const EYE_Y = 656;
/** A metre, a metre away, in the sheet's units. */
const FOCUS = 1382;
/** The eye's height over the floor, and how far off the far wall and the
 * glass are, in metres. */
export const EYE = 1.15;
export const WALL = 6.5;
export const GLASS = 7.02;
/** The side walls, to the left and the right of the eye. */
export const LEFT = -3.26;
export const RIGHT = 3.2;
/** A metre of the wall, and of the glass, in the sheet's units. */
export const ON_WALL = FOCUS / WALL;
const ON_GLASS = FOCUS / GLASS;

/** The wall is this much larger than the glass behind it. */
export const REVEAL = GLASS / WALL;

/** A point of the room, `x` metres right of the eye, `y` over the floor and
 * `away` from it, on the sheet. */
export const at = (x: number, y: number, away: number): Point => [EYE_X + (x * FOCUS) / away, EYE_Y - ((y - EYE) * FOCUS) / away];

/** How far away the floor is at a height of the sheet below the eye's. */
export const floorAt = (y: number): number => (EYE * FOCUS) / (y - EYE_Y);

/** Where the floor meets the far wall. */
export const FLOOR_Y = at(0, 0, WALL)[1];

/** A height over the floor, on the far wall. */
export const wallY = (metres: number): number => EYE_Y - (metres - EYE) * ON_WALL;

/** A metre at a distance, in the sheet's units. */
export const metre = (away: number): number => FOCUS / away;

/** The sheet on a page: how large a unit of it is there, in CSS pixels, how
 * far across its left edge is, and which of its units the page shows. */
export interface Sheet {
  width: number;
  height: number;
  dpr: number;
  unit: number;
  x: number;
  left: number;
  right: number;
}

/** The middle of the window. */
export const WINDOW_X = 1250;

/** The window stands at three fifths of a page as wide as most, the shelves
 * going on to the left as far as it does and the hearth coming in at the
 * right; on one on its side, in the middle. */
export function sheetOn(width: number, height: number, dpr: number): Sheet {
  const unit = height / HIGH;
  const x = between(width / 2 - WINDOW_X * unit, 0.6 * width - EYE_X * unit, smooth(800, 1900, width / unit));
  return { width, height, dpr, unit, x, left: -x / unit, right: (width - x) / unit };
}

/** A point of the page, on the sheet. */
export const toSheet = (s: Sheet, x: number, y: number): Point => [(x - s.x) / s.unit, y / s.unit];

/** How the window's light falls: by how much it drops, and goes sideways, in
 * a metre from the glass into the room. */
export interface Fall {
  drop: number;
  across: number;
}

/** The rose window's middle on the sheet, and its size. */
export const ROSE = { x: WINDOW_X, y: 233, r: 128 } as const;

/** Where on the floor the rose may fall: neither against the wall nor off
 * the sheet, nor so far to a side that the light would come in level with
 * the glass. */
const NEAREST = 2.95;
const FURTHEST = 4.6;
const SIDEWAYS = 0.42;

/** The light for the rose to fall round a point of the floor, on the sheet;
 * null where that isn't the floor. */
export function fallOn(x: number, y: number): Fall | null {
  if (!(y > FLOOR_Y + 6)) return null;
  const away = floorAt(y);
  const there = ((x - EYE_X) * away) / FOCUS;
  const into = GLASS - clamp(away, NEAREST, FURTHEST);
  return {
    drop: (EYE + (EYE_Y - ROSE.y) / ON_GLASS) / into,
    across: clamp((there - (ROSE.x - EYE_X) / ON_GLASS) / into, -SIDEWAYS, SIDEWAYS),
  };
}

/** With nobody on the floor: a little to the right of the window. */
export const UNASKED = fallOn(1390, 1074)!;

/** A row of the floor, as the light has it: which height of the glass falls
 * there, how much of that the row takes, how far across the glass's left edge
 * is, and how much larger than there. */
export function thrown(y: number, next: number, fall: Fall, left: number): { glass: number; high: number; x: number; scale: number } {
  const away = floorAt(y);
  const into = GLASS - away;
  return {
    glass: EYE_Y - (into * fall.drop - EYE) * ON_GLASS,
    high: (away - floorAt(next)) * fall.drop * ON_GLASS,
    x: EYE_X + (((left - EYE_X) / ON_GLASS + fall.across * into) * FOCUS) / away,
    scale: FOCUS / away / ON_GLASS,
  };
}

/** The light in the air, `into` metres from the glass: where the window's top
 * left corner has come to on the sheet, how much larger it is there, and down
 * to which height of the glass it hasn't met the floor yet. */
export function swept(into: number, fall: Fall, left: number, top: number): { x: number; y: number; scale: number; foot: number } {
  const away = GLASS - into;
  const m = FOCUS / away;
  const down = into * fall.drop;
  return {
    x: EYE_X + ((left - EYE_X) / ON_GLASS + fall.across * into) * m,
    y: EYE_Y - ((EYE_Y - top) / ON_GLASS - down) * m,
    scale: m / ON_GLASS,
    foot: EYE_Y - (down - EYE) * ON_GLASS,
  };
}
