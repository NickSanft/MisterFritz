/**
 * This page's monitor, as the shell says it (`wallpaper:screen`; asked
 * with `wallpaper_screen` by a page that starts later): whether it is the
 * primary, where the widgets are drawn (the owner's call), its work area,
 * the monitor less the taskbar, in physical pixels from the monitor's
 * corner, which the widgets are placed in, and how much of that, from its
 * left, the desktop's icons take.
 */

export const SCREEN_EVENT = "wallpaper:screen";
export const SCREEN_CMD = "wallpaper_screen";

export interface Area {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Screen {
  primary: boolean;
  work: Area;
  icons: number;
}

const int = (v: unknown): v is number => typeof v === "number" && Number.isSafeInteger(v);

/** A screen, null (the shell doesn't know yet), or undefined when it is
 * neither. */
export function parseScreen(v: unknown): Screen | null | undefined {
  if (v === null) return null;
  if (typeof v !== "object" || Array.isArray(v)) return undefined;
  const o = v as Record<string, unknown>;
  const w = o.work as Record<string, unknown> | null;
  if (typeof o.primary !== "boolean" || typeof w !== "object" || w === null || Array.isArray(w)) return undefined;
  if (!int(w.x) || !int(w.y) || !int(w.width) || !int(w.height) || w.width <= 0 || w.height <= 0) return undefined;
  if (!int(o.icons) || o.icons < 0) return undefined;
  return { primary: o.primary, work: { x: w.x, y: w.y, width: w.width, height: w.height }, icons: o.icons };
}
