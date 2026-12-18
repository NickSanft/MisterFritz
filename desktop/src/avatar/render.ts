/**
 * How his page draws, for measuring it (plan 18, § Risks 4 and M7's live
 * checks): settings.json's `diagnostics.render`, which the shell hands his
 * page as a global before it runs, in a dev build only (overlay_windows.rs).
 * With nothing set he is drawn as ever.
 *
 * - `fps`: a fixed frame rate, a whole number from 10 to 60, in place of
 *   the pace's 15 or 30 (slower, a hop couldn't keep to the shell's
 *   limits).
 * - `pixelRatio`: the cap on device pixels per CSS pixel, from 0.5 to 2,
 *   in place of 2.
 * - `antialias`: false for none.
 * - `wisps`: false for none.
 * - `loop`: what he does over and over, turn or no turn: a work that loops
 *   (`read`, `write` or `conjure`); `speak`, his mouth as if he spoke; or
 *   `hop`, to his desk's card and back, again once he has been home and
 *   still for `REST_S`, each a turn of its own. Nothing new shows on the
 *   card, so he comes home without his snap; with the card off the screen
 *   the shell refuses each time, and he snaps where he stands.
 * - `magenta`: a frame of his window painted solid magenta on each hop to
 *   a card, so a recording shows whether one from before the move reaches
 *   the card. With the cloak, every frame from the one he says he has
 *   vanished on until the move (none should be seen; magenta where he stood
 *   may flash as the cloak comes). Without it, only the first frame with
 *   none of him: five more empty ones and two compositions come before the
 *   move, so magenta at the card means the fallback let an old frame
 *   through.
 * - `cloak`: false moves him to a card uncloaked, the fallback's way (the
 *   shell reads it too).
 *
 * A value of the wrong kind, or out of range, counts as unset, and the
 * renderer's line in the desk's log names it.
 */
import { ACTS, workOf, type ActName } from "./acts";

/** The global the shell's init script sets (overlay_windows.rs). */
export const RENDER_GLOBAL = "__FRITZ_RENDER__";

/** What `loop` may be. */
export type Loop = ActName | "speak" | "hop";

export interface Render {
  fps: number | null;
  pixelRatio: number | null;
  antialias: boolean;
  wisps: boolean;
  loop: Loop | null;
  magenta: boolean;
  cloak: boolean;
}

/** Nothing set: as ever. */
export const PLAIN: Readonly<Render> = Object.freeze({
  fps: null,
  pixelRatio: null,
  antialias: true,
  wisps: true,
  loop: null,
  magenta: false,
  cloak: true,
});

/** How long he is home and still between looped hops, in seconds. */
export const REST_S = 2;

/** The page's paint for `magenta`. */
export const MAGENTA = 0xff00ff;

/** The loops `loop` may name: the works that loop, `speak` and `hop`. */
export const LOOPS: readonly Loop[] = Object.freeze([
  ...(Object.keys(ACTS) as ActName[]).filter((a) => workOf(a) !== null && ACTS[a].loop),
  "speak",
  "hop",
]);

/** The block as written, each field checked; `wrong` names each one set
 * that couldn't be used. */
export function parseRender(raw: unknown): { render: Render; wrong: string[] } {
  const wrong: string[] = [];
  if (raw === undefined || raw === null) return { render: { ...PLAIN }, wrong };
  if (typeof raw !== "object" || Array.isArray(raw)) return { render: { ...PLAIN }, wrong: ["diagnostics.render"] };
  const o = raw as Record<string, unknown>;
  const take = <T>(key: string, ok: (v: unknown) => v is T, plain: T): T => {
    const v = o[key];
    if (v === undefined || v === null) return plain;
    if (ok(v)) return v;
    wrong.push(key);
    return plain;
  };
  const render: Render = {
    fps: take("fps", (v): v is number => Number.isInteger(v) && (v as number) >= 10 && (v as number) <= 60, PLAIN.fps),
    pixelRatio: take("pixelRatio", (v): v is number => typeof v === "number" && v >= 0.5 && v <= 2, PLAIN.pixelRatio),
    antialias: take("antialias", (v): v is boolean => typeof v === "boolean", PLAIN.antialias),
    wisps: take("wisps", (v): v is boolean => typeof v === "boolean", PLAIN.wisps),
    loop: take("loop", (v): v is Loop => LOOPS.includes(v as Loop), PLAIN.loop),
    magenta: take("magenta", (v): v is boolean => typeof v === "boolean", PLAIN.magenta),
    cloak: take("cloak", (v): v is boolean => typeof v === "boolean", PLAIN.cloak),
  };
  return { render, wrong };
}

/** The work he loops, if `loop` names one. */
export function loopedWork(r: Render): ActName | null {
  return r.loop !== null && r.loop !== "speak" && r.loop !== "hop" ? r.loop : null;
}

/** What is set, in a few words, for the log: "none" when nothing is. */
export function describe(r: Render): string {
  const parts = [
    r.fps !== null && `${r.fps} fps`,
    r.pixelRatio !== null && `pixel ratio at most ${r.pixelRatio}`,
    !r.antialias && "no antialiasing",
    !r.wisps && "no wisps",
    r.loop !== null && `${r.loop} looped`,
    r.magenta && "magenta before a move",
    !r.cloak && "no cloak",
  ].filter((p): p is string => typeof p === "string");
  return parts.length > 0 ? parts.join(", ") : "none";
}

/** His mouth as if he spoke (`loop: "speak"`), at `t` seconds: open and
 * shut four times a second, never quite shut. */
export function speakingMouth(t: number): number {
  return 0.5 + 0.4 * Math.sin(t * Math.PI * 8);
}

/** Looped hops (`loop: "hop"`): a turn of their own for each, the next
 * once he has been home and still for `REST_S`; none before the first. */
export class Rehearsal {
  private n = 0;
  private rest = 0;

  /** Step `dt` seconds, `busy` with a hop or not. The turn to hop for. */
  tick(dt: number, busy: boolean): string | null {
    if (busy) this.rest = 0;
    else if ((this.rest += Number.isFinite(dt) && dt > 0 ? dt : 0) >= REST_S) {
      this.rest = 0;
      this.n += 1;
    }
    return this.n > 0 ? `rehearsal-${this.n}` : null;
  }
}

/** The part of a WebGL context the renderer's line reads. */
export interface GlInfo {
  readonly RENDERER: number;
  readonly SAMPLES: number;
  getParameter(p: number): unknown;
  getExtension(name: string): unknown;
  getContextAttributes(): WebGLContextAttributes | null;
}

/** The renderer's line for the desk's log, once a load: which GPU draws him
 * and with what, the pixel ratio, what `diagnostics.render` set, and what in
 * it couldn't be used (`wrong`). */
export function rendererLine(gl: GlInfo, ratio: number, r: Render, wrong: readonly string[] = []): string {
  const ext = gl.getExtension("WEBGL_debug_renderer_info") as { UNMASKED_RENDERER_WEBGL: number } | null;
  const named = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  const a = gl.getContextAttributes();
  const samples = Number(gl.getParameter(gl.SAMPLES)) || 0;
  return [
    typeof named === "string" && named !== "" ? named : "an unnamed renderer",
    a ? `antialias ${a.antialias === true}, ${samples} samples` : "no context attributes",
    a && `alpha ${a.alpha === true}, premultiplied ${a.premultipliedAlpha === true}, ${a.powerPreference ?? "default"}`,
    `pixel ratio ${Math.round(ratio * 100) / 100}`,
    `diagnostics.render: ${describe(r)}`,
    wrong.length > 0 && `couldn't use ${wrong.join(", ")}`,
  ].filter((p): p is string => typeof p === "string").join("; ");
}
