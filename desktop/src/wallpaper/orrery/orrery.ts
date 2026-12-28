/**
 * The orrery on the page (plan 28, F3): its still picture (plate.ts) on the
 * backdrop's canvas, and over it a bead that goes round with the seconds. The
 * threads to his cards are the page's (main.ts), as the quiet scene's are.
 *
 * It is round him, as large as he is: once he has stood somewhere for a while
 * it is drawn there, the old one fading into it (ghost.ts). Gone to another
 * monitor, or hidden, he leaves it where it was, with the Sun itself at its
 * middle.
 */
import type { WeatherPayload } from "../../shared/protocol";
import type { Accent, Mood } from "../../shared/settings";
import { placeOf, type Place } from "../../shared/sky";
import type { Box, Layer } from "../due";
import type { Follow } from "../follow";
import type { Ghost } from "../ghost";
import type { Overlay } from "../overlay";
import { TAU, css, disc, type Rgb } from "../study/pen";
import { SECONDS, dialOn, earthWay, on, type Dial } from "./dial";
import { BRASS, bake } from "./plate";

/** How long its picture is true: the hour's hand goes a degree in it. */
export const PLATE_MS = 4 * 60_000;
/** How much sooner it may be drawn, with another layer (ms). */
const EARLY_MS = 1000;
/** He has to have moved this far, in CSS pixels, or be another size by this
 * share, for it to come after him. */
const ASIDE = 16;
const GROWN = 0.03;
/** How far from the bead anything of it goes. */
const BEAD = 8;

/** What the page knows that it shows. */
export interface Told {
  mood: Mood;
  accent: Accent;
  /** The owner writes the time with two twelves. */
  twelves: boolean;
  /** What it is written in is there. */
  face: boolean;
  /** The grain that is drawn over it, whatever says it is another. */
  grain: string;
}

/** The page round it (main.ts). */
export interface Page {
  /** The backdrop's context. */
  ctx: CanvasRenderingContext2D;
  ghost: Ghost;
  bead: Overlay<CanvasRenderingContext2D>;
  him: Follow;
  /** The moods' own near-blacks. */
  darks: Record<Mood, Rgb>;
  /** Where his cards are, in CSS pixels. */
  cards(): readonly Box[];
  /** What moves by itself is to move now. */
  lively(): boolean;
  /** Drawn over the whole of the picture, in CSS pixels. */
  over(ctx: CanvasRenderingContext2D): void;
  /** Tells that a canvas was drawn on, for the live checks. */
  count(name: "light" | "life"): void;
}

export class Orrery {
  readonly layers: readonly Layer[];
  /** Where it is, as it was last drawn or is to be. */
  dial: Dial = dialOn(0, 0, null);
  private size = { width: 0, height: 0, dpr: 1 };
  private told: Told = { mood: "dusk", accent: "brand", twelves: true, face: false, grain: "" };
  private place: Place | null = null;
  /** Which way the earth is from its middle. */
  private way: number | null = null;
  /** It is round him, or was, and not where it is with nobody there. */
  private his = false;
  private due = Number.NEGATIVE_INFINITY;
  private drawn = false;
  private second = Number.NEGATIVE_INFINITY;

  constructor(private readonly page: Page) {
    this.layers = [this.picture(), page.ghost.layer, this.bead()];
  }

  /** The page's size, in CSS pixels: all of it is to be drawn again. */
  fit(width: number, height: number, dpr: number): void {
    this.size = { width, height, dpr };
    this.page.ghost.settle();
    this.page.bead.clear();
    this.drawn = false;
    this.his = false;
    this.dial = dialOn(width, height, null);
    this.way = null;
    this.aim();
    this.turn();
    this.stale();
  }

  /** The cards came, or moved: whether the sky is to turn, for the earth and
   * today to be clear of them. */
  turn(): boolean {
    const { width, height } = this.size;
    const way = earthWay(this.dial, width, height, this.page.cards(), this.way);
    if (way === this.way) return false;
    this.way = way;
    this.stale();
    return true;
  }

  /** The picture is to be painted anew at the next chance. */
  stale(): void {
    this.due = Number.NEGATIVE_INFINITY;
  }

  /** What the page came to know. Whether that changes it. */
  tell(news: Partial<Told>): boolean {
    const next = { ...this.told, ...news };
    const same = (Object.keys(next) as (keyof Told)[]).every((k) => next[k] === this.told[k]);
    this.told = next;
    if (!same) this.stale();
    return !same;
  }

  /** His weather card's word: only where it is for. Whether the sky is
   * another there. */
  hear(payload: WeatherPayload | null): boolean {
    const place = placeOf(payload);
    const same = place?.latitude === this.place?.latitude && place?.longitude === this.place?.longitude;
    this.place = place;
    if (!same) this.stale();
    return !same;
  }

  /** He has stood still for a while: it comes to be round him. Whether it is
   * to move. */
  aim(): boolean {
    const him = this.page.him.here;
    const { width, height } = this.size;
    if (!him?.shown || width <= 0) return false;
    const to = dialOn(width, height, him);
    const { x, y, r } = this.dial;
    if (this.his && Math.hypot(to.x - x, to.y - y) < ASIDE && Math.abs(to.r - r) < r * GROWN) return false;
    this.his = true;
    this.dial = to;
    this.turn();
    this.stale();
    return true;
  }

  /** Nothing of it is on the page any more. */
  clear(): void {
    this.page.ghost.settle();
    this.page.bead.clear();
    this.drawn = false;
    this.stale();
  }

  /** Till when its picture is true, by the page's clock. */
  get until(): number {
    return this.due;
  }

  /** For the live checks. */
  get state(): { dial: Dial; way: number | null; place: Place | null; twelves: boolean } {
    return { dial: this.dial, way: this.way, place: this.place, twelves: this.told.twelves };
  }

  private whole(): Box {
    return { left: 0, top: 0, right: this.size.width, bottom: this.size.height };
  }

  private picture(): Layer {
    return {
      due: () => this.due,
      early: EARLY_MS,
      keeps: true,
      box: () => this.whole(),
      draw: () => {
        const { page, told, dial, place } = this;
        const { width, height, dpr } = this.size;
        if (width <= 0) return;
        // Fades only over one that is there, and moving.
        if (this.drawn && page.lively()) page.ghost.keep();
        else page.ghost.settle();
        const { ctx } = page;
        ctx.save();
        bake(ctx, { width, height, dpr, dial, way: this.way ?? 0, ms: Date.now(), place, accent: told.accent, dark: page.darks[told.mood], twelves: told.twelves });
        ctx.restore();
        page.over(ctx);
        page.count("light");
        this.drawn = true;
        this.due = performance.now() + PLATE_MS;
      },
    };
  }

  /** The seconds, by the clock: held still, there is no bead. */
  private bead(): Layer {
    const { bead, lively } = this.page;
    const at = (): readonly [number, number] => on(this.dial, SECONDS, (Math.floor(Date.now() / 1000) % 60) / 60 * TAU - Math.PI / 2);
    return {
      due: () => {
        if (!lively() || !this.drawn) return bead.side > 0 ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY;
        return this.second;
      },
      box: () => bead.over(...at(), BEAD),
      draw: () => {
        if (!lively() || !this.drawn) {
          bead.clear();
          return;
        }
        this.second = performance.now() + 1000 - (Date.now() % 1000);
        const [x, y] = at();
        this.page.count("life");
        bead.draw(x, y, BEAD, this.size.dpr, (pen) => {
          const g = pen.createRadialGradient(x, y, 0, x, y, BEAD - 1);
          g.addColorStop(0, css(BRASS, 0.75));
          g.addColorStop(1, css(BRASS, 0));
          pen.fillStyle = g;
          pen.fillRect(x - BEAD + 1, y - BEAD + 1, 2 * BEAD - 2, 2 * BEAD - 2);
          disc(pen, x, y, 2.6, "#fff3d6");
        });
      },
    };
  }
}
