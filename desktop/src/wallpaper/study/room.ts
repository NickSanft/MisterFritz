/**
 * The study on the page (plan 28, F3 and F4): the still picture (bake.ts) on
 * the backdrop's canvas, what moves in it on small ones over it (life.ts), and
 * his shadow where he stands. Each is a layer that says when it is next to be
 * drawn (due.ts), so between a flame's two steps nothing is.
 *
 * The picture is painted anew every few minutes for the hour, and whenever
 * what is in it changes: the weather, the link to his brain, his place on the
 * floor, the colours. While the scene moves the old one fades into it
 * (ghost.ts); held still, it is simply there.
 */
import type { Accent as Dye, Mood } from "../../shared/settings";
import type { WeatherPayload } from "../../shared/protocol";
import { placeOf, skyAt } from "../../shared/sky";
import { steady, type Box, type Layer } from "../due";
import type { Follow } from "../follow";
import type { Ghost } from "../ghost";
import { Overlay } from "../overlay";
import { bake } from "./bake";
import { UNASKED, fallOn, sheetOn, toSheet, type Fall, type Sheet } from "./camera";
import { sameGold, stand, type Stood } from "./gold";
import { CANDLES, hourOf, lightLasts, weatherOf, type Hour } from "./hour";
import { LIVES, PARTS, draw, flicker, lives, type Life } from "./life";
import { LASTS, MOMENTS, PASSES, STEP, drawMoment, passed, passing, recall, remember, seasonAt, type Moment } from "./moments";
import { clamp, type Point, type Rgb } from "./pen";
import { drawShadow, feetOf, grounded, reachOf } from "./shadow";
import { Spot } from "./spot";

/** Between two steps of each thing that moves, in scene time (ms). Slow, like
 * a drawing brought to life by hand: what a frame costs is mostly that there
 * is one, so the dust keeps step with the rain. The hands go by the minute, and the pendulum by the second. */
const EACH: Record<Exclude<Life, "hands" | "pendulum">, number> = { fall: 250, flames: 260, motes: 500, glow: 2000, embers: 2000 };
const SWING_MS = 500;
const MINUTE_MS = 60_000;

/** Between two frames of his shadow while he is on his way, and while it only
 * comes or goes (ms). */
const MOVING_MS = 1000 / 30;
const FADING_MS = 100;

/** How long the weather last heard still counts (ms). */
const WEATHER_MS = 3 * 60 * 60 * 1000;
/** How often the room looks whether a rare moment may pass, while it can be
 * seen: so at once, as it comes out from under a window that was long over it.
 * How long after that it does, while the scene may still be looked at; and how
 * late it may (ms). */
const LOOK_MS = 5 * 60_000;
const SOON_MS = [12_000, 48_000] as const;
const LATE_MS = 60_000;

/** He has to have moved this far, on the sheet, for the light to follow. */
const ASIDE = 24;

/** Each mood's own near-black (tokens.css, --bg), which the room's corners go
 * down to on the light theme too: it is a dim room by day as well. */
export const DARKS: Record<Mood, Rgb> = { dusk: [7, 6, 13], ink: [8, 7, 11], midnight: [4, 4, 6] };

/** What the page knows that the room shows. */
export interface Told {
  /** He has his brain: the candles are lit. */
  lit: boolean;
  mood: Mood;
  accent: Dye;
  /** The tree outside changes with the seasons. */
  seasons: boolean;
  /** The grain that is drawn over it, whatever says it is another. */
  grain: string;
}

/** The page round the room (main.ts). */
export interface Page {
  /** The backdrop's context, scaled to CSS pixels. */
  ctx: CanvasRenderingContext2D;
  /** Its last picture, while that goes. */
  ghost: Ghost;
  /** Where the room's own canvases are put, over the backdrop. */
  host: HTMLElement;
  him: Follow;
  /** Where his cards are, in CSS pixels. */
  cards(): readonly Box[];
  /** Scene time, in seconds, and how fast it goes. */
  time(): number;
  pace(): number;
  /** What moves by itself is to move now. */
  lively(): boolean;
  /** How much he is doing, listening, thinking or speaking: 0 to 1, as the
   * light near him has it (doing.ts). */
  busy(): number;
  /** That one may pass by the window now, as far as the owner goes. */
  may(name: Moment): boolean;
  /** Drawn over the whole of the picture, in CSS pixels. */
  over(ctx: CanvasRenderingContext2D): void;
  /** Something is to be drawn again. */
  again(): void;
  /** Tells that a canvas was drawn on, for the live checks. */
  count(name: "light" | "life" | "shadow"): void;
}

/** On the south half of the earth. */
const south = (place: ReturnType<typeof placeOf>): boolean => place !== null && place.latitude < 0;

export class Room {
  readonly layers: readonly Layer[];
  private readonly spots: Record<Life, Spot>;
  private readonly rare: Record<Moment, Spot>;
  private readonly shade: Overlay<CanvasRenderingContext2D>;
  private sheet: Sheet | null = null;
  private told: Told = { lit: false, mood: "dusk", accent: "brand", seasons: true, grain: "" };
  private weather: { payload: WeatherPayload; at: number } | null = null;
  /** What the owner's legendaries are, and where each stands in gold. */
  private legends: readonly string[] = [];
  private gold: Stood[] = [];
  private fall: Fall = UNASKED;
  /** Where he stood when the light was last put there. */
  private aimed: Point | null = null;

  private hour: Hour | null = null;
  /** When the picture is next to be painted, by the page's clock (ms). */
  private due = Number.NEGATIVE_INFINITY;
  /** What is to be drawn whatever the time is: the picture under it is
   * another. */
  private readonly old = new Set<Life>(LIVES);
  /** What is to pass by the window, and when; `from`, since when it has, and
   * when it was last drawn, by the page's clock (ms). */
  private moment: { name: Moment; at: number; from: number | null; drawn: number } | null = null;
  private looked = Number.NEGATIVE_INFINITY;
  private shadeAt = Number.NEGATIVE_INFINITY;
  private shadeOld = true;
  /** Him, as his shadow was last drawn. */
  private shaded = { x: 0, y: 0, size: 0, presence: 0 };

  constructor(private readonly page: Page) {
    const canvas = (name: string): HTMLCanvasElement => {
      const c = document.createElement("canvas");
      c.id = `study-${name}`;
      c.width = c.height = 0;
      page.host.append(c);
      return c;
    };
    // Behind the rain, and all else that is on this side of the glass.
    this.rare = Object.fromEntries(MOMENTS.map((name) => [name, new Spot(canvas(name), PASSES[name], () => undefined)])) as Record<Moment, Spot>;
    this.spots = Object.fromEntries(LIVES.map((name) => [name, new Spot(canvas(name), PARTS[name], () => {
      this.old.add(name);
      page.again();
    })])) as Record<Life, Spot>;
    const shade = canvas("shadow");
    this.shade = new Overlay(shade, shade.getContext("2d"));
    shade.addEventListener("contextlost", () => this.shade.setLost(true));
    shade.addEventListener("contextrestored", () => {
      this.shade.setLost(false);
      this.shadeOld = true;
      page.again();
    });
    this.layers = [this.picture(), page.ghost.layer, this.passes(), ...LIVES.map((name) => this.life(name)), this.shadow()];
  }

  /** The page's size, in CSS pixels: all of it is to be drawn again. */
  fit(width: number, height: number, dpr: number): void {
    this.sheet = sheetOn(width, height, dpr);
    this.page.ghost.settle();
    for (const name of LIVES) this.spots[name].fit(this.sheet);
    this.gone();
    for (const name of MOMENTS) this.rare[name].fit(this.sheet);
    this.shade.clear();
    // Given a size, the page's canvas is empty: there is no old picture.
    this.hour = null;
    // The light falls where he is on the page as it is now.
    this.aimed = null;
    this.aim(true);
    this.shelve();
    this.stale();
  }

  /** The owner's legendaries, by their kinds; without them, the cards came or
   * moved. Whether another stands on the shelves for it, or elsewhere. */
  shelve(legends = this.legends): boolean {
    this.legends = legends;
    const s = this.sheet;
    if (!s) return false;
    const under = this.page.cards().map((c): Box => {
      const [[left, top], [right, bottom]] = [toSheet(s, c.left, c.top), toSheet(s, c.right, c.bottom)];
      return { left, top, right, bottom };
    });
    const gold = stand(legends, this.gold, s, under);
    if (sameGold(gold, this.gold)) return false;
    this.gold = gold;
    this.stale();
    return true;
  }

  /** The picture is to be painted anew at the next chance. */
  stale(): void {
    this.due = Number.NEGATIVE_INFINITY;
  }

  /** What the page came to know. Whether that changes the room. */
  tell(news: Partial<Told>): boolean {
    const next = { ...this.told, ...news };
    const same = (Object.keys(next) as (keyof Told)[]).every((k) => next[k] === this.told[k]);
    this.told = next;
    if (!same) this.stale();
    return !same;
  }

  /** His weather card's word, heard at the page's `at`: null, no more. Whether
   * the window shows another weather for it, or another sky. */
  hear(payload: WeatherPayload | null, at: number): boolean {
    const was = this.seen(at);
    this.weather = payload && { payload, at };
    const is = this.seen(at);
    const same = was.weather === is.weather && was.place?.latitude === is.place?.latitude && was.place?.longitude === is.place?.longitude;
    if (!same) this.stale();
    return !same;
  }

  /** He has stood still for a while: the light through the rose comes to fall
   * round his feet, if he stands on the floor. Whether it is to move. */
  aim(fresh = false): boolean {
    const s = this.sheet;
    const him = this.page.him.here;
    if (!s || !him?.shown) return false;
    const feet = feetOf(him);
    const [x, y] = toSheet(s, feet.x, feet.y);
    const fall = fallOn(x, y);
    if (!fall || (!fresh && this.aimed && Math.hypot(x - this.aimed[0], y - this.aimed[1]) < ASIDE)) return false;
    this.aimed = [x, y];
    this.fall = fall;
    this.stale();
    return true;
  }

  /** How much he stands on its floor, and not against the wall: 0 to 1. */
  get stood(): number {
    return this.sheet ? grounded(this.sheet, feetOf(this.page.him)) : 0;
  }

  /** Nothing of it is on the page any more. */
  clear(): void {
    this.page.ghost.settle();
    for (const name of LIVES) {
      this.spots[name].clear();
      this.old.add(name);
    }
    this.gone();
    this.shade.clear();
    this.shadeOld = true;
    this.hour = null;
    this.stale();
  }

  /** For the live checks. */
  get state(): { hour: Hour | null; fall: Fall; gold: readonly Stood[]; parts: Life[]; passes: Moment | null } {
    return { hour: this.hour, fall: this.fall, gold: this.gold, parts: LIVES.filter((name) => this.spots[name].drawn), passes: this.moment?.from == null ? null : this.moment.name };
  }

  /** What the window looks out on at the page's `now`. */
  private seen(now: number): { weather: ReturnType<typeof weatherOf>; place: ReturnType<typeof placeOf> } {
    const heard = this.weather;
    // A place stays where it is, however old the word of it.
    return { weather: weatherOf(heard && now - heard.at < WEATHER_MS ? heard.payload : null), place: placeOf(heard?.payload ?? null) };
  }

  private whole(): Box {
    const s = this.sheet;
    return { left: 0, top: 0, right: s?.width ?? 0, bottom: s?.height ?? 0 };
  }

  private picture(): Layer {
    return {
      due: () => this.due,
      // With a flame, not in a frame of its own.
      early: 1000,
      keeps: true,
      box: () => this.whole(),
      draw: () => this.paint(),
    };
  }

  private paint(): void {
    const { sheet: s, page, told } = this;
    if (!s) return;
    const now = performance.now();
    const { weather, place } = this.seen(now);
    const ms = Date.now();
    const sky = skyAt(ms, place);
    // Fades only over one that is there, and moving.
    if (this.hour && page.lively()) page.ghost.keep();
    else page.ghost.settle();
    this.hour = hourOf(sky, weather, told.lit, south(place), told.seasons ? seasonAt(ms, south(place)) : null);

    const { ctx } = page;
    ctx.save();
    bake(ctx, {
      sheet: s,
      hour: this.hour,
      sun: sky.sun.altitude,
      fall: this.fall,
      accent: told.accent,
      dark: DARKS[told.mood],
      // A cloud goes by in some minutes.
      clouds: (Date.now() / MINUTE_MS / 9) % 256,
      gold: this.gold,
    });
    ctx.restore();
    page.over(ctx);
    page.count("light");
    this.due = now + lightLasts(sky.sun.altitude);
    for (const name of LIVES) this.old.add(name);
    this.shadeOld = true;
  }

  /** What passes by the window, while something does. */
  private passes(): Layer {
    return {
      due: () => {
        const m = this.moment;
        if (!m) return this.hour && this.page.lively() ? this.looked + LOOK_MS : Number.POSITIVE_INFINITY;
        if (!this.passable(m.name)) return Number.NEGATIVE_INFINITY;
        return m.from === null ? m.at : m.drawn + STEP[m.name];
      },
      keeps: true,
      box: () => (this.moment ? this.rare[this.moment.name].box : { left: 0, top: 0, right: 0, bottom: 0 }),
      draw: () => {
        const [m, h] = [this.moment, this.hour];
        const now = performance.now();
        if (!m) this.look(now);
        if (!m || !h) return;
        // It was chosen a while ago, on a desk just started perhaps before the
        // town and the weather were known.
        if (!this.passable(m.name) || (m.from === null && (now > m.at + LATE_MS || this.mayNow(now) !== m.name))) {
          this.gone();
          return;
        }
        const ms = Date.now();
        if (m.from === null) {
          m.from = now;
          remember(passed(m.name, { ms, south: south(this.seen(now).place) }, recall()));
        }
        m.drawn = steady(m.drawn, STEP[m.name], now);
        const t = (now - m.from) / 1000;
        if (t >= LASTS[m.name]) {
          this.gone();
          return;
        }
        this.rare[m.name].draw((pen) => drawMoment(m.name, pen, h, t, Math.floor(ms / 864e5)));
        this.page.count("life");
      },
    };
  }

  /** Which may pass by now, if one may. */
  private mayNow(now: number): Moment | null {
    const { weather, place } = this.seen(now);
    const ms = Date.now();
    return passing({ ms, sky: skyAt(ms, place), weather, south: south(place) }, recall(), (n) => this.passable(n));
  }

  /** See whether one is to pass soon, and which. */
  private look(now: number): void {
    this.looked = now;
    const name = this.mayNow(now);
    const [soonest, latest] = SOON_MS;
    this.moment = name && { name, at: now + soonest + Math.random() * (latest - soonest), from: null, drawn: now };
  }

  private passable(name: Moment): boolean {
    return this.page.lively() && this.page.may(name) && this.rare[name].there;
  }

  /** Nothing passes, nor is to. */
  private gone(): void {
    if (this.moment) this.rare[this.moment.name].clear();
    this.moment = null;
  }

  /** How long a part just drawn holds, by the page's clock (ms). */
  private holds(name: Life): number {
    if (name === "hands") return MINUTE_MS - (Date.now() % MINUTE_MS);
    if (name === "pendulum") return SWING_MS - (Date.now() % SWING_MS);
    // Held still, as it will once it goes on.
    return EACH[name] / (this.page.pace() || 1);
  }

  private life(name: Life): Layer {
    const spot = this.spots[name];
    let next = Number.NEGATIVE_INFINITY;
    const here = (): boolean => this.hour !== null && spot.there && lives(name, this.hour);
    return {
      due: () => {
        if (!here()) return spot.drawn ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY;
        if (this.old.has(name)) return Number.NEGATIVE_INFINITY;
        // Held still since: it doesn't wait for what it was to be.
        return this.page.lively() || name === "hands" ? next : Number.POSITIVE_INFINITY;
      },
      // Another's frame, while the room is still, is no reason to draw it.
      keeps: true,
      box: () => spot.box,
      draw: () => {
        const h = this.hour;
        const now = performance.now();
        if (!h || !here()) {
          spot.clear();
          return;
        }
        const t = this.page.time();
        // Held still, the pendulum hangs plumb.
        const swung = this.page.lively() ? Math.round(Date.now() / SWING_MS) / 2 : 0;
        const wavers = name === "glow" || name === "embers";
        const anew = this.old.delete(name) || !spot.drawn;
        // A glow's canvas is the same all hour long: only how much of it shows
        // changes.
        if (!wavers || anew) {
          spot.draw((pen) => draw(name, pen, h, name === "pendulum" ? swung : t, Date.now(), name === "flames" ? this.lean() : 0));
          this.page.count("life");
        }
        if (wavers) spot.dim(name === "glow" ? flicker(t, 1.3) : flicker(t + 40, 2.1));
        const wait = this.holds(name);
        next = name === "hands" || name === "pendulum" ? now + wait : steady(next - wait, wait, now) + wait;
      },
    };
  }

  /** How far the flames lean his way while he is at something: -1, all to
   * the left, to 1. */
  private lean(): number {
    const { sheet: s, page } = this;
    if (!s || !page.lively()) return 0;
    const off = toSheet(s, page.him.x, page.him.y)[0] - CANDLES.x;
    return clamp(off / 240, -1, 1) * page.busy() * page.him.presence;
  }

  private shadow(): Layer {
    const { him } = this.page;
    const wait = (): number => {
      if (this.shadeOld) return 0;
      const { x, y, size, presence } = this.shaded;
      if (him.travelling || him.x !== x || him.y !== y || him.size !== size) return MOVING_MS;
      return him.moving || him.presence !== presence ? FADING_MS : Number.POSITIVE_INFINITY;
    };
    return {
      due: () => this.shadeAt + wait(),
      box: () => {
        const feet = feetOf(him);
        return this.shade.over(feet.x, feet.y, reachOf(feet));
      },
      draw: () => {
        const each = wait();
        if (each === Number.POSITIVE_INFINITY) return;
        this.shadeAt = steady(this.shadeAt, each, performance.now());
        this.shadeOld = false;
        this.shaded = { x: him.x, y: him.y, size: him.size, presence: him.presence };
        const [s, h] = [this.sheet, this.hour];
        const feet = feetOf(him);
        const share = s && him.presence > 0 ? him.presence * grounded(s, feet) : 0;
        if (!s || !h || share <= 0) {
          this.shade.clear();
          return;
        }
        this.shade.draw(feet.x, feet.y, reachOf(feet), s.dpr, (pen) => drawShadow(pen, feet, h, share, s.dpr));
        this.page.count("shadow");
      },
    };
  }
}
