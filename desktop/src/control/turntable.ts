/**
 * Where he is turned on Settings › Model's turntable, and how close the
 * camera is: what a drag, a key and a button each do to it, and the ease
 * there. No three.js here: figure.ts draws what this says.
 */
import { approach } from "../avatar/look";

/** Degrees he turns for each pixel dragged across. */
export const DEG_PER_PX = 0.6;
/** Each step closer, and the closest. */
export const CLOSER = 1.5;
export const CLOSEST = CLOSER ** 4;
/** Seconds to most of the way to where he was put. */
const TAU = 0.12;
/** Near enough to be there: degrees, or shares. */
const THERE = 0.01;

/** `deg` as a turn from the front, over -180 and up to 180. */
export function facing(deg: number): number {
  const turned = ((deg % 360) + 360) % 360;
  return turned > 180 ? turned - 360 : turned;
}

/** Which side of him that shows, in words. */
export function seenFrom(deg: number): string {
  const d = facing(deg);
  if (Math.abs(d) <= 45) return "from the front";
  if (Math.abs(d) >= 135) return "from behind";
  return d > 0 ? "from his right" : "from his left";
}

/** Where everything is, or is going. */
interface At {
  /** Degrees he is turned, the front at 0: not wrapped, so he turns the way
   * he is dragged. */
  yaw: number;
  /** How close: 1 has all of him in view. */
  zoom: number;
  /** Where the camera looks, closer than that: 0 at his feet, 1 at his
   * crown. */
  rise: number;
  /** How much room he takes, as a share of his height: his arms up need
   * more. */
  tall: number;
}

export class Turntable {
  private readonly now: At = { yaw: 0, zoom: 1, rise: 0.5, tall: 1 };
  private readonly to: At = { ...this.now };

  get at(): Readonly<At> {
    return this.now;
  }

  /** Which way he is being turned to, in whole degrees from the front. */
  get facing(): number {
    return Math.round(facing(this.to.yaw));
  }

  get closest(): boolean {
    return this.to.zoom >= CLOSEST - THERE;
  }

  get whole(): boolean {
    return this.to.zoom <= 1 + THERE;
  }

  /** Turn him by `deg` more. */
  turn(deg: number): void {
    this.to.yaw += deg;
  }

  /** Turn him to `deg` from the front, the shorter way round. */
  face(deg: number): void {
    this.to.yaw += facing(deg - this.to.yaw);
  }

  /** Dragged `dx` pixels right and `dy` down, on a stage `height` high: he
   * goes with the pointer. All of him in view, only across does anything. */
  drag(dx: number, dy: number, height: number): void {
    this.turn(dx * DEG_PER_PX);
    if (!this.whole && height > 0) this.look(dy / height / (this.to.zoom - 1));
  }

  /** Look higher up him by this share of the way, or lower. */
  look(up: number): void {
    this.to.rise = Math.min(1, Math.max(0, this.to.rise + up));
  }

  /** One step closer, or back. */
  closer(steps: 1 | -1): void {
    this.to.zoom = Math.min(CLOSEST, Math.max(1, this.to.zoom * CLOSER ** steps));
  }

  /** Make room for this share of his height. */
  room(tall: number): void {
    this.to.tall = tall;
  }

  /** Whether everything is where it was put. */
  get still(): boolean {
    return (Object.keys(this.to) as (keyof At)[]).every((k) => Math.abs(this.to[k] - this.now[k]) < THERE);
  }

  /** Ease on by `dt` seconds. */
  step(dt: number): void {
    for (const k of Object.keys(this.to) as (keyof At)[]) this.now[k] = approach(this.now[k], this.to[k], dt, TAU);
  }
}
