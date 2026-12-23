/**
 * A burst of his wisps (plans/18-fritz-model.md, M6, Effects, and M7's hop):
 * as he begins to go in patches, and as he begins to come back so (the
 * dissolve's `takeBurst`), a dozen wisps rise from across him, quickly, and
 * are gone within BURST_S: before all of him is (DISSOLVE_S), so the empty
 * frames a hop waits for have none of them. At rich motion only, since only
 * there does he go in patches; and only on his own body, where his wisps
 * rise (VrmActor's `burstFrom`).
 *
 * Wisps' smoke (wisps.ts), in the theme's accent, each facing the camera and
 * standing on where it rose from. Together they cover what the wisps at rest
 * leave of the window, at the most: never more than all of it with them.
 *
 * Kept apart from the page: it says where they rise from as each begins,
 * and the camera and the window's size every frame.
 */
import * as THREE from "three";
import type { WornTheme } from "../shared/settings";
import { ACCENT, tintFor } from "./tint";
import { AREA, PEAK, TALL, smoke, type WispFrame } from "./wisps";

/** How many wisps a burst has. */
export const BURST = 12;
/** Seconds from a burst's beginning until the last of it has gone. */
export const BURST_S = 0.5;
/** Seconds a wisp of it may wait before it rises: so they don't all rise
 * as one. */
export const BURST_WAIT_S = 0.08;
/** How wide one is, in metres, as it rises and as it goes. */
export const BURST_SIZE_M: readonly [number, number] = [0.06, 0.16];
/** How fast one rises and spreads, in metres a second, at the most. */
export const BURST_RISE = 0.3;
/** How far it leans out from his middle as it rises: 0 straight up. */
const SPREAD = 0.6;
/** How fast one turns, in radians a second, at the most. */
const SPIN = 0.8;

/** What they are drawn with, this frame. */
export type BurstFrame = Pick<WispFrame, "camera" | "widthPx" | "heightPx">;

interface Puff {
  sprite: THREE.Sprite;
  material: THREE.SpriteMaterial;
  /** Seconds since the burst began; the wait before it rises, and how long
   * it lasts once it has. */
  t: number;
  wait: number;
  life: number;
  alive: boolean;
  dir: THREE.Vector3;
  speed: number;
  spin: number;
}

const VIEW = new THREE.Vector3();

export class Burst {
  /** What is added to the scene, beside him and his wisps. */
  readonly group = new THREE.Group();
  private readonly texture = smoke();
  private readonly puffs: Puff[] = [];

  constructor(private readonly random: () => number = Math.random) {
    this.group.name = "burst";
    for (let i = 0; i < BURST; i++) {
      const material = new THREE.SpriteMaterial({ map: this.texture, transparent: true, opacity: 0, depthWrite: false });
      const sprite = new THREE.Sprite(material);
      sprite.center.set(0.5, 0);
      sprite.visible = false;
      this.group.add(sprite);
      this.puffs.push({ sprite, material, t: 0, wait: 0, life: 1, alive: false, dir: new THREE.Vector3(0, 1, 0), speed: 0, spin: 0 });
    }
    this.wear(null);
  }

  /** In the theme's accent (none heard yet: his own). */
  wear(theme: WornTheme | null): void {
    const colour = theme ? tintFor(theme).accent : ACCENT.brand;
    for (const p of this.puffs) p.material.color.set(colour);
  }

  /** Whether any of it is under way. */
  get shown(): boolean {
    return this.puffs.some((p) => p.alive);
  }

  /** A burst from `from`, in world metres, now: each wisp from one of them
   * in turn, leaning out from their middle. None from nowhere. */
  rise(from: readonly THREE.Vector3[]): void {
    if (from.length === 0) return;
    const r = this.random;
    const middle = from.reduce((m, p) => m.add(p), new THREE.Vector3()).divideScalar(from.length);
    this.puffs.forEach((p, i) => {
      const at = from[i % from.length]!;
      p.alive = true;
      p.t = 0;
      p.wait = BURST_WAIT_S * r();
      p.life = (BURST_S - BURST_WAIT_S) * (0.7 + 0.3 * r());
      p.dir.copy(at).sub(middle).setY(0);
      if (p.dir.lengthSq() > 0) p.dir.normalize().multiplyScalar(SPREAD);
      p.dir.x += (r() - 0.5) * 0.4;
      p.dir.z += (r() - 0.5) * 0.4;
      p.dir.y = 1;
      p.dir.normalize();
      p.speed = BURST_RISE * (0.7 + 0.3 * r());
      p.spin = SPIN * (r() * 2 - 1);
      p.material.rotation = (r() * 2 - 1) * 0.35;
      p.sprite.position.copy(at);
      p.sprite.visible = false;
    });
  }

  /** Move on by `dt` seconds. */
  tick(dt: number, frame: BurstFrame): void {
    const { camera } = frame;
    camera.updateMatrixWorld();
    // What each may cover, in physical pixels: what the wisps at rest leave.
    const share = ((1 - AREA) * frame.widthPx * frame.heightPx) / BURST;
    for (const p of this.puffs) {
      if (!p.alive) continue;
      p.t += dt;
      const age = p.t - p.wait;
      if (age >= p.life) {
        p.alive = false;
        p.sprite.visible = false;
        continue;
      }
      if (age < 0) continue;
      p.sprite.position.addScaledVector(p.dir, p.speed * Math.min(dt, age));
      p.material.rotation += p.spin * dt;
      const size = BURST_SIZE_M[0] + (BURST_SIZE_M[1] - BURST_SIZE_M[0]) * (age / p.life);
      p.material.opacity = PEAK * Math.sin((Math.PI * age) / p.life) ** 2;
      // Smaller where a metre is big on the window, so that all of them at
      // their biggest cover their share of it at the most.
      const at = VIEW.copy(p.sprite.position).applyMatrix4(camera.matrixWorldInverse);
      const ppm = (frame.heightPx * camera.projectionMatrix.elements[5]!) / (2 * Math.max(camera.near, -at.z));
      const biggest = TALL * (BURST_SIZE_M[1] * ppm) ** 2;
      const shrink = biggest > share ? Math.sqrt(share / biggest) : 1;
      p.sprite.scale.set(size * shrink, size * shrink * TALL, 1);
      p.sprite.visible = true;
    }
  }

  /** Give back what it holds. */
  dispose(): void {
    for (const p of this.puffs) p.material.dispose();
    this.texture.dispose();
    this.group.clear();
  }
}
