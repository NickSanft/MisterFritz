/**
 * Wisps of shadow (plans/18-fritz-model.md, M6, Effects): thin smoke that
 * rises from his cuffs and the ends of his coat's tails, in the theme's
 * accent at low alpha, curling as it goes, and fading. At rich motion only, and only
 * where the model has somewhere for them to rise from: his own body.
 *
 * They are drawn beside him in the scene, never under `vrm.scene`, whose box
 * would grow with them (three's Box3 counts what is hidden too). Each is a
 * small picture that always faces the camera, standing on where it rose
 * from. None of them moves by more than DRIFT_PX physical pixels a second,
 * its edges included, worked out where each one is, nearer the camera or
 * further: so at the calm pace a wisp steps by a pixel at most, and by two
 * while he goes easy on the PC (pace.ts). And together
 * they cover AREA of the window at the most.
 *
 * Kept apart from the page: it says where they rise from, the camera, and the
 * window's size, every frame.
 */
import * as THREE from "three";
import { MOTION_LEVELS } from "../divora/theme";
import type { WornTheme } from "../shared/settings";
import { ACCENT, tintFor } from "./tint";

/** Physical pixels a second that any edge of a wisp moves by, at the most. */
export const DRIFT_PX = 15;
/** The share of the window they cover together, at the most. */
export const AREA = 0.15;
/** The places they rise from on his body (VrmActor's `wispsFrom`), and how
 * many rise from each. */
export const PLACES = 4;
export const PER_PLACE = 2;
/** How see-through a wisp is at its thickest: 1 is not at all. */
export const PEAK = 0.7;
/** Seconds they take to go when the motion goes down, or to come back. */
export const FADE_S = 0.8;
/** Seconds a wisp lasts, at the least and at the most. */
export const LIFE_S: readonly [number, number] = [3.5, 5.5];
/** How wide a wisp is, in metres, as it begins and as it ends; and how many
 * times as tall. */
export const SIZE_M: readonly [number, number] = [0.05, 0.07];
export const TALL = 2.5;
/** How far a wisp's top corners are from its foot, in widths. */
const REACH = Math.hypot(0.5, TALL);
/** How fast one rises, in metres a second, at the most. */
const RISE = 0.012;
/** How fast one leans over, in radians a second, at the most; and how far
 * from upright it rises. */
const SPIN = 0.03;
const LEAN = 0.35;
/** The picture's width, in texels: it is TALL times as tall. */
const TEXELS = 32;

/** What they rise from, and what they rise on, this frame. */
export interface WispFrame {
  /** Where they rise from, in world metres: none, and those there go. */
  from: readonly THREE.Vector3[];
  /** The theme's motion, 0 to 1. */
  motion: number;
  /** The camera they are drawn with. */
  camera: THREE.PerspectiveCamera;
  /** The window's size, in physical pixels. */
  widthPx: number;
  heightPx: number;
}

const VIEW = new THREE.Vector3();

interface Wisp {
  sprite: THREE.Sprite;
  material: THREE.SpriteMaterial;
  /** Seconds since it rose, and how many it lasts; or, before it rises, how
   * long until it does. */
  age: number;
  life: number;
  wait: number;
  alive: boolean;
  dir: THREE.Vector3;
  speed: number;
  size: number;
  grow: number;
  spin: number;
}

const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** A wisp's picture: white, so the material's colour is all of its colour. A
 * thread of smoke from its foot, which widens and curls as it rises, streaked
 * along its length, and gone by its top. A burst's too (burst.ts). */
export function smoke(): THREE.DataTexture {
  const [wide, high] = [TEXELS, Math.round(TEXELS * TALL)];
  const data = new Uint8Array(wide * high * 4);
  for (let y = 0; y < high; y++) {
    for (let x = 0; x < wide; x++) {
      const u = ((x + 0.5) / wide) * 2 - 1;
      const v = (y + 0.5) / high;
      const middle = 0.4 * v * Math.sin(5 * v + 0.6);
      const off = Math.abs(u - middle) / (0.3 + 0.45 * v);
      const across = off >= 1 ? 0 : 1 - off;
      const along = smoothstep(0, 0.1, v) * (1 - smoothstep(0.5, 1, v));
      const streak = 0.75 + 0.25 * Math.sin(10 * (u - middle) + 3 * Math.sin(7 * v));
      const at = (y * wide + x) * 4;
      data[at] = data[at + 1] = data[at + 2] = 255;
      data[at + 3] = Math.round(255 * Math.min(1, across * along * streak));
    }
  }
  const texture = new THREE.DataTexture(data, wide, high, THREE.RGBAFormat);
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearFilter;
  texture.generateMipmaps = false;
  texture.needsUpdate = true;
  return texture;
}

export class Wisps {
  /** What is added to the scene, beside him. */
  readonly group = new THREE.Group();
  private readonly texture = smoke();
  private readonly wisps: Wisp[] = [];
  /** How much of them shows, 0 to 1: it eases down with the motion. */
  private presence = 0;
  /** Whether they were wanted at the last tick. */
  private wanted = false;

  constructor(private readonly random: () => number = Math.random) {
    this.group.name = "wisps";
    for (let i = 0; i < PLACES * PER_PLACE; i++) {
      const material = new THREE.SpriteMaterial({ map: this.texture, transparent: true, opacity: 0, depthWrite: false });
      const sprite = new THREE.Sprite(material);
      sprite.center.set(0.5, 0);
      sprite.visible = false;
      this.group.add(sprite);
      this.wisps.push({
        sprite, material, age: 0, life: 1, wait: this.random() * LIFE_S[1], alive: false,
        dir: new THREE.Vector3(0, 1, 0), speed: 0, size: SIZE_M[0], grow: 0, spin: 0,
      });
    }
    this.wear(null);
  }

  /** In the theme's accent (none heard yet: his own). */
  wear(theme: WornTheme | null): void {
    const colour = theme ? tintFor(theme).accent : ACCENT.brand;
    for (const w of this.wisps) w.material.color.set(colour);
  }

  /** Whether any of them shows. */
  get shown(): boolean {
    return this.wisps.some((w) => w.sprite.visible);
  }

  /** Whether they are on their way out: whatever draws them should go on
   * until they have gone. */
  get fading(): boolean {
    return !this.wanted && this.presence > 0;
  }

  /** Move on by `dt` seconds. */
  tick(dt: number, frame: WispFrame): void {
    const rich = frame.motion >= MOTION_LEVELS.rich && frame.from.length > 0;
    this.wanted = rich;
    this.presence = Math.min(1, Math.max(0, this.presence + (rich ? dt : -dt) / FADE_S));
    const { camera } = frame;
    camera.updateMatrixWorld();
    // What each may cover, in physical pixels.
    const share = (AREA * frame.widthPx * frame.heightPx) / this.wisps.length;
    this.wisps.forEach((w, i) => {
      if (w.alive && (w.age += dt) >= w.life) {
        w.alive = false;
        // So that, when they are wanted again, they come one after another.
        if (!rich) w.wait = this.random() * LIFE_S[1];
      }
      if (!w.alive && rich && (w.wait -= dt) <= 0) this.rise(w, frame.from[i % frame.from.length]!);
      if (!w.alive || this.presence === 0) {
        w.sprite.visible = false;
        return;
      }
      // Physical pixels to a metre, where it is.
      const at = VIEW.copy(w.sprite.position).applyMatrix4(camera.matrixWorldInverse);
      const depth = Math.max(camera.near, -at.z);
      const ppm = (frame.heightPx * camera.projectionMatrix.elements[5]!) / (2 * depth);
      // Its fastest edge: where it goes, across the window and as it nears
      // the camera; its top corners as it grows; and as it leans; as big as
      // it may be by the end of this frame.
      const reach = (w.size + w.grow * dt) * REACH;
      const edge = (w.speed * (1 + (Math.hypot(at.x, at.y) + reach) / depth) + w.grow * REACH + Math.abs(w.spin) * reach) * ppm;
      const k = edge > DRIFT_PX ? DRIFT_PX / edge : 1;
      w.sprite.position.addScaledVector(w.dir, w.speed * k * dt);
      w.size = Math.min(SIZE_M[1], w.size + w.grow * k * dt);
      w.material.rotation += w.spin * k * dt;
      w.material.opacity = PEAK * this.presence * Math.sin((Math.PI * w.age) / w.life) ** 2;
      w.sprite.visible = true;
      // Smaller where a metre is big on the window, so that all of them at
      // their biggest would cover AREA of it at the most. Each for itself:
      // one rising again changes none of the others.
      const biggest = TALL * (SIZE_M[1] * ppm) ** 2;
      const shrink = biggest > share ? Math.sqrt(share / biggest) : 1;
      w.sprite.scale.set(w.size * shrink, w.size * shrink * TALL, 1);
    });
  }

  /** It rises from `at` now, for another life. */
  private rise(w: Wisp, at: THREE.Vector3): void {
    const r = this.random;
    w.alive = true;
    w.age = 0;
    w.wait = 0;
    w.life = LIFE_S[0] + (LIFE_S[1] - LIFE_S[0]) * r();
    w.dir.set((r() - 0.5) * 0.8, 1, (r() - 0.4) * 0.5).normalize();
    w.speed = RISE * (0.6 + 0.4 * r());
    w.size = SIZE_M[0];
    w.grow = (SIZE_M[1] - SIZE_M[0]) / w.life;
    w.spin = SPIN * (r() * 2 - 1);
    w.material.rotation = (r() * 2 - 1) * LEAN;
    w.sprite.position.copy(at);
    // One life from the next, for whoever looks on.
    w.sprite.userData.rises = ((w.sprite.userData.rises as number | undefined) ?? 0) + 1;
  }

  /** Give back what they hold. */
  dispose(): void {
    for (const w of this.wisps) w.material.dispose();
    this.texture.dispose();
    this.group.clear();
  }
}
