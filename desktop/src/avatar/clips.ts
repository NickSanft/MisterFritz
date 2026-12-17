/**
 * The clips he plays (plans/18-fritz-model.md, M4): which is on, how much of
 * it shows, and what becomes of it. VrmActor ticks it, with his breathing
 * and his gaze taken off his bones first and laid on again after.
 *
 * - One at a time: another eases in over FADE_S, or a time of its own, as
 *   whatever showed before eases out, from as much of it as there was. Between them they never show
 *   more than one clip's worth, and what they leave is how he hung before.
 * - A clip that goes once eases out over its own end, as long as it took to
 *   come in, so it wants to be more than twice that long to show whole. One that loops goes on until
 *   another is asked for, or none: what comes before `from` he does once,
 *   to take up what he works with.
 * - What he works with is brought out by his clips too, as custom
 *   expressions of his model's, and fades with them.
 * - `ask` only says what is wanted. It starts in the next `tick`, because
 *   three keeps how each bone is turned at a clip's start to ease back to:
 *   between two ticks that has his gaze in it, and his head would turn twice
 *   as far as he looks.
 * - Each time a clip is asked for it is an action of its own, so the same one
 *   can come in while it is still going out.
 */
import * as THREE from "three";
import { smoothstep } from "../shared/motion";
import type { Gaze } from "./look";

/** Seconds a clip takes to come in, and to go, if it doesn't say. */
export const FADE_S = 0.25;

export interface Play {
  clip: THREE.AnimationClip;
  /** Over and over, until something else is asked for. */
  loop?: boolean;
  /** Seconds in that it goes back to each time round: its start, unless it
   * says. */
  from?: number;
  /** Where his head points is the clip's, so his gaze lets go of it (his
   * eyes still look). */
  head?: boolean;
  /** Where his eyes are meanwhile, if not where they are told (degrees, as
   * `setLook`). */
  look?: Gaze | null;
  /** Seconds it takes to come in, and to go: FADE_S unless it says. */
  fade?: number;
}

interface Playing {
  action: THREE.AnimationAction;
  /** The names of the bones it turns. */
  bones: ReadonlySet<string>;
  loop: boolean;
  from: number;
  head: boolean;
  look: Gaze | null;
  fade: number;
  /** How much of it shows, 0 to 1, and how much did at the last change. */
  share: number;
  had: number;
}

export class Clips {
  private readonly mixer: THREE.AnimationMixer;
  /** What is wanted from the next tick on: undefined is no change. */
  private asked: Play | null | undefined;
  private playing: Playing[] = [];
  /** The one coming in, or wholly in: every other is going. */
  private on: Playing | null = null;
  /** Seconds since `on` changed, and how many the change takes. */
  private since = 0;
  private over = FADE_S;

  /** For the bones under `root`, and any expression that isn't set there
   * every frame besides (VrmActor sets his blink, his mouth and his moods). */
  constructor(private readonly root: THREE.Object3D) {
    this.mixer = new THREE.AnimationMixer(root);
  }

  /** Play this from the next tick on, or (null) ease back to none. */
  ask(play: Play | null): void {
    this.asked = play;
  }

  /** Whether any of a clip shows, or is about to. */
  get busy(): boolean {
    return this.playing.length > 0 || (this.asked ?? null) !== null;
  }

  /** Whether any clip that shows turns this bone. */
  turns(bone: THREE.Object3D): boolean {
    return this.playing.some((p) => p.bones.has(bone.name));
  }

  /** How much of where his head points is a clip's, 0 to 1. */
  get head(): number {
    return this.playing.reduce((sum, p) => sum + (p.head ? p.share : 0), 0);
  }

  /** How many times a clip that loops has gone round, of all he has played:
   * as it goes up by one, he is back where that clip goes round from. */
  rounds = 0;

  /** Where the clip coming in, or in, has his eyes look. */
  get look(): Gaze | null {
    return this.on?.look ?? null;
  }

  /** Move on by `dt` seconds, and turn his bones as the clips say. */
  tick(dt: number): void {
    if (this.asked !== undefined) {
      this.turnTo(this.asked && this.start(this.asked));
      this.asked = undefined;
    }
    this.since += dt;
    const k = smoothstep(this.since / this.over);
    for (const p of this.playing) {
      p.share = p.had + ((p === this.on ? 1 : 0) - p.had) * k;
      p.action.setEffectiveWeight(p.share);
      const { duration } = p.action.getClip();
      if (p.loop && p.action.time + dt >= duration) {
        p.action.time -= duration - p.from;
        if (p === this.on) this.rounds += 1;
      }
    }
    this.mixer.update(dt);
    if (k === 1) {
      this.playing = this.playing.filter((p) => {
        // Which hands back the bones no other clip is turning.
        if (p !== this.on) this.mixer.uncacheClip(p.action.getClip());
        return p === this.on;
      });
    }
    const { on } = this;
    if (on && !on.loop && on.action.time >= on.action.getClip().duration - on.fade) this.turnTo(null);
  }

  /** From here on `next` comes in, and everything else goes: in the time
   * the slowest of them takes, so that none goes faster than it may. */
  private turnTo(next: Playing | null): void {
    if (next === this.on) return; // none, and none already: they are going
    for (const p of this.playing) p.had = p.share;
    this.over = Math.max(...this.playing.map((p) => p.fade));
    this.on = next;
    this.since = 0;
  }

  private start({ clip, loop = false, from = 0, head = false, look = null, fade = FADE_S }: Play): Playing {
    // three keeps one action a clip: a clip of the same tracks gets its own.
    const own = new THREE.AnimationClip(clip.name, clip.duration, clip.tracks, clip.blendMode);
    const action = this.mixer.clipAction(own);
    action.setLoop(loop ? THREE.LoopRepeat : THREE.LoopOnce, Infinity);
    action.clampWhenFinished = true;
    action.play();
    const bones = new Set(clip.tracks.filter((t) => t.name.endsWith(".quaternion")).map((t) => THREE.PropertyBinding.parseTrackName(t.name).nodeName));
    const p = { action, bones, loop, from, head, look, fade, share: 0, had: 0 };
    this.playing.push(p);
    return p;
  }

  /** Let go of him, for good. */
  dispose(): void {
    this.mixer.stopAllAction();
    this.mixer.uncacheRoot(this.root);
    this.playing = [];
    this.on = null;
    this.asked = undefined;
  }
}
