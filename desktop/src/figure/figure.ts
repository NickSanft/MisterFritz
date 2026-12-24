/**
 * Him on the turntable in Settings › Model: what he wears, drawn with the
 * desk's own lights and tint (src/avatar/stage.ts), to be turned round. The
 * tour's Up close (src/tour/UpClose.tsx) shows him the same way, going
 * through his animations one after another as he turns (`reel`).
 *
 * It is he who turns, not the camera, so his coat's tails swing as he is
 * spun and his back is in the light. He moves only for STIRS_S after he was
 * last touched, and only while this window is the one in use: then he holds
 * still and nothing is drawn, at an animation's next round if he is at one,
 * so never half way through a page, nor with any of him gone. Closing
 * Settings only hides its window, and Chromium is told never to slow a
 * hidden one here, so nothing else would stop him. The section closes him a
 * minute after that, and opens another when Settings is back.
 *
 * three.js is large and few who open Settings look at this, so the section
 * (src/control/sections/HisFigure.tsx) loads this module only once he is in
 * view, and the tour's panel only for Up close.
 */
import * as THREE from "three";
import { invoke } from "@tauri-apps/api/core";
import { PacedLoop } from "../avatar/PacedLoop";
import { ACTS, ACT_NAMES, type ActName } from "../avatar/acts";
import { clipsFor } from "../avatar/clipFiles";
import { DISSOLVE_S, Dissolve } from "../avatar/dissolve";
import { Face } from "../avatar/face";
import { MARGIN, frameSpan } from "../avatar/framing";
import { FPS } from "../avatar/pace";
import { FOV, dress, lights, pixelRatio } from "../avatar/stage";
import { ACCENT, tintFor } from "../avatar/tint";
import { isGlyph, type VrmActor } from "../avatar/VrmActor";
import { Wisps } from "../avatar/wisps";
import { Burst } from "../avatar/burst";
import { loadAs, shipped, wear, type Sources } from "../avatar/wear";
import { MOTION_LEVELS } from "../divora/theme";
import { browserClock, type Clock } from "../shared/clock";
import type { WornTheme } from "../shared/settings";
import type { NamedPose } from "./poses";
import { Turntable } from "./turntable";

/** Seconds he goes on moving once he was last touched. */
export const STIRS_S = 20;
/** Vanishing, over and over: seconds into each round when he comes back
 * (he goes at its start), and how long a round is. */
export const VANISH = { back: DISSOLVE_S + 0.8, round: 2 * DISSOLVE_S + 0.8 + 1.4 };
/** A reel's turning rests this many seconds after a hand last turned him;
 * an animation his model can't do is shown this long. */
export const REST_S = 3;
export const REEL_S = 3;
/** The shell's command for the owner's model's bytes. */
export const MODEL_BYTES = "model_bytes";
const RAD = Math.PI / 180;

/** What this needs of three's renderer; tests hand it a fake. */
export type Renderer = Pick<THREE.WebGLRenderer, "setSize" | "setPixelRatio" | "render" | "compile" | "dispose" | "forceContextLoss">;

/** His animations, for a model's bones. */
export type ReadClips = (vrm: VrmActor["vrm"]) => Promise<Record<ActName, THREE.AnimationClip>>;

export class Figure {
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(FOV, 1, 0.05, 20);
  private readonly stand = new THREE.Group();
  private readonly loop: PacedLoop;
  private actor: VrmActor | null = null;
  /** His animations; null until they are read, and on a model they can't
   * turn. */
  private clips: Record<ActName, THREE.AnimationClip> | null = null;
  /** How often they had gone round, as of the last frame. */
  private rounds = 0;
  private span = { bottom: 0, top: 1 };
  private theme: WornTheme | null = null;
  private motion = 1;
  private pose: NamedPose | null = null;
  /** His face, for the mood he is put in. */
  private readonly face = new Face();
  /** His wisps, beside him as on the desktop. */
  private readonly wisps = new Wisps();
  /** And a burst of them as he begins to go, and to come back. */
  private readonly burst = new Burst();
  /** His going and coming back, for the model he has on. */
  private dissolve: Dissolve | null = null;
  /** Seconds into a round of vanishing, while he is doing that. */
  private vanishing = 0;
  /** The stage's height in CSS pixels. */
  private high = 1;
  private seen = false;
  private attended = true;
  private closed = false;
  /** Seconds until he holds still. */
  private left = 0;
  /** He has been put in a pose since the last frame. */
  private struck = false;
  /** He has been put on since the last frame: wherever the last one was
   * turned, which would throw this one's coat and hair. */
  private fresh = false;
  /** Loads one at a time, in the order asked for. */
  private loading: Promise<unknown> = Promise.resolve();
  /** What he goes through, one after another (`reel`): where he has got
   * to, seconds at it, how often his animations had gone round as it
   * began, degrees he turns a second, and seconds before he turns again. */
  private reeling: { list: readonly NamedPose[]; at: number; t: number; from: number; spin: number; rest: number } | null = null;

  constructor(
    private readonly renderer: Renderer,
    private readonly from: Sources<VrmActor>,
    clock: Clock = browserClock,
    private readonly read: ReadClips = (vrm) => clipsFor(vrm, ACT_NAMES),
    readonly turntable = new Turntable(),
  ) {
    this.scene.add(...lights(), this.stand, this.wisps.group, this.burst.group);
    this.loop = new PacedLoop((dt) => this.tick(dt), FPS, clock);
  }

  /** Put him in the model that is there now: at first, and each time he has
   * loaded one on the desktop. Resolves with why his animations can't be
   * shown on it, or null when they can. Rejects when nothing loads, the last
   * one kept. */
  load(): Promise<string | null> {
    const next = async (): Promise<string | null> => {
      if (this.closed) return null;
      const { model } = await wear(this.from);
      if (this.closed) {
        model.dispose();
        return null;
      }
      this.drop();
      // A reel's time at what he does starts again with what he has on.
      if (this.reeling) this.reeling.t = 0;
      this.actor = model;
      this.span = model.bounds();
      dress(model, this.theme, this.motion);
      if (this.pose) model.strike(this.pose.pose);
      this.stand.add(model.vrm.scene);
      // Ready to go before he is first drawn. A model with a material the
      // twins can't be made for doesn't vanish.
      const dissolve = new Dissolve(model.vrm.scene, isGlyph);
      dissolve.glow(this.accent());
      try {
        dissolve.compile(this.renderer, this.scene, this.camera);
        this.dissolve = dissolve;
      } catch (e) {
        dissolve.dispose();
        console.warn("Settings › Model: he can't vanish in this model:", e);
      }
      this.fresh = true;
      this.stir();
      try {
        this.clips = await this.read(model.vrm);
      } catch (e) {
        return e instanceof Error ? e.message : String(e);
      }
      this.act();
      if (this.reeling) this.reeling.from = model.rounds;
      return null;
    };
    const loaded = this.loading.then(next, next);
    this.loading = loaded;
    return loaded;
  }

  wear(theme: WornTheme, motion: number): void {
    this.theme = theme;
    this.motion = motion;
    if (this.actor) dress(this.actor, theme, motion);
    this.wisps.wear(theme);
    this.burst.wear(theme);
    this.dissolve?.glow(this.accent());
    this.stir();
  }

  /** The theme's accent (none heard yet: his own). */
  private accent(): string {
    return this.theme ? tintFor(this.theme).accent : ACCENT.brand;
  }

  strike(pose: NamedPose): void {
    this.pose = pose;
    this.vanishing = 0;
    this.actor?.strike(pose.pose);
    this.act();
    this.turntable.room(pose.tall ?? 1);
    this.struck = true;
    this.stir();
  }

  /** Have him go through `list`, one after another, from the first again
   * after the last: each once round (a vanish for a round of it; one he
   * can't do, or a pose, REEL_S), turning `spin` degrees a second. null
   * leaves off, as he is. */
  reel(list: readonly NamedPose[] | null, spin = 0): void {
    if (list === null) {
      this.reeling = null;
      return;
    }
    if (list.length === 0) return;
    this.reeling = { list, at: 0, t: 0, from: 0, spin, rest: 0 };
    this.next(0);
  }

  /** A hand turned him: a reel's turning rests REST_S. */
  handled(): void {
    if (this.reeling) this.reeling.rest = REST_S;
    this.stir();
  }

  /** The reel's `at`, from its start. */
  private next(at: number): void {
    const reel = this.reeling;
    if (!reel) return;
    reel.at = at;
    reel.t = 0;
    this.strike(reel.list[at]);
    reel.from = this.actor?.rounds ?? 0;
  }

  /** The reel on by `dt`, as his animations have gone round `rounds` times:
   * before his vanishing is, so a vanish ends as its round would begin
   * again, never going for a frame first. */
  private roll(dt: number, rounds: number): void {
    const reel = this.reeling;
    if (!reel) return;
    reel.t += dt;
    const now = reel.list[reel.at];
    const done = now.act && this.clips ? rounds > reel.from : now.vanish && this.dissolve ? this.vanishing + dt >= VANISH.round : reel.t >= REEL_S;
    if (done) this.next((reel.at + 1) % reel.list.length);
  }

  /** Have him do what was chosen, again and again, or leave off. At any
   * motion: it was asked for here. */
  private act(): void {
    const act = this.pose?.act;
    if (this.clips) this.actor?.play(act ? { clip: this.clips[act], ...ACTS[act], loop: true } : null);
    this.stir();
  }

  /** The stage is this many CSS pixels now. */
  resize(width: number, height: number): void {
    const [w, h] = [Math.max(1, width), Math.max(1, height)];
    this.high = h;
    this.renderer.setPixelRatio(pixelRatio());
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    // Sizing the canvas clears it, and the next frame is a timer away.
    if (this.actor) this.draw();
    this.stir();
  }

  /** Whether any of him is in view. */
  see(on: boolean): void {
    this.seen = on;
    if (on) this.stir();
    else this.loop.stop();
  }

  /** Whether anyone is looking, as far as can be told: not, he is drawn
   * only until he is where he was put. */
  attend(on: boolean): void {
    this.attended = on;
    if (on) this.stir();
    else this.left = 0;
  }

  /** He was touched, or changed: he moves for a while. */
  stir(): void {
    this.left = this.attended ? STIRS_S : 0;
    if (this.seen && this.actor) this.loop.start();
  }

  close(): void {
    this.closed = true;
    this.loop.stop();
    this.drop();
    this.wisps.dispose();
    this.burst.dispose();
    this.renderer.dispose();
    // Chromium keeps only so many contexts, and frees one when it likes.
    this.renderer.forceContextLoss();
  }

  private drop(): void {
    if (!this.actor) return;
    this.stand.remove(this.actor.vrm.scene);
    this.dissolve?.dispose();
    this.dissolve = null;
    this.actor.dispose();
    this.actor = null;
    this.clips = null;
    this.rounds = 0;
  }

  private tick(dt: number): void {
    const { actor, turntable } = this;
    if (!actor) return;
    const reel = this.reeling;
    if (reel && reel.rest > 0) reel.rest = Math.max(0, reel.rest - dt);
    else if (reel) turntable.turn(reel.spin * dt);
    // With no motion nothing eases, and nothing of his is thrown by it.
    const jumps = this.fresh || (this.motion === 0 && (this.struck || !turntable.still));
    turntable.step(this.motion === 0 ? Infinity : dt);
    this.struck = this.fresh = false;
    this.stand.rotation.y = turntable.at.yaw * RAD;
    this.face.set(this.clips ? (this.pose?.mood ?? null) : null);
    this.face.tick(dt * 1000);
    actor.setFace(this.face.faces());
    actor.update(dt);
    this.roll(dt, actor.rounds);
    const ratio = window.devicePixelRatio || 1;
    const eye = { camera: this.camera, widthPx: this.high * this.camera.aspect * ratio, heightPx: this.high * ratio };
    this.vanish(dt);
    if (this.dissolve?.takeBurst()) this.burst.rise(actor.burstFrom());
    this.burst.tick(dt, eye);
    this.wisps.tick(dt, { from: actor.wispsFrom(), motion: this.motion, ...eye });
    if (jumps) actor.settle();
    this.draw();
    this.left -= dt;
    const round = actor.rounds !== this.rounds;
    this.rounds = actor.rounds;
    // Never on his way somewhere, half way through what he does or to a mood,
    // with his eyes shut, with his wisps on their way out or bursting, or any
    // of him gone.
    if (this.left <= 0 && turntable.still && (round || !actor.playing) && !this.face.easing && !actor.blinking && !this.wisps.fading && !this.burst.shown && (this.dissolve?.whole ?? true)) this.loop.stop();
  }

  /** Go and come back, over and over, while that was chosen; else come
   * back. In patches at rich motion, else fading: as on the desktop, but at
   * any motion, since it was asked for here. Back at once with no motion,
   * where coming back wasn't asked for. */
  private vanish(dt: number): void {
    const dissolve = this.dissolve;
    if (!dissolve) return;
    const way = this.motion >= MOTION_LEVELS.rich ? "dissolve" : "fade";
    if (this.pose?.vanish) {
      this.vanishing = (this.vanishing + dt) % VANISH.round;
      if (this.vanishing < VANISH.back) dissolve.out(way);
      else dissolve.back(way);
    } else dissolve.follow(false, this.motion);
    dissolve.tick(dt);
  }

  private draw(): void {
    const { bottom, top } = this.span;
    const { zoom, rise, tall } = this.turntable.at;
    const all = frameSpan(bottom, bottom + (top - bottom) * tall, FOV, MARGIN);
    const half = all.distance * Math.tan((FOV * RAD) / 2);
    const y = all.centerY + (rise * 2 - 1) * (half - half / zoom);
    this.camera.position.set(0, y, all.distance / zoom);
    this.camera.lookAt(0, y, 0);
    this.renderer.render(this.scene, this.camera);
  }
}

/** The model that is there now, read as his own page does
 * (src/avatar/main.ts), but through a command of Settings' and the tour
 * panel's: looking isn't wearing. It is what he wears unless the file has
 * changed since he loaded it, which Settings says. */
export const HIS_MODEL: Sources<VrmActor> = {
  owners: () => invoke<ArrayBuffer>(MODEL_BYTES),
  shipped,
  load: loadAs,
};

/** Him, on `canvas`, turned as `turned` has him if there is one. Throws where
 * there is no WebGL. */
export function openFigure(canvas: HTMLCanvasElement, turned?: Turntable): Figure {
  const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: "low-power" });
  renderer.setClearColor(0x000000, 0);
  const figure = new Figure(renderer, HIS_MODEL, undefined, undefined, turned);
  // A GPU reset takes the picture with it.
  canvas.addEventListener("webglcontextrestored", () => figure.stir());
  return figure;
}
