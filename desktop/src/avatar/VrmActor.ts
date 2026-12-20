/**
 * Fritz's body: a VRM loaded with @pixiv/three-vrm, posed and kept alive with
 * a procedural idle — breathing, a slow sway, a blink every few seconds — and
 * looking where he is told (`setLook`, from the cursor): his eyes through
 * three-vrm's look-at, his head turning a share of the way. `setPhase` is the
 * turn's: thinking, he glances up and away and tilts his head. His mouth
 * opens as his voice says (`setMouth`, lipSync.ts, PR 10), through the
 * model's `aa`, and his face shows his mood (`setFace`, face.ts, PR 11)
 * through its expressions, each looked for by name.
 *
 * At rich motion his coat's tails drift too, and he says where his wisps
 * rise from (`wispsFrom`, wisps.ts), and a burst of them (`burstFrom`,
 * burst.ts).
 *
 * He plays clips too (`play`, clips.ts). His breathing, his sway and his
 * gaze are laid over whatever a clip does with him, in each bone's own
 * frame, so each tick takes the last one's off, lets the clips turn his
 * bones, and lays on this one's (`update`).
 *
 * Poses go through three-vrm's normalized humanoid. That rig is built from
 * the bones as the file has them, before `VRMUtils.rotateVRM0` turns a VRM
 * 0.x model round to face +Z: a 0.x rig keeps the -Z frame it was authored
 * in, which is the 1.0 frame turned half round about Y. That turn negates
 * rotations about X and Z (and leaves Y alone), so every X and Z angle below
 * is multiplied by `k`, -1 for a 0.x model (three-vrm's own retargeting
 * examples do the same).
 */
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { VRMExpressionMaterialColorBind, VRMHumanBoneName, VRMLoaderPlugin, VRMUtils, type VRM, type VRMSpringBoneJoint } from "@pixiv/three-vrm";
import { MOTION_LEVELS } from "../divora/theme";
import { Clips, type Play } from "./clips";
import { AHEAD, EYE_TAU, HEAD_SHARE_PITCH, HEAD_SHARE_YAW, HEAD_TAU, approach, type Gaze } from "./look";
import { restBands, toView, type Band, type HitRect } from "./hitShape";
import { FPS } from "./pace";
import type { Phase } from "./state";
import type { FaceFor, FaceNow } from "./face";

const RAD = Math.PI / 180;
const ANGLES = new THREE.Euler();
const TURN = new THREE.Quaternion();
/** Where a gaze starts in a model whose file gives the head bone itself, or
 * nothing to look with: this far above that bone, in metres. */
const EYES_ABOVE_HEAD = 0.07;

/** Breaths a minute at rest. */
const BREATHS_PER_MINUTE = 14;
/** Seconds between blinks, drawn uniformly. */
const BLINK_GAP: readonly [number, number] = [2, 6];
/** Seconds a blink takes to close, then to open. */
const BLINK_CLOSE = 0.06;
const BLINK_OPEN = 0.1;

/** Starting to think, he glances up and away (degrees, as `setLook`), for
 * this many seconds, then back to what he was looking at. */
export const GLANCE: Gaze = Object.freeze({ yaw: -14, pitch: 12 });
export const GLANCE_S = 1.2;
/** While he thinks, his head tilts this far (degrees), easing in and out. */
export const THINK_TILT_DEG = 4;
const TILT_TAU = 0.3;
/** His head is where it was going once this near (degrees): the rest of the
 * way moves nothing on the page by a fifth of a pixel a frame. */
export const SETTLED_DEG = 1;

/** How a model's arms hang: turns from the T-pose the file is stored in,
 * in radians. */
export interface Arms {
  /** The upper arm's: down, then back. */
  down: number;
  back: number;
  /** The forearm's: further in to his side, then forward at the elbow. */
  bend: number;
  crook: number;
}

/** How he holds himself: each bone's turns from the T-pose, in radians, as a
 * VRM 1.0 rig has them. A bone it leaves out hangs as he stands. The bones
 * his breathing and his gaze turn are theirs, so none of them is here; and
 * his hips' turn about Y is his sway's, whatever a pose says. */
export type Pose = Readonly<Partial<Record<
  Exclude<VRMHumanBoneName, "chest" | "upperChest" | "leftShoulder" | "rightShoulder" | "head">,
  readonly [x: number, y: number, z: number]
>>>;

/** Seconds he takes to most of the way into a pose. */
export const POSE_TAU = 0.18;

/** Any model's: a little out from its sides, to clear whatever it wears. */
export const ARMS: Arms = Object.freeze({ down: 1.22, back: 0, bend: 0.12, crook: 0 });
/** His own body's: where his proportion table hangs them, which his coat
 * was cut round (desktop/model/design; fritzModel.test.ts holds them to
 * it). */
export const HIS_ARMS: Arms = Object.freeze({ down: 1.4825, back: 0.0457, bend: 0.029, crook: 0.1554 });

/** How far each joint of his fingers is bent as he stands, in radians, from
 * the knuckle out: a VRM is stored with them straight, which nobody's hand
 * is. His thumbs hang as they are. */
export const FINGER_CURL = Object.freeze({ Proximal: 10 * RAD, Intermediate: 15 * RAD, Distal: 10 * RAD });

/** How far the pull on his coat's tails wanders from straight down, in
 * degrees, at rich motion; and in how many seconds it goes to and fro, back
 * to front and side to side. */
export const DRIFT_DEG = 6;
export const DRIFT_S: readonly [number, number] = [37, 23];
/** A spring of his coat's tails, by its bone's name. */
const TAIL = /^(left|right)Tail\d$/;
/** Where his wisps rise from: a little up each forearm from the wrist (as a
 * share of the way from the elbow), and the end of each of his tails; each
 * so many metres further out from his middle, so that he doesn't hide them. */
const CUFF = 0.88;
const OUT = { cuff: 0.035, hem: 0.12 };
const HEM = ["leftTailEnd", "rightTailEnd"] as const;
/** Where a burst of his wisps rises from, besides where they rise at rest:
 * across him, from his head to his knees. */
const ACROSS = ["head", "upperChest", "hips", "leftHand", "rightHand", "leftLowerLeg", "rightLowerLeg"] as const;

/** The bones his breathing, his sway and his gaze turn. */
const LAID_ON = ["hips", "chest", "upperChest", "leftShoulder", "rightShoulder", "head"] as const;

/** How far `setTint` moves an outline from the model's own colour toward the
 * theme's: a lean, not a repaint. */
export const OUTLINE_MIX = 0.35;

/** The rim's falloff the tint gives a model whose own rim is off: VRM 1.0's
 * default, a light at the silhouette. A VRoid 0.x export leaves its rim black
 * with a falloff of 1, which would spread the accent over half his body. */
export const RIM_FRESNEL = 5;

/** What his own body's build names the material of each layer of his face.
 * They are authored to glow in grey, and take the theme's accent; whatever
 * else glows on a model of the owner's keeps its own colour. */
const GLYPH = /^Glyph/;
/** Whether `m` is a material of his glyphs: his face's, and those of what
 * he works with and his second hands (fritz_props.py), which glow as they
 * do. The dissolve draws them in, rather than cutting them. */
export const isGlyph = (m: THREE.Material): boolean => GLYPH.test(m.name);
/** His bow tie's pulse for how open a mouth would be: a voice's level raised
 * to this. Most of what he says would open a mouth only a quarter, which is
 * a mouth's whole shape but a hair's breadth on a bow tie. */
const PULSE = 0.6;

/** An MToon material (three-vrm's), as far as the tint and the motion reach
 * into it. */
interface Toon {
  isMToonMaterial: true;
  name: string;
  emissive: THREE.Color;
  outlineColorFactor: THREE.Color;
  parametricRimColorFactor: THREE.Color;
  parametricRimFresnelPowerFactor: number;
  parametricRimLiftFactor: number;
  uvAnimationScrollXSpeedFactor: number;
  uvAnimationScrollYSpeedFactor: number;
  uvAnimationRotationSpeedFactor: number;
}

/** How fast an MToon material's pictures move, as the file has it. */
const PICTURE_SPEEDS = [
  "uvAnimationScrollXSpeedFactor", "uvAnimationScrollYSpeedFactor", "uvAnimationRotationSpeedFactor",
] as const;

/** What the model's file says, kept so every tint starts from it. */
interface Authored {
  outline: THREE.Color;
  rim: THREE.Color;
  fresnel: number;
  lift: number;
}

function isToon(m: unknown): m is Toon {
  return (m as Partial<Toon> | null)?.isMToonMaterial === true;
}

export class VrmActor {
  private t = 0;
  private nextBlink: number;
  private blinkAt = -1;
  /** The sign of X and Z rotations: -1 for a VRM 0.x rig (see above). */
  private readonly k: number;
  /** Where he has been told to look, and where his eyes and head are now
   * on the way there. */
  private aim: Gaze = AHEAD;
  private eyes: Gaze = { ...AHEAD };
  private headTurn: Gaze = { ...AHEAD };
  /** The point three-vrm's look-at turns the eyes to: a metre out from his
   * head, in the direction of `eyes`. It is told the whole gaze; it works
   * out the eyes' part from where the head already points. */
  readonly lookTarget = new THREE.Object3D();
  /** The theme's motion factor (theme.ts): 1 is everything; 0 stills his
   * sway, glance and tilt and holds his gaze ahead (the blink, the
   * breathing, his mouth and his face still move). */
  private motion = 1;
  /** The turn's phase, the glance's seconds left, and the head's tilt now
   * (degrees). */
  private phase: Phase = "idle";
  /** How open his mouth is, 0 to 1 (`setMouth`). */
  private mouth = 0;
  private murmur = 0;
  /** His face (`setFace`): each expression's names and weight, and which
   * of the names the model has, looked for once a list. */
  private face: readonly FaceFor[] = [];
  private readonly faceNames = new Map<string, string | null>();
  private glance = 0;
  private tilt = 0;
  /** How far his head still has to turn or tilt, in degrees. */
  private toGo = 0;
  private readonly clips: Clips;
  /** How each bone in LAID_ON is turned without what is laid on it. */
  private readonly bases = new Map<THREE.Object3D, THREE.Quaternion>();
  /** How each bone hangs as he stands. */
  private readonly standing = new Map<THREE.Object3D, THREE.Vector3>();
  /** The bones `strike` has moved: each one's angles now, and where they are
   * going. Kept here, since a bone a clip has turned reads back as other
   * angles for the same turn, once it is more than 90 degrees about Y. */
  private readonly posed = new Map<THREE.Object3D, { now: THREE.Vector3; to: THREE.Vector3 }>();
  /** How tall he is, standing at rest, whatever a clip does with him. */
  private readonly extent: Readonly<{ bottom: number; top: number }>;
  /** How far the top of the model (his hair) is over his head bone, in
   * metres, standing at rest. */
  readonly crownAboveHead: number;
  /** His shape standing at rest, in world metres (hitShape.ts): measured
   * once, from his own vertices. */
  private readonly rest: Band[];
  /** Each material's picture that moves by itself (his rings of glyphs turn),
   * with its own speed, which `setMotion` takes a share of. */
  private readonly moving: { m: Toon; speed: (typeof PICTURE_SPEEDS)[number]; own: number }[] = [];
  /** Each MToon material's own outline and rim, as the file has them:
   * every tint starts from these, so tints never compound. */
  private readonly authored = new WeakMap<Toon, Authored>();
  /** Each layer of his face, with its own glow as the file has it. */
  private readonly glyphs = new Map<Toon, { glow: THREE.Color; rim: THREE.Color }>();
  /** The tint now, and the colours an expression owns: three-vrm puts those
   * back to the file's every frame (its colour binds), so the tint is laid on
   * them again after each update. */
  private tint: { toward: THREE.Color; glow: THREE.Color; accent: THREE.Color } | null = null;
  private boundRim = new Set<Toon>();
  private boundOutline = new Set<Toon>();
  private boundGlyphs = new Set<Toon>();
  /** The springs of his tails, each with its pull as the file has it. */
  private readonly drifting: { joint: VRMSpringBoneJoint; made: THREE.Vector3 }[] = [];
  /** Their pull isn't as made. */
  private drifted = false;
  /** What his wisps rise from: each forearm, and his hem's two ends. None on
   * a model without tails. */
  private readonly cuffs: [THREE.Object3D, THREE.Object3D][] = [];
  private readonly hem: THREE.Object3D[] = [];
  private readonly across: THREE.Object3D[] = [];
  private readonly hips: THREE.Object3D | null;

  private constructor(
    readonly vrm: VRM,
    private readonly random: () => number,
    arms: Arms,
  ) {
    this.k = vrm.meta?.metaVersion === "0" ? -1 : 1;
    this.nextBlink = this.gap();
    this.restPose(arms);
    this.clips = new Clips(vrm.scene);
    for (const name of Object.values(VRMHumanBoneName)) {
      const bone = this.bone(name);
      if (bone) this.standing.set(bone, new THREE.Vector3().setFromEuler(bone.rotation));
    }
    for (const name of LAID_ON) {
      const bone = this.bone(name);
      if (bone) this.bases.set(bone, bone.quaternion.clone());
    }
    if (vrm.lookAt) {
      vrm.lookAt.target = this.lookTarget;
      vrm.lookAt.autoUpdate = true;
      // The add-on writes nothing but zeros for a maker who set none: he
      // would look from his neck.
      const from = vrm.lookAt.offsetFromHeadBone;
      if (from.lengthSq() === 0) from.y = EYES_ABOVE_HEAD;
    }
    // Pose the bones now, so bounds() frames him standing, not in T-pose.
    vrm.humanoid?.update();
    this.placeLookTarget();
    vrm.scene.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(vrm.scene);
    this.extent = { bottom: box.min.y, top: box.max.y };
    const head = vrm.humanoid?.getRawBoneNode("head");
    this.crownAboveHead = head ? box.max.y - head.getWorldPosition(new THREE.Vector3()).y : 0;
    this.rest = restBands(vrm.scene, this.bounds());
    for (const joint of vrm.springBoneManager?.joints ?? []) {
      if (TAIL.test(joint.bone.name)) this.drifting.push({ joint, made: joint.settings.gravityDir.clone() });
    }
    this.hips = vrm.humanoid?.getRawBoneNode("hips") ?? null;
    const ends = HEM.map((name) => vrm.scene.getObjectByName(name));
    if (ends.every((end) => end !== undefined)) {
      this.hem.push(...(ends as THREE.Object3D[]));
      for (const side of ["left", "right"] as const) {
        const [elbow, wrist] = [vrm.humanoid?.getRawBoneNode(`${side}LowerArm`), vrm.humanoid?.getRawBoneNode(`${side}Hand`)];
        if (elbow && wrist) this.cuffs.push([elbow, wrist]);
      }
      for (const name of ACROSS) {
        const bone = vrm.humanoid?.getRawBoneNode(name);
        if (bone) this.across.push(bone);
      }
    }
    this.toons = VrmActor.toonsOf(vrm.scene);
    for (const m of this.toons) {
      for (const speed of PICTURE_SPEEDS) if (m[speed] !== 0) this.moving.push({ m, speed, own: m[speed] });
      if (GLYPH.test(m.name)) this.glyphs.set(m, { glow: m.emissive.clone(), rim: m.parametricRimColorFactor.clone() });
    }
  }

  /** His MToon materials, outlines included, as he was put on: not
   * whatever he wears for a while (the dissolve's twins), which share their
   * settings. */
  private readonly toons: Set<Toon>;

  private static toonsOf(scene: THREE.Object3D): Set<Toon> {
    const found = new Set<Toon>();
    scene.traverse((o) => {
      const material = (o as THREE.Mesh).material as THREE.Material | THREE.Material[] | undefined;
      for (const m of material ? [material].flat() : []) if (isToon(m)) found.add(m);
    });
    return found;
  }

  /** Parse a .vrm (glTF binary), its arms to hang as `arms` says. Throws
   * when the file isn't a VRM. */
  static async load(data: ArrayBuffer, random: () => number = Math.random, arms: Arms = ARMS): Promise<VrmActor> {
    const loader = new GLTFLoader();
    loader.register((parser) => new VRMLoaderPlugin(parser));
    const gltf = await loader.parseAsync(data, "");
    const vrm = gltf.userData.vrm as VRM | undefined;
    if (!vrm) throw new Error("That file has no VRM in it.");
    VRMUtils.removeUnnecessaryVertices(gltf.scene);
    VRMUtils.combineSkeletons(gltf.scene);
    VRMUtils.rotateVRM0(vrm);
    // three-vrm takes where each spring starts as it parses, before a 0.x
    // model is turned round: its springs started behind it and whipped
    // through it (135° in the first quarter second). Taken again here, from
    // where it stands; a 1.0 model's are unchanged.
    vrm.scene.updateMatrixWorld(true);
    vrm.springBoneManager?.setInitState();
    // Skinned meshes keep their bind-pose bounds; posed limbs would be culled.
    vrm.scene.traverse((o) => {
      o.frustumCulled = false;
    });
    return new VrmActor(vrm, random, arms);
  }

  /** The model's vertical extent in world units, feet to crown, standing at
   * rest. */
  bounds(): Readonly<{ bottom: number; top: number }> {
    return this.extent;
  }

  /** Where his body is on a page `width` × `height` CSS pixels big, seen by
   * `camera`: his shape at rest as a few boxes, padded for his idle's sway
   * (hitShape.ts). The speech bubble over his head is no part of it. */
  hitRects(camera: THREE.Camera, width: number, height: number): HitRect[] {
    // The camera may have been moved since it last drew.
    camera.updateMatrixWorld(true);
    return toView(this.rest, camera, { width, height });
  }

  /** Play a clip (made for his normalized bones), from the next `update` on;
   * one that is playing eases out as it eases in. Null: ease back to his
   * idle. */
  play(clip: Play | null): void {
    this.clips.ask(clip);
  }

  /** How many times a clip that loops has gone round (`Clips.rounds`). */
  get rounds(): number {
    return this.clips.rounds;
  }

  /** Whether he is playing a clip, or easing back from one. */
  get playing(): boolean {
    return this.clips.busy;
  }

  /** Whether he moves by more than his idle: a clip, or his head on its way
   * somewhere. Either swings his coat or his hair. (His eyes are there in a
   * blink's time, and turn his head too if they go far.) */
  get stirring(): boolean {
    return this.playing || this.toGo > SETTLED_DEG;
  }

  /** Give back what he holds. He isn't drawn again. */
  dispose(): void {
    this.clips.dispose();
    VRMUtils.deepDispose(this.vrm.scene);
  }

  /** Advance him by `dt` seconds, a frame's: by as many steps as he would
   * have taken at FPS. three-vrm slows a spring by the step, whatever its
   * length, so drawn half as often in single steps his coat would swing
   * otherwise. */
  update(dt: number): void {
    const steps = Math.max(1, Math.round(dt * FPS));
    for (let i = 0; i < steps; i++) this.step(dt / steps);
    this.retint();
  }

  private step(dt: number): void {
    this.t += dt;
    // What the last tick laid on comes off before the clips turn his bones:
    // three writes a bone only when its clip moved it, and one held still
    // would gather another breath every frame.
    for (const [bone, base] of this.bases) bone.quaternion.copy(base);
    this.hold(dt);
    this.clips.tick(dt);
    for (const [bone, base] of this.bases) base.copy(bone.quaternion);
    this.look(dt, this.breathe());
    this.blink(dt);
    // After the blink, before the expressions are applied. A model without
    // an `aa` (or without expressions) shows nothing of it, nor a mood it
    // has no expression for.
    const em = this.vrm.expressionManager;
    em?.setValue("aa", this.glyphic ? Math.max(this.mouth ** PULSE, this.motion > 0 ? this.murmur : 0) : this.mouth);
    if (em) {
      for (const f of this.face) {
        const name = this.expressionFor(f.names);
        if (name !== null) em.setValue(name, f.weight);
      }
    }
    this.drift();
    this.vrm.update(dt);
  }

  /** At rich motion the pull on his coat's tails wanders a few degrees from
   * where it was made, slowly, so that they seem to breathe; at any other
   * they hang as they were made. */
  private drift(): void {
    const on = this.motion >= MOTION_LEVELS.rich;
    if (!on && !this.drifted) return;
    this.drifted = on;
    const wave = (s: number) => (on ? DRIFT_DEG * RAD * Math.sin((2 * Math.PI * this.t) / s) : 0);
    TURN.setFromEuler(ANGLES.set(wave(DRIFT_S[0]), 0, wave(DRIFT_S[1])));
    for (const { joint, made } of this.drifting) joint.settings.gravityDir.copy(made).applyQuaternion(TURN);
  }

  /** Where his wisps rise from now, in world metres: beside his cuffs, then
   * beside his hem's two ends. None on a model with no tails. */
  wispsFrom(): THREE.Vector3[] {
    const at = (o: THREE.Object3D) => o.getWorldPosition(new THREE.Vector3());
    const middle = this.hips ? at(this.hips) : new THREE.Vector3();
    const out = (by: number) => (p: THREE.Vector3) => p.add(p.clone().sub(middle).setY(0).normalize().multiplyScalar(by));
    return [...this.cuffs.map(([elbow, wrist]) => out(OUT.cuff)(at(elbow).lerp(at(wrist), CUFF))), ...this.hem.map(at).map(out(OUT.hem))];
  }

  /** Where a burst of his wisps rises from now, in world metres: across him,
   * his head to his knees, then where they rise at rest. None on a model
   * with no tails, as with those. */
  burstFrom(): THREE.Vector3[] {
    if (this.hem.length === 0) return [];
    return [...this.across.map((o) => o.getWorldPosition(new THREE.Vector3())), ...this.wispsFrom()];
  }

  /** Lay the tint again on what three-vrm has just put back. His glyphs'
   * glow is multiplied, so a mood's brighter or dimmer grey shows through. */
  private retint(): void {
    if (!this.tint) return;
    for (const m of this.boundRim) m.parametricRimColorFactor.add(this.tint.glow);
    for (const m of this.boundOutline) m.outlineColorFactor.lerp(this.tint.toward, OUTLINE_MIX);
    for (const m of this.boundGlyphs) m.emissive.multiply(this.tint.accent);
  }

  /** Hold himself so from here on (null: standing). He eases into it over
   * the next frames, or is there at the next one with no motion. */
  strike(pose: Pose | null): void {
    for (const [bone, p] of this.posed) p.to.copy(this.standing.get(bone)!);
    for (const [name, [x, y, z]] of Object.entries(pose ?? {})) {
      const bone = this.bone(name as VRMHumanBoneName);
      if (!bone) continue;
      const now = this.posed.get(bone)?.now ?? this.standing.get(bone)!.clone();
      this.posed.set(bone, { now, to: new THREE.Vector3(x * this.k, name === "hips" ? 0 : y, z * this.k) });
    }
  }

  /** Ease into the pose struck. A bone that a clip turns stays as it was
   * when the clip began, which is where the clip hands it back. */
  private hold(dt: number): void {
    const step = this.motion === 0 && dt > 0 ? Infinity : dt;
    for (const [bone, { now, to }] of this.posed) {
      if (this.clips.turns(bone)) continue;
      now.set(approach(now.x, to.x, step, POSE_TAU), approach(now.y, to.y, step, POSE_TAU), approach(now.z, to.z, step, POSE_TAU));
      bone.rotation.setFromVector3(now);
    }
  }

  /** Whether his eyes are on their way shut or open again. */
  get blinking(): boolean {
    return this.blinkAt >= 0;
  }

  /** Whether he is, or will be before another `seconds` are out (the wait
   * for the next is over until this one is). */
  blinksWithin(seconds: number): boolean {
    return this.nextBlink <= seconds;
  }

  /** Let his hair and his coat hang as they were made to, still: after a
   * jump, which would otherwise throw them. */
  settle(): void {
    this.vrm.springBoneManager?.reset();
  }

  /** Look this way (degrees; right and up positive, as the page sees it).
   * He eases there over the next frames. */
  setLook(g: Gaze): void {
    this.aim = { yaw: g.yaw, pitch: g.pitch };
  }

  /** Where he looks now, on the way to the last `setLook`. */
  get gaze(): Gaze {
    return { ...this.eyes };
  }

  /** Where the turn is. Thinking starts a glance up and away (GLANCE, for
   * GLANCE_S) and tilts his head while it lasts. The others are
   * kept, and pose nothing here: he listens by a clip (acts.ts). */
  setPhase(p: Phase): void {
    if (p === this.phase) return;
    if (p === "thinking") this.glance = GLANCE_S;
    this.phase = p;
  }

  get currentPhase(): Phase {
    return this.phase;
  }

  /** Whether his face is made of glyphs, and not a human one. */
  private get glyphic(): boolean {
    return this.glyphs.size > 0;
  }

  /** How open his mouth is, 0 shut to 1 wide (his voice's level): applied at
   * the next `update`, whatever the motion. */
  setMouth(open: number): void {
    this.mouth = Number.isFinite(open) ? Math.min(1, Math.max(0, open)) : 0;
  }

  get mouthOpen(): number {
    return this.mouth;
  }

  /** The beat of words that come in with no voice (lipSync.ts's Murmur), 0
   * to 1: his bow tie keeps it, unless there is to be no motion. A mouth
   * doesn't: it would be seen to speak and not be heard. */
  setMurmur(beat: number): void {
    this.murmur = Number.isFinite(beat) ? Math.min(1, Math.max(0, beat)) : 0;
  }

  /** His face: each expression at its weight (0 to 1), or at how much of it
   * is `shown` if his face is made of glyphs; applied at the next `update`,
   * whatever the motion. An expression is the first of its names the model
   * has; one it has none of is left out. */
  setFace(faces: readonly (FaceFor | FaceNow)[]): void {
    this.face = faces.map((f) => {
      const weight = this.glyphic && "shown" in f ? f.shown : f.weight;
      return { names: f.names, weight: Number.isFinite(weight) ? Math.min(1, Math.max(0, weight)) : 0 };
    });
  }

  /** An expression's weight on the model now (0 for one it hasn't). */
  expressionValue(name: string): number {
    return this.vrm.expressionManager?.getValue(name) ?? 0;
  }

  /** The first of `names` the model has an expression for, or null. */
  private expressionFor(names: readonly string[]): string | null {
    const key = names.join("\n");
    let name = this.faceNames.get(key);
    if (name === undefined) {
      const em = this.vrm.expressionManager;
      name = names.find((n) => em?.getExpression(n) != null) ?? null;
      this.faceNames.set(key, name);
    }
    return name;
  }

  /** The theme's motion factor (0 to 1): it scales his sway and how fast his
   * glyphs turn (any picture that moves by itself), and at 0 he
   * looks ahead whatever `setLook` says, with no glance or tilt (plan 14:
   * with no motion, only the blink and the breathing move; the owner's calls
   * since keep his mouth moving as he speaks, PR 10, and his face showing his
   * mood, PR 11). None of those is ever scaled. */
  setMotion(factor: number): void {
    this.motion = Math.min(1, Math.max(0, factor));
    for (const { m, speed, own } of this.moving) m[speed] = own * this.motion;
  }

  /** Lean his MToon outlines toward `outline`, and light him in `accent`
   * (both sRGB hex): `rimStrength` of it is added to his rim light, and his
   * glyphs glow in it. Always from the model's own colours, so a second tint
   * replaces the first. Where the model's own rim is off (black), its
   * falloff shows nothing, so the tint gives it a rim's (RIM_FRESNEL, no
   * lift); a rim the model lights itself keeps its shape. Other materials
   * are left alone. It shows at once, mood and all: the page draws him
   * straight after it. */
  setTint(outline: string, accent: string, rimStrength: number): void {
    // Whatever an expression is showing comes off first, so that what is
    // read below is the model's own; `update` puts it back.
    for (const e of this.vrm.expressionManager?.expressions ?? []) e.clearAppliedWeight();
    const toward = new THREE.Color(outline);
    const glow = new THREE.Color(accent).multiplyScalar(rimStrength);
    this.tint = { toward, glow, accent: new THREE.Color(accent) };
    for (const m of this.toons) {
      const glyph = this.glyphs.get(m);
      if (glyph) {
        // No rim light but their own, which only his second hands have: the
        // rest are flat, so seen from the side it would lie over the whole
        // of them.
        m.emissive.copy(glyph.glow).multiply(this.tint.accent);
        m.parametricRimColorFactor.copy(glyph.rim).multiply(this.tint.accent);
        continue;
      }
      let own = this.authored.get(m);
      if (!own) {
        own = {
          outline: m.outlineColorFactor.clone(),
          rim: m.parametricRimColorFactor.clone(),
          fresnel: m.parametricRimFresnelPowerFactor,
          lift: m.parametricRimLiftFactor,
        };
        this.authored.set(m, own);
      }
      m.outlineColorFactor.copy(own.outline).lerp(toward, OUTLINE_MIX);
      m.parametricRimColorFactor.copy(own.rim).add(glow);
      const off = own.rim.r === 0 && own.rim.g === 0 && own.rim.b === 0;
      m.parametricRimFresnelPowerFactor = off ? Math.max(own.fresnel, RIM_FRESNEL) : own.fresnel;
      m.parametricRimLiftFactor = off ? 0 : own.lift;
    }
    // The colours an expression owns, looked for now (not at load), so an
    // expression registered since is seen.
    this.boundRim = new Set();
    this.boundOutline = new Set();
    this.boundGlyphs = new Set();
    for (const e of this.vrm.expressionManager?.expressions ?? []) {
      for (const b of e.binds) {
        if (!(b instanceof VRMExpressionMaterialColorBind) || !isToon(b.material)) continue;
        if (this.glyphs.has(b.material)) {
          if (b.type === "emissionColor") this.boundGlyphs.add(b.material);
        } else if (b.type === "rimColor") this.boundRim.add(b.material);
        else if (b.type === "outlineColor") this.boundOutline.add(b.material);
      }
    }
    this.vrm.expressionManager?.update();
    this.retint();
  }

  /** Where his gaze starts, in the world: the point his model's file gives,
   * which turns with his head. */
  private eyesAt(head: THREE.Object3D): THREE.Vector3 {
    const at = head.getWorldPosition(new THREE.Vector3());  // which brings its matrix up to date
    if (this.vrm.lookAt) return this.vrm.lookAt.getLookAtWorldPosition(at);
    at.y += EYES_ABOVE_HEAD;
    return at;
  }

  /** Where he looks from, or the point `above` metres over his head bone,
   * on a page `width` × `height` CSS pixels big, seen by `camera`: where a
   * gaze toward the cursor starts, and what the bubble points at. */
  headScreen(camera: THREE.Camera, width: number, height: number, above?: number): { x: number; y: number } {
    const head = this.vrm.humanoid?.getRawBoneNode("head");
    if (!head) return { x: width / 2, y: height / 4 };
    const p = above === undefined ? this.eyesAt(head) : head.getWorldPosition(new THREE.Vector3());
    p.y += above ?? 0;
    p.project(camera);
    return { x: ((p.x + 1) / 2) * width, y: ((1 - p.y) / 2) * height };
  }

  /** Ease toward the aim: the eyes quickly, the head a share of the way and
   * slower, on top of the breathing's `nod`, and only as far as no clip has
   * his head. Where a clip has him look is the aim, or a glance, while it
   * lasts; with no motion, ahead is. */
  private look(dt: number, nod: number): void {
    if (dt > 0) this.glance = Math.max(0, this.glance - dt);
    const aim = this.motion === 0 ? AHEAD : this.clips.look ?? (this.glance > 0 ? GLANCE : this.aim);
    this.eyes.yaw = approach(this.eyes.yaw, aim.yaw, dt, EYE_TAU);
    this.eyes.pitch = approach(this.eyes.pitch, aim.pitch, dt, EYE_TAU);
    this.headTurn.yaw = approach(this.headTurn.yaw, aim.yaw * HEAD_SHARE_YAW, dt, HEAD_TAU);
    this.headTurn.pitch = approach(this.headTurn.pitch, aim.pitch * HEAD_SHARE_PITCH, dt, HEAD_TAU);
    // The thinking tilt, a roll about Z, eased in and out.
    const tilt = this.phase === "thinking" && this.motion > 0 ? THINK_TILT_DEG : 0;
    this.tilt = approach(this.tilt, tilt, dt, TILT_TAU);
    this.toGo = Math.max(
      Math.abs(aim.yaw * HEAD_SHARE_YAW - this.headTurn.yaw),
      Math.abs(aim.pitch * HEAD_SHARE_PITCH - this.headTurn.pitch),
      Math.abs(tilt - this.tilt),
    );
    // Facing +Z, turning about Y toward +X turns him to the page's right, in
    // either rig. About X a positive angle tips the face down in a 1.0 rig,
    // so up is negative, times k.
    const free = (1 - this.clips.head) * RAD;
    this.lay("head", nod - this.headTurn.pitch * free * this.k, this.headTurn.yaw * free, this.tilt * free * this.k);
    this.placeLookTarget();
  }

  /** A metre out from his eyes, along `eyes`, ahead of him whichever way
   * what he stands on is turned (as he is made he faces +Z, and the page's
   * right is +X). */
  private placeLookTarget(): void {
    const head = this.vrm.humanoid?.getRawBoneNode("head");
    if (!head) return;
    const origin = this.eyesAt(head);
    const yaw = this.eyes.yaw * RAD;
    const pitch = this.eyes.pitch * RAD;
    const out = this.lookTarget.position.set(
      Math.sin(yaw) * Math.cos(pitch),
      Math.sin(pitch),
      Math.cos(yaw) * Math.cos(pitch),
    );
    const on = this.vrm.scene.parent;
    if (on) out.applyQuaternion(on.getWorldQuaternion(new THREE.Quaternion()));
    out.add(origin);
    this.lookTarget.updateMatrixWorld();
  }

  /** Turn a bone by this much more, in its own frame. */
  private lay(name: (typeof LAID_ON)[number], x: number, y: number, z: number): void {
    this.bone(name)?.quaternion.multiply(TURN.setFromEuler(ANGLES.set(x, y, z)));
  }

  private bone(name: VRMHumanBoneName): THREE.Object3D | null {
    return this.vrm.humanoid?.getNormalizedBoneNode(name) ?? null;
  }

  private restPose({ down, back, bend, crook }: Arms): void {
    // The model's left arm lies along +X: turning it about Z by a negative
    // angle lowers it, and about X, once it's down, swings it back. The
    // forearm, in the upper arm's frame, comes forward about Y. The right
    // arm mirrors.
    const k = this.k;
    for (const [side, m] of [["left", -1], ["right", 1]] as const) {
      this.bone(`${side}UpperArm`)?.rotation.set(back * k, 0, down * m * k);
      this.bone(`${side}LowerArm`)?.rotation.set(0, crook * m, bend * m * k);
      // Toward the palm, which faces down in the T-pose.
      for (const finger of ["Index", "Middle", "Ring", "Little"] as const) {
        for (const [joint, curl] of Object.entries(FINGER_CURL) as [keyof typeof FINGER_CURL, number][]) {
          this.bone(`${side}${finger}${joint}`)?.rotation.set(0, 0, curl * m * k);
        }
      }
    }
  }

  /** Lay this moment's breath and sway on him; returns the nod his head has
   * of it, which his gaze is laid on with. */
  private breathe(): number {
    const k = this.k;
    const s = Math.sin((this.t * 2 * Math.PI * BREATHS_PER_MINUTE) / 60);
    this.lay("chest", -0.008 * s * k, 0, 0);
    this.lay("upperChest", -0.012 * s * k, 0, 0);
    this.lay("leftShoulder", 0, 0, 0.015 * s * k);
    this.lay("rightShoulder", 0, 0, -0.015 * s * k);
    this.lay("hips", 0, 0.02 * Math.sin(this.t * 0.31) * this.motion, 0);
    return 0.01 * Math.sin(this.t * 0.47 + 1) * k;
  }

  private blink(dt: number): void {
    // Set every frame, open or not, so that nothing else leaves them half shut.
    this.vrm.expressionManager?.setValue("blink", this.shut(dt));
  }

  /** How far shut his eyes are, `dt` on. */
  private shut(dt: number): number {
    if (this.blinkAt < 0) {
      this.nextBlink -= dt;
      if (this.nextBlink > 0) return 0;
      this.blinkAt = 0;
    }
    this.blinkAt += dt;
    const p = this.blinkAt;
    let w: number;
    if (p < BLINK_CLOSE) w = p / BLINK_CLOSE;
    else if (p < BLINK_CLOSE + BLINK_OPEN) w = 1 - (p - BLINK_CLOSE) / BLINK_OPEN;
    else {
      w = 0;
      this.blinkAt = -1;
      this.nextBlink = this.gap();
    }
    return w;
  }

  private gap(): number {
    const [lo, hi] = BLINK_GAP;
    return lo + (hi - lo) * this.random();
  }
}
