/**
 * His springs, kept (plans/18-fritz-model.md, M1): the placeholder (VRM 1.0)
 * and its VRM 0.x copy, springs and all, through a hip turn, a leg swung back
 * into the coat tails and a sideways step, 120 updates at 30 fps; every
 * spring joint's rotation at rest and at four frames, against
 * springGolden.json, written under three-vrm 3.5.5. The 1.0 rig's tails
 * strike the leg capsules and the 0.x copy's the spheres it has for them, so
 * an update of three-vrm that moves a spring, or changes how one collides,
 * fails here (M2's first commit must pass it unchanged).
 *
 * Only when a change to the springs is meant: SPRING_GOLDEN=write writes the
 * file again from this run, and says so.
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { VRMLoaderPlugin, VRMUtils, type VRM } from "@pixiv/three-vrm";
import { describe, expect, it } from "vitest";
import { asVrm0, placeholderBytes, vrm0Springs } from "./testModels";

const FILE = fileURLToPath(new URL("./springGolden.json", import.meta.url));
const DT = 1 / 30;
const UPDATES = 120;
/** Mid-turn; the leg back, and coming forward, with the tails against it;
 * mid-step: each more than 5° from rest in both rigs. */
const KEPT = [26, 44, 52, 66];
/** Where the leg holds the tails back: the colliders' doing, in both rigs. */
const STRUCK = [44, 52];
/** Each component, after aligning sign: about 1e-4°, as close as M4's idle
 * trace. The same library and the same inputs give the same numbers, so
 * this is room for rounding, not for change. */
const CLOSE = 1e-6;

/** Each kept frame's joints, and "0" at rest: bone name to its rotation,
 * [x, y, z, w], w ≥ 0. */
type Trace = Record<string, Record<string, number[]>>;

/** Parsed as the page parses it (VrmActor.load, whose springs then start
 * from where he stands), and nothing more: his own posing, which M4
 * replaces, is no part of this. */
async function parse(bytes: ArrayBuffer): Promise<VRM> {
  const loader = new GLTFLoader();
  loader.register((parser) => new VRMLoaderPlugin(parser));
  const gltf = await loader.parseAsync(bytes, "");
  const vrm = gltf.userData.vrm as VRM;
  VRMUtils.removeUnnecessaryVertices(gltf.scene);
  VRMUtils.combineSkeletons(gltf.scene);
  VRMUtils.rotateVRM0(vrm);
  vrm.scene.updateMatrixWorld(true);
  vrm.springBoneManager!.setInitState();
  return vrm;
}

/** 0 before frame `a`, 1 from `b`, smoothly between. */
function ease(n: number, a: number, b: number): number {
  const t = Math.min(1, Math.max(0, (n - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

/** Still to frame 20; his hips turned 30° by 26, sharply; his left leg swung
 * 40° back from 36 to 42 and forward again from 48 to 54, through where the
 * left tail hangs; his hips stepped 0.15 m aside from 60 to 64; held between
 * and after, for the tie and tails to swing and settle. Without `colliders`,
 * every joint's are taken away first. */
function trace(vrm: VRM, { colliders = true } = {}): Trace {
  // Back is +x on a 1.0 rig's normalized leg, and -x on a 0.x one's, which
  // faces the other way in its own space (VrmActor's k).
  const k = vrm.meta?.metaVersion === "0" ? -1 : 1;
  const hips = vrm.humanoid.getNormalizedBoneNode("hips")!;
  const leg = vrm.humanoid.getNormalizedBoneNode("leftUpperLeg")!;
  const rest = hips.position.clone();
  const joints = [...vrm.springBoneManager!.joints].sort((a, b) => a.bone.name.localeCompare(b.bone.name));
  if (!colliders) for (const j of joints) j.colliderGroups = [];
  const keep = () => Object.fromEntries(joints.map((j) => {
    const q = j.bone.quaternion.toArray() as number[];
    return [j.bone.name, q[3] < 0 ? q.map((c) => -c) : q];
  }));
  const out: Trace = { 0: keep() };
  for (let n = 1; n <= UPDATES; n++) {
    hips.rotation.y = THREE.MathUtils.degToRad(30) * ease(n, 20, 26);
    leg.rotation.x = k * THREE.MathUtils.degToRad(40) * (ease(n, 36, 42) - ease(n, 48, 54));
    hips.position.x = rest.x + 0.15 * ease(n, 60, 64);
    vrm.update(DT);
    if (KEPT.includes(n)) out[n] = keep();
  }
  return out;
}

/** The angle between two unit rotations, in degrees. */
function apart(a: number[], b: number[]): number {
  const dot = Math.abs(a.reduce((s, c, i) => s + c * b[i], 0));
  return THREE.MathUtils.radToDeg(2 * Math.acos(Math.min(1, dot)));
}

/** How far apart two rotations' components are, q and -q being one. */
function off(a: number[], b: number[]): number {
  const s = a.reduce((d, c, i) => d + c * b[i], 0) < 0 ? -1 : 1;
  return Math.max(...a.map((c, i) => Math.abs(c - s * b[i])));
}

const RIGS = {
  "VRM 1.0": () => placeholderBytes(),
  "VRM 0.x": () => asVrm0(placeholderBytes(), [], { springs: true }),
} as const;

describe("his springs, against the golden trace", () => {
  it("move as they did under three-vrm 3.5.5, in both rigs", async () => {
    const now: Record<string, Trace> = {};
    for (const [rig, bytes] of Object.entries(RIGS)) now[rig] = trace(await parse(bytes()));

    if (process.env.SPRING_GOLDEN === "write") {
      writeFileSync(FILE, `${JSON.stringify(now, null, 1)}\n`);
      console.warn(`springGolden: wrote ${FILE}`);
      return;
    }
    expect(existsSync(FILE), "springGolden.json is missing").toBe(true);
    const kept = JSON.parse(readFileSync(FILE, "utf8")) as Record<string, Trace>;
    expect(Object.keys(now)).toEqual(Object.keys(kept));
    for (const rig of Object.keys(kept)) {
      expect(Object.keys(now[rig]), rig).toEqual(["0", ...KEPT.map(String)]);
      for (const frame of ["0", ...KEPT.map(String)]) {
        expect(Object.keys(now[rig][frame]), `${rig}, frame ${frame}`).toEqual(Object.keys(kept[rig][frame]));
        for (const [bone, q] of Object.entries(kept[rig][frame])) {
          expect(off(now[rig][frame][bone], q), `${rig}, frame ${frame}, ${bone}`).toBeLessThanOrEqual(CLOSE);
        }
      }
    }
  });

  it("is a trace worth keeping: both rigs have springs, and they swing", async () => {
    // The tie and both coat tails. A 1.0 spring's last joint is only its tip;
    // 0.x moves every bone under the root, tips too.
    const moving = ["tailL1", "tailL2", "tailR1", "tailR2", "tie1", "tie2", "tie3"];
    const expected: Record<string, string[]> = {
      "VRM 1.0": moving,
      "VRM 0.x": [...moving, "tailLTip", "tailRTip", "tieTip"].sort(),
    };
    for (const [rig, bytes] of Object.entries(RIGS)) {
      const t = trace(await parse(bytes()));
      const bones = Object.keys(t["66"]);
      expect(bones, rig).toEqual(expected[rig]);
      for (const frame of KEPT.map(String)) {
        const swung = Math.max(...bones.map((b) => apart(t[frame][b], t["0"][b])));
        expect(swung, `${rig}, frame ${frame}`).toBeGreaterThan(5);
      }
    }
  });

  it("is a trace of collisions too: without their colliders, the tails swing through the leg", async () => {
    for (const [rig, bytes] of Object.entries(RIGS)) {
      const struck = trace(await parse(bytes()));
      const free = trace(await parse(bytes()), { colliders: false });
      for (const frame of STRUCK.map(String)) {
        const bones = Object.keys(struck[frame]);
        const held = Math.max(...bones.map((b) => apart(struck[frame][b], free[frame][b])));
        expect(held, `${rig}, frame ${frame}`).toBeGreaterThan(5);
      }
    }
  });
});

describe("the 0.x copy's springs (vrm0Springs)", () => {
  const joint = { hitRadius: 0.02, stiffness: 0.5, gravityPower: 0.3, gravityDir: [0, -1, 0.5], dragForce: 0.6 };
  const ext = {
    colliders: [
      { node: 4, shape: { sphere: { offset: [0.1, 0.2, 0.3], radius: 0.05 } } },
      { node: 7, shape: { capsule: { offset: [0, 0, 0], radius: 0.08, tail: [0, -0.4, 0.2] } } },
    ],
    colliderGroups: [{ colliders: [0] }, { colliders: [1] }, { colliders: [0, 1] }],
    springs: [{ name: "Tail", joints: [{ ...joint, node: 11 }, { ...joint, node: 12 }, { ...joint, node: 13 }], colliderGroups: [1, 2] }],
  };

  it("says each setting as 0.x does, from the first joint", () => {
    const { boneGroups } = vrm0Springs(ext);
    expect(boneGroups).toEqual([{
      comment: "Tail", bones: [11], stiffiness: 0.5, gravityPower: 0.3, gravityDir: { x: 0, y: -1, z: 0.5 },
      dragForce: 0.6, hitRadius: 0.02, colliderGroups: [1, 0, 1],
    }]);
  });

  it("makes each collider a group of spheres, a capsule's at its ends and middle, z turned", () => {
    expect(vrm0Springs(ext).colliderGroups).toEqual([
      { node: 4, colliders: [{ offset: { x: 0.1, y: 0.2, z: -0.3 }, radius: 0.05 }] },
      { node: 7, colliders: [
        { offset: { x: 0, y: 0, z: -0 }, radius: 0.08 },
        { offset: { x: 0, y: -0.2, z: -0.1 }, radius: 0.08 },
        { offset: { x: 0, y: -0.4, z: -0.2 }, radius: 0.08 },
      ] },
    ]);
  });

  it("refuses moving joints whose settings differ, which 0.x can't say, and minds no tip's", () => {
    const tail = ext.springs[0];
    const springs = (joints: object[], more = {}) => ({ ...ext, springs: [{ ...tail, joints, ...more }] });
    const uneven = springs([{ ...joint, node: 11 }, { ...joint, node: 12, stiffness: 0.9 }, { ...joint, node: 13 }]);
    expect(() => vrm0Springs(uneven as typeof ext)).toThrow("Tail: its joints' settings differ");
    const tip = springs([{ ...joint, node: 11 }, { ...joint, node: 12 }, { node: 13, hitRadius: 0, stiffness: 1, gravityPower: 0,
                                                                           gravityDir: [0, -1, 0], dragForce: 0.5 }]);
    expect(vrm0Springs(tip as typeof ext).boneGroups[0].stiffiness).toBe(0.5);
  });

  it("refuses what this copy doesn't carry: a center, or a limit", () => {
    const tail = ext.springs[0];
    expect(() => vrm0Springs({ ...ext, springs: [{ ...tail, center: 3 }] })).toThrow("Tail: a center");
    const limited = tail.joints.map((j) => ({ ...j, extensions: { VRMC_springBone_limit: { cone: { angle: 0.5 } } } }));
    expect(() => vrm0Springs({ ...ext, springs: [{ ...tail, joints: limited }] })).toThrow("Tail: a joint's extensions");
  });
});
