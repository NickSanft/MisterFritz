/**
 * The poses on his own body: they move what they say, alike on both sides,
 * and keep to what his clothes allow (desktop/model/README.md).
 */
import * as THREE from "three";
import type { VRMHumanBoneName } from "@pixiv/three-vrm";
import { describe, expect, it } from "vitest";
import { fritzBytes, standInForImages } from "../avatar/testModels";
import type { VrmActor } from "../avatar/VrmActor";
import { loadAs } from "../avatar/wear";
import { ACT_NAMES } from "../avatar/acts";
import { ANIMATIONS, DOES, HIS_OWN, POSES, type NamedPose } from "./poses";

standInForImages();

const pose = (id: string): NamedPose => POSES.find((p) => p.id === id)!;

async function holding(id: string): Promise<{ actor: VrmActor; at(bone: VRMHumanBoneName): THREE.Vector3 }> {
  const actor = await loadAs(fritzBytes(), "fritz", () => 0.5);
  actor.setMotion(0);
  actor.strike(pose(id).pose);
  actor.update(1 / 60);
  actor.vrm.scene.updateMatrixWorld(true);
  return { actor, at: (bone) => actor.vrm.humanoid.getRawBoneNode(bone)!.getWorldPosition(new THREE.Vector3()) };
}

describe("his poses in Settings", () => {
  it("begin with him standing, and each has a name of its own", () => {
    expect(POSES[0].pose).toBeNull();
    const all = [...POSES, ...ANIMATIONS];
    for (const key of ["id", "label"] as const) expect(new Set(all.map((p) => p[key])).size).toBe(all.length);
  });

  it("come with each of his animations, done from where he stands", () => {
    expect(ANIMATIONS.filter((d) => d.act).map((d) => d.act)).toEqual(ACT_NAMES);
    // And his vanishing, which is no animation of his bones.
    expect(ANIMATIONS.filter((d) => !d.act)).toEqual([{ id: "vanish", label: "Vanish", pose: null, vanish: true }]);
    expect([...POSES, ...ANIMATIONS].filter((p) => p.vanish).map((p) => p.id)).toEqual(["vanish"]);
    expect(ANIMATIONS).toEqual([...DOES, ...HIS_OWN]);
    expect(ANIMATIONS.map((d) => d.pose)).toEqual(ANIMATIONS.map(() => null));
    expect(POSES.filter((p) => p.act)).toEqual([]);
  });

  it("show a mood with the face it has, and nothing else with one", () => {
    expect([...POSES, ...ANIMATIONS].filter((p) => p.mood).map((p) => [p.act, p.mood])).toEqual([["pleased", "pleased"], ["alarmed", "alarmed"], ["weary", "weary"]]);
  });

  it("bend only bones he has", async () => {
    const { actor } = await holding("stand");
    for (const p of POSES) {
      for (const bone of Object.keys(p.pose ?? {})) {
        expect(actor.vrm.humanoid.getNormalizedBoneNode(bone as VRMHumanBoneName), `${p.label}: ${bone}`).not.toBeNull();
      }
    }
  });

  it("are the same on both sides of him, but for the arm of the one bent over, and the stride", async () => {
    for (const id of ["stand", "out", "up", "fists"]) {
      const { at } = await holding(id);
      for (const bone of ["Hand", "IndexDistal", "ThumbDistal", "Foot"] as const) {
        const right = at(`right${bone}` as VRMHumanBoneName);
        // He breathes, a hair.
        expect(at(`left${bone}` as VRMHumanBoneName).distanceTo(right.setX(-right.x)), `${id}: ${bone}`).toBeLessThan(0.01);
      }
    }
  });

  it("put his arms out and up, with room for his hands", async () => {
    const out = await holding("out");
    expect(out.at("leftHand").y).toBeCloseTo(out.at("leftUpperArm").y, 1);
    expect(out.at("leftHand").x).toBeGreaterThan(0.6);
    const up = await holding("up");
    const { bottom, top } = up.actor.bounds();
    const reach = up.at("leftMiddleDistal").y + 0.04;
    expect(reach).toBeGreaterThan(top);
    const room = bottom + (top - bottom) * pose("up").tall!;
    expect(room).toBeGreaterThan(reach);
    expect(room - reach, "and no more than it needs").toBeLessThan(0.15);
  });

  it("bend him over straight legs, a hand to his middle", async () => {
    const { at } = await holding("bent");
    expect(at("head").z - at("hips").z).toBeGreaterThan(0.35);
    expect(at("leftFoot").distanceTo((await holding("stand")).at("leftFoot"))).toBeLessThan(0.03);
    expect(Math.abs(at("rightHand").x)).toBeLessThan(0.1);
    expect(at("rightHand").z, "in front of him").toBeGreaterThan(at("spine").z + 0.1);
  });

  it("stride no further back than his coat's tails can lie along", async () => {
    const { at } = await holding("stride");
    const [hip, knee] = [at("rightUpperLeg"), at("rightLowerLeg")];
    const back = (Math.atan2(hip.z - knee.z, hip.y - knee.y) * 180) / Math.PI;
    expect(back).toBeGreaterThan(20);
    expect(back).toBeLessThan(35);
    expect(at("leftFoot").z).toBeGreaterThan(0.3);
  });

  it("close his hands", async () => {
    const [open, shut] = [await holding("stand"), await holding("fists")];
    for (const finger of ["Index", "Middle", "Ring", "Little"] as const) {
      const reach = (h: typeof open) => h.at(`left${finger}Distal`).distanceTo(h.at("leftHand"));
      expect(reach(shut), finger).toBeLessThan(0.75 * reach(open));
    }
  });
});
