/**
 * His poses (`strike`), and standing on something that turns (Settings ›
 * Model's turntable), on the placeholder in a 1.0 rig and a 0.x one, whose X
 * and Z turn the other way.
 */
import * as THREE from "three";
import type { VRMHumanBoneName } from "@pixiv/three-vrm";
import { describe, expect, it } from "vitest";
import { POSE_TAU, VrmActor, type Pose } from "./VrmActor";
import { asVrm0, placeholderBytes } from "./testModels";

const FRAME = 1 / 30;
const ARM_UP_LEG_FORWARD: Pose = { leftUpperArm: [0, 0, 1], leftUpperLeg: [-0.6, 0, 0] };

for (const [rig, load] of [
  ["a VRM 1.0 rig", () => VrmActor.load(placeholderBytes(), () => 0.5)],
  ["a VRM 0.x rig", () => VrmActor.load(asVrm0(placeholderBytes()), () => 0.5)],
] as const) {
  describe(`his poses, in ${rig}`, () => {
    const at = (actor: VrmActor, bone: VRMHumanBoneName) => {
      actor.vrm.scene.updateMatrixWorld(true);
      return actor.vrm.humanoid.getRawBoneNode(bone)!.getWorldPosition(new THREE.Vector3());
    };
    const run = (actor: VrmActor, seconds: number) => {
      for (let i = 0; i < Math.round(seconds / FRAME); i++) actor.update(FRAME);
    };

    it("turn his bones as a 1.0 rig has them, and back to how he stands", async () => {
      const actor = await load();
      run(actor, FRAME);
      const [hand, knee] = [at(actor, "leftHand"), at(actor, "leftLowerLeg")];
      actor.strike(ARM_UP_LEG_FORWARD);
      run(actor, 3);
      expect(at(actor, "leftHand").y, "up").toBeGreaterThan(at(actor, "leftUpperArm").y + 0.3);
      expect(at(actor, "leftLowerLeg").z, "forward").toBeGreaterThan(knee.z + 0.15);
      actor.strike(null);
      run(actor, 3);
      expect(at(actor, "leftHand").distanceTo(hand)).toBeLessThan(0.02);
      expect(at(actor, "leftLowerLeg").distanceTo(knee)).toBeLessThan(0.02);
    });

    it("let go of a bone the next one leaves out", async () => {
      const actor = await load();
      const knee = at(actor, "leftLowerLeg");
      actor.strike(ARM_UP_LEG_FORWARD);
      run(actor, 3);
      actor.strike({ leftUpperArm: [0, 0, 1] });
      run(actor, 3);
      expect(at(actor, "leftLowerLeg").distanceTo(knee)).toBeLessThan(0.02);
      expect(at(actor, "leftHand").y).toBeGreaterThan(at(actor, "leftUpperArm").y + 0.3);
    });

    it("are eased into, and with no motion taken up at once", async () => {
      const there = async (motion: number) => {
        const actor = await load();
        actor.setMotion(motion);
        actor.strike({ leftUpperLeg: [-0.6, 0, 0] });
        run(actor, FRAME);
        return Math.abs(actor.vrm.humanoid.getNormalizedBoneNode("leftUpperLeg")!.rotation.x);
      };
      expect(await there(1)).toBeCloseTo(0.6 * (1 - Math.exp(-FRAME / POSE_TAU)));
      expect(await there(0)).toBeCloseTo(0.6);
    });

    it("leave him breathing, and a bone he hasn't is passed over", async () => {
      const actor = await load();
      actor.strike({ leftIndexDistal: [1, 0, 0], hips: [0.4, 0, 0] });
      const chest = actor.vrm.humanoid.getNormalizedBoneNode("chest")!;
      run(actor, 2);
      const was = chest.rotation.x;
      run(actor, 1);
      expect(chest.rotation.x).not.toBe(was);
      expect(Math.abs(actor.vrm.humanoid.getNormalizedBoneNode("hips")!.rotation.x)).toBeCloseTo(0.4, 2);
    });

    it("are eased into from the one before", async () => {
      const actor = await load();
      const arm = actor.vrm.humanoid.getNormalizedBoneNode("leftUpperLeg")!;
      actor.strike({ leftUpperLeg: [0.9, 0, 0] });
      run(actor, 3);
      const was = arm.rotation.x;
      expect(Math.abs(was)).toBeCloseTo(0.9, 3);
      actor.strike({ leftUpperLeg: [1.1, 0, 0] });
      run(actor, 1 / 30);
      expect(Math.abs(arm.rotation.x - was)).toBeLessThan(0.05);
    });

    it("leave his hips' turn to his sway", async () => {
      const [posed, not] = await Promise.all([load(), load()]);
      posed.strike({ hips: [0, 1, 0] });
      for (const a of [posed, not]) run(a, 2);
      const turn = (a: VrmActor) => a.vrm.humanoid.getNormalizedBoneNode("hips")!.rotation.y;
      expect(turn(posed)).toBe(turn(not));
    });

    it("look ahead of him whichever way he is turned", async () => {
      const actor = await load();
      const stand = new THREE.Group();
      stand.add(actor.vrm.scene);
      for (const turn of [0, Math.PI / 2, Math.PI]) {
        stand.rotation.y = turn;
        stand.updateMatrixWorld(true);
        run(actor, 1);
        const out = actor.lookTarget.position.clone().sub(at(actor, "head")).setY(0).normalize();
        expect(out.distanceTo(new THREE.Vector3(Math.sin(turn), 0, Math.cos(turn)))).toBeLessThan(0.05);
      }
    });
  });
}

describe("his blink", () => {
  it("is told of from its start to its end", async () => {
    const actor = await VrmActor.load(placeholderBytes(), () => 0);
    expect(actor.blinking).toBe(false);
    let shut = 0;
    for (let i = 0; i < 30 * 2.5; i++) {
      actor.update(FRAME);
      if (actor.expressionValue("blink") > 0) expect(actor.blinking).toBe(true);
      shut += actor.blinking ? 1 : 0;
    }
    expect(shut).toBeGreaterThan(1);
    expect(shut).toBeLessThan(10);
    expect(actor.blinking).toBe(false);
  });
});
