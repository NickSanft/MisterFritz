/**
 * Clips over his idle (plans/18-fritz-model.md, M4), each beside a twin who
 * has played none: his breathing, his sway and his gaze go on over a clip,
 * nothing gathers on a bone it holds still, nothing jumps as one comes or
 * goes, and after it he stands as the twin does, to the last place.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import type { VRMHumanBoneName } from "@pixiv/three-vrm";
import { describe, expect, it } from "vitest";
import { Clips, FADE_S } from "./clips";
import { asVrm0, fritzBytes, placeholderBytes, standInForImages } from "./testModels";
import { VrmActor, type Pose } from "./VrmActor";

const DEG = 180 / Math.PI;
const FRAME = 1 / 30;
const FADE = Math.ceil(FADE_S / FRAME);
const BONES = [
  "hips", "spine", "chest", "upperChest", "neck", "head", "leftShoulder", "rightShoulder",
  "leftUpperArm", "leftLowerArm", "rightUpperArm", "rightLowerArm", "leftUpperLeg", "rightUpperLeg",
] as const;
type Bone = (typeof BONES)[number];

const bone = (a: VrmActor, name: VRMHumanBoneName) => a.vrm.humanoid.getNormalizedBoneNode(name)!;
/** A turn in degrees, as a VRM 1.0 rig has it: a 0.x one's is the other way
 * about x and z (VrmActor.ts). */
function turned(a: VrmActor, x: number, y: number, z: number): THREE.Quaternion {
  const k = (a.vrm.meta?.metaVersion === "0" ? -1 : 1) / DEG;
  return new THREE.Quaternion().setFromEuler(new THREE.Euler(x * k, y / DEG, z * k));
}
const AHEAD = new THREE.Quaternion();
/** In degrees, by the sine: exact for a small one. */
function apart(a: THREE.Quaternion, b: THREE.Quaternion): number {
  const { x, y, z } = a.clone().conjugate().multiply(b);
  return 2 * Math.asin(Math.min(1, Math.hypot(x, y, z))) * DEG;
}

/** A clip of `seconds` turning each bone as it says at each moment, 0 to 1
 * of the way through, in degrees. */
function clip(a: VrmActor, seconds: number, turns: Partial<Record<Bone, (t: number) => [number, number, number]>>): THREE.AnimationClip {
  const times = Array.from({ length: Math.round(seconds * 30) + 1 }, (_, i) => i / 30);
  return new THREE.AnimationClip("test", seconds, Object.entries(turns).map(([name, at]) =>
    new THREE.QuaternionKeyframeTrack(`${bone(a, name as Bone).name}.quaternion`, times,
      times.flatMap((t) => turned(a, ...at(t / seconds)).toArray()))));
}

/** A lean held still, with what he breathes and looks with in it. */
const LEAN = { hips: [0, 0, 3], chest: [8, 0, 0], head: [0, 5, 0], leftUpperArm: [0, 0, -40] } as const;
const held = (a: VrmActor, seconds: number) =>
  clip(a, seconds, Object.fromEntries(Object.entries(LEAN).map(([b, turn]) => [b, () => [...turn]])));

for (const [rig, bytes] of [["VRM 1.0", () => placeholderBytes()], ["VRM 0.x", () => asVrm0(placeholderBytes())]] as const) {
  describe(`a clip over his idle, ${rig}`, () => {
    /** Him, and the twin: both told and moved on alike. */
    async function two() {
      const [him, twin] = await Promise.all([0, 1].map(() => VrmActor.load(bytes(), () => 0.5)));
      const both = (f: (a: VrmActor) => void) => [him!, twin!].forEach(f);
      const was = new Map(BONES.map((b) => [b, bone(him!, b).quaternion.clone()]));
      let most = 0;
      const run = (frames: number, each: (frame: number) => void = () => {}, dt = FRAME) => {
        for (let i = 1; i <= frames; i++) {
          both((a) => a.update(dt));
          for (const [b, q] of was) {
            most = Math.max(most, apart(q, bone(him!, b).quaternion));
            q.copy(bone(him!, b).quaternion);
          }
          each(i);
        }
      };
      /** The most any bone turned in one frame since this was last asked. */
      const step = () => {
        const s = most;
        most = 0;
        return s;
      };
      const off = () => Math.max(
        ...BONES.map((b) => apart(bone(him!, b).quaternion, bone(twin!, b).quaternion)),
        bone(him!, "hips").position.distanceTo(bone(twin!, "hips").position),
      );
      return { him: him!, twin: twin!, both, run, step, off };
    }

    it("held still, stays where it is, with his breath and his gaze laid on it once", async () => {
      const { him, twin, both, run } = await two();
      both((a) => a.setLook({ yaw: 30, pitch: -10 }));
      run(60);
      him.play({ clip: held(him, 4), loop: true });
      run(FADE);
      run(300, (i) => {
        for (const [b, turn] of Object.entries(LEAN)) {
          const laid = b === "leftUpperArm" ? new THREE.Quaternion() : bone(twin, b as Bone).quaternion;
          const want = turned(him, ...(turn as [number, number, number])).multiply(laid);
          expect(apart(bone(him, b as Bone).quaternion, want), `${b}, frame ${i}`).toBeLessThan(1e-4);
        }
      });
    });

    it("gone once, leaves him as he would have been, hips and all", async () => {
      const { him, run, off } = await two();
      const bow = clip(him, 1.2, {
        hips: (t) => [20 * Math.sin(Math.PI * t), 0, 5 * t], spine: (t) => [30 * Math.sin(Math.PI * t), 0, 0],
        head: () => [10, 20, 0], rightUpperArm: (t) => [0, 0, 80 - 60 * t],
      });
      bow.tracks.push(new THREE.VectorKeyframeTrack(`${bone(him, "hips").name}.position`, [0, 1.2], [0, 0.9, 0, 0.1, 0.7, 0]));
      run(40);
      him.play({ clip: bow });
      expect(him.playing, "from when it is asked for").toBe(true);
      run(18);
      expect(off()).toBeGreaterThan(20);
      run(36 - 18 + 1);
      expect(him.playing).toBe(false);
      for (let i = 0; i < 5; i++) {
        expect(off()).toBeLessThan(1e-9);
        run(30);
      }
    });

    it("comes in and goes with no jump, asked for at any moment, his head turned", async () => {
      const { him, both, run, step, off } = await two();
      both((a) => a.setLook({ yaw: 40, pitch: 15 }));
      run(90);
      step();
      // His head as it would be anyway: nothing of it may change.
      him.play({ clip: clip(him, 1, { head: () => [0, 0, 0], spine: () => [12, 0, 0] }) });
      run(1);
      expect(apart(bone(him, "spine").quaternion, AHEAD), "gently at first").toBeLessThan((0.5 * 12) / FADE);
      run(45, (i) => expect(apart(bone(him, "head").quaternion, AHEAD), `frame ${i}`).toBeGreaterThan(10));
      expect(off()).toBeLessThan(1e-9);
      // 12 degrees over a quarter of a second, at its quickest half as fast
      // again as its mean.
      expect(step()).toBeLessThan((1.6 * 12) / 7.5);
    });

    it("comes and goes in the time it says, or in the slower one's where one takes over from another", async () => {
      const { him, run, off } = await two();
      const lean = (deg: number, seconds: number) => clip(him, seconds, { neck: () => [0, 0, deg] });
      const at = () => apart(bone(him, "neck").quaternion, AHEAD);
      // Half a second, there and back.
      him.play({ clip: lean(10, 2), loop: true, fade: 0.5 });
      run(8);
      expect(at()).toBeGreaterThan(4);
      expect(at()).toBeLessThan(7);
      run(8);
      expect(at()).toBeCloseTo(10, 4);
      // A quicker one over it waits for it to go, half a second still.
      him.play({ clip: lean(20, 2), loop: true });
      run(FADE);
      expect(at()).toBeGreaterThan(13);
      expect(at()).toBeLessThan(17);
      run(FADE);
      expect(at()).toBeCloseTo(20, 4);
      him.play({ clip: lean(10, 2), loop: true, fade: 0.5 });
      run(FADE);
      expect(at()).toBeGreaterThan(13);
      run(FADE);
      him.play(null);
      run(FADE + 1);
      expect(him.playing).toBe(true);
      run(FADE - 1);
      expect(him.playing).toBe(false);
      expect(off()).toBeLessThan(1e-9);
      // Once, it begins to go as long before its end.
      him.play({ clip: lean(10, 2), fade: 0.5 });
      run(45);
      expect(at()).toBeCloseTo(10, 4);
      run(8);
      expect(at()).toBeLessThan(6);
      run(8);
      expect(him.playing).toBe(false);
    });

    it("takes his head from his gaze only if it claims it, and gives it back", async () => {
      const { him, twin, both, run, step, off } = await two();
      both((a) => {
        a.setLook({ yaw: 40, pitch: 0 });
        a.setPhase("thinking");
      });
      run(90);
      const looks = apart(bone(twin, "head").quaternion, AHEAD);
      expect(looks).toBeGreaterThan(10);
      step();
      him.play({ clip: clip(him, 2, { head: () => [0, 0, 0] }), loop: true, head: true });
      run(FADE + 1);
      // What is left is his breath's nod, under a degree.
      expect(apart(bone(him, "head").quaternion, AHEAD)).toBeLessThan(1);
      him.play(null);
      run(FADE + 1);
      expect(off()).toBeLessThan(1e-9);
      expect(step()).toBeLessThan((1.6 * looks) / FADE + 0.2);
    });

    it("has his eyes where it says, for as long as it is on, and none with no motion", async () => {
      const actor = await VrmActor.load(bytes(), () => 0.5);
      const look = { yaw: 12, pitch: -30 };
      const eyes = (seconds: number) => {
        for (let i = 0; i < seconds * 30; i++) actor.update(FRAME);
        return actor.gaze;
      };
      const near = (g: { yaw: number; pitch: number }, yaw: number, pitch: number) => {
        expect(g.yaw).toBeCloseTo(yaw, 1);
        expect(g.pitch).toBeCloseTo(pitch, 1);
      };
      actor.setLook({ yaw: -8, pitch: 5 });
      near(eyes(1), -8, 5);
      actor.play({ clip: held(actor, 1), loop: true, look });
      near(eyes(1), 12, -30);
      actor.setPhase("thinking"); // whose glance would be up and away
      near(eyes(0.8), 12, -30);
      actor.play({ clip: held(actor, 1), loop: true });
      near(eyes(1.5), -8, 5);
      actor.play({ clip: held(actor, 1), loop: true, look });
      near(eyes(1), 12, -30);
      actor.setMotion(0);
      near(eyes(1), 0, 0);
      actor.setMotion(1);
      actor.play(null);
      near(eyes(1), -8, 5);
      // They are his again as it begins to go, however long it takes.
      actor.play({ clip: held(actor, 1), loop: true, look, fade: 2 });
      near(eyes(2.5), 12, -30);
      actor.play(null);
      near(eyes(1), -8, 5);
      expect(actor.playing).toBe(true);
    });

    it("gives way to another, or to none, half way in, and all of them leave nothing behind", async () => {
      const { him, run, step, off } = await two();
      const left = { clip: clip(him, 3, { spine: () => [0, 0, 10], neck: () => [0, 0, 5] }) };
      const right = { clip: clip(him, 3, { spine: () => [0, 0, -10], leftUpperArm: () => [0, 0, -60] }), loop: true, head: true };
      run(30);
      step();
      for (const [next, frames] of [[left, 4], [right, 3], [left, 5], [left, 2], [null, 3], [right, 6], [null, 1], [left, 12]] as const) {
        him.play(next);
        run(frames);
      }
      const spine = apart(bone(him, "spine").quaternion, turned(him, 0, 0, 10));
      expect(spine, "the last asked for shows whole").toBeLessThan(1e-4);
      him.play(null);
      run(FADE + 1);
      expect(him.playing).toBe(false);
      expect(off()).toBeLessThan(1e-9);
      // From one side to the other is 20 degrees; his arm has 30 to go.
      expect(step()).toBeLessThan((1.6 * 30) / FADE);
    });

    it("can be asked for again while it is still going", async () => {
      const { him, run, step, off } = await two();
      const lean = { clip: clip(him, 2, { spine: () => [0, 0, 10] }) };
      step();
      for (let i = 0; i < 5; i++) {
        him.play(lean);
        run(3);
      }
      run(FADE);
      expect(apart(bone(him, "spine").quaternion, turned(him, 0, 0, 10))).toBeLessThan(1e-4);
      run(60);
      expect(him.playing).toBe(false);
      expect(off()).toBeLessThan(1e-9);
      expect(step()).toBeLessThan((1.6 * 10) / FADE);
    });

    it("shows until it has wholly gone, though its own end comes first", async () => {
      const { him, run } = await two();
      // Ending just after a frame, so it begins to go nearly a frame late.
      him.play({ clip: clip(him, 20 / 30 + FADE_S + 0.001, { spine: () => [0, 0, 90] }) });
      run(28);
      expect(apart(bone(him, "spine").quaternion, AHEAD)).toBeGreaterThan(0.5);
      run(1);
      expect(him.playing).toBe(false);
    });

    it("goes as soon when none is asked for at every frame", async () => {
      const { him, run } = await two();
      him.play({ clip: held(him, 1), loop: true });
      run(20);
      for (let i = 0; i < FADE + 1; i++) {
        him.play(null);
        run(1);
      }
      expect(him.playing).toBe(false);
    });

    it("goes round until something else is asked for", async () => {
      const { him, run } = await two();
      him.play({ clip: clip(him, 0.5, { leftUpperArm: (t) => [0, 0, -40 * Math.sin(Math.PI * t)] }), loop: true });
      const seen: number[] = [];
      run(150, () => seen.push(apart(bone(him, "leftUpperArm").quaternion, AHEAD)));
      const last = seen.slice(-15);
      expect(Math.max(...last) - Math.min(...last), "still at it, five seconds on").toBeGreaterThan(30);
      him.play({ clip: held(him, 0.5), loop: true });
      run(150);
      expect(him.playing).toBe(true);
      expect(apart(bone(him, "leftUpperArm").quaternion, turned(him, 0, 0, -40))).toBeLessThan(1e-4);
      him.play({ clip: held(him, 0.5) });
      run(15 + 1);
      expect(him.playing, "once, it ends by itself").toBe(false);
    });

    it("has him while it plays, and the pose he held comes back after", async () => {
      const { him, both, run, off } = await two();
      // His forearm past a right angle about Y, as his fists have it: those
      // angles read back as others once a clip has turned it.
      const arm: Pose = { leftUpperArm: [0, 0, 1], leftLowerArm: [0, -1.7, 0], spine: [0.2, 0, 0] };
      both((a) => a.strike(arm));
      run(90);
      him.play({ clip: clip(him, 2, { leftUpperArm: () => [0, 0, -40], leftLowerArm: () => [0, -100, 30] }) });
      run(FADE + 1);
      expect(apart(bone(him, "leftUpperArm").quaternion, turned(him, 0, 0, -40))).toBeLessThan(1e-4);
      let gone = 0;
      run(90, () => {
        if (him.playing) return;
        gone++;
        expect(off(), `${gone} frames after`).toBeLessThan(1e-3);
      });
      expect(gone).toBeGreaterThan(20);
    });

    it("doesn't change how tall he is taken to be, nor his head's room", async () => {
      const { him, twin, run } = await two();
      // What would show in a measure taken now: it isn't part of him.
      him.vrm.humanoid.getRawBoneNode("head")!.add(new THREE.Mesh(new THREE.BoxGeometry(4, 4, 4)));
      him.play({ clip: clip(him, 2, { spine: () => [80, 0, 0], leftUpperArm: () => [0, 0, 80] }), loop: true });
      run(30);
      expect(new THREE.Box3().setFromObject(him.vrm.scene).max.y).toBeGreaterThan(him.bounds().top + 0.5);
      expect(him.bounds()).toEqual(twin.bounds());
      expect(him.crownAboveHead).toBe(twin.crownAboveHead);
    });

    it("that every one of them holds is held through any number of changes", async () => {
      const { him, run } = await two();
      const hold = { clip: clip(him, 9, { leftUpperArm: () => [0, 0, 20] }) };
      him.play(hold);
      run(FADE + 1);
      for (const frames of [2, 5, 3, 6, 1, 4, 5]) {
        him.play({ ...hold });
        run(frames, () => expect(apart(bone(him, "leftUpperArm").quaternion, turned(him, 0, 0, 20))).toBeLessThan(1e-4));
      }
    });

    it("takes a frame of no time, and a very long one", async () => {
      const { him, run, off } = await two();
      him.play({ clip: held(him, 1) });
      run(3, () => {}, 0);
      expect(off(), "no time has passed").toBeLessThan(1e-9);
      expect(him.playing).toBe(true);
      run(1);
      run(3, () => {}, 60);
      expect(him.playing).toBe(false);
      expect(off()).toBeLessThan(1e-9);
    });
  });
}

describe("a clip's expressions", () => {
  const face = (a: VrmActor, name: string, seconds: number, weight: number) => new THREE.AnimationClip("face", seconds, [
    new THREE.NumberKeyframeTrack(a.vrm.expressionManager!.getExpressionTrackName(name)!, [0, seconds], [weight, weight]),
  ]);

  it("show, where he doesn't set them himself, and go with it", async () => {
    const actor = await VrmActor.load(placeholderBytes(), () => 0.5);
    const free = actor.vrm.expressionManager!.expressions.map((e) => e.expressionName).find((n) => !["blink", "aa"].includes(n))!;
    actor.play({ clip: face(actor, free, 1, 0.8) });
    for (let i = 0; i < 15; i++) actor.update(FRAME);
    expect(actor.expressionValue(free)).toBeCloseTo(0.8, 5);
    for (let i = 0; i < 20; i++) actor.update(FRAME);
    expect(actor.expressionValue(free)).toBe(0);
  });

  it("go round from where the clip says, what comes before that once", async () => {
    const actor = await VrmActor.load(placeholderBytes(), () => 0.5);
    const name = actor.vrm.expressionManager!.expressions.map((e) => e.expressionName).find((n) => !["blink", "aa"].includes(n))!;
    // It counts a second up, then goes from 0.5 to 1, again and again.
    const clip = new THREE.AnimationClip("count", 1, [
      new THREE.NumberKeyframeTrack(actor.vrm.expressionManager!.getExpressionTrackName(name)!, [0, 1], [0, 1]),
    ]);
    for (const from of [0.5, 0]) {
      actor.play({ clip, loop: true, from, fade: 0.1 });
      const seen: number[] = [];
      const dt = 0.03; // no whole number of them goes round
      for (let i = 0; i < 100; i++) {
        actor.update(dt);
        if (i >= 3) seen.push(actor.expressionValue(name));
      }
      seen.forEach((value, i) => {
        const t = (i + 4) * dt;
        if (t > 1 - 1e-6 && Math.abs(((t - from) / (1 - from)) % 1 - 0.5) > 0.49) return; // as it goes back
        expect(value, `from ${from}, ${t.toFixed(2)} s in`).toBeCloseTo(t < 1 - 1e-6 ? t : from + ((t - from) % (1 - from)), 4);
      });
      expect(Math.abs(Math.min(...seen.slice(34)) - from)).toBeLessThan(0.031);
      actor.play(null);
      for (let i = 0; i < 10; i++) actor.update(FRAME);
      expect(actor.expressionValue(name)).toBe(0);
    }
  });

  it("stay as they were at the end of one that goes once, till it has gone", async () => {
    const actor = await VrmActor.load(placeholderBytes(), () => 0.5);
    const name = actor.vrm.expressionManager!.expressions.map((e) => e.expressionName).find((n) => !["blink", "aa"].includes(n))!;
    actor.play({ clip: new THREE.AnimationClip("count", 1, [
      new THREE.NumberKeyframeTrack(actor.vrm.expressionManager!.getExpressionTrackName(name)!, [0, 1], [0, 1]),
    ]), fade: 0.1 });
    for (let i = 0; i < 25; i++) actor.update(FRAME);
    // Another comes in slowly: it passes its own end on the way out.
    actor.play({ clip: held(actor, 1), loop: true, fade: 1 });
    let was = 0, most = 0;
    for (let i = 0; i < 30; i++) {
      actor.update(FRAME);
      const value = actor.expressionValue(name);
      if (i > 0) most = Math.max(most, was - value);
      was = value;
    }
    expect(was).toBeLessThan(0.01);
    expect(most, "in a frame").toBeLessThan(0.08);
  });

  it("never hold his blink, whenever one starts or ends", async () => {
    const [him, twin] = await Promise.all([0, 1].map(() => VrmActor.load(placeholderBytes(), () => 0)));
    const step = () => {
      for (const a of [him!, twin!]) a.update(FRAME);
      expect(him!.expressionValue("blink")).toBe(twin!.expressionValue("blink"));
    };
    for (let round = 0; round < 3; round++) {
      while (!him!.blinking) step();
      him!.play({ clip: face(him!, "blink", 1, 1) });
      for (let i = 0; i < 45; i++) step();
    }
  });
});

describe("the clips' player", () => {
  it("holds nothing of a clip that has gone, nor of a model let go", () => {
    const root = new THREE.Object3D();
    root.name = "root";
    const turn = () => new THREE.AnimationClip("turn", 1, [new THREE.QuaternionKeyframeTrack("root.quaternion", [0, 1], [0, 0, 0, 1, 0, 1, 0, 0])]);
    const clips = new Clips(root);
    const { stats } = (clips as unknown as { mixer: THREE.AnimationMixer & { stats: Record<string, { total: number; inUse: number }> } }).mixer;
    const same = turn();
    for (let i = 0; i < 20; i++) {
      clips.ask({ clip: i % 2 ? same : turn() });
      for (let n = 0; n < 10; n++) clips.tick(FRAME);
    }
    expect(stats.actions!.total).toBeLessThanOrEqual(2);
    for (let n = 0; n < 40; n++) clips.tick(FRAME);
    expect([clips.busy, stats.actions!.total, stats.bindings!.total]).toEqual([false, 0, 0]);
    expect(root.quaternion.toArray()).toEqual([0, 0, 0, 1]);
    clips.ask({ clip: turn(), loop: true, head: true });
    clips.tick(FRAME);
    clips.tick(FRAME);
    expect(clips.head).toBeGreaterThan(0);
    clips.dispose();
    expect([clips.busy, clips.head, stats.actions!.total, stats.bindings!.total]).toEqual([false, 0, 0, 0]);
  });

  it("is let go of with his model, by the page that loads another", async () => {
    const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
    expect(main).toContain("    scene.remove(old.vrm.scene);\n    old.dispose();\n");
    standInForImages();
    const actor = await VrmActor.load(fritzBytes(), () => 0.5);
    actor.play({ clip: clip(actor, 1, { spine: () => [10, 0, 0] }) });
    actor.update(FRAME);
    const gone: string[] = [];
    actor.vrm.scene.traverse((o) => {
      const { geometry } = o as THREE.Mesh;
      geometry?.addEventListener("dispose", () => gone.push(o.name));
    });
    actor.dispose();
    expect(actor.playing).toBe(false);
    expect(gone.length).toBeGreaterThan(0);
  });
});
