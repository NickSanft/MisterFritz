/**
 * How often he is drawn (pace.ts): what keeps him at the full rate, how long
 * after, and that he moves the same at either.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import type { VRMHumanBoneName } from "@pixiv/three-vrm";
import { describe, expect, it } from "vitest";
import { Face, IN_MS, OUT_MS } from "./face";
import { AHEAD, HEAD_SHARE_PITCH, HEAD_SHARE_YAW } from "./look";
import { MAX_DT, PacedLoop } from "./PacedLoop";
import { CALM_FPS, EASY_FPS, FPS, Pace, SWING_S, blinkNear, calmFps, type Moving } from "./pace";
import { FakeClock } from "../shared/testClock";
import { asVrm0, placeholderBytes } from "./testModels";
import { GLANCE_S, SETTLED_DEG, VrmActor } from "./VrmActor";

const STILL: Moving = Object.freeze({
  turn: false, bubble: false, mouth: false, mood: false, blink: false, body: false, arranging: false, arriving: false,
  hop: false,
});
const REASONS = Object.keys(STILL) as (keyof Moving)[];
const RIGS = {
  "VRM 1.0": () => placeholderBytes(),
  "VRM 0.x": () => asVrm0(placeholderBytes(), [], { springs: true }),
} as const;

/** One that has had nothing to do for a while. */
function calm(): Pace {
  const pace = new Pace();
  pace.tick(SWING_S + 1, STILL);
  return pace;
}

describe("how often he is drawn", () => {
  it("is half as often, with nothing moving but his idle", () => {
    expect(calm().tick(1 / CALM_FPS, STILL)).toBe(CALM_FPS);
    expect(CALM_FPS).toBe(FPS / 2);
  });

  it.each(REASONS)("is the full rate for his %s, at once", (why) => {
    expect(calm().tick(1 / CALM_FPS, { ...STILL, [why]: true })).toBe(FPS);
  });

  it("stays so while his coat and his hair swing, and no longer", () => {
    const pace = calm();
    pace.tick(1 / FPS, { ...STILL, body: true });
    expect(SWING_S).toBe(1.5);
    let frames = 0;
    while (pace.tick(1 / FPS, STILL) === FPS) frames++;
    expect(Math.abs(frames / FPS - SWING_S)).toBeLessThanOrEqual(1.5 / FPS);
  });

  it.each(REASONS.filter((why) => why !== "body"))("falls again at once after his %s, which swings nothing", (why) => {
    const pace = calm();
    pace.tick(1 / FPS, { ...STILL, [why]: true });
    expect(pace.tick(1 / FPS, STILL)).toBe(CALM_FPS);
  });

  it("begins at the full rate", () => {
    expect(new Pace().tick(1 / FPS, STILL)).toBe(FPS);
  });

  it("is half that again while he is to go easy on the PC, and only with nothing else moving", () => {
    expect(EASY_FPS).toBe(CALM_FPS / 2);
    expect([calmFps(false), calmFps(true)]).toEqual([CALM_FPS, EASY_FPS]);
    expect(calm().tick(1 / EASY_FPS, STILL, true)).toBe(EASY_FPS);
    for (const why of REASONS) expect(calm().tick(1 / EASY_FPS, { ...STILL, [why]: true }, true), why).toBe(FPS);
    // His coat swings on as long as ever.
    const pace = calm();
    pace.tick(1 / FPS, { ...STILL, body: true }, true);
    expect(pace.tick(SWING_S - 0.1, STILL, true)).toBe(FPS);
    expect(pace.tick(0.2, STILL, true)).toBe(EASY_FPS);
    expect(pace.tick(1 / EASY_FPS, STILL, false), "and no longer").toBe(CALM_FPS);
  });

  /** The measure the rest is for: how many frames an idle minute takes. */
  it.each([[false, CALM_FPS, 1], [true, EASY_FPS, 2]] as const)("comes to hardly more than that over an idle minute, blinks and all (going easy: %s)", async (easy, least, more) => {
    // Blinks at uneven times, so that they begin anywhere in a frame.
    let n = 0;
    const actor = await VrmActor.load(placeholderBytes(), () => (n = (n + 0.6180339887) % 1));
    const pace = calm();
    let [t, fps, frames] = [0, least as number, 0];
    const blinks: number[][] = [];
    while (t < 60) {
      const was = actor.blinking;
      actor.update(1 / fps);
      t += 1 / fps;
      frames++;
      if (actor.blinking && !was) blinks.push([]);
      if (actor.blinking) blinks.at(-1)!.push(actor.expressionValue("blink"));
      fps = pace.tick(1 / fps, { ...STILL, blink: actor.blinksWithin(blinkNear(easy)), body: actor.stirring }, easy);
    }
    expect(blinks.length).toBeGreaterThan(10);
    // Half shut, shut, and open again: each as it is at the full rate.
    for (const b of blinks) expect(b.map((w) => Math.round(w * 10))).toEqual([6, 9, 6, 3]);
    expect(frames / 60).toBeGreaterThan(least);
    expect(frames / 60).toBeLessThan(least + more);
  });

  /** A frame at the slowest rate is longer than any used to be told of: cut
   * short, he would breathe and sway a quarter slower. */
  it.each([FPS, CALM_FPS, EASY_FPS])("moves him as far in a minute at %s frames a second", (fps) => {
    const clock = new FakeClock();
    let moved = 0;
    const loop = new PacedLoop((dt) => void (moved += dt), fps, clock);
    loop.start();
    clock.advance(60_000);
    expect(Math.abs(moved - 60)).toBeLessThan(2 / fps);
    // After a stall he moves on by a frame and a half of it at the most.
    const before = moved;
    clock.t += 5000;
    clock.advance(1);
    expect(moved - before).toBeCloseTo(Math.max(MAX_DT, 1.5 / fps), 9);
    expect(1.5 / CALM_FPS, "as ever at the calm rate").toBeCloseTo(MAX_DT, 9);
  });
});

describe("whether he moves by more than his idle", () => {
  const after = (actor: VrmActor, seconds: number) => {
    for (let n = 0; n < seconds * FPS; n++) actor.update(1 / FPS);
    return actor.stirring;
  };

  it("is so from a look to where he has got to, and not for a hair's breadth", async () => {
    const actor = await VrmActor.load(placeholderBytes(), () => 0.5);
    expect(after(actor, 5)).toBe(false);
    for (const look of [{ yaw: 25, pitch: 0 }, { yaw: 25, pitch: -15 }, AHEAD, { yaw: 0, pitch: 15 }, AHEAD]) {
      actor.setLook(look);
      expect(after(actor, 1 / FPS), JSON.stringify(look)).toBe(true);
      expect(after(actor, 0.2)).toBe(true);
      expect(after(actor, 1.5)).toBe(false);
    }
    // His head's share of a look is what counts, against a degree.
    expect(SETTLED_DEG).toBe(1);
    for (const [far, is] of [[0.9, false], [1.1, true]] as const) {
      for (const look of [{ yaw: far / HEAD_SHARE_YAW, pitch: 0 }, { yaw: 0, pitch: -far / HEAD_SHARE_PITCH }]) {
        actor.setLook(look);
        actor.update(0);
        expect(actor.stirring, JSON.stringify(look)).toBe(is);
      }
    }
  });

  it("is so as he tilts his head to think, and as he straightens it", async () => {
    const actor = await VrmActor.load(placeholderBytes(), () => 0.5);
    actor.setPhase("thinking");
    expect(after(actor, 1 / FPS)).toBe(true);
    expect(after(actor, GLANCE_S + 2.5)).toBe(false);
    actor.setPhase("idle");
    expect(after(actor, 1 / FPS)).toBe(true);
    expect(after(actor, 1.5)).toBe(false);
  });

  it("is so for as long as a clip has him", async () => {
    const actor = await VrmActor.load(placeholderBytes(), () => 0.5);
    after(actor, 1);
    const still = new THREE.AnimationClip("still", 1, [new THREE.QuaternionKeyframeTrack(
      `${actor.vrm.humanoid.getNormalizedBoneNode("spine")!.name}.quaternion`, [0, 1], [0, 0, 0, 1, 0, 0, 0, 1])]);
    actor.play({ clip: still });
    expect(actor.stirring).toBe(true);
    expect(after(actor, 0.9)).toBe(true);
    expect(after(actor, 0.2)).toBe(false);
  });
});

describe("whether a mood is coming or going", () => {
  it("is so until it is there, and until it is gone", () => {
    const face = new Face();
    face.tick(OUT_MS);
    expect(face.easing).toBe(false);
    // With another to go first it takes as long as that one does.
    for (const [mood, ms] of [["pleased", IN_MS], ["weary", OUT_MS], [null, OUT_MS], ["alarmed", IN_MS], ["dry", OUT_MS]] as const) {
      face.set(mood);
      expect(face.easing, `${mood} asked for`).toBe(true);
      face.tick(ms - 20);
      expect(face.easing, `${mood}, nearly`).toBe(true);
      face.tick(21);
      expect(face.easing, `${mood}, there`).toBe(false);
      const there = JSON.stringify(face.faces());
      face.tick(5000);
      expect(JSON.stringify(face.faces()), `${mood}, for good`).toBe(there);
    }
    // One hardly there yet goes as slowly on a face of glyphs.
    face.set("pleased");
    face.tick(150);
    face.set(null);
    face.tick(OUT_MS - 20);
    expect(face.easing).toBe(true);
    expect(face.faces()[0]!.shown).toBeGreaterThan(0);
    face.tick(21);
    expect(face.easing).toBe(false);
  });
});

describe.each(Object.entries(RIGS))("his coat tails at half the rate, %s", (_, bytes) => {
  const SECONDS = 3;
  /** Where each of his springs is, every `every` seconds, as he swings his
   * hips and a leg back and lets them go, drawn at these frame times. */
  async function swing(frames: number[], limp = true): Promise<THREE.Vector3[][]> {
    const actor = await VrmActor.load(bytes(), () => 0.5);
    const { humanoid, meta } = actor.vrm;
    const k = meta.metaVersion === "0" ? -1 : 1;
    const track = (name: VRMHumanBoneName, angles: [number, number, number][]) => new THREE.QuaternionKeyframeTrack(
      `${humanoid.getNormalizedBoneNode(name)!.name}.quaternion`, [0, 0.3, 1.2],
      angles.flatMap(([x, y, z]) => new THREE.Quaternion().setFromEuler(new THREE.Euler(x * k, y, z * k)).toArray()));
    actor.play({ clip: new THREE.AnimationClip("swing", 1.2, [
      track("hips", [[0, 0, 0], [0, 0.6, 0.1], [0, 0, 0]]),
      track("leftUpperLeg", [[0, 0, 0], [0.7, 0, 0], [0, 0, 0]]),
    ]) });
    const joints = [...actor.vrm.springBoneManager!.joints].map((j) => j.child ?? j.bone);
    if (!limp) for (const j of [...actor.vrm.springBoneManager!.joints]) actor.vrm.springBoneManager!.deleteJoint(j);
    return frames.map((dt) => {
      actor.update(dt);
      return joints.map((j) => j.getWorldPosition(new THREE.Vector3()));
    });
  }
  const worst = (a: THREE.Vector3[][], b: THREE.Vector3[][]) =>
    Math.max(...a.flatMap((joints, i) => joints.map((p, j) => p.distanceTo(b[i]![j]!))));
  const full = () => swing(Array(SECONDS * FPS).fill(1 / FPS) as number[]);

  it("are where they would have been at the full one", async () => {
    const [often, seldom] = [await full(), await swing(Array(SECONDS * CALM_FPS).fill(1 / CALM_FPS) as number[])];
    expect(worst(seldom, often.filter((_, i) => i % 2 === 1))).toBeLessThan(1e-9);
    const stiff = await swing(Array(SECONDS * FPS).fill(1 / FPS) as number[], false);
    expect(worst(often, stiff), "and they swing").toBeGreaterThan(0.03);
  });

  /** In single steps they are 22 mm out or more. */
  it("are within 4 mm of it with frames as uneven as a timer's", async () => {
    // Pairs that come to two frames' worth, so that every other one ends at
    // the same moment as one at the full rate.
    const uneven = Array.from({ length: (SECONDS * CALM_FPS - 1) / 2 }, (_, i) => {
      const late = 0.004 * Math.sin(i * 2.4);
      return [1 / CALM_FPS + late, 1 / CALM_FPS - late];
    }).flat();
    const [often, seldom] = [await full(), await swing(uneven)];
    expect(worst(seldom.filter((_, i) => i % 2 === 1), often.filter((_, i) => i % 4 === 3))).toBeLessThan(4e-3);
  });
});

describe("his page", () => {
  const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
  const tick = main.slice(main.indexOf("const loop = new PacedLoop((dt) => {"), main.indexOf("\n}, FPS);"));

  it("sets the rate last thing in every frame", () => {
    expect(tick.endsWith(`
  // A fixed rate, if diagnostics.render sets one, once a frame is drawn.
  loop.setFps(render.fps ?? pace.tick(dt, {
    turn: !turn.ended || tour.active,
    bubble: bubbleClock.moving,
    mouth: speech.busy || mouth > 0 || murmur > 0,
    mood: face.easing,
    blink: actor?.blinksWithin(blinkNear(easy)) ?? false,
    body: actor?.stirring ?? false,
    arranging: status?.mode === "arrange",
    arriving: paintIn > 0,
    hop: hop.busy || !(dissolve?.whole ?? true),
  }, easy));`)).toBe(true);
    expect(main.split("setFps(").length - 1).toBe(1);
  });
});
