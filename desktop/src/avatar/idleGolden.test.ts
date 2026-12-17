/**
 * His idle, kept (plans/18-fritz-model.md, M4): the placeholder (VRM 1.0)
 * and its VRM 0.x copy, through a minute at 30 fps of a set script of looks,
 * turns and motion settings; how each bone he holds and moves by himself is
 * turned, once a second, against idleGolden.json, written by the code from
 * before he could play clips. Breathing, sway, gaze, glance and tilt are
 * laid over whatever a clip does now, and with no clip they must come out
 * as they did.
 *
 * Only when a change to his idle is meant: IDLE_GOLDEN=write writes the file
 * again from this run, and says so.
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { Gaze } from "./look";
import type { Phase } from "./state";
import { asVrm0, placeholderBytes } from "./testModels";
import { VrmActor } from "./VrmActor";

const FILE = fileURLToPath(new URL("./idleGolden.json", import.meta.url));
const FPS = 30;
const SECONDS = 60;
/** Degrees apart two turns may be. */
const CLOSE = 1e-4;

/** What moves by itself, then what only hangs. */
const MOVING = ["hips", "chest", "upperChest", "leftShoulder", "rightShoulder", "head"] as const;
const HANGING = ["leftUpperArm", "leftLowerArm", "rightUpperArm", "rightLowerArm"] as const;

/** From each second on: where he looks, the turn, and the motion setting. */
const SCRIPT: Record<number, { look?: Gaze; phase?: Phase; motion?: number }> = {
  3: { look: { yaw: 30, pitch: -10 } },
  9: { look: { yaw: -35, pitch: 20 } },
  14: { phase: "thinking" },
  21: { phase: "speaking", look: { yaw: 5, pitch: 5 } },
  26: { phase: "idle" },
  30: { motion: 0.35, look: { yaw: -20, pitch: -20 } },
  34: { phase: "thinking" },
  40: { phase: "idle", motion: 0 },
  47: { motion: 1 },
  52: { look: { yaw: 0, pitch: 0 } },
};

/** Each second's bones, and "0" as he is loaded: [x, y, z, w], w >= 0. */
type Trace = Record<string, Record<string, number[]>>;

function turns(actor: VrmActor, bones: readonly (typeof MOVING | typeof HANGING)[number][]): Record<string, number[]> {
  return Object.fromEntries(bones.map((name) => {
    const q = actor.vrm.humanoid.getNormalizedBoneNode(name)!.quaternion.toArray() as number[];
    return [name, q.map((c) => Number((q[3]! < 0 ? -c : c).toFixed(10)))];
  }));
}

async function trace(bytes: ArrayBuffer): Promise<Trace> {
  const actor = await VrmActor.load(bytes, () => 0.5);
  const out: Trace = { 0: turns(actor, [...MOVING, ...HANGING]) };
  for (let s = 0; s < SECONDS; s++) {
    const { look, phase, motion } = SCRIPT[s] ?? {};
    if (look) actor.setLook(look);
    if (phase) actor.setPhase(phase);
    if (motion !== undefined) actor.setMotion(motion);
    for (let n = 0; n < FPS; n++) actor.update(1 / FPS);
    out[s + 1] = turns(actor, s + 1 === SECONDS ? [...MOVING, ...HANGING] : MOVING);
  }
  return out;
}

/** The angle between two turns, in degrees: by the sine, which a small one
 * leaves exact. */
function apart(a: number[], b: number[]): number {
  const [p, q] = [a, b].map((c) => new THREE.Quaternion().fromArray(c).normalize());
  const { x, y, z } = p!.conjugate().multiply(q!);
  return THREE.MathUtils.radToDeg(2 * Math.asin(Math.min(1, Math.hypot(x, y, z))));
}

const RIGS = { "VRM 1.0": () => placeholderBytes(), "VRM 0.x": () => asVrm0(placeholderBytes()) } as const;

describe("his idle, against the golden trace", () => {
  it("moves as it did before he could play clips, in both rigs", async () => {
    const now: Record<string, Trace> = {};
    for (const [rig, bytes] of Object.entries(RIGS)) now[rig] = await trace(bytes());

    if (process.env.IDLE_GOLDEN === "write") {
      const lines = Object.entries(now).map(([rig, t]) =>
        `${JSON.stringify(rig)}: {\n${Object.entries(t).map(([s, b]) => ` ${JSON.stringify(s)}: ${JSON.stringify(b)}`).join(",\n")}\n}`);
      writeFileSync(FILE, `{\n${lines.join(",\n")}\n}\n`);
      console.warn(`idleGolden: wrote ${FILE}`);
      return;
    }
    expect(existsSync(FILE), "idleGolden.json is missing").toBe(true);
    const kept = JSON.parse(readFileSync(FILE, "utf8")) as Record<string, Trace>;
    expect(Object.keys(now)).toEqual(Object.keys(kept));
    for (const [rig, t] of Object.entries(kept)) {
      expect(Object.keys(now[rig]!), rig).toEqual(Object.keys(t));
      for (const [s, bones] of Object.entries(t)) {
        expect(Object.keys(now[rig]![s]!), `${rig}, ${s} s`).toEqual(Object.keys(bones));
        for (const [bone, q] of Object.entries(bones)) {
          expect(apart(now[rig]![s]![bone]!, q), `${rig}, ${s} s, ${bone}`).toBeLessThanOrEqual(CLOSE);
        }
      }
    }
  });

  it("is a trace worth keeping: each bone moves, and the gaze, the tilt and the stillness are in it", () => {
    const kept = JSON.parse(readFileSync(FILE, "utf8")) as Record<string, Trace>;
    for (const [rig, t] of Object.entries(kept)) {
      for (const bone of MOVING) {
        const most = Math.max(...Object.values(t).map((b) => apart(b[bone]!, t["0"]![bone]!)));
        expect(most, `${rig}, ${bone}`).toBeGreaterThan(0.4);
      }
      const head = (s: number) => new THREE.Euler().setFromQuaternion(new THREE.Quaternion().fromArray(t[s]!.head!));
      expect(head(9).y, `${rig}: he looks to the right`).toBeGreaterThan(0.1);
      expect(head(14).y, `${rig}: and to the left`).toBeLessThan(-0.1);
      expect(Math.abs(head(20).z), `${rig}: he tilts his head, thinking`).toBeGreaterThan(0.06);
      expect(Math.abs(head(47).y) + Math.abs(head(47).z), `${rig}: with no motion he looks ahead`).toBeLessThan(0.001);
    }
  });
});
