/**
 * His own body as it ships (public/fritz.vrm, built by desktop/model): it
 * loads, the actor can drive it, and it keeps within plan 18's budgets, so
 * a build that outgrows them never reaches the desk. CI never runs Blender:
 * tests/test_model_body.py checks that this file's shape and weights are
 * the ones its scripts and design make. His clips have their own tests
 * (acts.test.ts).
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import type { MToonMaterial, VRMHumanBoneName } from "@pixiv/three-vrm";
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { HEAD_SHARE_PITCH, HEAD_SHARE_YAW, MAX_PITCH, MAX_YAW } from "./look";
import { DRIFT_DEG, DRIFT_S, HIS_ARMS, VrmActor } from "./VrmActor";
import { checkShape, checkShapeFits } from "./shapeChecks";
import { asVrm0, fritzBytes, glbParts, standInForImages } from "./testModels";
import { Face, IN_MS, OUT_MS } from "./face";
import { MURMUR } from "./lipSync";
import type { MoodName } from "../shared/protocol";
import { loadAs } from "./wear";
import { MOTION_LEVELS } from "../divora/theme";

standInForImages();

const bytes = fritzBytes();
const { json, bin } = glbParts(bytes);
const load = () => loadAs(bytes, "fritz", () => 0.5);
const design = (name: string) =>
  JSON.parse(readFileSync(fileURLToPath(new URL(`../../model/design/${name}.json`, import.meta.url)), "utf8"));

function meshes(actor: VrmActor): THREE.Mesh[] {
  const found: THREE.Mesh[] = [];
  actor.vrm.scene.traverse((o) => void (o instanceof THREE.Mesh && found.push(o)));
  return found;
}

/** An accessor of four floats each, as the file has it. */
function vec4s(accessor: number): number[][] {
  const a = json.accessors[accessor];
  expect([a.type, a.componentType]).toEqual(["VEC4", 5126]);
  const view = json.bufferViews[a.bufferView];
  const at = bin.byteOffset + (view.byteOffset ?? 0) + (a.byteOffset ?? 0);
  const floats = new DataView(bin.buffer);
  return Array.from({ length: a.count }, (_, i) =>
    [0, 4, 8, 12].map((c) => floats.getFloat32(at + i * (view.byteStride ?? 16) + c, true)));
}

interface Binds {
  morphTargetBinds?: { node: number; index: number }[];
  materialColorBinds?: { material: number; type: string; targetValue: number[] }[];
  textureTransformBinds?: { material: number }[];
}
const expressions: [string, Binds][] = Object.entries({
  ...json.extensions.VRMC_vrm.expressions.preset, ...json.extensions.VRMC_vrm.expressions.custom,
});

describe("his own body", () => {
  it("is a VRM 1.0 with the bones the body drives", async () => {
    const { vrm } = await load();
    expect(vrm.meta.metaVersion).toBe("1");
    for (const bone of ["hips", "spine", "chest", "upperChest", "neck", "head", "leftShoulder", "rightShoulder",
      "leftUpperArm", "rightUpperArm", "leftLowerArm", "rightLowerArm", "leftHand", "rightHand", "leftUpperLeg",
      "rightUpperLeg", "leftLowerLeg", "rightLowerLeg", "leftFoot", "rightFoot"] as const) {
      expect(vrm.humanoid.getRawBoneNode(bone), bone).not.toBeNull();
    }
  });

  it("has three bones to each finger and thumb, for his clips to close his hands with", async () => {
    const { vrm } = await load();
    for (const side of ["left", "right"] as const) {
      for (const finger of ["Index", "Middle", "Ring", "Little"] as const) {
        for (const joint of ["Proximal", "Intermediate", "Distal"] as const) {
          expect(vrm.humanoid.getRawBoneNode(`${side}${finger}${joint}`), `${side}${finger}${joint}`).not.toBeNull();
        }
      }
      for (const joint of ["Metacarpal", "Proximal", "Distal"] as const) {
        expect(vrm.humanoid.getRawBoneNode(`${side}Thumb${joint}`), `${side}Thumb${joint}`).not.toBeNull();
      }
    }
  });

  it("stands on the ground, 1.9 m tall", async () => {
    const { bottom, top } = (await load()).bounds();
    expect(Math.abs(bottom)).toBeLessThan(0.02);
    expect(top - bottom).toBeGreaterThan(1.85);
    expect(top - bottom).toBeLessThan(1.95);
  });

  it("is a few boxes on his page, as the placeholder is, at any size", async () => {
    const actor = await load();
    checkShape("his own body", actor);
    checkShapeFits(actor);
  });

  it("stands with his arms where his proportion table hangs them", async () => {
    const { vrm } = await load();
    const { joints } = design("proportions");
    for (const [bone, joint] of [["UpperArm", "shoulderL"], ["LowerArm", "elbowL"], ["Hand", "wristL"]] as const) {
      for (const [side, mirror] of [["left", 1], ["right", -1]] as const) {
        const at = vrm.humanoid.getRawBoneNode(`${side}${bone}`)!.getWorldPosition(new THREE.Vector3());
        const [x, y, z] = joints[joint];
        expect(at.distanceTo(new THREE.Vector3(x * mirror, y, z)), `${side} ${joint}, in metres`).toBeLessThan(0.001);
      }
    }
  });

  /** His face as it shows: each layer's glow, how large its picture is
   * drawn, and where the picture's middle is, as he is seen from the front;
   * and by which expressions it is laid out anew, and how far. */
  function shows(actor: VrmActor) {
    const layers = meshes(actor).filter((m) => m.name.startsWith("Glyph"));
    return Object.fromEntries(layers.map(({ name, material, morphTargetDictionary, morphTargetInfluences }) => {
      const { emissive, emissiveIntensity, emissiveMap } = material as THREE.MeshStandardMaterial;
      const { offset, repeat } = emissiveMap!;
      // Sampled at uv x repeat + offset, in glTF's axes, whose v runs down.
      const move = [(0.5 - offset.x) / repeat.x - 0.5, 0.5 - (0.5 - offset.y) / repeat.y];
      const hangs = Object.fromEntries(Object.entries(morphTargetDictionary ?? {}).map(([by, i]) => [by, morphTargetInfluences![i]!]));
      return [name, { glow: emissive.r * emissiveIntensity, size: [1 / repeat.x, 1 / repeat.y], move, hangs }];
    }));
  }

  it("shows each of his expressions on his glyphs, as his design has it", async () => {
    const { expressions, flares, layers } = design("face");
    const asked = { ...expressions, ...flares };
    // As the desk sets them: his eyes turn this far once his head has its share.
    const gaze = { lookLeft: [1, 0], lookRight: [-1, 0], lookUp: [0, 1], lookDown: [0, -1] } as Record<string, number[]>;
    expect(Object.keys(asked).sort()).toEqual(["aa", "blink", "happy", "sad", "surprised", ...Object.keys(gaze), "glyph_flare", "glyph_swap"].sort());
    for (const name of [null, ...Object.keys(asked)]) {
      const actor = await load();
      const looks = gaze[name ?? ""];
      if (looks) actor.setLook({ yaw: MAX_YAW * looks[0]!, pitch: MAX_PITCH * looks[1]! });
      else if (name === "aa") actor.setMouth(1);
      else if (name) actor.setFace([{ names: [name], weight: 1 }]);
      for (let i = 0; i < 90; i++) actor.update(1 / 30);
      const now = shows(actor);
      expect(Object.keys(now).sort()).toEqual(layers.map((l: { name: string }) => l.name).sort());
      for (const layer of layers) {
        const { glow = layer.glow, size = 1, move = [0, 0] } = asked[name ?? ""]?.[layer.name] ?? {};
        const got = now[layer.name]!;
        const what = `${name ?? "at rest"}, ${layer.name}`;
        expect(got.glow, what).toBeCloseTo(glow, 5);
        [size].flat().concat(size).slice(0, 2).forEach((s: number, n: number) => expect(got.size[n], what).toBeCloseTo(s, 2));
        // His eyes stray a little by themselves, at any of them.
        move.forEach((m: number, n: number) => expect(Math.abs(got.move[n]! - m), what).toBeLessThan(0.01));
        const hung = Object.keys(asked).filter((e) => asked[e][layer.name]?.hang ?? asked[e][layer.name]?.stretch);
        expect(got.hangs, what).toEqual(Object.fromEntries(hung.map((e) => [e, e === name ? 1 : 0])));
      }
    }
  });

  it("has two rings change places, the marks within the dots, over nothing of his bow tie nor past his face's rim", async () => {
    const { layers, flares: { glyph_swap: swap } } = design("face");
    const [ring, dots, core] = ["GlyphRing", "GlyphDots", "GlyphCore"].map((name) => layers.find((l: { name: string }) => l.name === name));
    expect(ring.band[0], "at rest").toBeGreaterThan(dots.span[1]);
    const by = (name: string) => swap[name].stretch.map((s: number, _: number, [across]: number[]) => (expect(s, "round").toBe(across), s))[0];
    const [inner, outer] = [by("GlyphRing"), by("GlyphDots")];
    expect(ring.span[0] * inner, "clear of his bow tie, his mouth wide open").toBeGreaterThan((core.size / 2) * design("face").expressions.aa.GlyphCore.size);
    expect(ring.span[1] * inner).toBeLessThan(dots.band[0] * outer);
    expect(dots.span[1] * outer).toBeLessThanOrEqual(ring.span[1]);
    const actor = await load();
    const out = (name: string) => {
      const m = actor.vrm.scene.getObjectByName(name) as THREE.SkinnedMesh;
      const middle = new THREE.Vector3(), p = new THREE.Vector3(), { count } = m.geometry.getAttribute("position");
      for (let i = 0; i < count; i++) middle.add(m.getVertexPosition(i, p).divideScalar(count));
      return Math.max(...Array.from({ length: count }, (_, i) => m.getVertexPosition(i, p).distanceTo(middle)));
    };
    const was = [out("GlyphRing"), out("GlyphDots")];
    actor.setFace([{ names: ["glyph_swap"], weight: 1 }]);
    actor.update(1 / 30);
    expect(out("GlyphRing") / was[0]!).toBeCloseTo(inner, 2);
    expect(out("GlyphDots") / was[1]!).toBeCloseTo(outer, 2);
  });

  it("shows a mood whole, where a human face shows a share of it, and never two as more than one", async () => {
    const actor = await load();
    const face = new Face();
    const hangs = () => {
      const { glyph_swap: swap, ...moods } = shows(actor).GlyphRing!.hangs;
      expect(swap, "a clip's, and no mood's").toBe(0);
      return moods;
    };
    const run = (mood: MoodName | null, ms: number) => {
      face.set(mood);
      for (let t = 0; t < ms; t += 10) {
        face.tick(10);
        actor.setFace(face.faces());
        actor.update(0.01);
        expect(hangs().happy! + hangs().surprised! + hangs().sad!, `${mood}, ${t} ms`).toBeLessThanOrEqual(1 + 1e-9);
      }
    };
    run("pleased", IN_MS);
    expect(hangs()).toEqual({ happy: 1, surprised: 0, sad: 0 });
    run("weary", 200);
    run("alarmed", 100);
    run("weary", IN_MS);
    expect(hangs()).toEqual({ happy: 0, surprised: 0, sad: 1 });
    run(null, OUT_MS);
    expect(hangs()).toEqual({ happy: 0, surprised: 0, sad: 0 });
  });

  it("pulses his bow tie with his voice, more than a mouth would open, and softly to words with none", async () => {
    const actor = await load();
    const size = () => {
      actor.update(0);
      return shows(actor).GlyphCore!.size[0]!;
    };
    const [quiet, most, loud] = [0, 0.25, 1].map((open) => {
      actor.setMouth(open);
      return size();
    });
    expect(quiet).toBeCloseTo(1, 5);
    expect(most, "for most of what he says").toBeGreaterThan(1.1);
    expect(loud).toBeGreaterThan(most! + 0.2);
    actor.setMurmur(MURMUR);
    expect(size(), "his voice is the louder").toBeCloseTo(loud!, 5);
    actor.setMouth(0);
    const soft = size();
    expect(soft).toBeGreaterThan(1.1);
    expect(soft).toBeLessThan(loud!);
    for (const [beat, want] of [[NaN, 1], [-1, 1], [7, loud!]] as const) {
      actor.setMurmur(beat);
      expect(size(), `a beat of ${beat}`).toBeCloseTo(want, 5);
    }
    actor.setMurmur(MURMUR);
    actor.setMotion(0);
    expect(size(), "no motion, and nobody hears why").toBeCloseTo(1, 5);
    actor.setMouth(1);
    expect(size(), "but he is heard").toBeCloseTo(loud!, 5);
  });

  it("looks from the middle of his face", async () => {
    const actor = await load();
    actor.update(0);
    const core = meshes(actor).find((m) => m.name === "GlyphCore") as THREE.SkinnedMesh;
    actor.vrm.scene.updateMatrixWorld(true);
    const at = new THREE.Vector3();
    const { uv } = core.geometry.attributes as Record<string, THREE.BufferAttribute>;
    const middle = Array.from({ length: uv!.count }, (_, i) => i).find((i) => Math.hypot(uv!.getX(i) - 0.5, uv!.getY(i) - 0.5) < 1e-4)!;
    core.getVertexPosition(middle, at).applyMatrix4(core.matrixWorld);
    const from = actor.vrm.lookAt!.getLookAtWorldPosition(new THREE.Vector3());
    // The core lies that far behind it.
    const { gap } = design("face").layers.find((l: { name: string }) => l.name === "GlyphCore");
    expect(from.distanceTo(at)).toBeCloseTo(gap, 4);
    expect(from.z, "in front of it").toBeGreaterThan(at.z);
  });

  it("turns his glyphs by the motion he is set to, and holds them still at none", async () => {
    const actor = await load();
    const layers = design("face").layers as { name: string; turn?: { seconds: number; clockwise: boolean } }[];
    const phases = () => layers.map(({ name }) =>
      (meshes(actor).find((m) => m.name === name)!.material as THREE.ShaderMaterial).uniforms.uvAnimationRotationPhase.value as number);
    const turned = (motion: number) => {
      actor.setMotion(motion);
      const from = phases();
      for (let i = 0; i < 30; i++) actor.update(1 / 30);
      return phases().map((p, i) => p - from[i]!);
    };
    const second = layers.map(({ turn }) => (turn ? ((turn.clockwise ? 1 : -1) * 2 * Math.PI) / turn.seconds : 0));
    expect(second.some((s) => s > 0) && second.some((s) => s < 0), "one way and the other").toBe(true);
    for (const motion of [1, 0, 0.6, 1]) {
      turned(motion).forEach((by, i) => expect(by, `${layers[i]!.name} at ${motion}`).toBeCloseTo(motion * second[i]!, 5));
    }
  });
});

/** What he works with: each mesh, and the expressions that bring it out. */
const PROPS: Record<string, string[]> = {
  Tome: ["prop_tome", "tome_open", "page_lift", "page_turn"],
  Quill: ["prop_quill"],
  Watch: ["prop_watch", "watch_open", "watch_swing"],
  Chain: ["prop_chain", "chain_drawn", "chain_swing"],
  Writing: ["prop_line", ...design("props").line.marks.map((_: unknown, n: number) => `line_${n + 1}`)],
  Sigil: ["prop_sigil", "sigil_ground", ...[...design("props").sigil.marks, "middle"].map((_: unknown, n: number) => `sigil_${n + 1}`)],
  Hands: ["hands_trace", "hands_apart", "hands_down"],
  HandsSent: ["hands_go", "hands_away", "hands_gone"],
};
/** What his glyphs do for a clip, and not for a mood. */
const FLARES = Object.keys(design("face").flares);

describe("what he works with", () => {
  it("is brought out by expressions of its own, one morph each, whole", () => {
    const { custom } = json.extensions.VRMC_vrm.expressions;
    expect(Object.keys(custom).sort()).toEqual([...Object.values(PROPS).flat(), ...FLARES].sort());
    for (const [mesh, names] of Object.entries(PROPS)) {
      const node = json.nodes.findIndex((n: { name: string; mesh?: number }) => n.name === mesh && n.mesh !== undefined);
      expect(json.meshes[json.nodes[node].mesh].extras.targetNames, mesh).toEqual(names);
      names.forEach((name, index) => {
        expect(custom[name].morphTargetBinds, name).toEqual([{ node, index, weight: 1 }]);
        for (const other of ["materialColorBinds", "textureTransformBinds"]) expect(custom[name][other] ?? [], name).toEqual([]);
        expect(["overrideBlink", "overrideLookAt", "overrideMouth"].map((o) => custom[name][o] ?? "none"), name).toEqual(["none", "none", "none"]);
        expect(custom[name].isBinary ?? false, name).toBe(false);
      });
    }
  });

  it("is nowhere to be seen until then: each at one point, or next to it, inside him, his shape as it was without", async () => {
    const actor = await load();
    actor.update(0);
    actor.vrm.scene.updateMatrixWorld(true);
    const box = (of: THREE.Mesh[]) => {
      const b = new THREE.Box3();
      for (const m of of as THREE.SkinnedMesh[]) {
        m.skeleton.update();
        const p = new THREE.Vector3();
        for (let v = 0; v < m.geometry.getAttribute("position").count; v++) b.expandByPoint(m.getVertexPosition(v, p).applyMatrix4(m.matrixWorld));
      }
      return b;
    };
    const [props, him] = [meshes(actor).filter((m) => m.name in PROPS), meshes(actor).filter((m) => !(m.name in PROPS))];
    expect(props.map((m) => m.name).sort()).toEqual(Object.keys(PROPS).sort());
    const [with_, without] = [box(meshes(actor)), box(him)];
    expect(with_.min.distanceTo(without.min) + with_.max.distanceTo(without.max)).toBeLessThan(0.001);
    for (const m of props) {
      const size = box([m]).getSize(new THREE.Vector3());
      expect(size.length(), m.name).toBeLessThan(m.name.startsWith("Hands") ? 0.01 : 1e-6);
      // A line out from it goes out of him once more than it goes in, for
      // each part it is in, every part of him being closed.
      const at = box([m]).getCenter(new THREE.Vector3());
      const body = him.filter((h) => !h.name.startsWith("Glyph")) as THREE.SkinnedMesh[];
      const ray = new THREE.Ray(at, new THREE.Vector3(0.13, 0.21, 0.97).normalize());
      let out = 0;
      for (const h of new Set(body.map((b) => b.geometry))) {
        const skin = body.find((b) => b.geometry === h)!;
        const corner = Array.from({ length: h.getAttribute("position").count }, (_, v) => skin.getVertexPosition(v, new THREE.Vector3()).applyMatrix4(skin.matrixWorld));
        // Its outline is the same faces once more, as a group of its own.
        const faces = new Set(Array.from({ length: h.index!.count / 3 }, (_, i) => [0, 1, 2].map((k) => h.index!.getX(3 * i + k)).join()));
        for (const f of faces) {
          const [a, b, c] = f.split(",").map((v) => corner[Number(v)]!);
          if (ray.intersectTriangle(a!, b!, c!, false, new THREE.Vector3()) === null) continue;
          out += Math.sign(b!.clone().sub(a!).cross(c!.clone().sub(a!)).dot(ray.direction));
        }
      }
      expect(out, `${m.name}, inside him`).toBeGreaterThan(0);
    }
  });

  it("is lit in the theme's accent where it glows, with no outline, and shaded alike all round", async () => {
    const actor = await load();
    const made = new Set(meshes(actor).filter((m) => m.name in PROPS && !m.name.startsWith("Hands")).map((m) => m.material as MToonMaterial));
    expect(made.size, "one material for all of it").toBe(1);
    const [m] = made;
    expect(m!.name).toBe("GlyphProps");
    expect(m!.side).toBe(THREE.FrontSide);
    const file = json.materials.find((f: { name: string }) => f.name === "GlyphProps");
    const toon = file.extensions.VRMC_materials_mtoon;
    expect([toon.shadeColorFactor, toon.shadeMultiplyTexture.index]).toEqual(
      [file.pbrMetallicRoughness.baseColorFactor.slice(0, 3), file.pbrMetallicRoughness.baseColorTexture.index]);
    expect(file.emissiveFactor).toEqual([1, 1, 1]);
    actor.setTint("#ffffff", "#ff8000", 0.5);
    const { r, g, b } = new THREE.Color("#ff8000");
    expect(m!.emissive.r).toBeCloseTo(r, 5);
    expect(m!.emissive.g).toBeCloseTo(g, 5);
    expect(m!.emissive.b).toBeCloseTo(b, 5);
    expect(m!.parametricRimColorFactor.getHex(), "no rim light on it").toBe(0);
  });

  it("is seen through where it is his second hands, whose edges are lit in the theme's accent", async () => {
    const actor = await load();
    const made = new Set(meshes(actor).filter((o) => o.name.startsWith("Hands")).map((o) => o.material as MToonMaterial));
    expect(made.size, "one material for both pairs").toBe(1);
    const m = [...made][0]!;
    const { ghost } = design("props").hands;
    expect(m.name).toBe("GlyphGhost");
    expect([m.transparent, m.color.getHex(), m.side]).toEqual([true, 0, THREE.FrontSide]);
    expect(m.opacity).toBeCloseTo(ghost.alpha, 5);
    // With the nearest drawn first (fritz_props.py), or one finger would
    // show through another.
    expect(m.depthWrite).toBe(true);
    for (const accent of ["#ff8000", "#6d5bf0"]) {
      actor.setTint("#ffffff", accent, 0.5);
      const lit = new THREE.Color(accent).toArray();
      m.emissive.toArray().forEach((c, i) => expect(c).toBeCloseTo(ghost.glow * lit[i]!, 5));
      m.parametricRimColorFactor.toArray().forEach((c, i) => expect(c).toBeCloseTo(ghost.rim * lit[i]!, 5));
    }
    expect(m.parametricRimFresnelPowerFactor).toBeCloseTo(ghost.fresnel, 5);
    expect(m.rimLightingMixFactor, "lit so in any light").toBe(0);
  });
});

/** What swings on him, as design/springs.json says it. */
const DEG = 180 / Math.PI;
const [swings] = design("springs").springs;
const FRAME = 1 / 30;

/** Him, and how far each joint of his tails is turned from where it was
 * made, in degrees: back, and out to its own side. */
/** Him, at the motion given: below rich, his tails are plain springs. */
async function tailed(motion = MOTION_LEVELS.ambient) {
  const actor = await load();
  actor.setMotion(motion);
  const { vrm } = actor;
  const springs = [...vrm.springBoneManager!.joints];
  const made = new Map(springs.map((j) => [j, j.bone.quaternion.clone().invert()]));
  const turned = () => springs.map((j) => {
    const way = new THREE.Vector3(0, 1, 0).applyQuaternion(made.get(j)!.clone().multiply(j.bone.quaternion));
    const n = swings.bones.indexOf(j.bone.name.replace(/^right/, "left"));
    const out = Math.asin(way.x) * (j.bone.name.startsWith("left") ? 1 : -1);
    return { bone: j.bone.name, n, back: Math.atan2(way.z, way.y) * DEG, out: out * DEG };
  });
  const run = (frames: number, move: (frame: number) => void = () => {}) => {
    for (let i = 1; i <= frames; i++) {
      move(i);
      actor.update(FRAME);
    }
  };
  return { actor, vrm, springs, turned, run };
}

/** How many points of his tails are inside the rest of him: every part of
 * him is closed, so a line from one out behind him crosses an odd number of
 * his faces. */
function inside(actor: VrmActor): number {
  const all = meshes(actor).filter((m): m is THREE.SkinnedMesh => m instanceof THREE.SkinnedMesh);
  const of = (m: THREE.SkinnedMesh) => {
    const [joint, share] = [m.geometry.getAttribute("skinIndex"), m.geometry.getAttribute("skinWeight")];
    const tail = m.skeleton.bones.map((b) => b.name.includes("Tail"));
    return (v: number) => [0, 1, 2, 3].reduce((n, k) => n + (tail[joint.getComponent(v, k)] ? share.getComponent(v, k) : 0), 0);
  };
  const cloth = all.find((m) => {
    const tails = of(m);
    return Array.from({ length: m.geometry.getAttribute("position").count }, (_, v) => v).some((v) => tails(v) > 0);
  })!;
  actor.vrm.scene.updateMatrixWorld(true);
  cloth.skeleton.update();
  const share = of(cloth);
  const index = cloth.geometry.index!;
  const at = Array.from({ length: cloth.geometry.getAttribute("position").count }, (_, v) => cloth.getVertexPosition(v, new THREE.Vector3()));
  // Each face with the box it is in, seen from behind: most are nowhere near
  // a line, which is quick to see.
  const faces: { face: THREE.Vector3[]; box: THREE.Box2 }[] = [];
  for (let i = 0; i < index.count; i += 3) {
    const corners = [index.getX(i), index.getX(i + 1), index.getX(i + 2)];
    if (corners.some((v) => share(v) > 0)) continue;
    const face = corners.map((v) => at[v]!);
    faces.push({ face, box: new THREE.Box2().setFromPoints(face.map((p) => new THREE.Vector2(p.x, p.y))) });
  }
  const line = new THREE.Ray(new THREE.Vector3(), new THREE.Vector3(0, 0, -1));
  const hit = new THREE.Vector3();
  let found = 0;
  let points = 0;
  at.forEach((p, v) => {
    if (share(v) < 0.5) return; // where his coat and seat still hold it, it goes under them
    points++;
    line.origin.set(p.x + 1.3e-6, p.y + 1.7e-6, p.z);
    const seen = new THREE.Vector2(line.origin.x, line.origin.y);
    const crossed = faces.filter(({ face: [a, b, c], box }) => box.containsPoint(seen) && line.intersectTriangle(a!, b!, c!, false, hit));
    found += crossed.length % 2;
  });
  expect(points, "points of his tails").toBeGreaterThan(200);
  return found;
}

describe("his coat's tails", () => {
  it("drift a few degrees, slowly, at rich motion, so that they seem to breathe", async () => {
    const [rich, plain] = [await tailed(MOTION_LEVELS.rich), await tailed()];
    // Where an end is from his hips, which his sway turns.
    const end = (a: VrmActor) => a.vrm.humanoid.getRawBoneNode("hips")!.worldToLocal(a.vrm.scene.getObjectByName("leftTailEnd")!.getWorldPosition(new THREE.Vector3()));
    const pulled = (j: (typeof rich.springs)[number]) => j.settings.gravityDir.angleTo(new THREE.Vector3(0, -1, 0)) * DEG;
    const ends = { rich: [] as THREE.Vector3[], plain: [] as THREE.Vector3[] };
    let most = 0, fastest = 0, was = rich.springs.map(pulled);
    for (let s = 1; s <= 60; s++) {
      rich.run(30);
      plain.run(30);
      if (s > 5) for (const [a, at] of [[rich, ends.rich], [plain, ends.plain]] as const) at.push(end(a.actor));
      const now = rich.springs.map(pulled);
      most = Math.max(most, ...now);
      fastest = Math.max(fastest, ...now.map((p, n) => Math.abs(p - was[n]!)));
      was = now;
      for (const j of plain.springs) expect(pulled(j), "straight down below rich").toBe(0);
    }
    expect([DRIFT_DEG, DRIFT_S]).toEqual([6, [37, 23]]);
    expect(most).toBeGreaterThan(DRIFT_DEG);
    expect(most).toBeLessThanOrEqual(DRIFT_DEG * Math.SQRT2 + 1e-6);
    expect(fastest, "degrees in a second").toBeLessThan(2);
    const [x, , z] = new THREE.Box3().setFromPoints(ends.rich).getSize(new THREE.Vector3()).toArray();
    expect([x > 0.015, z > 0.04, z < 0.12], `${x}, ${z}`).toEqual([true, true, true]);
    expect(new THREE.Box3().setFromPoints(ends.plain).getSize(new THREE.Vector3()).length(), "a plain spring is still").toBeLessThan(0.001);
    rich.actor.setMotion(MOTION_LEVELS.ambient);
    rich.run(1);
    for (const j of rich.springs) expect(pulled(j), "and straight down again once there is less").toBeCloseTo(0, 9);
    const [one] = rich.springs;
    one!.settings.gravityDir.set(1, 0, 0);
    rich.run(30);
    expect(one!.settings.gravityDir.toArray(), "and then left alone").toEqual([1, 0, 0]);
  });

  it("are two chains of springs, with his legs to meet", async () => {
    const { vrm, springs } = await tailed();
    expect(springs.map((j) => j.bone.name).sort()).toEqual(
      ["left", "right"].flatMap((side) => swings.bones.slice(0, -1).map((b: string) => b.replace("left", side))).sort());
    expect(vrm.springBoneManager!.colliders).toHaveLength(4);
    for (const j of springs) {
      expect(j.colliderGroups.flatMap((g) => g.colliders), j.bone.name).toHaveLength(4);
      expect(j.limit, j.bone.name).not.toBeNull();
    }
  });

  it("hang where they were made, and are still", async () => {
    const { actor, turned, run } = await tailed();
    run(90);
    const then = turned();
    for (const t of then) expect(Math.hypot(t.back, t.out), t.bone).toBeLessThan(1);
    run(1);
    turned().forEach((t, i) => expect(Math.hypot(t.back - then[i]!.back, t.out - then[i]!.out), t.bone).toBeLessThan(0.01));
    expect(inside(actor)).toBe(0);
  });

  it("turn as far as his design lets them each way, and no further, however hard they are pulled", async () => {
    // Each bone pulled its own way, square to where it was made: behind it
    // is its z, and to his left its x.
    for (const [way, x, z] of [["back", 0, 1], ["forward", 0, -1], ["out", 1, 0], ["in", -1, 0]] as const) {
      const { springs, turned, run } = await tailed();
      const pulls = springs.map((j) => ({ j, made: j.bone.quaternion.clone(), side: j.bone.name.startsWith("left") ? 1 : -1 }));
      for (const { j } of pulls) {
        j.settings.gravityPower = 50;
        j.colliderGroups = []; // his legs would stop them first
      }
      run(60, () => {
        for (const { j, made, side } of pulls) {
          j.settings.gravityDir.set(x * side, 0, z).applyQuaternion(made)
            .applyQuaternion(j.bone.parent!.getWorldQuaternion(new THREE.Quaternion()));
        }
      });
      for (const t of turned()) {
        const far = { back: t.back, forward: -t.back, out: t.out, in: -t.out }[way];
        // Pulled in, against no room at all, it slips a little back, where
        // its limit is about a degree off.
        expect(Math.abs(far - swings[way][t.n]), `${t.bone} ${way}: ${far}°`).toBeLessThan(way === "in" ? 1.5 : 1);
      }
    }
  });

  it("drop toward the floor as he bows, and don't stand out behind him with his back", async () => {
    const { actor, vrm, run } = await tailed();
    const bow = 20 / DEG;
    actor.strike({ hips: [bow, 0, 0], leftUpperLeg: [-bow, 0, 0], rightUpperLeg: [-bow, 0, 0] }); // they stay upright
    run(90);
    expect(vrm.humanoid.getNormalizedBoneNode("hips")!.rotation.x).toBeCloseTo(bow, 3);
    for (const side of ["left", "right"]) {
      for (const [bone, next] of [["Tail2", "Tail3"], ["Tail3", "TailEnd"]]) {
        const [from, to] = [bone, next].map((b) => vrm.scene.getObjectByName(side + b)!.getWorldPosition(new THREE.Vector3()));
        const down = to!.sub(from!).angleTo(new THREE.Vector3(0, -1, 0)) * DEG;
        expect(down, `${side}${bone}, from straight down`).toBeLessThan(10);
      }
    }
    expect(inside(actor)).toBe(0);
  });

  it("lie along a leg he moves as far as the README lets a clip, not in it", async () => {
    const swung = async (back: number, aside: number, colliders = true) => {
      const { actor, vrm, springs, run } = await tailed();
      if (!colliders) for (const j of springs) j.colliderGroups = [];
      const leg = vrm.humanoid.getNormalizedBoneNode("leftUpperLeg")!;
      let worst = 0;
      run(40, (i) => {
        leg.rotation.x = Math.min(1, i / 9) * (back / DEG);
        leg.rotation.z = Math.min(1, i / 9) * (aside / DEG);
        // On the way, as his leg stops, while his tail still swings, and at rest.
        if ((colliders ? [5, 8, 9, 10, 13, 20, 40] : [40]).includes(i)) worst = Math.max(worst, inside(actor));
      });
      return worst;
    };
    for (const [back, aside] of [[35, 0], [30, 5], [0, 10], [25, -15]] as const) {
      expect(await swung(back, aside), `${back}° back, ${aside}° out`).toBe(0);
    }
    for (const [back, aside] of [[35, 0], [25, -15]] as const) {
      expect(await swung(back, aside, false), `${back}° back, ${aside}° out, without his legs to meet`).toBeGreaterThan(10);
    }
    // Two to four seconds on GitHub's machines, which can be slower still.
  }, 30_000);

  it("trail behind him as he steps, flare as he steps aside, and settle", async () => {
    const step = async (axis: "x" | "z") => {
      const { vrm, turned, run } = await tailed();
      const most = new Map<string, { back: number; out: number }>();
      run(15, (i) => {
        vrm.scene.position[axis] = 0.3 * Math.min(1, i / 9);
        for (const t of turned()) {
          const m = most.get(t.bone) ?? { back: 0, out: 0 };
          most.set(t.bone, { back: Math.max(m.back, t.back), out: i <= 9 ? Math.max(m.out, t.out) : m.out });
        }
      });
      run(60);
      for (const t of turned()) expect(Math.hypot(t.back, t.out), `${t.bone}, two seconds on`).toBeLessThan(1);
      return (bone: string) => most.get(bone)!;
    };
    const ahead = await step("z");
    for (const side of ["left", "right"]) expect(ahead(`${side}Tail1`).back, side).toBeGreaterThan(8);
    const aside = await step("x"); // to his left: his right tail is left behind, and his left one keeps off it
    expect(aside("rightTail1").out).toBeGreaterThan(4);
    expect(aside("leftTail1").out).toBeLessThan(2);
  });
});

describe("his own body's budgets", () => {
  it("at most 6 MB, 30,000 triangles, 12 materials and 32 draw calls", async () => {
    expect(bytes.byteLength).toBeLessThanOrEqual(6 * 1024 * 1024);
    const all = meshes(await load());
    const triangles = all.reduce((n, m) => n + (m.geometry.index ?? m.geometry.getAttribute("position")).count / 3, 0);
    expect(triangles).toBeGreaterThan(10_000); // counted, not missed
    expect(triangles).toBeLessThanOrEqual(30_000);
    expect(json.materials.length).toBeLessThanOrEqual(12);
    // An outlined mesh is drawn once more for its outline: a group each.
    const draws = all.reduce((n, m) => n + Math.max(1, m.geometry.groups.length), 0);
    expect(draws).toBeGreaterThanOrEqual(4); // his clothes, their outline, what has none, his glyphs
    expect(draws).toBeLessThanOrEqual(32);
  });

  it("textures of at most 1024 a side, read from their own bytes", () => {
    expect(json.images.length).toBeGreaterThan(0);
    for (const image of json.images) {
      // PNG: its size is in the header, at 16.
      expect(image.mimeType, image.name).toBe("image/png");
      const view = json.bufferViews[image.bufferView];
      const png = new DataView(bin.buffer, bin.byteOffset + (view.byteOffset ?? 0), view.byteLength);
      expect(png.getUint32(0), image.name).toBe(0x89504e47);
      for (const side of [png.getUint32(16), png.getUint32(20)]) {
        expect(side, image.name).toBeGreaterThan(0);
        expect(side, image.name).toBeLessThanOrEqual(1024);
      }
    }
  });

  it("stands with his fingers a little bent toward his palms, on a VRM 0.x rig too", async () => {
    for (const bytes of [fritzBytes(), asVrm0(fritzBytes())]) {
      const { vrm } = await VrmActor.load(bytes, () => 0.5, HIS_ARMS);
      vrm.scene.updateMatrixWorld(true);
      const at = (name: string) => vrm.humanoid.getRawBoneNode(name as VRMHumanBoneName)!.getWorldPosition(new THREE.Vector3());
      for (const side of ["left", "right"]) {
        // His arms hang, so his palms face his sides.
        const toPalm = side === "left" ? -1 : 1;
        for (const finger of ["Index", "Middle", "Ring", "Little"]) {
          const [knuckle, mid, tip] = ["Proximal", "Intermediate", "Distal"].map((joint) => at(`${side}${finger}${joint}`));
          const along = mid!.clone().sub(knuckle!).normalize(), end = tip!.clone().sub(mid!).normalize();
          const bend = along.angleTo(end) * DEG;
          expect(bend, `${side} ${finger}`).toBeCloseTo(15, 0);
          expect((end.x - along.x) * toPalm, `${side} ${finger}, toward his palm`).toBeGreaterThan(0.1);
          // And each of its joints that way, by its own share.
          const turns = ["Proximal", "Intermediate", "Distal"].map((joint) =>
            vrm.humanoid.getNormalizedBoneNode(`${side}${finger}${joint}` as VRMHumanBoneName)!.rotation.z * DEG);
          const way = Math.sign(turns[1]!);
          expect(turns.map((t) => Math.round(t * way)), `${side} ${finger}`).toEqual([10, 15, 10]);
        }
      }
    }
  });

  it("every mesh on his bones: four to a vertex at most, their weights whole, and no morphs but his rings' and his props'", async () => {
    for (const mesh of meshes(await load())) {
      expect(mesh, mesh.name).toBeInstanceOf(THREE.SkinnedMesh);
      expect(Object.keys(mesh.morphTargetDictionary ?? {}), mesh.name).toEqual({ GlyphRing: ["happy", "surprised", "sad", "glyph_swap"], GlyphDots: ["glyph_swap"] }[mesh.name] ?? PROPS[mesh.name] ?? []);
      // They cost on every vertex of their mesh.
      if (mesh.name.startsWith("Glyph")) expect(mesh.geometry.getAttribute("position").count).toBeLessThan(200);
      if (mesh.name in PROPS) expect(mesh.geometry.getAttribute("position").count, mesh.name).toBeLessThan(1000);
    }
    // From the file's own bytes: three.js makes them whole as it loads.
    for (const { name, primitives } of json.meshes) {
      for (const { attributes } of primitives) {
        // A second set of four is where a fifth bone would be.
        expect(attributes, name).not.toHaveProperty("JOINTS_1");
        let off = 0;
        for (const four of vec4s(attributes.WEIGHTS_0)) off = Math.max(off, Math.abs(four.reduce((a, w) => a + w) - 1));
        expect(off, `${name}: the furthest a vertex's weights are from 1`).toBeLessThan(1e-3);
      }
    }
  });

  it("helper bones at his shoulders and elbows, each turned by its constraint", async () => {
    const { vrm } = await load();
    expect(vrm.nodeConstraintManager?.constraints.size ?? 0).toBeGreaterThanOrEqual(4);
  });

  it("an outline round his clothes alone, which takes the theme's lean", async () => {
    const actor = await load();
    const lines = meshes(actor).flatMap((m) => (Array.isArray(m.material) ? m.material : []))
      .filter((m): m is MToonMaterial => (m as MToonMaterial).isOutline);
    expect(lines.map((m) => m.name)).toEqual(["Cloth (Outline)"]);
    // Lit, its colour would be lost in the black it is drawn round.
    expect(lines[0]!.outlineLightingMixFactor).toBe(0);
    const own = lines[0]!.outlineColorFactor.clone();
    actor.setTint("#ffffff", "#000000", 0);
    expect(lines[0]!.outlineColorFactor.r).toBeGreaterThan(own.r + 0.3);
  });

  it("MToon on every material", () => {
    for (const m of json.materials) expect(m.extensions, m.name).toHaveProperty("VRMC_materials_mtoon");
  });

  it("expressions that bind each thing once, on materials of one part each", () => {
    const bound = new Set<number>();
    for (const [name, e] of expressions) {
      const laid = (e.morphTargetBinds ?? []).map((b) => `${b.node} ${b.index}`);
      expect(new Set(laid).size, `${name}: a morph bound twice`).toBe(laid.length);
      const colours = (e.materialColorBinds ?? []).map((b) => `${b.material} ${b.type}`);
      expect(new Set(colours).size, `${name}: a colour bound twice`).toBe(colours.length);
      const moves = (e.textureTransformBinds ?? []).map((b) => b.material);
      expect(new Set(moves).size, `${name}: a texture bound twice`).toBe(moves.length);
      for (const b of [...(e.materialColorBinds ?? []), ...(e.textureTransformBinds ?? [])]) bound.add(b.material);
    }
    expect(bound.size, "his glyphs are bound").toBeGreaterThan(0);
    // three-vrm binds once a mesh part: a material on two would be bound twice.
    const parts = json.meshes.flatMap((m: { primitives: { material: number }[] }) => m.primitives.map((p) => p.material));
    for (const material of bound) {
      expect(parts.filter((p: number) => p === material), json.materials[material].name).toHaveLength(1);
    }
  });

  it("glows, and only his glyphs: at full strength, through a picture, over a black that reflects nothing", () => {
    const glowing = json.materials.filter((m: { name: string; emissiveFactor?: number[] }) =>
      !["GlyphProps", "GlyphGhost"].includes(m.name) && (m.emissiveFactor ?? [0, 0, 0]).some((c) => c > 0));
    const layers = design("face").layers as { name: string; glow: number }[];
    expect(glowing.map((m: { name: string }) => m.name).sort()).toEqual(layers.map((l) => l.name).sort());
    for (const m of glowing) {
      const { glow } = layers.find((l) => l.name === m.name)!;
      for (const c of m.emissiveFactor) expect(c, m.name).toBeCloseTo(glow, 5);
      expect(m.pbrMetallicRoughness.baseColorFactor, m.name).toEqual([0, 0, 0, 1]);
      expect(m.extensions.VRMC_materials_mtoon.shadeColorFactor, m.name).toEqual([0, 0, 0]);
      // Read from its smaller copies (9987: between two of them), or its
      // marks would flicker as they turn: on the desk they are that small.
      expect(json.samplers[json.textures[m.emissiveTexture.index].sampler].minFilter, m.name).toBe(9987);
      // three.js multiplies the glow by this; absent, it is 1.
      expect(m.extensions.KHR_materials_emissive_strength?.emissiveStrength ?? 1, m.name).toBe(1);
      expect(m, m.name).toHaveProperty("emissiveTexture");
    }
  });

  it("has only his moods and a clip's flare light his glyphs: what moves fast never changes their glow", () => {
    const lighting = expressions.filter(([, e]) => (e.materialColorBinds ?? []).length > 0).map(([name]) => name);
    expect(lighting.sort()).toEqual(["glyph_flare", "happy", "sad", "surprised"]);
    expect(FLARES).toEqual(["glyph_flare", "glyph_swap"]);
    // Nor does either of a clip's own do what the other does.
    const { custom } = json.extensions.VRMC_vrm.expressions;
    const does = (name: string) => ["morphTargetBinds", "materialColorBinds", "textureTransformBinds"].filter((b) => (custom[name][b] ?? []).length > 0);
    expect(FLARES.map(does)).toEqual([["materialColorBinds"], ["morphTargetBinds"]]);
  });

  it("looks with his glyphs, as far as the desk turns his eyes", () => {
    const { lookAt } = json.extensions.VRMC_vrm;
    const { look } = design("face");
    expect(lookAt.type).toBe("expression");
    expect(look).toEqual({ yaw: MAX_YAW * (1 - HEAD_SHARE_YAW), pitch: MAX_PITCH * (1 - HEAD_SHARE_PITCH) });
    for (const way of ["HorizontalInner", "HorizontalOuter", "VerticalDown", "VerticalUp"]) {
      const inputMaxValue = way.startsWith("H") ? look.yaw : look.pitch;
      expect(lookAt[`rangeMap${way}`], way).toEqual({ inputMaxValue, outputScale: 1 });
    }
  });

  it("glows in grey, so the accent can colour it", () => {
    const glows = json.materials.map((m: { emissiveFactor?: number[] }) => m.emissiveFactor ?? [0, 0, 0]);
    for (const [, e] of expressions) {
      for (const b of e.materialColorBinds ?? []) if (b.type === "emissionColor") glows.push(b.targetValue.slice(0, 3));
    }
    expect(glows.some(([r]: number[]) => r > 0), "something glows").toBe(true);
    for (const [r, g, b] of glows) expect([g, b]).toEqual([r, r]);
  });
});

describe("his own body's licence", () => {
  it("is his design's: his author's to use, and nobody's to pass on or change", () => {
    const said = design("meta");
    const meta = json.extensions.VRMC_vrm.meta;
    for (const field of ["name", "version", "authors", "avatarPermission", "commercialUsage", "creditNotation",
      "allowRedistribution", "modification"]) {
      expect(meta[field], field).toEqual(said[field]);
    }
    expect(meta.copyrightInformation).toBe(said.copyright);
    expect([meta.avatarPermission, meta.allowRedistribution, meta.modification]).toEqual(["onlyAuthor", false, "prohibited"]);
  });
});
