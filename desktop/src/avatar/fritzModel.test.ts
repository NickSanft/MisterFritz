/**
 * His own body as it ships (public/fritz.vrm, built by desktop/model): it
 * loads, the actor can drive it, and it keeps within plan 18's budgets, so
 * a build that outgrows them never reaches the desk. CI never runs Blender:
 * tests/test_model_body.py checks that this file's shape and weights are
 * the ones its scripts and design make.
 *
 * Still to come, with what they check: his springs (M2c), his whole face and its look-at by expression (M3), and his props
 * and clips (M4 on).
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import type { MToonMaterial } from "@pixiv/three-vrm";
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { VrmActor } from "./VrmActor";
import { checkShape, checkShapeFits } from "./shapeChecks";
import { fritzBytes, glbParts, standInForImages } from "./testModels";
import { loadAs } from "./wear";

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
  morphTargetBinds?: unknown[];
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

  it("shows his voice and his mood on his glyphs", async () => {
    const actor = await load();
    const ring = meshes(actor).find((m) => m.name === "GlyphRing")!.material as THREE.MeshStandardMaterial;
    const now = () => [ring.emissive.r * ring.emissiveIntensity, ring.emissiveMap!.repeat.x];
    const drawn = (mouth: number, happy: number) => {
      actor.setMouth(mouth);
      actor.setFace([{ names: ["happy"], weight: happy }]);
      actor.update(1 / 30);
      return now();
    };
    const face = design("face");
    const [rest, size] = drawn(0, 0);
    expect(rest).toBeCloseTo(face.glow);
    expect(size).toBeCloseTo(1);
    expect(drawn(1, 0)[1], "speaking").toBeCloseTo(face.binds.aa.scale);
    const [glow, shut] = drawn(0, 1);
    expect(glow, "happy").toBeCloseTo(face.binds.happy.glow);
    expect(shut).toBeCloseTo(1);
  });

  it("turns his glyphs by the motion he is set to, and holds them still at none", async () => {
    const actor = await load();
    const ring = meshes(actor).find((m) => m.name === "GlyphRing")!.material as THREE.ShaderMaterial;
    const turned = (motion: number) => {
      actor.setMotion(motion);
      const from = ring.uniforms.uvAnimationRotationPhase.value as number;
      for (let i = 0; i < 30; i++) actor.update(1 / 30);
      return (ring.uniforms.uvAnimationRotationPhase.value as number) - from;
    };
    const second = (2 * Math.PI) / design("face").ring.periodSeconds;
    expect(Math.abs(turned(1))).toBeCloseTo(second, 5);
    expect(turned(0)).toBe(0);
    expect(Math.abs(turned(0.6))).toBeCloseTo(0.6 * second, 5);
    expect(Math.abs(turned(1)), "its own speed again").toBeCloseTo(second, 5);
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

  it("every mesh on his bones: four to a vertex at most, their weights whole, and no morphs", async () => {
    for (const mesh of meshes(await load())) {
      expect(mesh, mesh.name).toBeInstanceOf(THREE.SkinnedMesh);
      expect(mesh.geometry.morphAttributes, mesh.name).toEqual({});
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
      expect(e.morphTargetBinds ?? [], name).toEqual([]);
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
    const glowing = json.materials.filter((m: { emissiveFactor?: number[] }) => (m.emissiveFactor ?? [0, 0, 0]).some((c) => c > 0));
    expect(glowing.map((m: { name: string }) => m.name)).toEqual(["GlyphRing"]);
    for (const m of glowing) {
      // three.js multiplies the glow by this; absent, it is 1.
      expect(m.extensions.KHR_materials_emissive_strength?.emissiveStrength ?? 1, m.name).toBe(1);
      expect(m, m.name).toHaveProperty("emissiveTexture");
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
