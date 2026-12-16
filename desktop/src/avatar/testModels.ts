/**
 * Models for the tests (never imported by the page): his own body's and the
 * placeholder's bytes, as committed, and the placeholder rewritten as a VRM
 * 0.x export.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { vi } from "vitest";

function shippedBytes(name: string): ArrayBuffer {
  const b = readFileSync(fileURLToPath(new URL(`../../public/${name}.vrm`, import.meta.url)));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
}

export const placeholderBytes = (): ArrayBuffer => shippedBytes("placeholder");
/** His own body, built by desktop/model (plans/18-fritz-model.md). */
export const fritzBytes = (): ArrayBuffer => shippedBytes("fritz");

/** GLTFLoader decodes a model's images with the browser's own decoder, which
 * node hasn't: stand in for it with a picture of the right size and no
 * pixels. Call it before loading a model with textures (his own body has
 * six; the placeholder none). */
export function standInForImages(): void {
  vi.stubGlobal("self", globalThis);
  vi.stubGlobal("createImageBitmap", async (image: Blob) => {
    const png = new DataView(await image.arrayBuffer());
    return { width: png.getUint32(16), height: png.getUint32(20), close: () => undefined };
  });
}

/** What a GLB holds: its glTF, and the bytes its views are cut from. */
export function glbParts(glb: ArrayBuffer): { json: any; bin: Uint8Array } {
  const view = new DataView(glb);
  const jsonLength = view.getUint32(12, true);
  const binAt = 20 + jsonLength;
  return {
    json: JSON.parse(new TextDecoder().decode(new Uint8Array(glb, 20, jsonLength))),
    bin: new Uint8Array(glb, binAt + 8, view.getUint32(binAt, true)),
  };
}

/** A GLB of a glTF and its bytes: what `glbParts` takes apart. */
export function glbOf({ json, bin }: { json: unknown; bin: Uint8Array }): ArrayBuffer {
  const text = new TextEncoder().encode(JSON.stringify(json));
  const textPad = (4 - (text.length % 4)) % 4;
  const binPad = (4 - (bin.length % 4)) % 4;
  const total = 12 + 8 + text.length + textPad + 8 + bin.length + binPad;
  const out = new Uint8Array(total);
  const o = new DataView(out.buffer);
  o.setUint32(0, 0x46546c67, true);
  o.setUint32(4, 2, true);
  o.setUint32(8, total, true);
  o.setUint32(12, text.length + textPad, true);
  o.setUint32(16, 0x4e4f534a, true);
  out.set(text, 20);
  out.fill(0x20, 20 + text.length, 20 + text.length + textPad);
  const at = 20 + text.length + textPad;
  o.setUint32(at, bin.length + binPad, true);
  o.setUint32(at + 4, 0x004e4942, true);
  out.set(bin, at + 8);
  return out.buffer;
}

/** A VRM 0.x blend shape group: its preset ("joy", "a", or "unknown" for a
 * custom one, which three-vrm names by `name`), with no binds. */
export interface Vrm0Group {
  presetName: string;
  name: string;
}

/** The owner's export's expressions for his moods and mouth (VRoid 0.x):
 * Joy, Sorrow, Fun, Angry, A, and a custom Surprised. */
export const VROID0_GROUPS: readonly Vrm0Group[] = [
  { presetName: "joy", name: "Joy" },
  { presetName: "sorrow", name: "Sorrow" },
  { presetName: "fun", name: "Fun" },
  { presetName: "angry", name: "Angry" },
  { presetName: "a", name: "A" },
  { presetName: "unknown", name: "Surprised" },
];

/** A VRM 1.0 spring collider, sphere or capsule, as the placeholder has. */
interface Collider1 {
  node: number;
  shape: { sphere?: { offset: number[]; radius: number }; capsule?: { offset: number[]; radius: number; tail: number[] } };
}

interface Joint1 {
  node: number;
  hitRadius: number;
  stiffness: number;
  gravityPower: number;
  gravityDir: number[];
  dragForce: number;
  extensions?: Record<string, unknown>;
}

interface Spring1 {
  name: string;
  joints: Joint1[];
  colliderGroups?: number[];
  center?: number;
}

/** What a 0.x bone group says once for all its bones. */
const SAID_ONCE = ["hitRadius", "stiffness", "gravityPower", "gravityDir", "dragForce"] as const;

/** VRMC_springBone's springs as VRM 0.x's secondaryAnimation: each spring a
 * bone group from its first joint (0.x takes every bone below the root),
 * with that joint's settings, which must be every moving joint's (the last
 * is only the tip, whose settings three-vrm never reads); each collider a
 * group of its node's spheres, a capsule as spheres at its two ends and
 * middle; z negated, as three-vrm turns a 0.x offset's z back. A spring
 * with a center, or a joint with an extension such as a limit, is refused:
 * this copy carries neither. */
export function vrm0Springs(ext: { colliders: Collider1[]; colliderGroups: { colliders: number[] }[]; springs: Spring1[] }) {
  const v = (a: number[]) => ({ x: a[0], y: a[1], z: -a[2] });
  const colliderGroups = ext.colliders.map((c) => {
    const s = c.shape.sphere ?? c.shape.capsule!;
    const ends = c.shape.capsule
      ? [s.offset, s.offset.map((o, i) => (o + c.shape.capsule!.tail[i]) / 2), c.shape.capsule.tail]
      : [s.offset];
    return { node: c.node, colliders: ends.map((e) => ({ offset: v(e), radius: s.radius })) };
  });
  const boneGroups = ext.springs.map((s) => {
    const [j] = s.joints;
    if (s.center !== undefined) throw new Error(`spring ${s.name}: a center, which this copy doesn't carry`);
    for (const k of s.joints.slice(0, -1)) {
      if (k.extensions !== undefined) {
        throw new Error(`spring ${s.name}: a joint's extensions, which this copy doesn't carry`);
      }
      if (SAID_ONCE.some((key) => JSON.stringify(k[key]) !== JSON.stringify(j[key]))) {
        throw new Error(`spring ${s.name}: its joints' settings differ, which 0.x can't say`);
      }
    }
    return {
      comment: s.name, bones: [j.node], stiffiness: j.stiffness, gravityPower: j.gravityPower,
      gravityDir: { x: j.gravityDir[0], y: j.gravityDir[1], z: j.gravityDir[2] }, dragForce: j.dragForce,
      hitRadius: j.hitRadius, colliderGroups: (s.colliderGroups ?? []).flatMap((g) => ext.colliderGroups[g].colliders),
    };
  });
  return { boneGroups, colliderGroups };
}

/** The placeholder's GLB rewritten as a VRM 0.x export would arrive: the
 * `VRM` extension instead of `VRMC_vrm`, and the model facing -Z (the whole
 * scene turned half round about Y), as VRoid's "VRM 0.0" export does. Its
 * blend shape groups are `groups` (none, unless given); its springs are
 * dropped unless `springs` (vrm0Springs). */
export function asVrm0(glb: ArrayBuffer, groups: readonly Vrm0Group[] = [], { springs = false } = {}): ArrayBuffer {
  const { json, bin } = glbParts(glb);
  const humanBones = json.extensions.VRMC_vrm.humanoid.humanBones as Record<string, { node: number }>;
  const secondaryAnimation = springs ? vrm0Springs(json.extensions.VRMC_springBone) : { boneGroups: [], colliderGroups: [] };
  json.extensions = {
    VRM: {
      specVersion: "0.0",
      meta: { title: "Fritz (placeholder as VRM 0.x)", version: "1", author: "test", licenseName: "CC0" },
      humanoid: { humanBones: Object.entries(humanBones).map(([bone, b]) => ({ bone, node: b.node, useDefaultValues: true })) },
      blendShapeMaster: { blendShapeGroups: groups.map((g) => ({ ...g, binds: [], materialValues: [], isBinary: false })) },
      firstPerson: { firstPersonBone: humanBones.head.node, meshAnnotations: [], lookAtTypeName: "BlendShape" },
      secondaryAnimation,
      materialProperties: [],
    },
  };
  json.extensionsUsed = ["VRM"];
  for (const m of json.materials) delete m.extensions;
  json.nodes.push({ name: "Vrm0Root", rotation: [0, 1, 0, 0], children: json.scenes[0].nodes });
  json.scenes[0].nodes = [json.nodes.length - 1];
  return glbOf({ json, bin });
}
