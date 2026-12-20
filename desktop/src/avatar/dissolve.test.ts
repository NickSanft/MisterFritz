/**
 * The dissolve: a twin for every material of his, ready before he is drawn
 * and on him only while any of him is gone; twins that keep in step with his
 * tint and expressions; and how he goes, and comes back.
 */
import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { MOTION_LEVELS } from "../divora/theme";
import { COLLAPSED_BY, DISSOLVE_S, Dissolve, EDGE, twinShader, type Compiler } from "./dissolve";
import { fritzBytes, standInForImages } from "./testModels";
import { isGlyph, type VrmActor } from "./VrmActor";
import { loadAs } from "./wear";

const FRAME = 1 / 30;

async function him(): Promise<VrmActor> {
  standInForImages();
  return loadAs(fritzBytes(), "fritz", () => 0.5);
}

/** Every material on what is under `body` now, in order. */
function on(body: THREE.Object3D): THREE.Material[] {
  const all: THREE.Material[] = [];
  body.traverse((o) => void ((o as THREE.Mesh).isMesh && all.push(...([(o as THREE.Mesh).material].flat() as THREE.Material[]))));
  return all;
}

/** A twin's shader, as three would hand it over: its uniforms then are the
 * ones the twins share. */
function compiled(twin: THREE.Material, from?: { vertexShader: string; fragmentShader: string }) {
  const own = twin as THREE.ShaderMaterial;
  const shader = {
    vertexShader: from?.vertexShader ?? own.vertexShader,
    fragmentShader: from?.fragmentShader ?? own.fragmentShader,
    uniforms: (own.isShaderMaterial ? own.uniforms : {}) as Record<string, THREE.IUniform>,
  };
  twin.onBeforeCompile(shader as unknown as THREE.WebGLProgramParametersWithUniforms, null as unknown as THREE.WebGLRenderer);
  return shader;
}

/** A dissolve on him, with its twins compiled; and what they share. */
async function ready() {
  const a = await him();
  const own = on(a.vrm.scene);
  const dissolve = new Dissolve(a.vrm.scene);
  let twins: THREE.Material[] = [];
  const renderer: Compiler = { compile: vi.fn((scene: THREE.Object3D) => new Set((twins = on(scene)))) };
  dissolve.compile(renderer, new THREE.Scene().add(a.vrm.scene) as THREE.Scene, new THREE.PerspectiveCamera());
  const { uniforms } = compiled(twins[0]!);
  const cut = () => uniforms.dissolveCut!.value as number;
  const patches = () => uniforms.dissolvePatches!.value as number;
  const wearing = () => (on(a.vrm.scene).every((m, i) => m === own[i]) ? "own" : on(a.vrm.scene).every((m, i) => m === twins[i]) ? "twins" : "mixed");
  return { a, own, twins, dissolve, renderer, uniforms, cut, patches, wearing };
}

describe("the dissolve", () => {
  it("has a twin of every material of his, outlines and all, compiled before he is drawn, and then has his own back on", async () => {
    const { own, twins, renderer, wearing } = await ready();
    expect(renderer.compile).toHaveBeenCalledTimes(1);
    expect(twins).toHaveLength(own.length);
    expect(own.some((m) => m.name.endsWith("(Outline)"))).toBe(true);
    twins.forEach((t, i) => {
      expect(t, own[i]!.name).not.toBe(own[i]);
      expect(t.name).toBe(`${own[i]!.name} (dissolve)`);
      expect(t.customProgramCacheKey()).toBe(`${own[i]!.customProgramCacheKey()},dissolve`);
    });
    // One twin for each material, however many places have it.
    expect(new Set(twins).size).toBe(new Set(own).size);
    expect(wearing()).toBe("own");
  });

  it("has twins that go on with his tint, his expressions and his turning glyphs while they are on", async () => {
    const { a, own, twins, dissolve, wearing } = await ready();
    dissolve.out("dissolve");
    dissolve.tick(FRAME);
    expect(wearing()).toBe("twins");
    a.setMotion(1);
    // Tinted twice while the twins are on, as a theme changed mid-way.
    a.setTint("#203040", "#6D5BF0", 0.5);
    a.setTint("#102030", "#F2A857", 0.5);
    for (let i = 0; i < 30; i++) a.update(FRAME);
    // A ring of his glyphs, which turns.
    const toon = own.findIndex((m) => /^Glyph/.test(m.name) && (m as unknown as { uvAnimationRotationSpeedFactor: number }).uvAnimationRotationSpeedFactor !== 0);
    expect(toon).toBeGreaterThanOrEqual(0);
    const [mine, its] = [own[toon] as unknown as Record<string, unknown>, twins[toon] as unknown as Record<string, unknown>];
    for (const key of ["emissive", "outlineColorFactor", "parametricRimColorFactor"]) expect(its[key], key).toBe(mine[key]);
    expect(its.uvAnimationRotationPhase).toBe(mine.uvAnimationRotationPhase);
    expect(mine.uvAnimationRotationPhase).not.toBe(0);
    // And just as he would be tinted once with all of him there, on him
    // and on the twins, and after he is back.
    const whole = await him();
    whole.setMotion(1);
    whole.setTint("#102030", "#F2A857", 0.5);
    for (let i = 0; i < 30; i++) whole.update(FRAME);
    const colours = (ms: THREE.Material[]) => ms.map((m) => {
      const c = m as unknown as Record<string, THREE.Color | number | undefined>;
      return ["emissive", "outlineColorFactor", "parametricRimColorFactor", "parametricRimFresnelPowerFactor", "parametricRimLiftFactor"]
        .map((k) => (c[k] instanceof THREE.Color ? (c[k] as THREE.Color).getHexString() : c[k]));
    });
    expect(colours(twins)).toEqual(colours(on(whole.vrm.scene)));
    dissolve.jump(false);
    a.update(FRAME);
    whole.update(FRAME);
    expect(colours(on(a.vrm.scene))).toEqual(colours(on(whole.vrm.scene)));
  });

  it("goes over DISSOLVE_S and comes back over it, gently, in patches with lit edges", async () => {
    const { dissolve, cut, patches, wearing } = await ready();
    expect(DISSOLVE_S).toBeGreaterThanOrEqual(1 / 3);
    expect([dissolve.whole, dissolve.vanished]).toEqual([true, false]);
    dissolve.out("dissolve");
    expect(dissolve.whole, "on his way, though none of him has gone yet").toBe(false);
    const cuts: number[] = [];
    for (let i = 0; i < Math.round(DISSOLVE_S / FRAME); i++) {
      dissolve.tick(FRAME);
      cuts.push(cut());
      if (i < Math.round(DISSOLVE_S / FRAME) - 1) expect(dissolve.vanished, `frame ${i}`).toBe(false);
    }
    expect([dissolve.vanished, dissolve.whole, patches(), wearing()]).toEqual([true, false, 1, "twins"]);
    // Past the most the noise can be, so none of him is drawn.
    expect(cut()).toBeGreaterThan(1);
    // Eased: it begins and ends slowly, edges in hand at first.
    expect(cuts[0]).toBeLessThan(-EDGE + 0.02);
    expect(cuts[0]).toBeGreaterThan(-EDGE);
    for (let i = 1; i < cuts.length; i++) expect(cuts[i]!).toBeGreaterThan(cuts[i - 1]!);
    const steps = cuts.slice(1).map((c, i) => c - cuts[i]!);
    expect(steps[Math.floor(steps.length / 2) - 1]!).toBeGreaterThan(steps[0]! * 3);
    dissolve.back("dissolve");
    for (let i = 0; i < Math.round(DISSOLVE_S / FRAME) - 1; i++) dissolve.tick(FRAME);
    expect(dissolve.whole).toBe(false);
    dissolve.tick(FRAME);
    expect([dissolve.whole, wearing()]).toEqual([true, "own"]);
  });

  it("fades below rich: no patches, no edges, the same twins", async () => {
    const { dissolve, cut, patches, wearing } = await ready();
    dissolve.out("fade");
    for (let i = 0; i < 9; i++) dissolve.tick(FRAME);
    const half = 0.5 * 0.5 * (3 - 2 * 0.5);
    expect([patches(), wearing()]).toEqual([0, "twins"]);
    expect(cut()).toBeCloseTo(half, 9);
    // Turned into patches half way, it goes on from where it is.
    dissolve.out("dissolve");
    dissolve.tick(0);
    expect(cut()).toBeCloseTo(-EDGE + half * (1 + EDGE), 9);
    // And back the way he is told to come back.
    dissolve.back("fade");
    dissolve.tick(0);
    expect([patches(), cut()]).toEqual([0, expect.closeTo(half, 9)]);
  });

  it("goes, or comes back, at once when asked to jump", async () => {
    const { dissolve, cut, wearing } = await ready();
    dissolve.jump(true);
    expect([dissolve.vanished, wearing()]).toEqual([true, "twins"]);
    expect(cut()).toBeGreaterThan(1);
    dissolve.tick(FRAME);
    expect(dissolve.vanished).toBe(true);
    dissolve.jump(false);
    expect([dissolve.whole, wearing()]).toEqual([true, "own"]);
  });

  it("lights the edges in the accent, as the screen shows it", async () => {
    const { dissolve, uniforms } = await ready();
    expect(uniforms.dissolveGlow!.value.toArray()).toEqual([1, 1, 1]);
    dissolve.glow("#F2A857");
    expect((uniforms.dissolveGlow!.value as THREE.Vector3).toArray().map((v) => Math.round(v * 255))).toEqual([0xf2, 0xa8, 0x57]);
  });

  it("puts his own back and lets the twins go, and nothing of his own", async () => {
    const { own, twins, dissolve, wearing } = await ready();
    dissolve.jump(true);
    const let_ = new Set<THREE.Material>();
    for (const m of [...own, ...twins]) m.addEventListener("dispose", () => let_.add(m));
    dissolve.dispose();
    expect(wearing()).toBe("own");
    expect(twins.every((t) => let_.has(t))).toBe(true);
    expect(own.some((m) => let_.has(m))).toBe(false);
  });
});

describe("his glyphs", () => {
  /** A dissolve on him that draws his glyphs in, gone at once so that its
   * twins are on him; each material of each mesh, his own and its twin. */
  async function drawnIn() {
    const a = await him();
    const all = (mesh: THREE.Mesh) => [mesh.material].flat() as THREE.Material[];
    const own = new Map<THREE.Mesh, THREE.Material[]>();
    a.vrm.scene.traverse((o) => void ((o as THREE.Mesh).isMesh && own.set(o as THREE.Mesh, all(o as THREE.Mesh))));
    const dissolve = new Dissolve(a.vrm.scene, isGlyph);
    dissolve.jump(true);
    const meshes = [...own].flatMap(([mesh, mine]) => mine.map((m, i) => ({ mesh, own: m, twin: all(mesh)[i]! })));
    const glyphs = meshes.filter((m) => isGlyph(m.own));
    return { a, dissolve, meshes, glyphs };
  }
  const middle = (mesh: THREE.Mesh) =>
    new THREE.Box3().setFromBufferAttribute(mesh.geometry.getAttribute("position") as THREE.BufferAttribute).getCenter(new THREE.Vector3());

  it("each draw in to the middle of their own mesh, a twin to each, the rest of him as before", async () => {
    const { meshes, glyphs } = await drawnIn();
    // His face's three layers, and what he works with and his second hands.
    expect(glyphs.length).toBeGreaterThan(3);
    expect(new Set(glyphs.map((g) => g.twin)).size, "a twin for each mesh").toBe(glyphs.length);
    expect(new Set(glyphs.map((g) => g.own)).size, "though some share a material").toBeLessThan(glyphs.length);
    const rest = meshes.filter((m) => !isGlyph(m.own));
    expect(new Set(rest.map((m) => m.twin)).size, "the rest, a twin for each material").toBe(new Set(rest.map((m) => m.own)).size);
    for (const { own, twin } of rest) expect(twin.customProgramCacheKey()).toBe(`${own.customProgramCacheKey()},dissolve`);
    const collapse = compiled(glyphs[0]!.twin).uniforms.dissolveCollapse;
    for (const { mesh, own, twin } of glyphs) {
      expect(twin.name).toBe(`${own.name} (dissolve)`);
      expect(twin.customProgramCacheKey()).toBe(`${own.customProgramCacheKey()},dissolve,collapse`);
      const { uniforms } = compiled(twin);
      expect((uniforms.dissolveCentre!.value as THREE.Vector3).toArray(), mesh.name).toEqual(middle(mesh).toArray());
      expect(uniforms.dissolveCollapse, "one for all of them").toBe(collapse);
    }
    // His face's layers, to the middle of his face: one place, give or take
    // the depth they are stacked at.
    const face = glyphs.filter((g) => !["GlyphProps", "GlyphGhost"].includes(g.own.name)).map((g) => middle(g.mesh));
    expect(face).toHaveLength(3);
    for (const c of face) expect([Math.abs(c.x - face[0]!.x), Math.abs(c.y - face[0]!.y), Math.abs(c.z - face[0]!.z)].every((d) => d < 0.005)).toBe(true);
    // What he works with, each to where it is put away, not to another's.
    const props = new Set(glyphs.filter((g) => g.own.name === "GlyphProps").map((g) => middle(g.mesh).toArray().join()));
    expect(props.size).toBeGreaterThan(1);
  });

  it("are drawn in after his shape keys and before his bones, and aren't cut into patches", async () => {
    const { glyphs } = await drawnIn();
    const { vertexShader: v, fragmentShader: f } = compiled(glyphs[0]!.twin);
    const draw = "transformed = mix(transformed, dissolveCentre, dissolveCollapse);";
    expect(v.split(draw)).toHaveLength(2);
    expect(v.indexOf("vDissolveAt = transformed;")).toBeLessThan(v.indexOf(draw));
    expect(v.indexOf(draw)).toBeLessThan(v.indexOf("#include <skinning_vertex>"));
    expect(v).toContain("uniform vec3 dissolveCentre;");
    expect(f).not.toContain("if (dissolveN < dissolveCut) discard;");
    expect(f).toContain("if (dissolveCut > 1.0 || (dissolvePatches < 0.5 && fract(");
    expect(f.indexOf("#include <dithering_fragment>")).toBeLessThan(f.indexOf("discard;"));
  });

  it("are a point by COLLAPSED_BY of his going in patches, and come out from it as he comes back; never as he fades", async () => {
    const { dissolve, glyphs } = await drawnIn();
    const { uniforms } = compiled(glyphs[0]!.twin);
    const collapse = () => uniforms.dissolveCollapse!.value as number;
    const cut = () => uniforms.dissolveCut!.value as number;
    expect(COLLAPSED_BY).toBeLessThan(1);
    dissolve.jump(false);
    expect(collapse()).toBe(0);
    dissolve.out("dissolve");
    const going: number[] = [];
    const frames = Math.round(DISSOLVE_S / FRAME);
    for (let i = 0; i < frames; i++) {
      dissolve.tick(FRAME);
      going.push(collapse());
    }
    for (let i = 1; i < going.length; i++) expect(going[i]!).toBeGreaterThanOrEqual(going[i - 1]!);
    const point = Math.ceil((COLLAPSED_BY * DISSOLVE_S) / FRAME - 1e-9) - 1;
    expect(going[point - 1]!).toBeLessThan(1);
    expect(going[point], "a point, while some of him is left").toBe(1);
    expect(going.slice(point).every((c) => c === 1)).toBe(true);
    expect(going[0]!, "gently at first").toBeLessThan(0.05);
    dissolve.back("dissolve");
    const coming: number[] = [];
    for (let i = 0; i < frames; i++) {
      dissolve.tick(FRAME);
      coming.push(collapse());
    }
    expect(coming[frames - point - 2]!, "still a point").toBe(1);
    expect(coming.at(-1)).toBe(0);
    expect(dissolve.whole).toBe(true);
    // A fade fades them with the rest of him.
    dissolve.out("fade");
    for (let i = 0; i < frames; i++) {
      dissolve.tick(FRAME);
      expect(collapse()).toBe(0);
    }
    expect(cut()).toBeGreaterThan(1);
  });

  it("aren't drawn in where nothing is picked", async () => {
    const a = await him();
    const dissolve = new Dissolve(a.vrm.scene);
    dissolve.jump(true);
    for (const m of on(a.vrm.scene)) expect(m.customProgramCacheKey().endsWith(",dissolve")).toBe(true);
  });
});

describe("a burst of his wisps, asked for", () => {
  it("once as he begins to go in patches, and once as he begins to come back so", async () => {
    const { dissolve } = await ready();
    expect(dissolve.takeBurst()).toBe(false);
    dissolve.follow(true, 1);
    expect([dissolve.takeBurst(), dissolve.takeBurst()]).toEqual([true, false]);
    for (let i = 0; i < 5; i++) {
      dissolve.follow(true, 1);
      dissolve.tick(FRAME);
      expect(dissolve.takeBurst(), `frame ${i}`).toBe(false);
    }
    dissolve.follow(false, 1);
    expect([dissolve.takeBurst(), dissolve.takeBurst()]).toEqual([true, false]);
    for (let i = 0; i < 30; i++) {
      dissolve.follow(false, 1);
      dissolve.tick(FRAME);
      expect(dissolve.takeBurst()).toBe(false);
    }
    expect(dissolve.whole).toBe(true);
  });

  it("never as he fades, nor with no motion, nor when he never went", async () => {
    const { dissolve } = await ready();
    dissolve.follow(true, MOTION_LEVELS.ambient);
    for (let i = 0; i < 30; i++) dissolve.tick(FRAME);
    dissolve.follow(false, MOTION_LEVELS.ambient);
    expect(dissolve.takeBurst()).toBe(false);
    for (let i = 0; i < 30; i++) dissolve.tick(FRAME);
    dissolve.follow(true, 0);
    dissolve.follow(false, 0);
    expect(dissolve.takeBurst()).toBe(false);
    // Asked to go and to come back before a frame: he never went.
    dissolve.out("dissolve");
    dissolve.back("dissolve");
    expect(dissolve.takeBurst()).toBe(false);
    // Gone at once, the burst asked for is let go of; coming back from
    // there (as for the tour) asks for one.
    dissolve.out("dissolve");
    dissolve.jump(true);
    expect(dissolve.takeBurst()).toBe(false);
    dissolve.back("dissolve");
    expect(dissolve.takeBurst()).toBe(true);
  });
});

describe("going and coming back by the theme's motion", () => {
  it("is in patches at rich, a fade below it, and at once with none", async () => {
    const { dissolve, wearing } = await ready();
    const way = (d: Dissolve) => (d as unknown as { way: string }).way;
    dissolve.follow(true, MOTION_LEVELS.rich);
    dissolve.tick(FRAME);
    expect([way(dissolve), dissolve.vanished, wearing()]).toEqual(["dissolve", false, "twins"]);
    dissolve.follow(false, MOTION_LEVELS.ambient);
    expect(way(dissolve)).toBe("fade");
    for (let i = 0; i < 40; i++) dissolve.tick(FRAME);
    expect([dissolve.whole, wearing()]).toEqual([true, "own"]);
    // With none: gone, and back, at once, and nothing eases after.
    dissolve.follow(true, MOTION_LEVELS.functional);
    expect(dissolve.vanished).toBe(true);
    dissolve.tick(FRAME);
    expect(dissolve.vanished).toBe(true);
    dissolve.follow(false, 0);
    expect([dissolve.whole, wearing()]).toEqual([true, "own"]);
  });
});

describe("a twin's shader", () => {
  it("is MToon's own, cut where its patch has gone, the points of him where his model has them", async () => {
    const { twins, uniforms } = await ready();
    const shader = compiled(twins[1]!);
    for (const [source, add] of [[shader.vertexShader, "vDissolveAt = transformed;"], [shader.fragmentShader, "if (dissolveN < dissolveCut) discard;"]] as const) {
      expect(source.split(add)).toHaveLength(2);
      expect(source.split("varying vec3 vDissolveAt;")).toHaveLength(2);
    }
    // After his shape keys, before his bones; at the very end of the pixel.
    const v = shader.vertexShader;
    expect(v.indexOf("#include <morphtarget_vertex>")).toBeLessThan(v.indexOf("vDissolveAt = transformed;"));
    expect(v.indexOf("vDissolveAt = transformed;")).toBeLessThan(v.indexOf("#include <skinning_vertex>"));
    const f = shader.fragmentShader;
    expect(f.indexOf("#include <dithering_fragment>")).toBeLessThan(f.indexOf("discard;"));
    // MToon's own defines, still first.
    expect(f.startsWith("#define")).toBe(true);
    for (const name of ["dissolveCut", "dissolveGlow", "dissolvePatches"]) expect(shader.uniforms[name], name).toBe(uniforms[name]);
  });

  it("is three's own for a material that isn't MToon", () => {
    const body = new THREE.Group().add(new THREE.Mesh(new THREE.BoxGeometry(), new THREE.MeshStandardMaterial({ color: 0x336699 })));
    const dissolve = new Dissolve(body);
    dissolve.jump(true);
    const twin = on(body)[0] as THREE.MeshStandardMaterial;
    expect([twin.name, twin.color.getHex()]).toEqual([" (dissolve)", 0x336699]);
    const shader = compiled(twin, THREE.ShaderLib.standard);
    expect(shader.fragmentShader).toContain("if (dissolveN < dissolveCut) discard;");
    expect(shader.vertexShader).toContain("vDissolveAt = transformed;");
    expect(Object.keys(shader.uniforms)).toEqual(["dissolveCut", "dissolveGlow", "dissolvePatches"]);
  });

  it("is refused, not half made, where a shader hasn't a place it needs", () => {
    const shared = { dissolveCut: { value: 0 }, dissolveGlow: { value: new THREE.Vector3() }, dissolvePatches: { value: 1 } };
    for (const [vertexShader, fragmentShader, missing] of [
      ["#include <common>\nvoid main() {}", "#include <common>\n#include <dithering_fragment>", /morphtarget_vertex/],
      ["#include <common>\n#include <morphtarget_vertex>", "#include <common>\nvoid main() {}", /dithering_fragment/],
    ] as const) {
      const shader = { vertexShader, fragmentShader, uniforms: {} };
      expect(() => twinShader(shader, shared)).toThrow(missing);
      expect(shader).toEqual({ vertexShader, fragmentShader, uniforms: {} });
    }
  });
});
