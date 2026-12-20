/**
 * The dissolve (plans/18-fritz-model.md, M6, Effects): he goes, and comes
 * back, a patch at a time, each patch's edge glowing in the theme's accent;
 * or, below rich motion, he fades; with no motion he is gone or back at
 * once (`follow`). For his hop (M7) and the tour's coming and going (plan
 * 20), and shown meanwhile in Settings › Model.
 *
 * Every material of his has a twin that throws away the patches already
 * gone, made when he is put on and compiled then, before he is drawn. The
 * twins are put on him only while he is going or coming back: so nothing is
 * compiled half way through, and nothing is thrown away the rest of the day,
 * which would cost every frame. An MToon twin shares its original's uniforms,
 * where three-vrm keeps its colours and its pictures' movement, so his tint,
 * his expressions and his turning glyphs go on as before while it is on.
 * What three-vrm keeps outside them (whether it is see-through, its side,
 * its alpha test, which pictures it has) is copied when the twin is made,
 * and nothing changes those later. A twin of three's own materials, on a
 * model of yours, is a copy as it was when he was put on.
 *
 * His glyphs (the materials the page names, VrmActor's `isGlyph`) aren't
 * cut into patches: as he goes in patches each mesh with them draws in to
 * the middle of what it draws in its own pose, gone by COLLAPSED_BY of the
 * way, and comes out from it as he comes back. His face's layers draw in to
 * the middle of his face; a prop, or his second hands, to where it is put
 * away (they share a material, so each such mesh has a twin of its own).
 * Going in patches, or coming back so, asks once for a burst of his wisps
 * (`takeBurst`, burst.ts).
 *
 * The technique, a threshold over noise with a band at the edge, is
 * Codrops' (Implementing a Dissolve Effect with Shaders and Particles in
 * Three.js, 2025); none of its code is used.
 */
import * as THREE from "three";
import { MOTION_LEVELS } from "../divora/theme";
import { smoothstep } from "../shared/motion";

/** Seconds he takes to go, or to come back. */
export const DISSOLVE_S = 0.6;
/** How wide each patch's glowing edge is, as a share of the noise. */
export const EDGE = 0.08;
/** How far through his going in patches his glyphs have drawn in to a
 * point, as a share of the way: before the last of him. */
export const COLLAPSED_BY = 0.7;
/** How many patches to a metre of him, about. */
const SCALE = 7;

/** How he goes: in patches with glowing edges, or a plain fade. */
export type Way = "dissolve" | "fade";

/** The settings every twin shares, so that one change reaches them all. */
interface Shared {
  [name: string]: THREE.IUniform;
  /** Where the noise is cut: below it is gone. */
  dissolveCut: THREE.IUniform<number>;
  /** The edges' colour, as the screen shows it (sRGB). */
  dissolveGlow: THREE.IUniform<THREE.Vector3>;
  /** 1 for the patches' noise and their edges; 0 for the fade's. */
  dissolvePatches: THREE.IUniform<number>;
}

/** What a twin of a glyph's material has besides. */
interface Glyph {
  [name: string]: THREE.IUniform;
  /** How far they have drawn in: 0, not at all; 1, to a point. All of his
   * glyphs share it. */
  dissolveCollapse: THREE.IUniform<number>;
  /** Where to: the middle of its mesh, in the mesh's own pose. */
  dissolveCentre: THREE.IUniform<THREE.Vector3>;
}

const DECLARE_VERTEX = "varying vec3 vDissolveAt;";
const DECLARE_GLYPH_VERTEX = `${DECLARE_VERTEX}
uniform float dissolveCollapse;
uniform vec3 dissolveCentre;`;

const DECLARE_FRAGMENT = `varying vec3 vDissolveAt;
uniform float dissolveCut;
uniform vec3 dissolveGlow;
uniform float dissolvePatches;
float dissolveHash(vec3 p) {
  p = fract(p * 0.3183099 + 0.1);
  p *= 17.0;
  return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
float dissolveNoise(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(dissolveHash(i), dissolveHash(i + vec3(1.0, 0.0, 0.0)), f.x),
        mix(dissolveHash(i + vec3(0.0, 1.0, 0.0)), dissolveHash(i + vec3(1.0, 1.0, 0.0)), f.x), f.y),
    mix(mix(dissolveHash(i + vec3(0.0, 0.0, 1.0)), dissolveHash(i + vec3(1.0, 0.0, 1.0)), f.x),
        mix(dissolveHash(i + vec3(0.0, 1.0, 1.0)), dissolveHash(i + vec3(1.0, 1.0, 1.0)), f.x), f.y),
    f.z);
}`;

/** Where each point of him was in the model's own pose, so the patches
 * stay on him as he moves. After his shape keys, before his bones. */
const AT_VERTEX = "vDissolveAt = transformed;";
/** A glyph drawn in toward its mesh's middle, before his bones move it. */
const COLLAPSE_VERTEX = "transformed = mix(transformed, dissolveCentre, dissolveCollapse);";

/** The fade's noise: fine, and fixed to the screen. */
const FADE_NOISE = "fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))))";

/** At the very end, once the pixel's colour is all worked out: thrown
 * away if its patch has gone, lit at a patch's edge. The fade's noise is
 * fine and fixed to the screen, so it reads as a fade, and leaves what is
 * behind him where it was (no see-through layers of coat). */
const CUT_FRAGMENT = `{
  float dissolveN;
  if (dissolvePatches > 0.5) {
    vec3 dissolveP = vDissolveAt * ${SCALE.toFixed(1)};
    dissolveN = smoothstep(0.2, 0.8, 0.65 * dissolveNoise(dissolveP) + 0.35 * dissolveNoise(dissolveP * 2.3 + 7.1));
  } else {
    dissolveN = ${FADE_NOISE};
  }
  if (dissolveN < dissolveCut) discard;
  float dissolveBand = dissolvePatches * (1.0 - smoothstep(0.0, ${EDGE.toFixed(2)}, dissolveN - dissolveCut));
  gl_FragColor.rgb = mix(gl_FragColor.rgb, min(dissolveGlow * 1.3, vec3(1.0)), dissolveBand);
}`;

/** A glyph's: never cut into patches, but drawn in (COLLAPSE_VERTEX), and
 * gone with the last of him; faded as the rest of him is. */
const CUT_GLYPH_FRAGMENT = `{
  if (dissolveCut > 1.0 || (dissolvePatches < 0.5 && ${FADE_NOISE} < dissolveCut)) discard;
}`;

/** `source` with `add` after `at`, which must be there once. */
function after(source: string, at: string, add: string): string {
  if (source.split(at).length !== 2) throw new Error(`dissolve: no single ${at} in a shader`);
  return source.replace(at, `${at}\n${add}`);
}

/** Make `shader` a twin's, or a glyph's twin's: three's own materials and
 * three-vrm's MToon both have the places this needs. */
export function twinShader(shader: { vertexShader: string; fragmentShader: string; uniforms: Record<string, THREE.IUniform> }, shared: Shared, glyph: Glyph | null = null): void {
  const vertex = after(after(shader.vertexShader, "#include <common>", glyph ? DECLARE_GLYPH_VERTEX : DECLARE_VERTEX), "#include <morphtarget_vertex>", glyph ? `${AT_VERTEX}\n${COLLAPSE_VERTEX}` : AT_VERTEX);
  const fragment = after(after(shader.fragmentShader, "#include <common>", DECLARE_FRAGMENT), "#include <dithering_fragment>", glyph ? CUT_GLYPH_FRAGMENT : CUT_FRAGMENT);
  shader.vertexShader = vertex;
  shader.fragmentShader = fragment;
  Object.assign(shader.uniforms, shared, glyph);
}

function isShader(m: THREE.Material): m is THREE.ShaderMaterial {
  return (m as THREE.ShaderMaterial).isShaderMaterial === true;
}

/** The middle of what `mesh` draws, in its own pose: its shape keys and
 * its bones aside. */
function middleOf(mesh: THREE.Mesh): THREE.Vector3 {
  const at = mesh.geometry.getAttribute("position") as THREE.BufferAttribute | undefined;
  return at ? new THREE.Box3().setFromBufferAttribute(at).getCenter(new THREE.Vector3()) : new THREE.Vector3();
}

/** `own`'s twin, a glyph's if `glyph`. Its settings are its own copies, but
 * for an MToon's (or any shader material's), which are the very ones `own`
 * has. */
function twin(own: THREE.Material, shared: Shared, glyph: Glyph | null): THREE.Material {
  const made = own.clone();
  if (isShader(own) && isShader(made)) made.uniforms = { ...own.uniforms };
  const compile = made.onBeforeCompile.bind(made);
  const key = made.customProgramCacheKey.bind(made);
  made.onBeforeCompile = (shader, renderer) => {
    compile(shader, renderer);
    twinShader(shader, shared, glyph);
  };
  made.customProgramCacheKey = () => `${key()},dissolve${glyph ? ",collapse" : ""}`;
  made.name = `${own.name} (dissolve)`;
  return made;
}

interface Worn {
  mesh: THREE.Mesh;
  own: THREE.Material | THREE.Material[];
  twin: THREE.Material | THREE.Material[];
}

/** What compiles the twins; three's renderer, or a test's stand-in. */
export type Compiler = Pick<THREE.WebGLRenderer, "compile">;

export class Dissolve {
  private readonly shared: Shared = {
    dissolveCut: { value: 0 },
    dissolveGlow: { value: new THREE.Vector3(1, 1, 1) },
    dissolvePatches: { value: 1 },
  };
  private readonly worn: Worn[] = [];
  private readonly twins = new Set<THREE.Material>();
  /** How much of him has gone: 0, none of him; 1, all. */
  private gone = 0;
  /** Where that is heading. */
  private toward = 0;
  private way: Way = "dissolve";
  private on = false;
  /** How far his glyphs have drawn in, for each of their twins. */
  private readonly collapse: THREE.IUniform<number> = { value: 0 };
  /** A burst of his wisps is due. */
  private bursting = false;

  /** For everything drawn under `body`: his model's scene. What
   * `collapses` picks (his glyphs' materials) draws in as he goes in
   * patches, rather than being cut. */
  constructor(body: THREE.Object3D, collapses: (m: THREE.Material) => boolean = () => false) {
    const made = new Map<THREE.Material, THREE.Material>();
    const twinOf = (mesh: THREE.Mesh) => (m: THREE.Material) => {
      // A glyph's twin is its mesh's own: it draws in to that mesh's middle.
      if (collapses(m)) {
        const t = twin(m, this.shared, { dissolveCollapse: this.collapse, dissolveCentre: { value: middleOf(mesh) } });
        this.twins.add(t);
        return t;
      }
      let t = made.get(m);
      if (!t) {
        t = twin(m, this.shared, null);
        made.set(m, t);
        this.twins.add(t);
      }
      return t;
    };
    body.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh || !mesh.material) return;
      const own = mesh.material;
      const of = twinOf(mesh);
      this.worn.push({ mesh, own, twin: Array.isArray(own) ? own.map(of) : of(own) });
    });
  }

  /** Compile the twins for `scene` and `camera`, as they are drawn: now,
   * before he is drawn, so they are ready whenever he goes. */
  compile(renderer: Compiler, scene: THREE.Scene, camera: THREE.Camera): void {
    this.wear(true);
    try {
      renderer.compile(scene, camera);
    } finally {
      this.wear(this.gone > 0);
    }
  }

  /** The edges in the theme's accent (sRGB hex). */
  glow(accent: string): void {
    const c = new THREE.Color(accent).getRGB({ r: 0, g: 0, b: 0 }, THREE.SRGBColorSpace);
    this.shared.dissolveGlow.value.set(c.r, c.g, c.b);
  }

  /** Go, `way`. */
  out(way: Way): void {
    if (this.toward !== 1 && this.gone < 1 && way === "dissolve") this.bursting = true;
    this.toward = 1;
    this.way = way;
  }

  /** Come back, `way`. */
  back(way: Way): void {
    if (this.toward !== 0 && this.gone > 0 && way === "dissolve") this.bursting = true;
    this.toward = 0;
    this.way = way;
  }

  /** Whether a burst of his wisps is due, once: he has just begun to go, or
   * to come back, in patches, and isn't whole. */
  takeBurst(): boolean {
    const due = this.bursting && !this.whole;
    this.bursting = false;
    return due;
  }

  /** Gone or back as `gone` says, as the theme's `motion` allows: in
   * patches at rich, fading below it, at once with none. */
  follow(gone: boolean, motion: number): void {
    if (motion <= 0) return this.jump(gone);
    const way = motion >= MOTION_LEVELS.rich ? "dissolve" : "fade";
    if (gone) this.out(way);
    else this.back(way);
  }

  /** Gone, or back, at once: for no motion. */
  jump(gone: boolean): void {
    this.toward = this.gone = gone ? 1 : 0;
    this.bursting = false;
    this.show();
  }

  /** All of him is there, and he isn't going. */
  get whole(): boolean {
    return this.gone === 0 && this.toward === 0;
  }

  /** None of him is drawn. */
  get vanished(): boolean {
    return this.gone === 1;
  }

  /** Move on by `dt` seconds. */
  tick(dt: number): void {
    const step = dt / DISSOLVE_S;
    this.gone = this.toward > this.gone ? Math.min(this.toward, this.gone + step) : Math.max(this.toward, this.gone - step);
    this.show();
  }

  private show(): void {
    const patches = this.way === "dissolve";
    const eased = this.gone * this.gone * (3 - 2 * this.gone);
    // At 1, past the most the noise can be; at 0, below the least, edges
    // and all.
    this.shared.dissolveCut.value = this.gone >= 1 ? 1.01 : patches ? -EDGE + eased * (1 + EDGE) : eased;
    this.shared.dissolvePatches.value = patches ? 1 : 0;
    this.collapse.value = patches ? smoothstep(this.gone / COLLAPSED_BY) : 0;
    this.wear(this.gone > 0);
  }

  private wear(twins: boolean): void {
    if (twins === this.on) return;
    this.on = twins;
    for (const w of this.worn) w.mesh.material = twins ? w.twin : w.own;
  }

  /** His own materials back on, and the twins let go of. */
  dispose(): void {
    this.wear(false);
    for (const t of this.twins) t.dispose();
    this.twins.clear();
  }
}
