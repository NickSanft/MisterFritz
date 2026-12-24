/**
 * Him on the turntable, drawn by a renderer that only counts, by a clock the
 * test moves: when he is drawn and when he holds still, what he wears, and
 * what turning him does to his coat.
 */
import { readFileSync, readdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { afterEach, describe, expect, it, vi } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import { fritzBytes, placeholderBytes, standInForImages } from "../avatar/testModels";
import { FPS } from "../avatar/pace";
import { Wisps } from "../avatar/wisps";
import { BURST_S } from "../avatar/burst";
import { DISSOLVE_S, Dissolve, EDGE } from "../avatar/dissolve";
import { MOTION_LEVELS } from "../divora/theme";
import type { VrmActor } from "../avatar/VrmActor";
import { clipFor, readClip } from "../avatar/clipFiles";
import { ACTS, ACT_NAMES, type ActName } from "../avatar/acts";
import { loadAs, type Sources } from "../avatar/wear";
import type { WornTheme } from "../shared/settings";
import { FakeClock } from "../shared/testClock";
import { Figure, HIS_MODEL, MODEL_BYTES, REEL_S, REST_S, STIRS_S, VANISH, type ReadClips, type Renderer } from "./figure";
import { DEG_PER_PX, Turntable } from "./turntable";
import { ANIMATIONS, POSES } from "./poses";

standInForImages();
vi.stubGlobal("window", { devicePixelRatio: 1.5 });
const THEME = fixture.themeDefaults as WornTheme;
const pose = (id: string) => [...POSES, ...ANIMATIONS].find((p) => p.id === id)!;

/** His animations, from their files. */
const clips: ReadClips = async (vrm) => Object.fromEntries(await Promise.all(ACT_NAMES.map(async (act) => {
  const b = readFileSync(fileURLToPath(new URL(`../../public/anims/${act}.vrma`, import.meta.url)));
  return [act, clipFor(await readClip(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer), vrm, act)];
}))) as Record<ActName, THREE.AnimationClip>;

class Pen implements Renderer {
  frames = 0;
  scene: THREE.Object3D | null = null;
  camera: THREE.PerspectiveCamera | null = null;
  setPixelRatio = vi.fn();
  setSize = vi.fn();
  dispose = vi.fn();
  forceContextLoss = vi.fn();
  /** What was on him each time his scene was compiled, and how many frames
   * had been drawn by then. */
  compiled: { materials: THREE.Material[]; frames: number }[] = [];
  /** A material it can't compile, so that compiling throws. */
  refuses = false;
  compile = (scene: THREE.Object3D): Set<THREE.Material> => {
    if (this.refuses) throw new Error("dissolve: no single #include <dithering_fragment> in a shader");
    const materials: THREE.Material[] = [];
    scene.traverse((o) => void ((o as THREE.Mesh).isMesh && materials.push(...([(o as THREE.Mesh).material].flat() as THREE.Material[]))));
    this.compiled.push({ materials, frames: this.frames });
    return new Set(materials);
  };
  render = (scene: THREE.Object3D, camera: THREE.Camera): void => {
    this.frames += 1;
    this.scene = scene;
    this.camera = camera as THREE.PerspectiveCamera;
  };
}

/** His own body, or another, on a stage 600 by 400, not yet in view. */
async function stood(from: Partial<Sources<VrmActor>> = {}, read = clips, refuses = false) {
  const pen = new Pen();
  pen.refuses = refuses;
  const clock = new FakeClock();
  const worn: VrmActor[] = [];
  const figure = new Figure(pen, {
    owners: () => Promise.reject("none"),
    shipped: async () => fritzBytes(),
    load: async (bytes, as) => {
      const actor = await loadAs(bytes, as, () => 0.5);
      worn.push(actor);
      return actor;
    },
    ...from,
  }, clock, read);
  figure.resize(600, 400);
  const stiff = await figure.load();
  const seconds = (s: number) => clock.advance(s * 1000);
  const drawn = (s: number) => {
    const was = pen.frames;
    seconds(s);
    return pen.frames - was;
  };
  const tail = () => worn[worn.length - 1].vrm.scene.getObjectByName("leftTail2")!;
  /** How much of something he works with shows. */
  const out = (name: string) => worn[worn.length - 1].expressionValue(name);
  return { figure, pen, clock, worn, seconds, drawn, tail, out, stiff };
}

/** Whether what `actor` had of the graphics card has been given back. */
function letGoOf(actor: VrmActor): () => boolean {
  const gone = new Set<string>();
  actor.vrm.scene.traverse((o) => {
    if (!(o instanceof THREE.Mesh)) return;
    o.geometry.addEventListener("dispose", () => gone.add("geometry"));
    for (const m of [o.material].flat() as THREE.Material[]) m.addEventListener("dispose", () => gone.add("material"));
  });
  return () => gone.size === 2;
}

afterEach(() => void vi.restoreAllMocks());

describe("him on the turntable", () => {
  it("is drawn only while he is in view", async () => {
    const { figure, drawn } = await stood();
    expect(drawn(1)).toBe(0);
    figure.see(true);
    expect(drawn(1)).toBeGreaterThan(25);
    figure.see(false);
    expect(drawn(1)).toBe(0);
    figure.stir();
    figure.strike(pose("up"));
    expect(drawn(1), "touched out of sight").toBe(0);
  });

  it("is drawn at the desk's own rate, so his springs swing as they do there", async () => {
    const { figure, drawn, worn } = await stood();
    const step = vi.spyOn(worn[0], "update");
    figure.see(true);
    expect(Math.abs(drawn(1) - FPS)).toBeLessThanOrEqual(1);
    expect(step.mock.lastCall![0]).toBeCloseTo(1 / 30);
  });

  it("holds still once nobody is looking, but where he was put", async () => {
    const { figure, drawn, seconds, worn } = await stood();
    figure.see(true);
    seconds(1);
    figure.turntable.face(180);
    figure.stir();
    figure.attend(false);
    seconds(2);
    expect(Math.cos(worn[0].vrm.scene.parent!.rotation.y)).toBeCloseTo(-1, 4);
    expect(drawn(5)).toBe(0);
    figure.wear(THEME, 1);
    await figure.load();
    expect(drawn(1), "once changed, drawn as he is now").toBeGreaterThan(0);
    expect(drawn(5), "and no more").toBe(0);
    figure.attend(true);
    expect(drawn(1)).toBeGreaterThan(25);
  });

  it("holds still a while after he was last touched, until he is again", async () => {
    const { figure, drawn, seconds, clock } = await stood();
    figure.see(true);
    seconds(STIRS_S / 2);
    figure.turntable.turn(40);
    figure.stir();
    seconds(STIRS_S - 1);
    expect(drawn(0.5)).toBeGreaterThan(10);
    seconds(2);
    expect(drawn(60)).toBe(0);
    expect(clock.pending, "no timer left").toBe(0);
    for (const touch of [() => figure.stir(), () => figure.strike(pose("bent")), () => figure.wear(THEME, 1), () => figure.resize(500, 400)]) {
      touch();
      expect(drawn(1)).toBeGreaterThan(25);
      seconds(STIRS_S + 1);
      expect(drawn(5)).toBe(0);
    }
  });

  it("never holds still with his eyes shut", async () => {
    const { figure, worn, seconds, drawn } = await stood();
    let shut = true;
    vi.spyOn(worn[0], "blinking", "get").mockImplementation(() => shut);
    figure.see(true);
    seconds(STIRS_S + 5);
    expect(drawn(1)).toBeGreaterThan(25);
    shut = false;
    seconds(0.1);
    expect(drawn(1)).toBe(0);
  });

  it("has him do each of his animations again and again, until something else is chosen", async () => {
    const { figure, worn, seconds, out, stiff } = await stood();
    expect(stiff).toBeNull();
    const [him] = worn;
    const play = vi.spyOn(him, "play");
    figure.see(true);
    for (const act of ACT_NAMES) {
      figure.strike(pose(act));
      expect(play, act).toHaveBeenLastCalledWith({ ...ACTS[act], clip: expect.objectContaining({ name: act }), loop: true });
      const was = him.rounds;
      seconds(16);
      expect(him.rounds, act).toBeGreaterThan(was + 1);
      expect(him.playing).toBe(true);
      expect([out("prop_tome"), out("prop_quill")]).toEqual([act === "read" ? 1 : 0, act === "write" ? 1 : 0]);
    }
    figure.strike(pose("up"));
    expect(play).toHaveBeenLastCalledWith(null);
    seconds(1);
    expect(him.playing).toBe(false);
    expect(out("prop_quill")).toBe(0);
  });

  it("does each from where he stands, whatever pose he was in, and goes back to one with no jump", async () => {
    const turned = (him: VrmActor) => Object.keys(him.vrm.humanoid.humanBones)
      .map((b) => [b, him.vrm.humanoid.getNormalizedBoneNode(b as "head")!.quaternion.clone()] as const);
    /** The bone that differs most, and by how many degrees. */
    const most = (a: ReturnType<typeof turned>, b: typeof a) =>
      a.map(([name, q], n) => [q.angleTo(b[n]![1]) * 180 / Math.PI, name] as const).sort((x, y) => y[0] - x[0])[0]!;
    for (const [from, act] of [["stride", "glyphs"], ["fists", "weary"], ["out", "cuff"], ["bent", "read"], ["stride", "cravat"]]) {
      const [posed, stood_] = [await stood(), await stood()];
      for (const [one, first] of [[posed, from], [stood_, "stand"]] as const) {
        one.figure.see(true);
        one.figure.strike(pose(first));
        one.seconds(2);
        one.figure.strike(pose(act));
        one.seconds(2);
      }
      const [far, bone] = most(turned(posed.worn[0]!), turned(stood_.worn[0]!));
      expect(far, `${from}, then ${act}: his ${bone}`).toBeLessThan(0.5);
      posed.figure.strike(pose(from));
      // Where the animation lets go of him.
      let was = turned(posed.worn[0]!);
      while (posed.worn[0]!.playing) {
        was = turned(posed.worn[0]!);
        posed.seconds(1 / 30);
      }
      posed.seconds(1 / 30);
      // A bone it held eases from there into the pose: the first step of that
      // is a few degrees, where a jump would be the whole way (up to 97°).
      expect(most(was, turned(posed.worn[0]!))[0], `${act}, then ${from}`).toBeLessThan(10);
    }
  });

  it("has his wisps beside him, at rich motion only, and lets them go with him", async () => {
    const tick = vi.spyOn(Wisps.prototype, "tick");
    const { figure, pen, seconds } = await stood();
    figure.see(true);
    seconds(8);
    // Seen by his camera, on his stage of 600 by 400 CSS pixels at 150%.
    const [, frame] = tick.mock.lastCall!;
    expect([frame.camera.type, frame.camera.aspect, frame.widthPx, frame.heightPx, frame.from.length]).toEqual(["PerspectiveCamera", 1.5, 900, 600, 4]);
    const wisps = pen.scene!.getObjectByName("wisps")!;
    const shown = () => wisps.children.some((s) => s.visible);
    expect(wisps.parent).toBe(pen.scene);
    expect(shown()).toBe(true);
    figure.wear({ ...THEME, accent: "ember" }, 1);
    expect((wisps.children[0] as THREE.Sprite).material.color.getHexString(), "in the theme's accent").toBe(new THREE.Color("#F2A857").getHexString());
    // Even with no one looking, he isn't left with them up.
    figure.attend(false);
    figure.wear(THEME, 0.6);
    seconds(2);
    expect(shown(), "not below rich").toBe(false);
    const sprite = wisps.children[0] as THREE.Sprite;
    let gone = false;
    sprite.material.addEventListener("dispose", () => void (gone = true));
    figure.close();
    expect(gone).toBe(true);
  });

  it("has a burst of his wisps as he begins to vanish and to come back, in patches only, and draws his glyphs in", async () => {
    const { figure, pen, seconds } = await stood();
    expect(pen.compiled[0]!.materials.some((m) => m.customProgramCacheKey().endsWith(",dissolve,collapse")), "his glyphs' twins").toBe(true);
    figure.see(true);
    seconds(0.2);
    const burst = pen.scene!.getObjectByName("burst")!;
    const shown = () => burst.children.some((s) => s.visible);
    expect([burst.parent, shown()]).toEqual([pen.scene, false]);
    figure.strike(pose("vanish"));
    seconds(0.1);
    expect(shown(), "as he begins to go").toBe(true);
    seconds(BURST_S);
    expect(shown()).toBe(false);
    seconds(VANISH.back - BURST_S);
    expect(shown(), "as he begins to come back").toBe(true);
    seconds(BURST_S);
    expect(shown()).toBe(false);
    // Below rich he fades, with none.
    figure.wear({ ...THEME, accent: "ember" }, MOTION_LEVELS.ambient);
    expect((burst.children[0] as THREE.Sprite).material.color.getHexString(), "in the theme's accent").toBe(new THREE.Color("#F2A857").getHexString());
    figure.strike(pose("vanish"));
    for (let i = 0; i < 3 * 30; i++) {
      seconds(1 / 30);
      expect(shown(), `frame ${i}`).toBe(false);
    }
    let gone = false;
    (burst.children[0] as THREE.Sprite).material.addEventListener("dispose", () => void (gone = true));
    figure.close();
    expect(gone).toBe(true);
  });

  it("vanishes and comes back, again and again, in patches at rich motion and else fading, and holds still only when he is all there", async () => {
    const { figure, pen, worn, seconds, drawn } = await stood();
    const body = worn[0].vrm.scene;
    /** What is on him now. */
    const on = () => {
      const all: THREE.Material[] = [];
      body.traverse((o) => void ((o as THREE.Mesh).isMesh && all.push(...([(o as THREE.Mesh).material].flat() as THREE.Material[]))));
      return all;
    };
    const twins = () => on().filter((m) => m.name.endsWith("(dissolve)")).length;
    // Compiled once he was put on, before he was drawn; his own back on.
    expect(pen.compiled).toHaveLength(1);
    expect(pen.compiled[0]!.frames).toBe(0);
    expect(pen.compiled[0]!.materials.every((m) => m.name.endsWith("(dissolve)"))).toBe(true);
    expect(pen.compiled[0]!.materials.length).toBe(on().length);
    expect(twins()).toBe(0);
    // The settings they share, as the twins are compiled for real.
    const twin = pen.compiled[0]!.materials[0] as THREE.ShaderMaterial;
    const shader = { vertexShader: twin.vertexShader, fragmentShader: twin.fragmentShader, uniforms: twin.uniforms };
    twin.onBeforeCompile(shader as unknown as THREE.WebGLProgramParametersWithUniforms, null as unknown as THREE.WebGLRenderer);
    const cut = () => shader.uniforms.dissolveCut!.value as number;
    const patches = () => shader.uniforms.dissolvePatches!.value as number;
    const glow = () => (shader.uniforms.dissolveGlow!.value as THREE.Vector3).toArray().map((v) => Math.round(v * 255));
    // Its edges in the accent: his own until a theme is heard, then the
    // theme's.
    expect(glow()).toEqual([0x6d, 0x5b, 0xf0]);
    figure.wear({ ...THEME, accent: "ember" }, 1);
    expect(glow()).toEqual([0xf2, 0xa8, 0x57]);
    figure.wear(THEME, 1);
    figure.see(true);
    figure.strike(pose("vanish"));
    seconds(1.2);
    // Chosen again, it starts again: still gone half a second on.
    figure.strike(pose("vanish"));
    seconds(0.5);
    expect(cut(), "still gone").toBeGreaterThan(1);
    figure.strike(pose("stand"));
    seconds(DISSOLVE_S + 0.1);
    figure.strike(pose("vanish"));
    seconds(0.3);
    expect(twins()).toBe(on().length);
    expect([cut() > -EDGE, cut() < 1, patches()]).toEqual([true, true, 1]);
    seconds(DISSOLVE_S);
    expect(cut(), "gone").toBeGreaterThan(1);
    seconds(VANISH.back + DISSOLVE_S + 0.1 - 0.3 - DISSOLVE_S);
    expect(twins(), "back, in his own").toBe(0);
    // Below rich, a fade, and the same twins: nothing compiled again.
    figure.wear(THEME, MOTION_LEVELS.ambient);
    seconds(VANISH.round - VANISH.back - DISSOLVE_S + 0.3);
    expect([twins() > 0, patches()]).toEqual([true, 0]);
    expect(pen.compiled).toHaveLength(1);
    // With no one looking he goes on until he is back, and only then holds
    // still.
    figure.attend(false);
    seconds(0.5);
    expect(twins()).toBeGreaterThan(0);
    seconds(VANISH.round);
    expect(drawn(2)).toBe(0);
    expect(twins()).toBe(0);
    // Chosen otherwise, he comes back.
    figure.stir();
    figure.attend(true);
    seconds(0.3);
    figure.strike(pose("stand"));
    seconds(DISSOLVE_S + 0.1);
    expect(twins()).toBe(0);
    seconds(4);
    expect(twins()).toBe(0);
    // Chosen otherwise with no motion: back at once.
    figure.strike(pose("vanish"));
    seconds(DISSOLVE_S + 0.1);
    expect(cut(), "gone").toBeGreaterThan(1);
    figure.wear(THEME, MOTION_LEVELS.functional);
    figure.strike(pose("stand"));
    seconds(1 / 30);
    expect([twins(), cut()]).toEqual([0, 0]);
    figure.wear(THEME, 1);
    // Put on again: the old twins let go of, new ones compiled.
    const gone = vi.fn();
    pen.compiled[0]!.materials[0]!.addEventListener("dispose", gone);
    await figure.load();
    expect(gone).toHaveBeenCalled();
    expect(pen.compiled).toHaveLength(2);
  });

  it("doesn't vanish in a model the twins can't be made for, and is put on all the same", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const { figure, worn, seconds, drawn, stiff } = await stood({}, clips, true);
    expect(stiff).toBeNull();
    expect(warn).toHaveBeenCalledWith("Settings › Model: he can't vanish in this model:", expect.any(Error));
    figure.see(true);
    figure.strike(pose("vanish"));
    seconds(1);
    const twins: THREE.Material[] = [];
    worn[0].vrm.scene.traverse((o) => void ((o as THREE.Mesh).isMesh && twins.push(...([(o as THREE.Mesh).material].flat() as THREE.Material[]).filter((m) => m.name.endsWith("(dissolve)")))));
    expect(twins).toEqual([]);
    expect(drawn(1)).toBeGreaterThan(0);
  });

  it("has the face of a mood as he shows it, and holds still with it, or once it has gone", async () => {
    const { figure, worn, seconds, drawn, out } = await stood();
    figure.see(true);
    const faces = () => ["happy", "surprised", "sad"].map((name) => worn[0].expressionValue(name));
    for (const [act, face] of [["pleased", [1, 0, 0]], ["alarmed", [0, 1, 0]], ["weary", [0, 0, 1]], ["cuff", [0, 0, 0]], ["glyphs", [0, 0, 0]]] as const) {
      figure.strike(pose(act));
      seconds(1.5);
      expect(faces(), act).toEqual(face);
      expect(out("glyph_swap"), act).toBeCloseTo(act === "glyphs" ? 1 : 0, 9);
    }
    figure.strike(pose("weary"));
    seconds(STIRS_S + 6);
    expect(drawn(1)).toBe(0);
    expect(faces()).toEqual([0, 0, 1]);
    figure.strike(pose("stand"));
    figure.attend(false);
    seconds(2);
    expect(drawn(1)).toBe(0);
    expect(faces(), "never left half way").toEqual([0, 0, 0]);
  });

  it("keeps his resting face in a model that can't show a mood with the rest of him", async () => {
    const { figure, worn, seconds } = await stood({}, () => Promise.reject(new Error("No names.")));
    figure.see(true);
    figure.strike(pose("pleased"));
    seconds(1);
    expect(worn[0].expressionValue("happy")).toBe(0);
  });

  it("holds still where an animation goes round, never half way through it", async () => {
    const { figure, worn, seconds, drawn, out } = await stood();
    figure.see(true);
    for (const away of [false, true]) {
      figure.strike(pose("read"));
      // The time is up as he turns a page, 5.1 to 6.1 s into a round.
      const { from } = ACTS.read, round = 7.4 - from;
      seconds(5.5 + (away ? 0 : 3 * round - STIRS_S));
      if (away) figure.attend(false);
      else figure.stir();
      seconds(away ? 0.1 : STIRS_S);
      expect(out("page_turn"), "a page half turned").toBeGreaterThan(0.1);
      expect(out("page_turn")).toBeLessThan(0.9);
      expect(drawn(0.3)).toBeGreaterThan(5);
      seconds(7);
      expect(drawn(5)).toBe(0);
      expect([out("tome_open"), out("page_turn")]).toEqual([1, 0]);
      expect(worn[0].playing).toBe(true);
      figure.strike(pose("stand"));
    }
    // Leaving off: never with the tome half away.
    seconds(1);
    expect(out("prop_tome")).toBe(0);
    expect(drawn(5)).toBe(0);
  });

  it("does what was chosen before his animations had come, and on a model put on later", async () => {
    let come = (): void => {};
    let first = true;
    const { figure, worn, seconds, out } = await stood({}, async (vrm) => {
      if (!first) await new Promise<void>((r) => (come = r));
      first = false;
      return clips(vrm);
    });
    figure.see(true);
    figure.strike(pose("write"));
    const loading = figure.load();
    await vi.waitFor(() => expect(worn).toHaveLength(2));
    seconds(1);
    expect(worn[1].playing, "not read yet").toBe(false);
    come();
    expect(await loading).toBeNull();
    seconds(1);
    expect(worn[1].playing).toBe(true);
    expect(out("prop_quill")).toBe(1);
  });

  it("takes it up on a model put on while nobody is looking, before he holds still", async () => {
    const { figure, worn, seconds, drawn, out } = await stood();
    figure.see(true);
    figure.strike(pose("write"));
    seconds(10);
    expect(worn[0].rounds).toBeGreaterThan(0);
    figure.attend(false);
    await figure.load();
    seconds(10);
    expect([worn[1].rounds, out("prop_quill")]).toEqual([1, 1]);
    expect(drawn(5)).toBe(0);
  });

  it("says why a model can't do them, and has it in his poses all the same", async () => {
    const { figure, worn, drawn, stiff, seconds } = await stood({}, () => Promise.reject(new Error("No names.")));
    expect(stiff).toBe("No names.");
    figure.see(true);
    figure.strike(pose("read"));
    seconds(1);
    expect(worn[0].playing).toBe(false);
    figure.strike(pose("out"));
    seconds(1);
    expect(worn[0].vrm.humanoid.getNormalizedBoneNode("leftUpperArm")!.rotation.z).toBeCloseTo(0, 1);
    expect(drawn(1)).toBeGreaterThan(25);
    expect((await stood({}, () => Promise.reject("no"))).stiff).toBe("no");
  });

  it("never gives one model another's animations", async () => {
    let can = true;
    const { figure, worn, seconds } = await stood({}, (vrm) => (can ? clips(vrm) : Promise.reject(new Error("No names."))));
    figure.see(true);
    can = false;
    expect(await figure.load()).toBe("No names.");
    figure.strike(pose("read"));
    seconds(1);
    expect(worn[1].playing).toBe(false);
  });

  it("turns him on his feet, and his coat's tails swing with it", async () => {
    const { figure, pen, worn, seconds, tail } = await stood();
    figure.see(true);
    seconds(3);
    const hung = tail().quaternion.clone();
    figure.turntable.face(180);
    let swung = 0;
    for (let i = 0; i < 30; i++) {
      seconds(1 / 30);
      swung = Math.max(swung, tail().quaternion.angleTo(hung));
    }
    expect(swung).toBeGreaterThan(0.05);
    seconds(3);
    const nose = new THREE.Vector3(0, 0, 1).applyQuaternion(worn[0].vrm.scene.getWorldQuaternion(new THREE.Quaternion()));
    expect(nose.z).toBeCloseTo(-1, 3);
    expect(pen.camera!.position.x, "he turns, not the camera").toBe(0);
    expect(pen.camera!.position.z).toBeGreaterThan(3);
  });

  it("with no motion is there at once, and nothing of his is thrown", async () => {
    const { figure, worn, seconds, tail } = await stood();
    figure.wear(THEME, 0);
    figure.see(true);
    seconds(3);
    const hung = tail().quaternion.clone();
    figure.turntable.face(180);
    figure.stir();
    seconds(0.04);
    expect(Math.cos(worn[0].vrm.scene.parent!.rotation.y)).toBeCloseTo(-1, 5);
    let swung = 0;
    for (let i = 0; i < 30; i++) {
      seconds(1 / 30);
      swung = Math.max(swung, tail().quaternion.angleTo(hung));
    }
    expect(swung).toBeLessThan(0.05);
  });

  it("puts another on where the last was turned, and nothing of it is thrown", async () => {
    const { figure, seconds, tail } = await stood();
    figure.see(true);
    figure.turntable.face(180);
    seconds(3);
    const hung = tail().quaternion.clone();
    await figure.load();
    let swung = 0;
    for (let i = 0; i < 30; i++) {
      seconds(1 / 30);
      swung = Math.max(swung, tail().quaternion.angleTo(hung));
    }
    expect(swung).toBeLessThan(0.05);
  });

  it("is all in view, whatever he does with his arms, and closer, the part looked at", async () => {
    const { figure, pen, worn, seconds } = await stood();
    figure.see(true);
    const { bottom, top } = worn[0].bounds();
    const seen = (y: number) => new THREE.Vector3(0, y, 0).project(pen.camera!).y;
    seconds(1);
    expect(seen(bottom)).toBeGreaterThan(-1);
    expect(seen(top)).toBeLessThan(1);
    expect(seen(top) - seen(bottom), "and fills it").toBeGreaterThan(1.8);
    figure.strike(pose("up"));
    seconds(2);
    expect(seen(bottom + (top - bottom) * 1.25)).toBeLessThan(1);
    figure.strike(pose("stand"));
    figure.turntable.closer(1);
    seconds(2);
    expect(seen(top), "closer, his head is out of it").toBeGreaterThan(1);
    expect(seen((top + bottom) / 2)).toBeCloseTo(0, 1);
    figure.turntable.look(1);
    seconds(2);
    expect(seen(top)).toBeLessThan(1);
    expect(seen(top)).toBeGreaterThan(0.8);
    figure.turntable.look(-1);
    seconds(2);
    expect(seen(bottom)).toBeGreaterThan(-1);
    expect(seen(bottom)).toBeLessThan(-0.8);
  });

  it("is drawn as sharp as the monitor, and as wide as the stage", async () => {
    const { figure, pen, seconds } = await stood();
    expect(pen.setPixelRatio).toHaveBeenLastCalledWith(1.5);
    expect(pen.setSize).toHaveBeenLastCalledWith(600, 400, false);
    figure.see(true);
    seconds(0.1);
    expect(pen.camera!.aspect).toBe(1.5);
    const was = pen.frames;
    figure.resize(500, 400);
    expect(pen.frames, "drawn at once: sizing it cleared it").toBe(was + 1);
    expect(pen.camera!.aspect).toBe(1.25);
    figure.resize(0, 0);
    expect(pen.setSize, "never no size").toHaveBeenLastCalledWith(1, 1, false);
  });

  it("takes the theme, and a model put on later takes it and his pose too", async () => {
    const { figure, worn, seconds } = await stood();
    const tint = vi.spyOn(worn[0], "setTint");
    figure.wear(THEME, 0);
    expect(tint).toHaveBeenCalledOnce();
    figure.strike(pose("out"));
    figure.see(true);
    await figure.load();
    seconds(0.04);
    const arm = worn[1].vrm.humanoid.getNormalizedBoneNode("leftUpperArm")!;
    expect(arm.rotation.z, "there at once, so the motion is the theme's").toBeCloseTo(0, 5);
  });

  it("puts on what he loads next in place of the last, one at a time", async () => {
    let owners = (): Promise<ArrayBuffer> => Promise.reject("none");
    let loading = 0;
    let most = 0;
    const { figure, pen, worn, seconds } = await stood({
      owners: async () => {
        most = Math.max(most, ++loading);
        try {
          return await owners();
        } finally {
          loading -= 1;
        }
      },
    });
    figure.see(true);
    owners = async () => placeholderBytes();
    const freed = letGoOf(worn[0]);
    await Promise.all([figure.load(), figure.load()]);
    expect(most, "one at a time").toBe(1);
    expect(worn).toHaveLength(3);
    expect(freed()).toBe(true);
    seconds(1);
    const inScene = worn.map((a) => {
      let o: THREE.Object3D | null = a.vrm.scene;
      while (o && o !== pen.scene) o = o.parent;
      return o !== null;
    });
    expect(inScene).toEqual([false, false, true]);
  });

  it("keeps what he has on when nothing loads, and says so", async () => {
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    let there = true;
    const { figure, drawn } = await stood({ shipped: async () => (there ? fritzBytes() : Promise.reject(new Error("gone"))) });
    figure.see(true);
    there = false;
    await expect(figure.load()).rejects.toThrow("gone");
    expect(drawn(1)).toBeGreaterThan(25);
    there = true;
    await expect(figure.load(), "and may be asked again").resolves.toBeNull();
  });

  it("is let go of, whatever was still on its way", async () => {
    const freed: (() => boolean)[] = [];
    const worn: VrmActor[] = [];
    const { figure, pen, drawn } = await stood({
      load: async (bytes, as) => {
        const actor = await loadAs(bytes, as, () => 0.5);
        worn.push(actor);
        freed.push(letGoOf(actor));
        return actor;
      },
    });
    figure.see(true);
    const late = figure.load();
    await Promise.resolve();
    await Promise.resolve();
    figure.close();
    await late;
    expect(worn, "the one on its way came").toHaveLength(2);
    expect(freed.map((f) => f())).toEqual([true, true]);
    expect(pen.dispose).toHaveBeenCalledOnce();
    expect(pen.forceContextLoss).toHaveBeenCalledOnce();
    for (const a of worn) expect(a.vrm.scene.parent).toBeNull();
    figure.see(true);
    figure.stir();
    expect(drawn(1)).toBe(0);
    await figure.load();
    expect(worn, "nothing more is read").toHaveLength(2);
  });

  it("is let go of while his animations were still on their way", async () => {
    let come = (): void => {};
    let first = true;
    const { figure, worn } = await stood({}, async (vrm) => {
      if (!first) await new Promise<void>((r) => (come = r));
      first = false;
      return clips(vrm);
    });
    figure.strike(pose("read"));
    const late = figure.load();
    await vi.waitFor(() => expect(worn).toHaveLength(2));
    const play = vi.spyOn(worn[1], "play");
    figure.close();
    come();
    expect(await late).toBeNull();
    expect(play).not.toHaveBeenCalled();
  });

  it("goes through a reel one after another, each once round, turning slowly, and from the first again after the last", async () => {
    const { figure, worn, seconds } = await stood();
    const [him] = worn;
    const play = vi.spyOn(him, "play");
    const struck = vi.spyOn(figure, "strike");
    const ids = () => struck.mock.calls.map(([p]) => p.id);
    figure.see(true);
    figure.reel([pose("bow"), pose("vanish"), pose("out")], 15);
    expect(ids()).toEqual(["bow"]);
    // Its first round is the whole clip.
    const round = play.mock.calls.at(-1)![0]!.clip.duration;
    seconds(1);
    expect(figure.turntable.facing, "15° a second").toBeGreaterThanOrEqual(14);
    expect(figure.turntable.facing).toBeLessThanOrEqual(16);
    seconds(round - 1.3);
    expect(ids()).toEqual(["bow"]);
    seconds(0.6);
    expect(ids()).toEqual(["bow", "vanish"]);
    // A round of his vanishing, back whole at its end and never going
    // again first; a pose, REEL_S; then the first again.
    seconds(VANISH.back + 0.1 - 0.3);
    const goes = vi.spyOn(Dissolve.prototype, "out");
    seconds(VANISH.round - VANISH.back - 0.4);
    expect(ids()).toEqual(["bow", "vanish"]);
    seconds(0.6);
    expect(goes, "not going again as it ends").not.toHaveBeenCalled();
    goes.mockRestore();
    expect(ids()).toEqual(["bow", "vanish", "out"]);
    expect(worn[0].playing || figure.turntable.still).toBe(false);
    seconds(REEL_S - 0.4);
    expect(ids()).toHaveLength(3);
    seconds(0.6);
    expect(ids()).toEqual(["bow", "vanish", "out", "bow"]);
    // Nothing given: nothing to go through.
    struck.mockClear();
    figure.reel([], 15);
    expect(ids()).toEqual([]);
    // Left off: as he is, turning no more.
    figure.reel(null);
    const facing = figure.turntable.facing;
    seconds(REEL_S + VANISH.round + 8);
    expect([ids(), figure.turntable.facing]).toEqual([[], facing]);
  });

  it("rests a reel's turning a while after a hand turned him", async () => {
    const { figure, seconds } = await stood();
    figure.see(true);
    figure.reel([pose("out")], 15);
    seconds(1);
    const was = figure.turntable.facing;
    figure.turntable.drag(20, 0, 400);
    figure.handled();
    seconds(REST_S - 0.3);
    expect(figure.turntable.facing).toBe(Math.round(was + 20 * DEG_PER_PX));
    seconds(1.3);
    expect(figure.turntable.facing).toBeGreaterThanOrEqual(Math.round(was + 20 * DEG_PER_PX) + 14);
  });

  it("shows each REEL_S where his model can't do it", async () => {
    const stiff = await stood({}, async () => {
      throw new Error("no bones for it");
    });
    expect(stiff.stiff).toBe("no bones for it");
    const s = vi.spyOn(stiff.figure, "strike");
    stiff.figure.see(true);
    stiff.figure.reel([pose("bow"), pose("pleased")], 0);
    stiff.seconds(REEL_S - 0.3);
    expect(s.mock.calls.map(([p]) => p.id)).toEqual(["bow"]);
    stiff.seconds(0.6);
    expect(s.mock.calls.map(([p]) => p.id)).toEqual(["bow", "pleased"]);
    // And a vanish in a model the twins can't be made for.
    expect(VANISH.round).toBeGreaterThan(REEL_S + 0.3);
    const plain = await stood({}, clips, true);
    const v = vi.spyOn(plain.figure, "strike");
    plain.figure.see(true);
    plain.figure.reel([pose("vanish"), pose("out")], 0);
    plain.seconds(REEL_S + 0.2);
    expect(v.mock.calls.map(([p]) => p.id)).toEqual(["vanish", "out"]);
  });

  it("keeps to what he does while another model is put on part way through it", async () => {
    let read = 0;
    let come!: () => void;
    const { figure, worn, seconds } = await stood({}, async (vrm) => {
      if (read++ > 0) await new Promise<void>((r) => (come = r));
      return clips(vrm);
    });
    const struck = vi.spyOn(figure, "strike");
    figure.see(true);
    // Reading's round is the longest: past REEL_S into it.
    figure.reel([pose("read"), pose("bow")], 0);
    seconds(REEL_S + 1);
    const late = figure.load();
    await vi.waitFor(() => expect(read).toBe(2));
    expect(worn).toHaveLength(2);
    // His animations still on their way: not taken for one he can't do.
    seconds(1);
    expect(struck.mock.calls.map(([p]) => p.id)).toEqual(["read"]);
    come();
    expect(await late).toBeNull();
  });

  it("goes on with a reel in a model put on part way through it", async () => {
    const { figure, worn, seconds } = await stood();
    const struck = vi.spyOn(figure, "strike");
    figure.see(true);
    figure.reel([pose("bow"), pose("pleased")], 0);
    // Past the first: his animations have gone round.
    for (let i = 0; i < 300 && struck.mock.calls.length < 3; i++) seconds(0.1);
    expect(struck.mock.calls.length).toBe(3);
    expect(worn[0].rounds).toBeGreaterThan(1);
    await figure.load();
    expect(worn).toHaveLength(2);
    const at = struck.mock.calls.at(-1)![0].act!;
    const lengths = await clips(worn[1].vrm);
    seconds(lengths[at].duration + 0.3);
    expect(struck.mock.calls.length, "on after one round of the new one").toBe(4);
  });

  it("is opened as the last one was left turned (plan 26, E5)", () => {
    const turned = new Turntable();
    turned.turn(90);
    expect(new Figure(new Pen(), HIS_MODEL, undefined, undefined, turned).turntable).toBe(turned);
    expect(new Figure(new Pen(), HIS_MODEL).turntable.facing).toBe(0);
    // Its renderer needs WebGL, which there is none of here.
    const text = readFileSync(fileURLToPath(new URL("./figure.ts", import.meta.url)), "utf8");
    expect(text).toContain("const figure = new Figure(renderer, HIS_MODEL, undefined, undefined, turned);");
  });

  it("is loaded, three.js and all, only when asked for: by Settings and by the tour's panel", () => {
    const pages = ["control", "tour"].flatMap((window) => {
      const here = fileURLToPath(new URL(`../${window}`, import.meta.url));
      return readdirSync(here, { recursive: true, encoding: "utf8" }).filter((f) => /\.tsx?$/.test(f) && !/test\.tsx?$/.test(f)).map((f) => `${here}/${f}`);
    });
    expect(pages.map((f) => f.split(/[\\/]/).pop())).toEqual(expect.arrayContaining(["App.tsx", "HisFigure.tsx", "Panel.tsx", "UpClose.tsx"]));
    for (const f of pages) {
      const text = readFileSync(f, "utf8");
      expect(text, f).not.toMatch(/^import (?!type )[^;]*from "(three|@pixiv\/three-vrm|.*\/figure|.*avatar\/(VrmActor|stage|wear))"/m);
    }
  });

  it("reads the owner's model by this window's own command", async () => {
    const invoke = vi.fn().mockRejectedValue("none");
    vi.stubGlobal("window", { devicePixelRatio: 1.5, __TAURI_INTERNALS__: { invoke } });
    await expect(HIS_MODEL.owners()).rejects.toBe("none");
    expect(invoke.mock.calls[0][0]).toBe(fixture.commands.modelBytes.name);
    expect(MODEL_BYTES).toBe(fixture.commands.modelBytes.name);
  });
});
