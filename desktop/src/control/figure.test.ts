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
import { FPS } from "../avatar/stage";
import type { VrmActor } from "../avatar/VrmActor";
import { loadAs, type Sources } from "../avatar/wear";
import type { Theme } from "../shared/settings";
import { FakeClock } from "../shared/testClock";
import { Figure, HIS_MODEL, STIRS_S, type Renderer } from "./figure";
import { POSES } from "./poses";

standInForImages();
vi.stubGlobal("window", { devicePixelRatio: 1.5 });
const THEME = fixture.themeDefaults as Theme;
const pose = (id: string) => POSES.find((p) => p.id === id)!;

class Pen implements Renderer {
  frames = 0;
  scene: THREE.Object3D | null = null;
  camera: THREE.PerspectiveCamera | null = null;
  setPixelRatio = vi.fn();
  setSize = vi.fn();
  dispose = vi.fn();
  forceContextLoss = vi.fn();
  render = (scene: THREE.Object3D, camera: THREE.Camera): void => {
    this.frames += 1;
    this.scene = scene;
    this.camera = camera as THREE.PerspectiveCamera;
  };
}

/** His own body, or another, on a stage 600 by 400, not yet in view. */
async function stood(from: Partial<Sources<VrmActor>> = {}) {
  const pen = new Pen();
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
  }, clock);
  figure.resize(600, 400);
  await figure.load();
  const seconds = (s: number) => clock.advance(s * 1000);
  const drawn = (s: number) => {
    const was = pen.frames;
    seconds(s);
    return pen.frames - was;
  };
  const tail = () => worn[worn.length - 1].vrm.scene.getObjectByName("leftTail2")!;
  return { figure, pen, clock, worn, seconds, drawn, tail };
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
    for (const touch of [() => figure.stir(), () => figure.strike(pose("bow")), () => figure.wear(THEME, 1), () => figure.resize(500, 400)]) {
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
    await expect(figure.load(), "and may be asked again").resolves.toBeUndefined();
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

  it("is loaded, three.js and all, only when asked for", () => {
    const here = fileURLToPath(new URL(".", import.meta.url));
    const pages = readdirSync(here, { recursive: true, encoding: "utf8" }).filter((f) => /\.tsx?$/.test(f) && !/test\.tsx?$/.test(f));
    expect(pages).toContain("App.tsx");
    for (const f of pages.filter((p) => p !== "figure.ts")) {
      const text = readFileSync(`${here}/${f}`, "utf8");
      expect(text, f).not.toMatch(/^import (?!type )[^;]*from "(three|@pixiv\/three-vrm|.*\/figure|.*avatar\/(VrmActor|stage|wear))"/m);
    }
  });

  it("reads the owner's model by this window's own command", async () => {
    const invoke = vi.fn().mockRejectedValue("none");
    vi.stubGlobal("window", { devicePixelRatio: 1.5, __TAURI_INTERNALS__: { invoke } });
    await expect(HIS_MODEL.owners()).rejects.toBe("none");
    expect(invoke.mock.calls[0][0]).toBe(fixture.commands.modelBytes.name);
  });
});
