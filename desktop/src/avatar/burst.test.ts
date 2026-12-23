/**
 * A burst of his wisps: where it rises from, that it is gone before he is,
 * how much of his window it covers however near he is, how softly it comes
 * and goes, and where on him it rises from.
 */
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { WornTheme } from "../shared/settings";
import { BURST, BURST_RISE, BURST_S, BURST_SIZE_M, BURST_WAIT_S, Burst, type BurstFrame } from "./burst";
import { DISSOLVE_S } from "./dissolve";
import { FOV } from "./stage";
import { ACCENT } from "./tint";
import { fritzBytes, placeholderBytes, standInForImages } from "./testModels";
import { loadAs } from "./wear";
import fixture from "./wire.fixture.json";
import { AREA, PEAK, TALL } from "./wisps";

const FRAME = 1 / 30;

/** A camera `distance` metres in front of his middle, on a window so many
 * physical pixels wide and high. */
function eye(distance: number, widthPx: number, heightPx: number): BurstFrame {
  const camera = new THREE.PerspectiveCamera(FOV, widthPx / heightPx, 0.05, 20);
  camera.position.set(0, 1.1, distance);
  camera.lookAt(0, 1.1, 0);
  camera.updateProjectionMatrix();
  return { camera, widthPx, heightPx };
}
/** The desk's window at 200%, with him filling its height. */
const DESK = eye(5.5, 680, 1280);

/** About where it rises from on him as he stands: his head, his chest, his
 * hips, his hands, his knees, his cuffs and his hem's ends. */
const ACROSS = [[0, 1.7, 0], [0, 1.4, 0], [0, 1.0, 0], [0.3, 0.9, 0.05], [-0.3, 0.9, 0.05], [0.1, 0.5, 0], [-0.1, 0.5, 0],
  [0.28, 0.95, 0.05], [-0.28, 0.95, 0.05], [0.15, 0.6, -0.2], [-0.15, 0.6, -0.2]].map(([x, y, z]) => new THREE.Vector3(x, y, z));

/** Chance, the same at every run. */
function chance(seed = 11): () => number {
  return () => (seed = (seed * 16807) % 2147483647) / 2147483647;
}

const puffs = (b: Burst) => b.group.children as THREE.Sprite[];

/** Physical pixels a drawn wisp covers, seen by `by`: turning one doesn't
 * change how much it covers. */
function covers(s: THREE.Sprite, { camera, heightPx }: BurstFrame): number {
  const view = new THREE.Matrix4().compose(camera.position, camera.quaternion, camera.scale).invert();
  const depth = -s.position.clone().applyMatrix4(view).z;
  const ppm = (heightPx * camera.projectionMatrix.elements[5]!) / (2 * depth);
  return s.scale.x * ppm * s.scale.y * ppm;
}

describe("a burst of his wisps", () => {
  it("rises from each place given, in turn, all at once, and is gone within BURST_S: before he is", () => {
    expect(BURST_S).toBeLessThan(DISSOLVE_S);
    expect(BURST_WAIT_S).toBeLessThan(BURST_S / 4);
    const burst = new Burst(chance());
    expect(puffs(burst)).toHaveLength(BURST);
    expect(burst.shown).toBe(false);
    burst.rise(ACROSS);
    expect(burst.shown).toBe(true);
    puffs(burst).forEach((s, i) => {
      expect(s.position.toArray(), `wisp ${i}`).toEqual(ACROSS[i % ACROSS.length]!.toArray());
      expect(s.visible, "nothing drawn before a frame").toBe(false);
    });
    const seen = new Set<number>();
    const first: number[] = [];
    for (let t = FRAME; t < BURST_S - 1e-9; t += FRAME) {
      burst.tick(FRAME, DESK);
      puffs(burst).forEach((s, i) => {
        if (s.visible && !seen.has(i)) first.push(t);
        if (s.visible) seen.add(i);
      });
    }
    expect(seen.size, "every one of them").toBe(BURST);
    expect(Math.max(...first), "within its wait").toBeLessThanOrEqual(BURST_WAIT_S + FRAME + 1e-9);
    burst.tick(FRAME, DESK);
    expect([burst.shown, puffs(burst).some((s) => s.visible)]).toEqual([false, false]);
    // And gone as surely in steps of any size.
    for (const step of [1 / 60, 1 / 15, 0.2]) {
      burst.rise(ACROSS);
      for (let t = 0; t < BURST_S - 1e-9; t += step) burst.tick(Math.min(step, BURST_S - t), DESK);
      expect([burst.shown, puffs(burst).some((s) => s.visible)], `steps of ${step}`).toEqual([false, false]);
    }
  });

  it("rises up and out from the middle of where it rose from, quickly, wider as it goes", () => {
    const burst = new Burst(chance());
    burst.rise(ACROSS);
    const middle = ACROSS.reduce((m, p) => m.clone().add(p), new THREE.Vector3()).divideScalar(ACROSS.length);
    const sizes = new Map<number, number[]>();
    for (let t = 0; t < BURST_S * 0.8; t += FRAME) {
      burst.tick(FRAME, DESK);
      puffs(burst).forEach((s, i) => void (s.visible && sizes.set(i, [...(sizes.get(i) ?? []), s.scale.x])));
    }
    puffs(burst).forEach((s, i) => {
      const from = ACROSS[i % ACROSS.length]!;
      const went = s.position.clone().sub(from);
      expect(went.y, `wisp ${i} rises`).toBeGreaterThan(0.03);
      expect(went.length(), `wisp ${i}, at most so fast`).toBeLessThanOrEqual(BURST_RISE * BURST_S);
      const out = from.clone().sub(middle).setY(0);
      if (out.length() > 0.1) expect(went.clone().setY(0).dot(out), `wisp ${i} leans out`).toBeGreaterThan(0);
      const grew = sizes.get(i)!;
      expect(grew.at(-1)!, `wisp ${i} grows`).toBeGreaterThan(grew[0]!);
      expect(Math.max(...grew)).toBeLessThanOrEqual(BURST_SIZE_M[1]);
    });
  });

  it("comes and goes softly, and is faint at its thickest", () => {
    const burst = new Burst(chance());
    burst.rise(ACROSS);
    const alphas = new Map<number, number[]>();
    for (let t = 0; t < BURST_S; t += 1 / 120) {
      burst.tick(1 / 120, DESK);
      puffs(burst).forEach((s, i) => void (s.visible && alphas.set(i, [...(alphas.get(i) ?? []), s.material.opacity])));
    }
    for (const [i, a] of alphas) {
      expect(Math.max(...a), `wisp ${i}`).toBeLessThanOrEqual(PEAK);
      expect(Math.max(...a), `wisp ${i}`).toBeGreaterThan(PEAK * 0.9);
      expect([a[0]!, a.at(-1)!].every((x) => x < PEAK * 0.1), `wisp ${i} from nothing to nothing`).toBe(true);
    }
  });

  it("covers what his wisps at rest leave of the window, at the most, however near he is", () => {
    for (const by of [DESK, eye(1.2, 680, 1280), eye(0.6, 300, 300)]) {
      const burst = new Burst(chance());
      burst.rise(ACROSS);
      let most = 0;
      for (let t = 0; t < BURST_S; t += FRAME) {
        burst.tick(FRAME, by);
        const all = puffs(burst).filter((s) => s.visible).reduce((sum, s) => sum + covers(s, by), 0);
        most = Math.max(most, all);
        expect(all, `${by.widthPx} by ${by.heightPx}`).toBeLessThanOrEqual((1 - AREA) * by.widthPx * by.heightPx + 1e-6);
      }
      expect(most).toBeGreaterThan(0);
    }
    // Where he is small it is as wide as it was made; near, it is smaller.
    const near = eye(0.6, 300, 300);
    const [far, close] = [DESK, near].map((by) => {
      const burst = new Burst(chance());
      burst.rise(ACROSS);
      for (let t = 0; t < BURST_S * 0.7; t += FRAME) burst.tick(FRAME, by);
      return Math.max(...puffs(burst).map((s) => s.scale.y / TALL));
    });
    expect(close!).toBeLessThan(far!);
  });

  it("rises from nowhere not at all, and begins again when asked again", () => {
    const burst = new Burst(chance());
    burst.rise([]);
    burst.tick(FRAME, DESK);
    expect(burst.shown).toBe(false);
    burst.rise(ACROSS);
    for (let t = 0; t < BURST_S * 0.6; t += FRAME) burst.tick(FRAME, DESK);
    burst.rise(ACROSS.slice(0, 1));
    expect(puffs(burst).every((s) => s.position.equals(ACROSS[0]!))).toBe(true);
    for (let t = 0; t < BURST_S * 0.6; t += FRAME) burst.tick(FRAME, DESK);
    expect(burst.shown, "the second, still under way").toBe(true);
  });

  it("takes the theme's accent, stands on where it rose from, see-through, and is let go of", () => {
    const burst = new Burst();
    expect(burst.group.name).toBe("burst");
    const colours = () => new Set(puffs(burst).map((s) => s.material.color.getHexString()));
    expect(colours()).toEqual(new Set([new THREE.Color(ACCENT.brand).getHexString()]));
    burst.wear({ ...(fixture.themeDefaults as WornTheme), accent: "ember" });
    expect(colours()).toEqual(new Set([new THREE.Color(ACCENT.ember).getHexString()]));
    for (const s of puffs(burst)) {
      expect(s.center.toArray()).toEqual([0.5, 0]);
      expect([s.material.transparent, s.material.depthWrite]).toEqual([true, false]);
    }
    let gone = false;
    puffs(burst)[0]!.material.map!.addEventListener("dispose", () => void (gone = true));
    burst.dispose();
    expect([gone, burst.group.children.length]).toEqual([true, 0]);
  });
});

describe("where a burst rises from", () => {
  it("is across him, his head to his knees, then where his wisps rise", async () => {
    standInForImages();
    const a = await loadAs(fritzBytes(), "fritz", () => 0.5);
    for (let i = 0; i < 20; i++) a.update(FRAME);
    const at = (name: "head" | "upperChest" | "hips" | "leftHand" | "rightHand" | "leftLowerLeg" | "rightLowerLeg") =>
      a.vrm.humanoid.getRawBoneNode(name)!.getWorldPosition(new THREE.Vector3()).toArray();
    const from = a.burstFrom().map((p) => p.toArray());
    expect(from.slice(0, 7)).toEqual((["head", "upperChest", "hips", "leftHand", "rightHand", "leftLowerLeg", "rightLowerLeg"] as const).map(at));
    expect(from.slice(7)).toEqual(a.wispsFrom().map((p) => p.toArray()));
  });

  it("is nowhere on a model with no tails, as with his wisps", async () => {
    standInForImages();
    const a = await loadAs(placeholderBytes(), "placeholder", () => 0.5);
    expect(a.burstFrom()).toEqual([]);
  });
});
