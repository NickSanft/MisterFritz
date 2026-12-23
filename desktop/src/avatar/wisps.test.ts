/**
 * His wisps: where they rise from, how much of his window they cover and how
 * fast they go at each motion, how softly they come and go, and that they are
 * never part of him.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { MOTION_LEVELS } from "../divora/theme";
import type { WornTheme } from "../shared/settings";
import { ACCENT } from "./tint";
import { FOV } from "./stage";
import { fritzBytes, placeholderBytes, standInForImages } from "./testModels";
import { loadAs } from "./wear";
import fixture from "./wire.fixture.json";
import { AREA, DRIFT_PX, FADE_S, LIFE_S, PEAK, PER_PLACE, PLACES, SIZE_M, TALL, Wisps, type WispFrame } from "./wisps";

const FRAME = 1 / 30;
type Eye = Pick<WispFrame, "camera" | "widthPx" | "heightPx">;
/** A camera `distance` metres in front of his middle, on a window so many
 * physical pixels wide and high. */
function eye(distance: number, widthPx: number, heightPx: number): Eye {
  const camera = new THREE.PerspectiveCamera(FOV, widthPx / heightPx, 0.05, 20);
  camera.position.set(0, 0.75, distance);
  camera.lookAt(0, 0.75, 0);
  // Its world matrix is left for the wisps to bring up to date, as a page's
  // camera, just moved, would be.
  camera.updateProjectionMatrix();
  return { camera, widthPx, heightPx };
}
/** Physical pixels to a metre, `distance` metres from `at`'s camera. */
const perMetre = ({ camera, heightPx }: Eye, distance: number) => heightPx / (2 * distance * Math.tan((camera.fov * Math.PI) / 360));
/** The desk's window, 340 by 640 CSS pixels at 200%, with him filling its
 * height to its margins: about 600 physical pixels to a metre. */
const DESK = eye(5.5, 680, 1280);
/** His cuffs, and his hem's two ends, about where they are as he stands. */
const PLACED = [[0.25, 0.85, 0.05], [-0.25, 0.85, 0.05], [0.12, 0.62, -0.12], [-0.12, 0.62, -0.12]].map(([x, y, z]) => new THREE.Vector3(x, y, z));
/** The same with his back to the camera, his tails' ends nearest it. */
const TURNED = PLACED.map((p) => new THREE.Vector3(-p.x, p.y, 0.2 - p.z));

/** Chance, the same at every run. */
function chance(seed = 7): () => number {
  return () => (seed = (seed * 16807) % 2147483647) / 2147483647;
}

/** A wisp's four corners as drawn, in physical pixels on the window: as
 * three draws a sprite, about its centre, turned, in the camera's view. */
function corners(s: THREE.Sprite, { camera, widthPx, heightPx }: Eye): THREE.Vector2[] {
  // From where the camera is now, whatever its matrices say.
  const view = new THREE.Matrix4().compose(camera.position, camera.quaternion, camera.scale).invert();
  const mid = s.position.clone().applyMatrix4(view);
  const [cos, sin] = [Math.cos(s.material.rotation), Math.sin(s.material.rotation)];
  return [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]].map(([x, y]) => {
    const [ax, ay] = [(x! - (s.center.x - 0.5)) * s.scale.x, (y! - (s.center.y - 0.5)) * s.scale.y];
    const p = new THREE.Vector3(mid.x + cos * ax - sin * ay, mid.y + sin * ax + cos * ay, mid.z).applyMatrix4(camera.projectionMatrix);
    return new THREE.Vector2((p.x * widthPx) / 2, (p.y * heightPx) / 2);
  });
}

/** How many physical pixels `px` covers. */
const area = (px: THREE.Vector2[]) => Math.abs(px.reduce((sum, p, i) => sum + p.cross(px[(i + 1) % px.length]!), 0)) / 2;

/** Each wisp as it is drawn, seen by `by`. */
const drawn = (w: Wisps, by: Eye = DESK) => (w.group.children as THREE.Sprite[]).map((s) => ({
  shown: s.visible, at: s.position.clone(), size: s.scale.x, alpha: s.material.opacity, life: s.userData.rises as number, px: corners(s, by),
}));

/** A wisp has risen again since it was last drawn. */
const again = (s: ReturnType<typeof drawn>[number], was: ReturnType<typeof drawn>[number]) => s.life !== was.life;

/** Wisps, and a clock: each frame what is drawn of them is handed to `see`. */
function rising(frame: Partial<WispFrame> = {}, step = FRAME) {
  const wisps = new Wisps(chance());
  const run = (seconds: number, now: Partial<WispFrame> = {}, see: (seen: ReturnType<typeof drawn>, was: ReturnType<typeof drawn>) => void = () => {}) => {
    for (let i = 0; i < Math.round(seconds / step); i++) {
      const f = { from: PLACED, motion: MOTION_LEVELS.rich, ...DESK, ...frame, ...now };
      const was = drawn(wisps, f);
      wisps.tick(step, f);
      see(drawn(wisps, f), was);
    }
  };
  return { wisps, run };
}

describe("his wisps", () => {
  it("rise from each place he has, two from each, and only at rich motion", () => {
    expect([PLACES, PER_PLACE]).toEqual([4, 2]);
    for (const [motion, rise] of [[MOTION_LEVELS.rich, true], [MOTION_LEVELS.ambient, false], [MOTION_LEVELS.functional, false]] as const) {
      const { wisps, run } = rising({ motion });
      expect(wisps.group.children).toHaveLength(PLACES * PER_PLACE);
      const born = new Map<number, THREE.Vector3>();
      const first: number[] = [];
      let frame = 0;
      run(30, {}, (seen, was) => {
        frame += 1;
        seen.forEach((s, n) => {
          if (s.shown && !was[n]!.shown && !born.has(n)) first.push(frame * FRAME);
          if (s.shown && !was[n]!.shown) born.set(n, s.at);
        });
      });
      if (rise) expect(Math.max(...first) - Math.min(...first), "one after another, not all at once").toBeGreaterThan(2);
      // And so again, after a while without them.
      if (!rise) continue;
      run(8, { motion: MOTION_LEVELS.ambient });
      const back: number[] = [];
      frame = 0;
      run(8, {}, (seen, was) => {
        frame += 1;
        seen.forEach((s, n) => void (s.shown && !was[n]!.shown && back.push(frame * FRAME)));
      });
      expect(back.length).toBeGreaterThanOrEqual(PLACES * PER_PLACE);
      expect(Math.max(...back.slice(0, PLACES * PER_PLACE)) - Math.min(...back), "back one after another").toBeGreaterThan(2);
      expect(born.size > 0, String(motion)).toBe(rise);
      for (const [n, at] of born) expect(at.distanceTo(PLACED[n % PLACES]!), `wisp ${n}`).toBeLessThan(0.002);
      if (rise) expect(born.size).toBe(PLACES * PER_PLACE);
    }
  });

  it("go up and away, wider as they go, for a few seconds each", () => {
    const { run } = rising();
    const lives: { from: THREE.Vector3; to: THREE.Vector3; first: number; last: number; frames: number }[] = [];
    const open = new Map<number, (typeof lives)[number]>();
    run(40, {}, (seen, was) => seen.forEach((s, n) => {
      let life = open.get(n);
      if (life && (!s.shown || again(s, was[n]!))) {
        lives.push(life);
        open.delete(n);
        life = undefined;
      }
      if (s.shown && life) Object.assign(life, { to: s.at, last: s.size, frames: life.frames + 1 });
      else if (s.shown) open.set(n, { from: s.at, to: s.at, first: s.size, last: s.size, frames: 1 });
    }));
    expect(lives.length).toBeGreaterThan(20);
    for (const { from, to, first, last, frames } of lives) {
      expect(to.y - from.y).toBeGreaterThan(0.02);
      expect(last).toBeGreaterThan(first);
      expect(TALL).toBeGreaterThan(1);
      expect([first >= SIZE_M[0] - 1e-9, last <= SIZE_M[1] + 1e-9]).toEqual([true, true]);
      expect(frames * FRAME).toBeGreaterThan(LIFE_S[0] - 0.1);
      expect(frames * FRAME).toBeLessThan(LIFE_S[1] + 0.1);
    }
  });

  it("are seen as the tests here see them", () => {
    expect(perMetre(DESK, 5.5)).toBeCloseTo(600, -1);
    const { wisps, run } = rising();
    run(10);
    const s = (wisps.group.children as THREE.Sprite[]).find((one) => one.visible)!;
    // Its foot, where it stands, is drawn where three would draw it.
    const foot = s.position.clone().project(DESK.camera);
    const [a, b] = corners(s, DESK);
    expect(a!.clone().add(b!).divideScalar(2).toArray().map((v) => +v.toFixed(6))).toEqual([(foot.x * DESK.widthPx) / 2, (foot.y * DESK.heightPx) / 2].map((v) => +v.toFixed(6)));
    expect(a!.distanceTo(b!)).toBeCloseTo(s.scale.x * perMetre(DESK, DESK.camera.position.distanceTo(s.position)), -0.5);
  });

  const SETTINGS = eye(1, 640, 840);
  it.each([
    ["at the desk's pace", FRAME, DESK, PLACED],
    ["at the calm pace", 1 / 15, DESK, PLACED],
    ["with him filling a big screen", FRAME, eye(3.3, 2160, 3840), PLACED],
    ["in Settings, close to, with his back turned", FRAME, SETTINGS, TURNED],
    ["in Settings, close to, at the calm pace", 1 / 15, SETTINGS, PLACED],
    ["with a camera right up against his back", FRAME, eye(0.45, 640, 840), TURNED],
    ["with him well to one side of a wide view, close to", FRAME, eye(1.5, 3840, 2160), TURNED.map((p) => p.clone().setX(p.x + 0.4))],
  ] as const)(
    "move by at most DRIFT_PX physical pixels a second, every corner of them, %s",
    (_, step, by, from) => {
      const { run } = rising({ ...by, from }, step);
      let fastest = 0;
      run(60, {}, (seen, was) => seen.forEach((s, n) => {
        const w = was[n]!;
        if (!s.shown || !w.shown || again(s, w)) return;
        fastest = Math.max(fastest, ...s.px.map((p, c) => p.distanceTo(w.px[c]!) / step));
      }));
      expect(fastest).toBeLessThanOrEqual(DRIFT_PX + 1e-6);
      expect(fastest).toBeGreaterThan(DRIFT_PX / 4);
    },
  );

  it.each([
    ["his window at the desk", DESK, PLACED],
    ["one arranged narrow", eye(5.5, 240, 1040), PLACED],
    ["a postage stamp", eye(5.5, 100, 100), PLACED],
    ["Settings, close to, with his back turned", SETTINGS, TURNED],
  ] as const)(
    "cover at most a share of %s, at each motion",
    (_, by, from) => {
      for (const motion of Object.values(MOTION_LEVELS)) {
        const { run } = rising({ ...by, from, motion });
        let most = 0;
        run(60, {}, (seen) => {
          most = Math.max(most, seen.filter((s) => s.shown).reduce((sum, s) => sum + area(s.px), 0) / (by.widthPx * by.heightPx));
        });
        expect(most, String(motion)).toBeLessThanOrEqual(motion < MOTION_LEVELS.rich ? 0 : AREA + 1e-6);
        // Only Settings close to is too small for them all at their biggest:
        // on the stamp, he is as small as it is.
        if (motion === MOTION_LEVELS.rich) expect(most).toBeGreaterThan(by === SETTINGS ? AREA * 0.3 : 0.005);
      }
    },
  );

  it("are drawn for where the camera is now, before anything is drawn from there", () => {
    const by = eye(5.5, 640, 840);
    const { wisps, run } = rising(by);
    run(10);
    // Brought close, as Settings' zoom does, its matrices not yet worked out.
    by.camera.position.setZ(1);
    run(FRAME);
    const seen = drawn(wisps, by).filter((s) => s.shown);
    expect(seen.length).toBeGreaterThan(4);
    expect(seen.reduce((sum, s) => sum + area(s.px), 0) / (by.widthPx * by.heightPx)).toBeLessThanOrEqual(AREA + 1e-6);
  });

  it("come and go softly, and are faint at their thickest", () => {
    expect(PEAK, "faint").toBe(0.7);
    const { wisps, run } = rising();
    let fastest = 0, thickest = 0, soonest = 0;
    const age = new Map<number, number>();
    const watch = (seen: ReturnType<typeof drawn>, was: ReturnType<typeof drawn>) => seen.forEach((s, n) => {
      const before = was[n]!.shown ? was[n]!.alpha : 0;
      fastest = Math.max(fastest, Math.abs((s.shown ? s.alpha : 0) - before) / FRAME);
      thickest = Math.max(thickest, s.shown ? s.alpha : 0);
      age.set(n, !s.shown ? 0 : was[n]!.shown && !again(s, was[n]!) ? age.get(n)! + FRAME : FRAME);
      if (s.shown && age.get(n)! <= 0.3) soonest = Math.max(soonest, s.alpha);
    });
    run(30, {}, watch);
    // Each eases in from nothing: a tenth of its thickest at the most in its
    // first 0.3 s.
    expect(soonest).toBeLessThan(PEAK / 10);
    expect(soonest).toBeGreaterThan(0);
    let gone = -1;
    run(2, { motion: MOTION_LEVELS.ambient }, (seen, was) => {
      watch(seen, was);
      gone += 1;
      if (wisps.shown) gone = 0;
    });
    // Nothing lit comes or goes in under a third of a second.
    expect(fastest).toBeLessThanOrEqual(PEAK * 3);
    expect(thickest).toBeLessThanOrEqual(PEAK);
    expect(thickest).toBeGreaterThan(PEAK * 0.8);
    expect(wisps.shown, "gone once the motion is less").toBe(false);
    expect(gone * FRAME, "after FADE_S").toBeGreaterThan(2 - FADE_S - 2 * FRAME);
    run(1, { motion: MOTION_LEVELS.rich });
    expect(wisps.shown, "and back with it").toBe(true);
  });

  it("are smoke that is gone by its foot and its top, and thickest in between", () => {
    const map = ((new Wisps().group.children[0] as THREE.Sprite).material.map as THREE.DataTexture).image;
    const { width, height, data } = map as { width: number; height: number; data: Uint8Array };
    expect(height).toBe(Math.round(width * TALL));
    const row = (y: number) => Math.max(...Array.from({ length: width }, (_, x) => data[(y * width + x) * 4 + 3]!));
    expect([row(0), row(height - 1)]).toEqual([expect.any(Number), 0]);
    expect(row(0), "its foot").toBeLessThan(25);
    expect(row(Math.round(height * 0.3)), "a third of the way up").toBeGreaterThan(150);
  });

  it("stand on where they rose from, see-through, behind whatever of him is nearer, and are let go of", () => {
    const wisps = new Wisps();
    for (const s of wisps.group.children as THREE.Sprite[]) {
      expect(s.center.toArray()).toEqual([0.5, 0]);
      expect([s.material.transparent, s.material.depthWrite, s.material.depthTest]).toEqual([true, false, true]);
    }
    const map = (wisps.group.children[0] as THREE.Sprite).material.map!;
    let gone = false;
    map.addEventListener("dispose", () => void (gone = true));
    wisps.dispose();
    expect([gone, wisps.group.children.length]).toEqual([true, 0]);
  });

  it("go when there is nowhere for them to rise from, as on another model", () => {
    const { wisps, run } = rising();
    run(10);
    expect(wisps.shown).toBe(true);
    run(FADE_S / 2, { from: [] });
    expect([wisps.shown, wisps.fading], "on their way").toEqual([true, true]);
    run(FADE_S / 2 + 0.1, { from: [] });
    expect([wisps.shown, wisps.fading]).toEqual([false, false]);
  });

  it("take the theme's accent, and his own before one is heard", () => {
    const wisps = new Wisps();
    const colour = () => (wisps.group.children[0] as THREE.Sprite).material.color.getHexString();
    expect(colour()).toBe(new THREE.Color(ACCENT.brand).getHexString());
    wisps.wear({ ...(fixture.themeDefaults as WornTheme), accent: "ember" });
    expect(new Set((wisps.group.children as THREE.Sprite[]).map((s) => s.material.color.getHexString()))).toEqual(new Set([new THREE.Color(ACCENT.ember).getHexString()]));
  });
});

describe("where they rise from", () => {
  it("is beside his cuffs, a little up from each wrist, and beside his hem's two ends, as he moves", async () => {
    standInForImages();
    const a = await loadAs(fritzBytes(), "fritz", () => 0.5);
    const at = (o: THREE.Object3D) => o.getWorldPosition(new THREE.Vector3());
    const bone = (name: "leftHand" | "rightHand" | "leftLowerArm" | "rightLowerArm") => at(a.vrm.humanoid.getRawBoneNode(name)!);
    for (let i = 0; i < 40; i++) a.update(FRAME);
    const from = a.wispsFrom();
    expect(from).toHaveLength(PLACES);
    const hips = at(a.vrm.humanoid.getRawBoneNode("hips")!);
    /** How far `p` is from `on`, straight out from his middle. */
    const beside = (p: THREE.Vector3, on: THREE.Vector3) => {
      const out = on.clone().sub(hips).setY(0).normalize();
      return [p.clone().sub(on).dot(out), p.clone().sub(on).projectOnPlane(out).length()];
    };
    for (const [n, side] of [[0, "left"], [1, "right"]] as const) {
      const [wrist, elbow] = [bone(`${side}Hand`), bone(`${side}LowerArm`)];
      const cuff = elbow.clone().lerp(wrist, 0.88);
      const [out, off] = beside(from[n]!, cuff);
      expect([out, off], side).toEqual([expect.closeTo(0.035, 6), expect.closeTo(0, 6)]);
      expect(cuff.distanceTo(wrist)).toBeGreaterThan(0.01);
    }
    for (const [n, name] of [[2, "leftTailEnd"], [3, "rightTailEnd"]] as const) {
      const [out, off] = beside(from[n]!, at(a.vrm.scene.getObjectByName(name)!));
      expect([out, off], name).toEqual([expect.closeTo(0.12, 6), expect.closeTo(0, 6)]);
    }
    const box = a.bounds();
    const wisps = new Wisps(chance());
    const scene = new THREE.Scene().add(a.vrm.scene, wisps.group);
    for (let i = 0; i < 300; i++) {
      a.update(FRAME);
      wisps.tick(FRAME, { from: a.wispsFrom(), motion: 1, ...DESK });
      expect(wisps.fading).toBe(false);
    }
    expect(wisps.shown).toBe(true);
    expect(scene.children).toContain(wisps.group);
    expect(a.bounds(), "his box is his own").toEqual(box);
    let under = false;
    a.vrm.scene.traverse((o) => void (under ||= o === wisps.group));
    expect(under).toBe(false);
  });

  it("is nowhere on a model with no tails", async () => {
    standInForImages();
    const a = await loadAs(placeholderBytes(), "placeholder", () => 0.5);
    expect(a.wispsFrom()).toEqual([]);
  });
});

describe("the page's wisps", () => {
  const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");

  it("are beside him in the scene, moved after him and before he is drawn, at his own scale", () => {
    expect(main).toContain("const wisps = new Wisps();\nconst burst = new Burst();\nif (render.wisps) scene.add(wisps.group, burst.group);");
    // A burst as he begins to go or to come back, which the dissolve has
    // just been told of.
    expect(main).toContain("  actor?.update(dt);\n  vanish(dt);\n  if (dissolve?.takeBurst()) burst.rise(actor?.burstFrom() ?? []);\n" +
      "  burst.tick(dt, { camera, widthPx, heightPx });\n  wisps.tick(dt, { from: actor?.wispsFrom() ?? [], motion: motionFactor, camera, widthPx, heightPx });\n" +
      "  // Nothing of him, wisps and all, while he is gone.\n  const vanished = dissolve?.vanished ?? false;\n  wisps.group.visible = burst.group.visible = !vanished;\n");
    expect(main).toContain("    offerShape();\n  }\n  // The frames a move to a card might carry, magenta (render.ts).\n  if (render.magenta) {");
    expect(main).toContain("    renderer.setClearColor(pink ? MAGENTA : 0x000000, pink ? 1 : 0);\n  }\n  renderer.render(scene, camera);");
    expect(main).toContain("  camera.aspect = w / h;\n  [widthPx, heightPx] = [w * (window.devicePixelRatio || 1), h * (window.devicePixelRatio || 1)];\n  if (actor) {");
    expect(main).toContain("  dressAs(a, theme, motionFactor);\n  wisps.wear(theme);\n  burst.wear(theme);");
  });
});
