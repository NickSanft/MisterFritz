/**
 * What he does and when (plans/18-fritz-model.md, M4): the director by
 * itself, then each act's file on his own body, seen as the page sees him.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { ACTS, ACT_NAMES, Director, GREET_EVENT, SPARE, type ActName, type Standing } from "./acts";
import { clipFor, clipsFor, readClip } from "./clipFiles";
import { HEADROOM, MARGIN, frameSpan, roomBeside } from "./framing";
import { FOV } from "./stage";
import { asVrm0, fritzBytes, glbOf, glbParts, placeholderBytes, standInForImages } from "./testModels";
import type { VrmActor } from "./VrmActor";
import { loadAs } from "./wear";
import fixture from "./wire.fixture.json";

const FRAME = 1 / 30;
const DEG = 180 / Math.PI;
const STILL: Standing = { listening: false, busy: false, motion: 1, room: 1, playing: false };
const HELD: Partial<Standing> = { listening: true, busy: true };

describe("when he does what", () => {
  /** A director, and a page that plays what it says: a bow for `bowS`. */
  function page(bowS = 1) {
    const director = new Director();
    let left = 0;
    const said: (ActName | null)[] = [];
    const run = (seconds: number, now: Partial<Standing> = {}) => {
      for (let i = 0; i < Math.round(seconds / FRAME); i++) {
        const act = director.tick(FRAME, { ...STILL, playing: left > 0, ...now });
        left = Math.max(0, left - FRAME);
        if (act === undefined) continue;
        said.push(act);
        left = act === "listen" ? Infinity : act === "bow" ? bowS : 0.25;
      }
      return said.splice(0);
    };
    return { director, run };
  }

  it("does nothing unasked", () => {
    expect(page().run(60)).toEqual([]);
  });

  it("bows when he is to, once, and only after the wait", () => {
    const { director, run } = page();
    director.greet(0.6);
    expect(run(0.5)).toEqual([]);
    expect(run(0.2)).toEqual(["bow"]);
    expect(run(5)).toEqual([]);
    director.greet();
    expect(run(FRAME)).toEqual(["bow"]);
  });

  it("bows at once, and once, when his prompt opens before his first bow", () => {
    const { director, run } = page();
    director.greet(0.6);
    run(0.2);
    director.greet();
    expect(run(FRAME)).toEqual(["bow"]);
    expect(run(5)).toEqual([]);
  });

  it("leaves a bow out, and for good, over another and during a turn", () => {
    const { director, run } = page();
    director.greet();
    run(0.5);
    director.greet();
    expect(run(5)).toEqual([]);
    director.greet();
    expect(run(1, { busy: true })).toEqual([]);
    expect(run(5)).toEqual([]);
  });

  it("listens while push-to-talk is held, and no longer", () => {
    const { run } = page();
    expect(run(8, HELD)).toEqual(["listen"]);
    expect(run(3, { busy: true })).toEqual([null]);
    expect(run(1, HELD)).toEqual(["listen"]);
  });

  it("leaves off bowing to listen, and doesn't bow while he does", () => {
    const { director, run } = page();
    director.greet();
    expect(run(0.5)).toEqual(["bow"]);
    expect(run(1, HELD)).toEqual(["listen"]);
    director.greet();
    expect(run(1, HELD)).toEqual([]);
    expect(run(1)).toEqual([null]);
  });

  it("bows even as he leaves off listening", () => {
    const { director, run } = page();
    run(1, HELD);
    expect(run(FRAME)).toEqual([null]);
    director.greet();
    expect(run(FRAME, { playing: true })).toEqual(["bow"]);
  });

  it("starts listening again on another model", () => {
    const { run } = page();
    run(1, HELD);
    expect(run(FRAME, { ...HELD, playing: false })).toEqual(["listen"]);
  });

  it("does neither with no motion, and stops at once", () => {
    const { director, run } = page();
    director.greet();
    expect(run(1, { motion: 0 })).toEqual([]);
    expect(run(1, { ...HELD, motion: 0 })).toEqual([]);
    expect(run(1, { ...HELD, motion: 0.6 })).toEqual(["listen"]);
    expect(run(1, { ...HELD, motion: 0 })).toEqual([null]);
    run(1);
    director.greet();
    expect(run(0.5)).toEqual(["bow"]);
    expect(run(0.5, { motion: 0 })).toEqual([null]);
  });

  it.each(ACT_NAMES)("doesn't %s where his window is too narrow for it", (act) => {
    const just = ACTS[act].reach + SPARE;
    const now = act === "listen" ? HELD : {};
    for (const [room, does] of [[just, [act]], [just - 0.001, []]] as const) {
      const { director, run } = page();
      if (act === "bow") director.greet();
      expect(run(0.5, { ...now, room })).toEqual(does);
    }
  });

  it("hears of his prompt by the shell's name for it", () => {
    expect(GREET_EVENT).toBe(fixture.events.greet);
  });
});

/** The page's own part, which no test runs: read as it is written. */
describe("his page", () => {
  const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
  const of = (from: string, to: string) => main.slice(main.indexOf(from), main.indexOf(to, main.indexOf(from)));

  it("asks what he is to do at every frame, before he is moved", () => {
    const tick = of("const loop = new PacedLoop(", "}, FPS);");
    expect(tick).toMatch(/\n    direct\(dt, actor\);\n  }\n  actor\?\.update\(dt\);/);
    const direct = of("function direct(", "\n}\n");
    for (const said of [
      "if (!seen && isUp(status)) {\n    seen = true;\n    director.greet(FIRST_BOW_S);",
      "listening: listening(),", "busy: !turn.ended || speech.busy,", "motion: motionFactor,",
      "room: roomBeside(window.innerWidth, window.innerHeight),", "playing: a.playing,",
      "if (act !== undefined) a.play(act && { clip: clips[act], ...ACTS[act] });",
    ]) expect(direct).toContain(said);
    expect(main).toContain('const listening = (): boolean => turn.phase === "listening" && !turn.ended;');
  });

  it("has him greet only while he is drawn, so no bow is kept for later", () => {
    expect(main).toContain("await listen(GREET_EVENT, () => {\n    if (loop.running) director.greet();\n  });");
  });

  it("gives him his clips once he is there, and only to the model they fit", () => {
    const load = of("async function loadActor(", "\n}\n");
    expect(load).not.toContain("await clipsFor");
    expect(load).toMatch(/actor = next;\n.*\n  clips = null;\n  void clipsFor\(next\.vrm, ACT_NAMES\)\.then\(\n    \(its\) => void \(actor === next && \(clips = its\)\),/);
  });
});

const file = (act: string): ArrayBuffer => {
  const b = readFileSync(fileURLToPath(new URL(`../../public/anims/${act}.vrma`, import.meta.url)));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
};
/** His window's size as it comes. */
const WINDOW = { width: 340, height: 640 };
const ROOM = roomBeside(WINDOW.width, WINDOW.height);

/** Every corner of him, as he is now, on the page: x from his middle and y
 * down from its top, both as shares of the page's height. */
function* corners(a: VrmActor): Generator<[number, number]> {
  const { bottom, top } = a.bounds();
  const { centerY, distance } = frameSpan(bottom, top, FOV, MARGIN, HEADROOM);
  const half = Math.tan(FOV / 2 / DEG);
  const p = new THREE.Vector3();
  a.vrm.scene.updateMatrixWorld(true);
  const meshes: THREE.SkinnedMesh[] = [];
  a.vrm.scene.traverse((o) => void ((o as THREE.SkinnedMesh).isSkinnedMesh && meshes.push(o as THREE.SkinnedMesh)));
  for (const m of meshes) {
    m.skeleton.update();
    const { count } = m.geometry.getAttribute("position");
    for (let i = 0; i < count; i++) {
      m.getVertexPosition(i, p).applyMatrix4(m.matrixWorld);
      const deep = 2 * half * (distance - p.z);
      yield [p.x / deep, 0.5 - (p.y - centerY) / deep];
    }
  }
}
/** How far he gets to either side, in his own height, and how high. */
function extent(a: VrmActor): { side: number; top: number } {
  let side = 0, top = 1;
  for (const [x, y] of corners(a)) {
    side = Math.max(side, Math.abs(x));
    top = Math.min(top, y);
  }
  return { side: side * ((1 + 2 * MARGIN) / (1 - HEADROOM)), top };
}

/** In degrees, by the sine: exact for a small one. */
function apart(a: THREE.Quaternion, b: THREE.Quaternion): number {
  const { x, y, z } = a.clone().conjugate().multiply(b);
  return 2 * Math.asin(Math.min(1, Math.hypot(x, y, z))) * DEG;
}
const bones = (a: VrmActor) => Object.keys(a.vrm.humanoid.humanBones) as (keyof typeof a.vrm.humanoid.humanBones)[];
const turns = (a: VrmActor) =>
  new Map(bones(a).map((b) => [b, a.vrm.humanoid.getNormalizedBoneNode(b)!.quaternion.clone()] as const));

describe.each(ACT_NAMES)("his %s, on his own body", (act) => {
  const { loop, head, fade, reach } = ACTS[act];
  const him = () => {
    standInForImages();
    return loadAs(fritzBytes(), "fritz", () => 0.5);
  };

  it("stays in his window, below his bubble, as far out as acts.ts says", async () => {
    const a = await him();
    const clip = clipFor(await readClip(file(act)), a.vrm, act);
    a.update(FRAME);
    a.play({ clip, loop, head, fade });
    let side = 0, top = 1;
    for (let i = 0; i < 80; i++) {
      // The way there and back count too: an arm swings out as it goes up.
      // He listens until he is told to leave off; a bow ends by itself.
      if (act === "listen" && i === 40) a.play(null);
      a.update(FRAME);
      const now = extent(a);
      side = Math.max(side, now.side);
      top = Math.min(top, now.top);
    }
    expect(a.playing).toBe(false);
    expect(side).toBeLessThanOrEqual(reach);
    expect(side).toBeGreaterThan(reach - 0.01);
    expect(reach + SPARE).toBeLessThan(ROOM);
    expect(top).toBeGreaterThan(HEADROOM);
  }, 60_000);

  it("turns his bones, and nothing that is his own to move", async () => {
    const a = await him();
    const was = a.vrm.scene.children.length;
    const clip = clipFor(await readClip(file(act)), a.vrm, act);
    const nodes = new Set(bones(a).map((b) => a.vrm.humanoid.getNormalizedBoneNode(b)!.name));
    for (const { name } of clip.tracks) {
      const [node, what] = name.split(".");
      expect(nodes).toContain(node);
      expect(what).toBe("quaternion");
    }
    expect(a.vrm.scene.children, "nothing hung on him").toHaveLength(was);
    expect(clip.duration).toBeGreaterThan(2 * fade - 1e-6);
    expect(clip.duration).toBeLessThanOrEqual(3);
  });

  it(loop ? "ends as it begins" : "begins and ends as he stands", async () => {
    const a = await him();
    const stands = turns(a);
    const clip = clipFor(await readClip(file(act)), a.vrm, act);
    for (const t of clip.tracks) {
      const [first, last] = [0, t.values.length - 4].map((i) => new THREE.Quaternion().fromArray(t.values, i));
      const name = bones(a).find((b) => a.vrm.humanoid.getNormalizedBoneNode(b)!.name === t.name.split(".")[0])!;
      expect(apart(last!, first!), name).toBeLessThan(0.01);
      if (!loop) expect(apart(first!, stands.get(name)!), name).toBeLessThan(0.01);
    }
  });
});

describe("a clip's file on other models", () => {
  it("turns a VRM 0.x model the same way on the page", async () => {
    const animation = await readClip(file("bow"));
    const [one, two] = await Promise.all([placeholderBytes(), asVrm0(placeholderBytes())].map((b) => loadAs(b, "placeholder", () => 0.5)));
    const places = [one!, two!].map((a) => {
      const mixer = new THREE.AnimationMixer(a.vrm.scene);
      mixer.clipAction(clipFor(animation, a.vrm, "bow")).play();
      mixer.setTime(1);
      a.vrm.humanoid.update();
      a.vrm.scene.updateMatrixWorld(true);
      return (["head", "rightHand", "leftHand"] as const).map((b) => a.vrm.humanoid.getRawBoneNode(b)!.getWorldPosition(new THREE.Vector3()));
    });
    places[0]!.forEach((p, i) => expect(p.distanceTo(places[1]![i]!)).toBeLessThan(1e-3));
    // And it is a bow: his head forward of his feet, his hand at his middle.
    expect(places[0]![0]!.z).toBeGreaterThan(0.15);
    expect(Math.abs(places[0]![1]!.x)).toBeLessThan(0.2);
  });

  it("is refused by one whose bones have no names, which it would twist", async () => {
    const { json, bin } = glbParts(placeholderBytes());
    for (const node of json.nodes) delete node.name;
    const a = await loadAs(glbOf({ json, bin }), "placeholder");
    const animation = await readClip(file("bow"));
    expect(() => clipFor(animation, a.vrm, "bow")).toThrow(/no names/);
  });

  it("is read from where the app serves it, every one or none", async () => {
    const a = await loadAs(placeholderBytes(), "placeholder");
    const asked: string[] = [];
    const serve = (lost: string) => vi.fn(async (url: string) => {
      asked.push(url);
      return url.includes(lost) ? new Response("", { status: 404 }) : new Response(file(/(\w+)\.vrma$/.exec(url)![1]!));
    });
    vi.stubGlobal("fetch", serve("none of them"));
    try {
      const clips = await clipsFor(a.vrm, ACT_NAMES);
      expect(asked).toEqual(["/anims/bow.vrma", "/anims/listen.vrma"]);
      expect(Object.entries(clips).map(([n, c]) => [n, c.name])).toEqual(ACT_NAMES.map((n) => [n, n]));
      vi.stubGlobal("fetch", serve("listen"));
      await expect(clipsFor(a.vrm, ACT_NAMES)).rejects.toThrow("/anims/listen.vrma: 404");
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("is refused when there is no animation in it", async () => {
    const { json, bin } = glbParts(file("bow"));
    delete json.extensions;
    delete json.extensionsUsed;
    await expect(readClip(glbOf({ json, bin }))).rejects.toThrow(/no VRM animation/);
  });
});
