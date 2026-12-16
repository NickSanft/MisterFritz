import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ARMS, HIS_ARMS, VrmActor } from "./VrmActor";
import fixture from "./wire.fixture.json";
import { asVrm0, fritzBytes, placeholderBytes, standInForImages } from "./testModels";
import { WEARINGS } from "./status";
import { loadAs, shipped, wear, type Shipped, type Sources } from "./wear";

/** Sources that hand over names for bytes, the named ones broken: reading
 * it fails ("missing") or parsing it does ("broken"). */
function sources(wrong: Partial<Record<"owners" | Shipped, string>> = {}) {
  const asked: string[] = [];
  const bytes = (name: string) => new TextEncoder().encode(name).buffer as ArrayBuffer;
  const read = async (name: "owners" | Shipped) => {
    asked.push(name);
    const why = wrong[name];
    if (why !== undefined && !why.startsWith("parse: ")) throw name === "owners" ? why : new Error(why);
    return bytes(name);
  };
  const from: Sources<string> = {
    owners: () => read("owners"),
    shipped: read,
    load: async (b, as) => {
      const name = new TextDecoder().decode(b) as "owners" | Shipped;
      expect(as).toBe(name === "owners" ? "export" : name);
      if (wrong[name]?.startsWith("parse: ")) throw new Error(wrong[name]!.slice(7));
      return name;
    },
  };
  return { from, asked };
}

describe("which model he wears", () => {
  beforeEach(() => void vi.spyOn(console, "error").mockImplementation(() => undefined));
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("is the owner's when there is one, and nothing else is read", async () => {
    const { from, asked } = sources();
    expect(await wear(from)).toEqual({ model: "owners", wearing: "export", error: null });
    expect(asked).toEqual(["owners"]);
  });

  it("is his own body when there is none, which is no error", async () => {
    const { from, asked } = sources({ owners: "none" });
    expect(await wear(from)).toEqual({ model: "fritz", wearing: "fritz", error: null });
    expect(asked).toEqual(["owners", "fritz"]);
    expect(console.error).not.toHaveBeenCalled();
  });

  it("is his own body when the owner's is no use, and says why it was passed over", async () => {
    expect(await wear(sources({ owners: "C:\\m\\fritz.vrm is larger than 268435456 bytes" }).from))
      .toEqual({ model: "fritz", wearing: "fritz", error: "C:\\m\\fritz.vrm is larger than 268435456 bytes" });
    expect(await wear(sources({ owners: "parse: That file has no VRM in it." }).from))
      .toEqual({ model: "fritz", wearing: "fritz", error: "That file has no VRM in it." });
  });

  it("is the placeholder when his own body is no use either", async () => {
    for (const fritz of ["404", "parse: 404"]) {
      const { from, asked } = sources({ owners: "none", fritz });
      expect(await wear(from)).toEqual({ model: "placeholder", wearing: "placeholder", error: "404" });
      expect(asked).toEqual(["owners", "fritz", "placeholder"]);
    }
    // Both broken: the owner's is the one the owner can do something about.
    expect((await wear(sources({ owners: "parse: no VRM", fritz: "404" }).from)).error).toBe("no VRM");
  });

  it("fails when nothing loads, rather than claim a model", async () => {
    await expect(wear(sources({ owners: "none", fritz: "404", placeholder: "gone" }).from)).rejects.toThrow("gone");
  });

  it("calls each by the name the shell and the control window take", () => {
    expect(WEARINGS).toEqual(fixture.wearings);
  });

  it("works with the files that ship", async () => {
    standInForImages();
    const from = (owners: () => Promise<ArrayBuffer>): Sources<VrmActor> => ({
      owners,
      shipped: async (name) => (name === "fritz" ? fritzBytes() : placeholderBytes()),
      load: loadAs,
    });
    const own = await wear(from(() => Promise.reject("none")));
    expect([own.wearing, own.error]).toEqual(["fritz", null]);
    expect(own.model.vrm.meta).toMatchObject({ metaVersion: "1", name: "Mister Fritz" });
    const bad = await wear(from(async () => new TextEncoder().encode("not a model").buffer as ArrayBuffer));
    expect(bad.wearing).toBe("fritz");
    expect(bad.error).toBeTruthy();
  });

  it("reads what ships with the app, and says which isn't there", async () => {
    const has = fritzBytes();
    const asked = vi.fn(async (url: string) => (url === "/fritz.vrm" ? new Response(has) : new Response(null, { status: 404 })));
    vi.stubGlobal("fetch", asked);
    expect((await shipped("fritz")).byteLength).toBe(has.byteLength);
    await expect(shipped("placeholder")).rejects.toThrow("/placeholder.vrm: 404");
  });

  it("is how his page loads him, and what it tells the shell", () => {
    // main.ts runs only in his window, so its wiring is read here.
    const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
    expect(main).toContain("await wear({\n    owners: fetchOwnersModel,\n    shipped,\n    load: loadAs,\n  });");
    expect(main).toContain('import { loadAs, shipped, wear } from "./wear";');
    expect(main).toContain("await reportLoaded(wearing, error);");
  });
});

describe("how his arms hang", () => {
  const wrist = (a: VrmActor) => a.vrm.humanoid.getRawBoneNode("leftHand")!.getWorldPosition(new THREE.Vector3());

  it("is his own body's own way, and the usual way for any other model", async () => {
    const as = async (which: (typeof WEARINGS)[number]) => wrist(await loadAs(placeholderBytes(), which));
    const usual = wrist(await VrmActor.load(placeholderBytes(), undefined, ARMS));
    const his = wrist(await VrmActor.load(placeholderBytes(), undefined, HIS_ARMS));
    expect(usual.distanceTo(his)).toBeGreaterThan(0.05);
    expect((await as("export")).distanceTo(usual)).toBeLessThan(1e-6);
    expect((await as("placeholder")).distanceTo(usual)).toBeLessThan(1e-6);
    expect((await as("fritz")).distanceTo(his)).toBeLessThan(1e-6);
  });

  it("comes out the same on a 0.x rig, which is turned round", async () => {
    const arms = { down: 1.3, back: 0.2, bend: 0.1, crook: 0.5 };
    const now = wrist(await VrmActor.load(placeholderBytes(), undefined, arms));
    const old = wrist(await VrmActor.load(asVrm0(placeholderBytes()), undefined, arms));
    expect(old.distanceTo(now)).toBeLessThan(1e-4);
  });
});
