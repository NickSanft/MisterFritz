/**
 * The theme's accent on his glyphs: his own body's build names each layer's
 * material Glyph… and has it glow in grey, and the desk multiplies that by
 * the accent, under whatever mood is lighting it. On the placeholder, its
 * materials renamed and lit, so the numbers here are the test's own.
 */
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { FaceFor } from "./face";
import { dress } from "./stage";
import { glbOf, glbParts, placeholderBytes } from "./testModels";
import { ACCENT } from "./tint";
import { VrmActor } from "./VrmActor";

const BRAND = "#6D5BF0";
const EMBER = "#F2A857";
/** What each glows with: three of his glyphs, two of them no mood's and one
 * of those with a rim of its own, and something else a model has that glows. */
const OWN = { GlyphRing: [0.5, 0.5, 0.5], GlyphStill: [0.4, 0.4, 0.4], Lamp: [0.2, 0.1, 0], GlyphSeen: [0.3, 0.3, 0.3] } as const;
const LIT = { happy: { GlyphRing: [0.9, 0.9, 0.9], Lamp: [0, 1, 0.5] }, surprised: { GlyphRing: [1.6, 1.6, 1.6] } } as const;
type Name = keyof typeof OWN;

function glowing(): ArrayBuffer {
  const { json, bin } = glbParts(placeholderBytes());
  const names = Object.keys(OWN) as Name[];
  names.forEach((name, i) => Object.assign(json.materials[i], { name, emissiveFactor: OWN[name] }));
  const seen = json.materials[names.indexOf("GlyphSeen")].extensions.VRMC_materials_mtoon;
  Object.assign(seen, { parametricRimColorFactor: [0.6, 0.6, 0.6], parametricRimFresnelPowerFactor: 2 });
  for (const [mood, lit] of Object.entries(LIT)) {
    json.extensions.VRMC_vrm.expressions.preset[mood] = {
      materialColorBinds: Object.entries(lit).map(([name, to]) => ({
        material: names.indexOf(name as Name), type: "emissionColor", targetValue: [...to, 1],
      })),
    };
    // And a rim to one of his glyphs, which takes no rim light even so.
    if (mood === "happy") {
      json.extensions.VRMC_vrm.expressions.preset[mood].materialColorBinds.push(
        { material: names.indexOf("GlyphRing"), type: "rimColor", targetValue: [0, 0, 0, 1] });
    }
  }
  return glbOf({ json, bin });
}

async function lit() {
  const actor = await VrmActor.load(glowing(), () => 0.5);
  const found = new Map<string, any>();
  actor.vrm.scene.traverse((o) => {
    for (const m of [(o as THREE.Mesh).material ?? []].flat()) found.set(m.name, m);
  });
  const glow = (name: Name) => found.get(name).emissive.toArray() as number[];
  const face = (happy: number, surprised: number): FaceFor[] => [
    { names: ["happy"], weight: happy }, { names: ["surprised"], weight: surprised },
  ];
  /** The file's own, moved by the moods, in the accent if it takes it. */
  const want = (name: Name, happy: number, surprised: number, accent: string | null) => {
    const by = accent === null ? [1, 1, 1] : new THREE.Color(accent).toArray();
    const to = (mood: keyof typeof LIT) => (LIT[mood] as Partial<Record<Name, readonly number[]>>)[name] ?? OWN[name];
    return OWN[name].map((own, i) => (own + happy * (to("happy")[i]! - own) + surprised * (to("surprised")[i]! - own)) * by[i]!);
  };
  const near = (got: number[], to: number[], what: string) => got.forEach((c, i) => expect(Math.abs(c - to[i]!), `${what}, ${"rgb"[i]}`).toBeLessThan(1e-6));
  return { actor, found, glow, face, want, near };
}

describe("his glyphs' glow", () => {
  it("is the accent's, whatever moods light it and however often the theme changes", async () => {
    const { actor, glow, face, want, near } = await lit();
    for (let i = 0; i < 300; i++) {
      const [happy, surprised] = [0.4 * Math.abs(Math.sin(i / 20)), i > 100 ? 0.5 : 0];
      const accent = i < 150 ? BRAND : EMBER;
      if (i % 50 === 0) actor.setTint("#75694f", accent, 0.25);
      actor.setFace(face(happy, surprised));
      actor.update(1 / 30);
      near(glow("GlyphRing"), want("GlyphRing", happy, surprised, accent), `frame ${i}`);
      near(glow("GlyphStill"), want("GlyphStill", 0, 0, accent), `frame ${i}, one no mood lights`);
      near(glow("Lamp"), want("Lamp", happy, surprised, null), `frame ${i}, something else`);
    }
  });

  it("is so as soon as he is tinted, with his mood still showing: he is drawn before he next moves", async () => {
    const { actor, glow, face, want, near } = await lit();
    actor.setFace(face(0.4, 0));
    actor.update(1 / 30);
    near(glow("GlyphRing"), want("GlyphRing", 0.4, 0, null), "no theme yet");
    for (const accent of [BRAND, EMBER]) {
      actor.setTint("#75694f", accent, 0.25);
      near(glow("GlyphRing"), want("GlyphRing", 0.4, 0, accent), accent);
      near(glow("GlyphStill"), want("GlyphStill", 0, 0, accent), accent);
    }
  });

  it("is in the accent of the theme he is dressed in", async () => {
    const { actor, glow, want, near } = await lit();
    for (const accent of ["abyssal", "ember"] as const) {
      dress(actor, { theme: "dark", mood: "ink", accent, motion: 1, motionUser: false, grain: true, wordsStay: "briefly", textSize: "100" }, 1);
      near(glow("GlyphRing"), want("GlyphRing", 0, 0, ACCENT[accent]), accent);
    }
  });

  it("has the accent round their edges too, if their own rim is lit", async () => {
    const { actor, found } = await lit();
    const rim = () => found.get("GlyphSeen").parametricRimColorFactor.toArray();
    expect(rim()).toEqual([0.6, 0.6, 0.6]);
    for (const accent of [BRAND, EMBER]) {
      actor.setTint("#75694f", accent, 0.25);
      for (let i = 0; i < 3; i++) actor.update(1 / 30);
      rim().forEach((c: number, i: number) => expect(c).toBeCloseTo(0.6 * new THREE.Color(accent).toArray()[i]!, 6));
      expect(found.get("GlyphSeen").parametricRimFresnelPowerFactor, "and its falloff its own").toBe(2);
    }
  });

  it("is all the light the others give: no rim light lies over them", async () => {
    const { actor, found } = await lit();
    const rims = () => (["GlyphRing", "GlyphStill"] as const).map((name) => found.get(name).parametricRimColorFactor.toArray());
    const [own, lamp] = [rims(), found.get("Lamp").parametricRimColorFactor.b];
    actor.setTint("#75694f", BRAND, 0.25);
    actor.update(1 / 30);
    expect(rims()).toEqual(own);
    expect(found.get("Lamp").parametricRimColorFactor.b).toBeGreaterThan(lamp + 0.1);
  });
});
