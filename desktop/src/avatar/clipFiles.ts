/**
 * His clips as files (public/anims/*.vrma, built by desktop/model/
 * fritz_clips.py), read and laid on whatever model he wears: three-vrm's own
 * reader gives each bone's turns from the T-pose, for any humanoid.
 */
import type { VRM } from "@pixiv/three-vrm";
import {
  VRMAnimationLoaderPlugin,
  createVRMAnimationExpressionTracks,
  createVRMAnimationHumanoidTracks,
  type VRMAnimation,
} from "@pixiv/three-vrm-animation";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

/** Read a .vrma. Throws when the file isn't one. */
export async function readClip(bytes: ArrayBuffer): Promise<VRMAnimation> {
  const loader = new GLTFLoader();
  loader.register((parser) => new VRMAnimationLoaderPlugin(parser));
  const gltf = await loader.parseAsync(bytes, "");
  const animation = (gltf.userData.vrmAnimations as VRMAnimation[] | undefined)?.[0];
  if (!animation) throw new Error("That file has no VRM animation in it.");
  return animation;
}

/** Each of the clips named, for `vrm`'s bones. Rejects when any can't be
 * read. */
export async function clipsFor<N extends string>(vrm: VRM, names: readonly N[]): Promise<Record<N, THREE.AnimationClip>> {
  const made = await Promise.all(names.map(async (name) => {
    const r = await fetch(`/anims/${name}.vrma`);
    if (!r.ok) throw new Error(`/anims/${name}.vrma: ${r.status}`);
    return [name, clipFor(await readClip(await r.arrayBuffer()), vrm, name)] as const;
  }));
  return Object.fromEntries(made) as Record<N, THREE.AnimationClip>;
}

/** A clip for `vrm`'s bones, leaving out any it hasn't. Throws when two of
 * them go by one name (a file needn't name its nodes): a clip finds a bone by
 * its name, so all of it would turn the first. Where he looks is never a
 * clip's (three-vrm's own `createVRMAnimationClip` would hang a helper for
 * that on him, whether the file says or not). */
export function clipFor(animation: VRMAnimation, vrm: VRM, name: string): THREE.AnimationClip {
  const { translation, rotation } = createVRMAnimationHumanoidTracks(animation, vrm.humanoid, vrm.meta.metaVersion);
  const names = [...rotation.values()].map((t) => t.name);
  if (new Set(names).size < names.length) throw new Error("His bones have no names of their own, so no clip can turn them.");
  const shown = vrm.expressionManager ? createVRMAnimationExpressionTracks(animation, vrm.expressionManager) : null;
  return new THREE.AnimationClip(name, animation.duration, [
    ...translation.values(), ...rotation.values(), ...(shown?.preset.values() ?? []), ...(shown?.custom.values() ?? []),
  ]);
}
