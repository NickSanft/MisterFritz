/**
 * How he is lit and dressed wherever he is drawn: on the desktop (main.ts)
 * and on the turntable in Settings › Model (src/control/figure.ts), so he
 * looks the same in both.
 */
import * as THREE from "three";
import type { Theme } from "../shared/settings";
import { tintFor } from "./tint";
import type { VrmActor } from "./VrmActor";

/** How often he is drawn, a second. His springs take one step a frame and
 * three-vrm slows them by the step, not by its length, so at any other rate
 * his coat and his hair would swing otherwise. */
export const FPS = 30;

/** The camera's angle of view up and down, in degrees. */
export const FOV = 22;

/** His light: the room's, and a sun over the viewer's right shoulder. */
export function lights(): THREE.Light[] {
  const sun = new THREE.DirectionalLight(0xffffff, Math.PI);
  sun.position.set(0.6, 1.2, 1.5);
  return [new THREE.HemisphereLight(0xffffff, 0x404048, 1.2), sun];
}

/** Tint him and set his motion from the theme (none heard yet: his own
 * colours). */
export function dress(actor: VrmActor, theme: Theme | null, motionFactor: number): void {
  actor.setMotion(motionFactor);
  if (theme) {
    const t = tintFor(theme);
    actor.setTint(t.outline, t.accent, t.rimStrength);
  }
}

/** Device pixels per CSS pixel, capped: follows the monitor it is on. */
export function pixelRatio(): number {
  return Math.min(window.devicePixelRatio || 1, 2);
}
