/**
 * How he is lit and dressed wherever he is drawn: on the desktop (main.ts)
 * and on the turntable in Settings › Model (src/figure/figure.ts), so he
 * looks the same in both.
 */
import * as THREE from "three";
import type { WornTheme } from "../shared/settings";
import { tintFor } from "./tint";
import type { VrmActor } from "./VrmActor";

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
export function dress(actor: VrmActor, theme: WornTheme | null, motionFactor: number): void {
  actor.setMotion(motionFactor);
  if (theme) {
    const t = tintFor(theme);
    actor.setTint(t.outline, t.accent, t.rimStrength);
  }
}

/** The most device pixels per CSS pixel he is drawn with. */
export const MAX_PIXEL_RATIO = 2;

/** Device pixels per CSS pixel, capped at `cap`: follows the monitor it is
 * on. */
export function pixelRatio(cap = MAX_PIXEL_RATIO): number {
  return Math.min(window.devicePixelRatio || 1, cap);
}
