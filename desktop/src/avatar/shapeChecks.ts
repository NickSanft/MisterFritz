/**
 * What a model's shape on his page must be (hitShape.ts), for the tests of
 * each model that ships: his own body's (fritzModel.test.ts) and the
 * placeholder's. Never imported by the page.
 */
import { expect } from "vitest";
import * as THREE from "three";
import type { VrmActor } from "./VrmActor";
import { HEADROOM, MARGIN, frameSpan } from "./framing";

const inside = (r: { x: number; y: number; width: number; height: number }, p: { x: number; y: number }) =>
  p.x >= r.x && p.x < r.x + r.width && p.y >= r.y && p.y < r.y + r.height;

/** His shape on a page of this size, with the camera as the page's `fit()`
 * frames him, and where his head and his whole height come on that page. */
function shapeOn(actor: VrmActor, width: number, height: number) {
  const { bottom, top } = actor.bounds();
  const camera = new THREE.PerspectiveCamera(22, width / height, 0.05, 20);
  const f = frameSpan(bottom, top, 22, MARGIN, HEADROOM);
  // Moved only (from there it looks straight down -Z at him, as fit()'s
  // lookAt leaves it), and nothing has drawn since: its matrices still say
  // it stands at the origin, and hitRects must bring them up to date.
  camera.position.set(0, f.centerY, f.distance);
  camera.updateProjectionMatrix();
  const rects = actor.hitRects(camera, width, height);
  const y = (world: number) => ((1 - new THREE.Vector3(0, world, 0).project(camera).y) / 2) * height;
  return { rects, head: actor.headScreen(camera, width, height), crown: y(top), soles: y(bottom), headroom: height * HEADROOM };
}

/** A few boxes round him: his head and his feet in it, the corners beside
 * his head not, nor the room over it. */
export function checkShape(name: string, actor: VrmActor): void {
  const { rects, head, crown, soles, headroom } = shapeOn(actor, 340, 640);
  expect(rects.length, name).toBeGreaterThanOrEqual(2);
  expect(rects.length, name).toBeLessThanOrEqual(6);
  expect(rects.some((r) => inside(r, head)), `${name}: his head`).toBe(true);
  expect(rects.some((r) => inside(r, { x: 170, y: soles - 6 })), `${name}: his feet`).toBe(true);
  // From his crown to his soles, with the padding and little more (the
  // front of his head, nearer the camera, is seen a few pixels higher).
  const pad = 0.03 * 340;
  const top = Math.min(...rects.map((r) => r.y));
  const bottom = Math.max(...rects.map((r) => r.y + r.height));
  expect(top, name).toBeLessThanOrEqual(crown);
  expect(top, `${name}: padded`).toBeLessThanOrEqual(crown - Math.floor(pad));
  expect(top, name).toBeGreaterThanOrEqual(crown - pad - 8);
  expect(bottom, name).toBeGreaterThanOrEqual(Math.min(640, soles));
  expect(top, `${name}: under the bubble's room`).toBeGreaterThanOrEqual(headroom - pad - 2);
  // Beside his head (level with it, a third of the way in) is not his.
  expect(rects.some((r) => inside(r, { x: 340 * 0.12, y: head.y })), `${name}: beside his head`).toBe(false);
  expect(rects.some((r) => inside(r, { x: 340 * 0.88, y: head.y })), `${name}: beside his head`).toBe(false);
  // Nor is the room over his head, where his bubble shows.
  expect(rects.some((r) => inside(r, { x: 170, y: headroom / 2 })), `${name}: over his head`).toBe(false);
  const area = rects.reduce((a, r) => a + r.width * r.height, 0);
  expect(area / (340 * 640), name).toBeLessThan(0.5);
  // Measured standing, his arms down: in the T-pose the file is stored
  // in, his arms would span the page.
  expect(Math.max(...rects.map((r) => r.width)) / 340, `${name}: his arms are down`).toBeLessThan(0.6);
}

/** At any size of page, boxes on the page with his head in them. */
export function checkShapeFits(actor: VrmActor): void {
  for (const [w, h] of [[200, 640], [600, 400], [680, 1280]] as const) {
    const { rects, head } = shapeOn(actor, w, h);
    expect(rects.length, `${w}x${h}`).toBeGreaterThanOrEqual(1);
    for (const r of rects) {
      expect(r.x).toBeGreaterThanOrEqual(0);
      expect(r.y).toBeGreaterThanOrEqual(0);
      expect(r.x + r.width).toBeLessThanOrEqual(w);
      expect(r.y + r.height).toBeLessThanOrEqual(h);
    }
    expect(rects.some((r) => inside(r, head)), `${w}x${h}: his head`).toBe(true);
  }
}
