/**
 * The real sky (plan 28, F2): where the sun and the moon stand, how much of
 * the moon is lit and which way its lit side points, and where the planets
 * are, worked out here from the time and the place alone, asking nobody.
 *
 * The place comes with the weather, to the nearest degree (the brain's
 * widgets.py). With no town set the moon's phase is as true, but it hangs as
 * seen from 45 degrees north, and the day runs from six to six by the PC's
 * clock.
 *
 * Angles are in degrees, longitudes east; `d` is days since noon UTC on 1
 * January 2000 (`days`). Good for what is drawn, not for navigating: against
 * NASA/JPL's Horizons over 2026-2028 (sky.test.ts), the sun stands within
 * 0.02 of a degree, the moon within a third of one with its lit part within
 * a quarter of a hundredth, and a planet within 0.3 of a degree. Counting
 * months of 29.5 days, the usual way, has the lit part up to a tenth out.
 */

const R = Math.PI / 180;
const { sin, cos, tan, atan2, asin, sqrt } = Math;

/** An angle, from 0 up to 360. */
const turn = (a: number): number => ((a % 360) + 360) % 360;

/** How far the ecliptic leans from the equator. */
const LEAN = 23.439 * R;

/** Where the sky is looked at from. */
export interface Place {
  latitude: number;
  longitude: number;
}

/** Days since noon UTC on 1 January 2000, of `Date.now()`'s kind of time. */
export const days = (ms: number): number => ms / 864e5 - 10957.5;

/** The sun's longitude along the ecliptic (the US Naval Observatory's
 * approximate coordinates). */
export function sun(d: number): number {
  const g = (357.529 + 0.98560028 * d) * R;
  return turn(280.459 + 0.98564736 * d + 1.915 * sin(g) + 0.02 * sin(2 * g));
}

/** The moon's longitude and latitude on the ecliptic (Paul Schlyter's
 * method, with its largest terms). */
export function moon(d: number): { lon: number; lat: number } {
  const t = d + 1.5;
  const node = 125.1228 - 0.0529538083 * t;
  const w = 318.0634 + 0.1643573223 * t;
  const m = turn(115.3654 + 13.0649929509 * t);
  const e = 0.0549;
  let E = m + (e / R) * sin(m * R) * (1 + e * cos(m * R));
  E -= (E - (e / R) * sin(E * R) - m) / (1 - e * cos(E * R));
  const v = atan2(sqrt(1 - e * e) * sin(E * R), cos(E * R) - e) / R;
  const u = (v + w) * R;
  const tilt = 5.1454 * R;
  const ms = 356.047 + 0.9856002585 * t;
  const D = m + w + node - (ms + 282.9404 + 4.70935e-5 * t);
  const F = m + w;
  return {
    lon: turn(
      node +
        atan2(sin(u) * cos(tilt), cos(u)) / R -
        1.274 * sin((m - 2 * D) * R) +
        0.658 * sin(2 * D * R) -
        0.186 * sin(ms * R) -
        0.059 * sin((2 * m - 2 * D) * R) -
        0.057 * sin((m - 2 * D + ms) * R),
    ),
    lat: asin(sin(u) * sin(tilt)) / R - 0.173 * sin((F - 2 * D) * R),
  };
}

/** The moon's phase: `at` goes from 0 (new) by 0.5 (full) to 1, `lit` is the
 * lit part of its face, 0 to 1. */
export function phase(d: number): { at: number; lit: number; waxing: boolean } {
  const m = moon(d);
  const D = turn(m.lon - sun(d));
  return { at: D / 360, lit: (1 - cos(D * R) * cos(m.lat * R)) / 2, waxing: D < 180 };
}

/** Where a point of the ecliptic stands over a place: how high over the
 * horizon, and which way, clockwise from north. Without the air's bending. */
export function standing(d: number, at: Place, lon: number, lat = 0): { altitude: number; azimuth: number } {
  const l = lon * R;
  const b = lat * R;
  const dec = asin(sin(b) * cos(LEAN) + cos(b) * sin(LEAN) * sin(l));
  const ra = atan2(sin(l) * cos(LEAN) - tan(b) * sin(LEAN), cos(l));
  const hour = (280.46062 + 360.98564737 * d + at.longitude) * R - ra;
  const phi = at.latitude * R;
  return {
    altitude: asin(sin(phi) * sin(dec) + cos(phi) * cos(dec) * cos(hour)) / R,
    azimuth: turn(atan2(-sin(hour) * cos(dec), cos(phi) * sin(dec) - sin(phi) * cos(dec) * cos(hour)) / R),
  };
}

/** JPL's approximate orbits, 1800 to 2050: the half axis (AU), how far from
 * a circle, the mean longitude, the perihelion's, and how far those two go
 * in a century. */
const ORBITS = {
  mercury: [0.387099, 0.205636, 252.250324, 77.457796, 149472.674112, 0.160477],
  venus: [0.723336, 0.006777, 181.9791, 131.602467, 58517.815387, 0.002683],
  earth: [1.000003, 0.016711, 100.464572, 102.937682, 35999.37245, 0.323274],
  mars: [1.52371, 0.093394, -4.553432, -23.94363, 19140.302685, 0.444411],
  jupiter: [5.202887, 0.048386, 34.396441, 14.72848, 3034.746128, 0.212527],
  saturn: [9.536676, 0.053862, 49.954244, 92.598878, 1222.493622, -0.418972],
  uranus: [19.189165, 0.047257, 313.238105, 170.954276, 428.482028, 0.408053],
  neptune: [30.069923, 0.00859, -55.12003, 44.964762, 218.459453, -0.322415],
} as const;

export type Planet = keyof typeof ORBITS;
export const PLANETS = Object.keys(ORBITS) as Planet[];

/** The equinox's own way since 2000, in degrees a century: those orbits are
 * told from where it stood then. */
const EQUINOX = 1.397;

/** Where a planet is on its way round the sun, seen from above: its
 * longitude, and how far out (AU). */
export function orbit(name: Planet, d: number): { lon: number; r: number } {
  const [a, e, l0, p0, rate, drift] = ORBITS[name];
  const T = d / 36525;
  const p = p0 + drift * T;
  const m = (l0 + rate * T - p) * R;
  let E = m;
  for (let k = 0; k < 4; k++) E -= (E - e * sin(E) - m) / (1 - e * cos(E));
  const v = atan2(sqrt(1 - e * e) * sin(E), cos(E) - e);
  return { lon: turn(v / R + p + EQUINOX * T), r: a * (1 - e * cos(E)) };
}

/** Where a planet stands among the stars, seen from here: its longitude
 * along the ecliptic, as the sun's and the moon's. */
export function seen(name: Exclude<Planet, "earth">, d: number): number {
  const p = orbit(name, d);
  const e = orbit("earth", d);
  return turn(atan2(p.r * sin(p.lon * R) - e.r * sin(e.lon * R), p.r * cos(p.lon * R) - e.r * cos(e.lon * R)) / R);
}

/** The place the weather came for, or null: none set, or a brain from before
 * it said where. */
export function placeOf(weather: { latitude?: number | null; longitude?: number | null } | null): Place | null {
  const { latitude, longitude } = weather ?? {};
  if (typeof latitude !== "number" || typeof longitude !== "number") return null;
  return Math.abs(latitude) <= 90 && Math.abs(longitude) <= 180 ? { latitude, longitude } : null;
}

/** The sky at a time, as a scene draws it. */
export interface Sky {
  /** Below -0.8 it has set; below -6 lamps are needed; below -18 it is night. */
  sun: { altitude: number; azimuth: number };
  moon: {
    altitude: number;
    azimuth: number;
    at: number;
    lit: number;
    waxing: boolean;
    /** Which way its lit side points there, clockwise from straight up. */
    tilt: number;
  };
}

/** The height of a six-to-six day's sun at noon. */
const NOON = 50;

/** How far the moon stands lower than from the middle of the earth, at the
 * horizon. */
const PARALLAX = 0.95;

export function skyAt(ms: number, place: Place | null): Sky {
  const d = days(ms);
  const now = new Date(ms);
  // With no town, the moon as from the middle of the north, by the PC's zone.
  const at = place ?? { latitude: 45, longitude: -now.getTimezoneOffset() / 4 };
  const m = moon(d);
  const moonAt = standing(d, at, m.lon, m.lat);
  const sunAt = standing(d, at, sun(d));
  const tilt = bearing(moonAt, sunAt);
  if (!place) {
    const day = (now.getHours() + now.getMinutes() / 60 + now.getSeconds() / 3600) / 24;
    sunAt.altitude = NOON * sin((day - 0.25) * 360 * R);
    sunAt.azimuth = day * 360;
  }
  moonAt.altitude -= PARALLAX * cos(moonAt.altitude * R);
  return { sun: sunAt, moon: { ...moonAt, ...phase(d), tilt } };
}

type Standing = { altitude: number; azimuth: number };

/** Which way `b` is from `a`, both over one place, clockwise from straight up. */
function bearing(a: Standing, b: Standing): number {
  const [h1, h2, turned] = [a.altitude * R, b.altitude * R, (b.azimuth - a.azimuth) * R];
  return turn(atan2(cos(h2) * sin(turned), cos(h1) * sin(h2) - sin(h1) * cos(h2) * cos(turned)) / R);
}
