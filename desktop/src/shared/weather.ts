/**
 * The weather's own marks (plan 28, F10): one set, for the weather card's
 * head and the weather's node on his circle, as SVG path data in the 24-unit
 * box of src/divora/sigils/Sigil.tsx, stroked as its sigils are (1.5 wide,
 * round ends and corners). And which of them a WMO code is, as Open-Meteo
 * sends it.
 */
import type { WeatherPayload } from "./protocol";

export type SkySigil =
  | "weather" | "skyClear" | "skyNight" | "skyBrokenNight" | "skyCloud" | "skyFog" | "skyRain" | "skySnow" | "skyThunder" | "skyUnknown";

const RAISED = "M7.2 14.5 H16.8 A3.6 3.6 0 0 0 17.1 7.3 A5 5 0 0 0 7.5 7.8 A3.4 3.4 0 0 0 7.2 14.5 Z";

export const SKY_PATHS: Readonly<Record<SkySigil, readonly string[]>> = {
  // The sun behind a cloud: broken cloud by day, and the weather itself,
  // where none is told of.
  weather: [
    "M10.1 7.5 A2.6 2.6 0 1 1 4.9 7.5 A2.6 2.6 0 1 1 10.1 7.5 Z",
    "M7.5 2.5 V3.4 M2.5 7.5 H3.4 M3.95 3.95 L4.6 4.6 M11.05 3.95 L10.4 4.6 M3.95 11.05 L4.6 10.4",
    "M9.5 19 H17.5 A3.5 3.5 0 0 0 17.5 12 A4.5 4.5 0 0 0 9.8 13.2 A2.9 2.9 0 0 0 9.5 19 Z",
  ],
  skyClear: [
    "M16 12 A4 4 0 1 1 8 12 A4 4 0 1 1 16 12 Z",
    "M12 3.5 V5.3 M12 18.7 V20.5 M3.5 12 H5.3 M18.7 12 H20.5 M6 6 L7.3 7.3 M16.7 16.7 L18 18 M18 6 L16.7 7.3 M7.3 16.7 L6 18",
  ],
  skyNight: ["M19.5 14.6 A8 8 0 1 1 9.4 4.5 A6.4 6.4 0 0 0 19.5 14.6 Z"],
  skyBrokenNight: [
    "M11.1 8.4 A4.2 4.2 0 1 1 6.6 3.4 A3.5 3.5 0 0 0 11.1 8.4 Z",
    "M9.5 19 H17.5 A3.5 3.5 0 0 0 17.5 12 A4.5 4.5 0 0 0 9.8 13.2 A2.9 2.9 0 0 0 9.5 19 Z",
  ],
  skyCloud: ["M7 18 H17 A4 4 0 0 0 17.3 10 A5.5 5.5 0 0 0 6.9 10.6 A3.75 3.75 0 0 0 7 18 Z"],
  skyFog: ["M5 7 H16 M8 11 H20 M4 15 H15 M9 19 H18"],
  skyRain: [RAISED, "M8.6 17.5 L7.6 20.5 M12.6 17.5 L11.6 20.5 M16.6 17.5 L15.6 20.5"],
  skySnow: ["M12 4 V20 M5.1 8 L18.9 16 M18.9 8 L5.1 16", "M10 5 L12 7 L14 5 M10 19 L12 17 L14 19"],
  skyThunder: [RAISED, "M12.8 13.5 L10.4 17.4 H13.4 L11.2 21"],
  // A glass that says how warm it is and nothing of the sky.
  skyUnknown: ["M10 13.4 V5.5 A2 2 0 0 1 14 5.5 V13.4 A4 4 0 1 1 10 13.4 Z", "M12 9 V16.5"],
};

/** What a WMO code has falling, if anything; freezing rain said apart, since
 * it is worth knowing. */
export function fallingBy(code: number): "rain" | "freezing rain" | "snow" | "thunder" | null {
  if (code >= 95 && code <= 99) return "thunder";
  if ((code >= 71 && code <= 77) || code === 85 || code === 86) return "snow";
  if (code === 56 || code === 57 || code === 66 || code === 67) return "freezing rain";
  return code >= 51 && code <= 82 ? "rain" : null;
}

/** The mark for the weather as the brain has it: by its code and whether it
 * is day there; the plain one for a code it doesn't know, and the weather's
 * own before it is told of any. */
export function skyOf(p: Pick<WeatherPayload, "code" | "is_day"> | null): SkySigil {
  if (!p) return "weather";
  const { code, is_day: day } = p;
  if (code === 0 || code === 1) return day ? "skyClear" : "skyNight";
  if (code === 2) return day ? "weather" : "skyBrokenNight";
  if (code === 3) return "skyCloud";
  if (code === 45 || code === 48) return "skyFog";
  const falls = fallingBy(code);
  if (falls === "thunder") return "skyThunder";
  if (falls === "snow") return "skySnow";
  return falls ? "skyRain" : "skyUnknown";
}
