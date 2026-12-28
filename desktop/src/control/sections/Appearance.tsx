/**
 * Settings › Appearance: the theme every window wears (plan 14 build § 4.8,
 * DivoraVoice's own Appearance rows). Each pick is one `set_setting`; the
 * shell tells every window, the tray included, so this section shows what
 * the settings say rather than what was clicked.
 */
import { Show, type JSX } from "solid-js";
import { Segmented, type SegmentedOption } from "../../divora/components/Segmented";
import { Toggle } from "../../divora/components/Toggle";
import { MOTION_LEVELS, motionLevel, type MotionLevel } from "../../divora/theme";
import { TEXT_SIZES, wornTheme, type Moments, type Scene, type TextSize, type Theme, type WordsStay } from "../../shared/settings";
import { Row, Section } from "../layout";
import type { Wearing } from "../looks";
import { pickedFrom } from "../moving";
import { Marked, Picture, PictureChoice, Plate, type Pictured } from "../Pictured";
import type { Change } from "../view";

const THEMES: SegmentedOption<Theme["theme"]>[] = [
  { value: "dark", label: "Dark" },
  { value: "light", label: "Light" },
  { value: "system", label: "Same as Windows" },
];
const MOODS: { value: Theme["mood"]; label: string }[] = [
  { value: "ink", label: "Ink + candle" },
  { value: "dusk", label: "Dusk violet" },
  { value: "midnight", label: "Midnight" },
];
const ACCENTS: { value: Theme["accent"]; label: string }[] = [
  { value: "brand", label: "Brand" },
  { value: "abyssal", label: "Abyssal" },
  { value: "ember", label: "Ember" },
];
const MOTIONS: SegmentedOption<MotionLevel>[] = [
  { value: "functional", label: "Functional" },
  { value: "ambient", label: "Ambient" },
  { value: "rich", label: "Rich" },
];
const WORDS: SegmentedOption<WordsStay>[] = [
  { value: "briefly", label: "Briefly" },
  { value: "longer", label: "Longer" },
  { value: "untilCleared", label: "Until I clear them" },
];

const TEXTS: SegmentedOption<TextSize>[] = TEXT_SIZES.map((v) => ({ value: v, label: `${v}%` }));

/** What the Theme row says: which it is now, for one left to Windows. */
export function themeLine(t: Theme | null, windowsLight: boolean): string {
  if (t?.theme !== "system") return "Light, for a bright room.";
  return `As Windows has its apps: ${windowsLight ? "light" : "dark"}, just now.`;
}

/** What the His words stay row says each choice does (motion.ts
 * `holdMs`; plan 22, R14). */
export function wordsLine(stay: WordsStay): string {
  switch (stay) {
    case "briefly":
      return "A reply stays 6 to 30 seconds, by its length, then fades.";
    case "longer":
      return "Three times as long: 18 seconds to a minute and a half.";
    case "untilCleared":
      return "Until you ask him again or choose Never mind (his menu, or Esc in an empty box). A reminder still comes.";
  }
}

/** How long after a Text size is picked its zoom is waited for. */
export const ZOOM_WAIT_MS = 1000;

/** *Text size* zooms this window too, and moves what is on it: the row
 * picked on is kept in view as the window takes its new size, and left
 * alone after that (a refused pick zooms nothing). */
let following: AbortController | undefined;
function keepInView(): void {
  const row = document.activeElement?.closest(".row");
  following?.abort();
  const follow = new AbortController();
  following = follow;
  window.addEventListener("resize", () => row?.scrollIntoView({ block: "nearest" }), { signal: follow.signal });
  setTimeout(() => follow.abort(), ZOOM_WAIT_MS);
}

/** What the motion row says: what the level does, or that Windows has him
 * keeping still whatever it is. */
export function motionLine(t: Theme | null, lessMotion: boolean): string {
  if (t && lessMotion && !t.motionUser) {
    return "Windows is asking for less motion, so for now he only blinks and breathes.";
  }
  switch (motionLevel(t?.motion ?? MOTION_LEVELS.ambient)) {
    case "functional":
      return "He only blinks and breathes, and nothing here animates.";
    case "ambient":
      return "He sways a little.";
    case "rich":
      return "He sways freely.";
  }
}

const SCENE_NAMES: { value: Scene; label: string }[] = [
  { value: "study", label: "His study" },
  { value: "quiet", label: "Quiet" },
  { value: "orrery", label: "Orrery" },
];

/** What the scene is, as things are now. */
export const sceneLine = (scene: Scene | null): string =>
  scene === "study"
    ? "A library, dim on either theme. Its window has the sky over the town his weather is for, and the weather there; its candles go out while he is without his brain."
    : scene === "orrery"
      ? "He stands where the Sun would, with the day's hours round him, then the planets as they are today, and the year. Dark on either theme. Its threads are lit while his cards are up to date."
      : "A soft light in your colour mood, and a circle round him, its threads lit while his cards are up to date.";

const MOMENT_NAMES: { value: Moments; label: string }[] = [
  { value: "all", label: "All" },
  { value: "still", label: "Still only" },
  { value: "none", label: "None" },
];

/** What of them there is, as things are now. */
export const momentsLine = (moments: Moments | null): string =>
  moments === "none"
    ? "Nothing passes his window, and the tree outside is bare all year."
    : moments === "still"
      ? "The tree outside turns with the seasons, and nothing passes."
      : "The tree outside turns with the seasons, and on a few days a year something passes, for some seconds. Never while he is quiet, on battery, or kept still by Motion above.";

export interface AppearanceProps {
  /** null until the settings have loaded: every control waits. */
  theme: Theme | null;
  /** The study scene behind the icons; null until the settings have loaded. */
  wallpaper: boolean | null;
  /** Which it is. */
  scene: Scene | null;
  /** The study's rare moments, and whether the visitor is one. */
  moments: Moments | null;
  visitor: boolean;
  /** Windows is asking apps for less motion (its Animation effects off). */
  lessMotion: boolean;
  /** Windows has its apps light (its Personalisation › Colours). */
  windowsLight: boolean;
  set: (path: Change, value: unknown) => void;
}

/** The three that say what colours he and this window wear: here, and in the
 * first run's Choose his look (plan 22, R11). */
export type ColoursProps = Pick<AppearanceProps, "theme" | "windowsLight" | "set">;
/** What is worn now; his own look until the settings have loaded. */
const wearing = (props: Pick<AppearanceProps, "theme" | "windowsLight">): Wearing =>
  props.theme ? wornTheme(props.theme, props.windowsLight) : { theme: "dark", mood: "ink", accent: "brand" };

export function Colours(props: ColoursProps): JSX.Element {
  const t = () => props.theme;
  const off = () => !t();
  // Each in the two others that are worn now: what picking it brings.
  const moods: Pictured<Theme["mood"]>[] = MOODS.map((m) => ({
    ...m,
    picture: () => <Picture look={{ ...wearing(props), mood: m.value }} of="quiet"><Plate /></Picture>,
  }));
  const accents: Pictured<Theme["accent"]>[] = ACCENTS.map((a) => ({
    ...a,
    picture: () => <Picture look={{ ...wearing(props), accent: a.value }} of="circle"><Marked /></Picture>,
  }));
  return (
    <>
      <Row title="Theme" desc={themeLine(t(), props.windowsLight)} act="theme.theme">
        <Segmented
          ariaLabel="Theme"
          options={THEMES}
          value={t()?.theme ?? "dark"}
          disabled={off()}
          onChange={(v) => {
            pickedFrom(document.activeElement);
            props.set("theme.theme", v);
          }}
        />
      </Row>
      <Row title="Colour mood" desc="Ink + candle is his own." act="theme.mood">
        <PictureChoice
          ariaLabel="Colour mood"
          colours
          options={moods}
          value={t()?.mood ?? "ink"}
          disabled={off()}
          onChange={(v) => props.set("theme.mood", v)}
        />
      </Row>
      <Row title="Accent" desc="His face and his rim light, and this window's highlights." act="theme.accent">
        <PictureChoice
          ariaLabel="Accent"
          colours
          options={accents}
          value={t()?.accent ?? "brand"}
          disabled={off()}
          onChange={(v) => props.set("theme.accent", v)}
        />
      </Row>
    </>
  );
}

export function Appearance(props: AppearanceProps): JSX.Element {
  const t = () => props.theme;
  const off = () => !t();
  const scenes: Pictured<Scene>[] = SCENE_NAMES.map((s) => ({ ...s, picture: () => <Picture look={wearing(props)} of={s.value} /> }));
  return (
    <Section
      id="appearance"
      line="How the house looks"
      desc="He and this window both wear these, and change as soon as you pick."
    >
      <Colours theme={props.theme} windowsLight={props.windowsLight} set={props.set} />
      <Row
        title="Text size"
        desc="His words, the prompt, the study's cards and these windows. If text is larger in Windows, this adds to it."
        act="theme.textSize"
      >
        <Segmented
          ariaLabel="Text size"
          options={TEXTS}
          value={t()?.textSize ?? "100"}
          disabled={off()}
          onChange={(v) => {
            if (v !== t()?.textSize) keepInView();
            props.set("theme.textSize", v);
          }}
        />
      </Row>
      <Row title="Motion" desc={motionLine(t(), props.lessMotion)} act="theme.motion">
        <Segmented
          ariaLabel="Motion"
          options={MOTIONS}
          value={motionLevel(t()?.motion ?? MOTION_LEVELS.ambient)}
          disabled={off()}
          onChange={(level) => props.set("theme.motion", MOTION_LEVELS[level])}
        />
      </Row>
      <Row
        title="Keep his motion when Windows asks for less"
        desc={props.lessMotion
          ? "Windows is asking for less motion right now."
          : "For when Windows' Animation effects are turned off."}
        act="theme.motionUser"
      >
        <Toggle
          ariaLabel="Keep his motion when Windows asks for less"
          on={t()?.motionUser ?? false}
          disabled={off()}
          onChange={(on) => props.set("theme.motionUser", on)}
        />
      </Row>
      <Row title="His words stay" desc={wordsLine(t()?.wordsStay ?? "briefly")} act="theme.wordsStay">
        <Segmented
          ariaLabel="His words stay"
          options={WORDS}
          value={t()?.wordsStay ?? "briefly"}
          disabled={off()}
          onChange={(v) => props.set("theme.wordsStay", v)}
        />
      </Row>
      <Row
        title="Study scene behind the icons"
        desc="Drawn on every monitor in place of your wallpaper. It holds still while the PC is on battery, or Windows' energy saver is on. Off gives your wallpaper back."
        act="wallpaper.on"
      >
        <Toggle
          ariaLabel="Study scene behind the icons"
          on={props.wallpaper ?? false}
          disabled={props.wallpaper === null}
          onChange={(on) => props.set("wallpaper.on", on)}
        />
      </Row>
      <Row title="Which scene" desc={sceneLine(props.scene)} act="wallpaper.scene">
        <PictureChoice
          ariaLabel="Which scene"
          options={scenes}
          value={props.scene ?? "quiet"}
          disabled={!props.wallpaper}
          onChange={(v) => props.set("wallpaper.scene", v)}
        />
      </Row>
      <Show when={props.wallpaper && props.scene === "study"}>
        <Row title="Rare moments" desc={momentsLine(props.moments)} act="wallpaper.moments">
          <Segmented
            ariaLabel="Rare moments"
            options={MOMENT_NAMES}
            value={props.moments ?? "all"}
            disabled={props.moments === null}
            onChange={(v) => props.set("wallpaper.moments", v)}
          />
        </Row>
        <Show when={props.moments === "all"}>
          <Row title="The visitor" desc="One of them: on a night with no moon, about once a month, something very large goes by outside." act="wallpaper.visitor">
            <Toggle ariaLabel="The visitor" on={props.visitor} onChange={(on) => props.set("wallpaper.visitor", on)} />
          </Row>
        </Show>
      </Show>
      <Row title="Parchment grain" desc="A paper texture on this window, beneath its panels, and on the study scene; never over him." act="theme.grain">
        <Toggle
          ariaLabel="Parchment grain"
          on={t()?.grain ?? false}
          disabled={off()}
          onChange={(on) => props.set("theme.grain", on)}
        />
      </Row>
    </Section>
  );
}
