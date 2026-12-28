/**
 * The study, offered once to an owner who had Fritz before there were two
 * scenes behind the icons (plan 28, F3), above everything else in Settings:
 * the one they have and the other, each as it looks. Choosing either puts the
 * offer away for good, here or in Appearance; until then theirs stays.
 */
import { For, type JSX } from "solid-js";
import type { Scene } from "../../shared/settings";
import { Act, Row } from "../layout";
import quiet from "../scenes/quiet.webp";
import study from "../scenes/study.webp";

export const OFFER_TITLE = "He has a room now";
export const OFFER_DESC =
  "Behind your icons, in place of the quiet scene you have. Its window has your own hour, moon and weather, and its candles are lit while he has his brain. It asks about as little of your graphics chip, and up to 60 MB more memory for each monitor. Settings › Appearance has both.";

const SCENES: readonly { scene: Scene; picture: string; looks: string; choose: string }[] = [
  {
    scene: "study",
    picture: study,
    looks: "His study: a dim library, candles on a writing desk, and Fritz before a tall arched window at dusk, its light on the floor round him.",
    choose: "Use his study",
  },
  { scene: "quiet", picture: quiet, looks: "The quiet scene: a dark, soft light with a fine circle round Fritz.", choose: "Keep the quiet one" },
];

export function Offered(props: { choose: (scene: Scene) => void }): JSX.Element {
  return (
    <div class="panel offered" role="group" aria-label={OFFER_TITLE}>
      <Row title={OFFER_TITLE} desc={OFFER_DESC} act="wallpaper.scene" />
      <div class="offered-scenes">
        <For each={SCENES}>
          {(s) => (
            <div>
              <img src={s.picture} alt={s.looks} width="720" height="450" />
              <Act class={s.scene === "study" ? "btn btn-primary" : "btn btn-secondary"} onClick={() => props.choose(s.scene)}>
                {s.choose}
              </Act>
            </div>
          )}
        </For>
      </div>
    </div>
  );
}
