/**
 * His banner on Discord, in Settings › Discord (plan 28, F23): him, holding up
 * the moon as it is that night. It is on his profile there, for everybody to
 * see, so it is shown here first and goes up only when that is said. His brain
 * has the picture and does the rest, through his window (the shell's
 * `banner_ask`), whoever runs it, and what it says is what this says.
 *
 * Nothing is asked of it before the owner presses See it, and what it showed is
 * let go of as the window is closed: the moon will have moved on.
 */
import { createEffect, createMemo, createSignal, on, Show, useContext, type JSX } from "solid-js";
import type { LinkStatus } from "../../shared/companion";
import type { BannerAction } from "../../shared/protocol";
import type { BannerAnswer } from "../api";
import { Act, Confirm, createRefusals, Failing, Row } from "../layout";

export interface BannerProps {
  link: LinkStatus | null;
  /** What came of it; it throws why nothing did. */
  ask(action: BannerAction): Promise<BannerAnswer>;
}

const DOING: Record<BannerAction, string> = { status: "He is fetching it…", put_up: "He is putting it up…", take_down: "He is taking it down…" };

export function Banner(props: BannerProps): JSX.Element {
  const [answer, setAnswer] = createSignal<BannerAnswer | null>(null);
  const [doing, setDoing] = createSignal<BannerAction | null>(null);
  const [asking, setAsking] = createSignal(false);
  const refused = createRefusals<"banner">();
  const online = createMemo(() => props.link?.link === "online");
  const failures = useContext(Failing);
  let button: HTMLButtonElement | undefined;
  let closings = 0;

  createEffect(
    on(
      () => failures?.closed(),
      () => {
        closings += 1;
        setAnswer(null);
        setAsking(false);
      },
      { defer: true },
    ),
  );

  const run = async (action: BannerAction): Promise<void> => {
    if (!online()) return;
    setDoing(action);
    refused.say("banner", null);
    const asked = closings;
    try {
      const said = await props.ask(action);
      if (asked === closings) setAnswer(said);
    } catch (e) {
      if (asked === closings) refused.say("banner", typeof e === "string" ? e : String(e));
    } finally {
      setDoing(null);
    }
  };
  /** The question is answered: the focus goes back to where it was asked. */
  const answered = (): void => {
    setAsking(false);
    button?.focus();
  };
  /** What the button does, as things stand. */
  const next = (): [string, () => void] => {
    const up = answer()?.up ?? null;
    if (up === null) return [answer() ? "Ask again" : "See it", () => void run("status")];
    return up ? ["Take it down", () => void run("take_down")] : ["Put it up", () => setAsking(true)];
  };
  const desc = () => {
    const now = doing();
    if (now !== null) return DOING[now];
    const said = answer()?.text ?? "Him, holding up the moon as it is that night, for his Discord profile.";
    return online() ? said : `${said}\nOnce he's connected, he can see to it.`;
  };

  return (
    <>
      <Show
        when={asking()}
        fallback={
          <Row title="His banner" desc={desc()} failed={refused.said("banner")}>
            <Act ref={button} class="btn btn-secondary" can={online() && doing() === null} aria-busy={doing() !== null || undefined} onClick={() => next()[1]()}>
              {next()[0]}
            </Act>
          </Row>
        }
      >
        <Confirm
          title="Put it up on Discord?"
          desc="Whoever opens his profile there sees it. If he has another banner now, he keeps a copy and puts it back when you take his down."
          keep="Not now"
          act="Put it up"
          onKeep={answered}
          onAct={() => {
            answered();
            void run("put_up");
          }}
        />
      </Show>
      <Show when={answer()?.picture}>
        {(picture) => <img class="banner" src={`data:image/png;base64,${picture()}`} alt="His banner: him in gold line, the moon over his open hand" />}
      </Show>
    </>
  );
}
