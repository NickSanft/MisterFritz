/**
 * Settings › Documents & data's *Bring over what he knows* (plan 19, I7;
 * plan 22, R29): from the folder the owner ran him from before, to the brain Fritz runs. The owner
 * chooses it in Windows' own window; what is there, and what becomes of what
 * he knows here, is said before anything is copied. The copying is the
 * shell's, and goes on whichever page shows (setupStore.ts).
 *
 * What it says comes from setupView.ts.
 */
import { createEffect, createSignal, on, Show, type JSX } from "solid-js";
import { Act, createRefusals, Row } from "../layout";
import type { SetupStore } from "../setupStore";
import { bringLine, bringingLine, foundLine } from "../setupView";

export function BringOver(props: { setup: SetupStore }): JSX.Element {
  const { setup } = props;
  /** What was pressed and isn't answered yet, and why a press came to
   * nothing. */
  const [pressed, setPressed] = createSignal<"find" | "bring" | null>(null);
  const refused = createRefusals<"find" | "bring">();
  let panel: HTMLDivElement | undefined;

  const found = () => setup.bring()?.found ?? null;
  const busy = () => pressed() !== null || Boolean(setup.bring()?.bringing);
  const press = async (what: "find" | "bring"): Promise<void> => {
    if (busy()) return;
    setPressed(what);
    refused.say(what, null);
    refused.say(what, await (what === "find" ? setup.findHim() : setup.bringHim()));
    setPressed(null);
  };
  // Once he is brought over the rows about it go, with what had the focus.
  createEffect(
    on(() => found() === null, (gone) => {
      if (gone && document.activeElement === document.body) panel?.querySelector<HTMLElement>("button")?.focus();
    }, { defer: true }),
  );

  return (
    <div class="panel" ref={panel}>
      <Row
        live
        title={bringLine(setup.bring()).title}
        desc={bringLine(setup.bring()).detail}
        alert={found() ? null : setup.bring()?.failed}
        failed={refused.said("find")}
      >
        <Act class="btn btn-secondary" can={!busy()} onClick={() => void press("find")}>
          {found() ? "Another folder" : "Choose the folder"}
        </Act>
      </Row>
      <Show when={found()}>
        {(f) => (
          <>
            <Row title="What is there" desc={foundLine(f())} />
            <Row live title={bringingLine(setup.bring()!).title} desc={bringingLine(setup.bring()!).detail} alert={setup.bring()!.failed} failed={refused.said("bring")}>
              <Act class="btn btn-primary" can={!busy()} onClick={() => void press("bring")}>
                Bring him over
              </Act>
            </Row>
            <Show when={bringingLine(setup.bring()!).share !== null}>
              <div
                class="fetching"
                role="progressbar"
                aria-label="Bringing him over"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={Math.floor(bringingLine(setup.bring()!).share! * 100)}
                style={{ "--share": `${bringingLine(setup.bring()!).share! * 100}%` }}
              />
            </Show>
          </>
        )}
      </Show>
    </div>
  );
}
