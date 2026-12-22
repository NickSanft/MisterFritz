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
import { Row } from "../layout";
import type { SetupStore } from "../setupStore";
import { bringLine, bringingLine, foundLine } from "../setupView";

export function BringOver(props: { setup: SetupStore }): JSX.Element {
  const { setup } = props;
  /** What was pressed and isn't answered yet, and why a press came to
   * nothing. */
  const [pressed, setPressed] = createSignal<"find" | "bring" | null>(null);
  const [refused, setRefused] = createSignal<{ what: "find" | "bring"; why: string } | null>(null);
  let panel: HTMLDivElement | undefined;

  const found = () => setup.bring()?.found ?? null;
  const busy = () => pressed() !== null || Boolean(setup.bring()?.bringing);
  const why = (what: "find" | "bring") => (refused()?.what === what ? refused()!.why : null);
  const press = async (what: "find" | "bring"): Promise<void> => {
    if (busy()) return;
    setPressed(what);
    setRefused(null);
    const no = await (what === "find" ? setup.findHim() : setup.bringHim());
    if (no) setRefused({ what, why: no });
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
        alert={why("find") ?? (found() ? null : setup.bring()?.failed)}
      >
        <button type="button" class="btn btn-secondary" aria-disabled={busy() || undefined} onClick={() => void press("find")}>
          {found() ? "Another folder" : "Choose the folder"}
        </button>
      </Row>
      <Show when={found()}>
        {(f) => (
          <>
            <Row title="What is there" desc={foundLine(f())} />
            <Row live title={bringingLine(setup.bring()!).title} desc={bringingLine(setup.bring()!).detail} alert={why("bring") ?? setup.bring()!.failed}>
              <button type="button" class="btn btn-primary" aria-disabled={busy() || undefined} onClick={() => void press("bring")}>
                Bring him over
              </button>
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
