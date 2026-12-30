/**
 * Something the shell fetches for him on a click, on a row of its own: what
 * it is and whether it is here, and a button to fetch it, stop that, or
 * remove it, which is asked about first. For what he reads Google with, and
 * for the cinema's converter and the web server at its door.
 */
import { createEffect, createSignal, Match, on, Show, Switch, type JSX } from "solid-js";
import type { PartsStatus } from "../api";
import { Act, Confirm, Row } from "../layout";
import type { FetchProps } from "./Voice";

export type PartsProps<Status extends PartsStatus> = FetchProps<Status> & {
  /** True once it is asked for. */
  stop(): Promise<boolean>;
  remove(): void;
};

export function Parts(
  props: PartsProps<PartsStatus> & {
    title: string;
    desc: string;
    /** The fetch's button: "Fetch them". */
    label: string;
    /** A newer one there is, though one is here: "2.12.0". */
    newer?: string | null;
    /** What is asked before they are removed, and the button that doesn't. */
    asks: { title: string; desc: string; keep: string };
  },
): JSX.Element {
  /** Asking whether to remove them. */
  const [removing, setRemoving] = createSignal(false);
  /** Stop was pressed: a stalled connection may take a minute to end. */
  const [stopping, setStopping] = createSignal(false);
  createEffect(on(() => props.status?.fetching == null, (ended) => ended && setStopping(false)));
  let removeButton: HTMLButtonElement | undefined;
  const failed = () => props.status?.failed ?? null;
  const alert = () => props.unread ?? (failed() ? `The last fetch stopped: ${failed()}` : null);
  return (
    <Show
      when={removing()}
      fallback={
        <Row title={props.title} desc={props.desc} alert={alert()} act={props.act}>
          <Switch>
            <Match when={props.status?.fetching}>
              <Act
                class="btn btn-secondary"
                can={!stopping()}
                onClick={() => {
                  setStopping(true);
                  void props.stop().then((stopped) => stopped || setStopping(false));
                }}
              >
                {stopping() ? "Stopping…" : "Stop"}
              </Act>
            </Match>
            <Match when={props.status}>
              {(s) => (
                <div class="row-line">
                  <Show when={s().anything}>
                    <Act ref={removeButton} class="btn btn-secondary" onClick={() => setRemoving(true)}>
                      Remove
                    </Act>
                  </Show>
                  <Show when={!s().here || props.newer}>
                    <Act class="btn btn-primary" onClick={() => props.fetch()}>
                      {failed() ? "Fetch again" : props.newer ? `Fetch ${props.newer}` : props.label}
                    </Act>
                  </Show>
                </div>
              )}
            </Match>
          </Switch>
        </Row>
      }
    >
      <Confirm
        title={props.asks.title}
        desc={props.asks.desc}
        keep={props.asks.keep}
        act="Remove"
        danger
        onKeep={() => {
          setRemoving(false);
          removeButton?.focus();
        }}
        onAct={() => {
          setRemoving(false);
          props.remove();
        }}
      />
    </Show>
  );
}
