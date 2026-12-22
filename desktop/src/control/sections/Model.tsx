/**
 * The Model rows: which model he wears, one of the owner's to choose, the
 * folder one can go in, and loading it again. Settings › Model shows them,
 * and so does the first run's "Choose his look", without the folder and the
 * loading until there is something in either (`brief`).
 */
import { createSignal, onCleanup, Show, type JSX } from "solid-js";
import type { ModelInfo } from "../api";
import { Act, Row } from "../layout";
import { CHANGING, modelLines, OWN_MODEL, OWN_MODEL_ON } from "../view";

export interface ModelRowsProps {
  /** null until the shell has said. */
  model: ModelInfo | null;
  /** He is putting another on, and hasn't said yet what he wears. */
  changing: boolean;
  /** Have the owner choose a model in Windows' own window, and him wear it:
   * settled once they have, or haven't. */
  choose(): Promise<unknown>;
  /** Wear the chosen one no more. */
  takeOff(): void;
  openFolder(): void;
  reload(): void;
}

export function ModelRows(props: ModelRowsProps & { brief?: boolean }): JSX.Element {
  const lines = () => (props.changing ? CHANGING : modelLines(props.model));
  /** Windows' window is open, or about to be: one at a time. */
  const [asking, setAsking] = createSignal(false);
  const choose = async (): Promise<void> => {
    setAsking(true);
    try {
      await props.choose();
    } finally {
      setAsking(false);
    }
  };
  const chosen = () => props.model?.from === "setting";
  const amiss = () => !props.changing && (props.model?.changed === true || lines().tone === "warn");
  let another: HTMLButtonElement | undefined;
  /** A button that goes when it has done its work: not the focus. */
  const goes = (button: HTMLButtonElement): void => {
    onCleanup(() => document.activeElement === button && another?.focus());
  };
  /** He wears the one in his folder, which is had off by taking it out. */
  const fromFolder = () => props.model?.from === "folder" && props.model.found;
  return (
    <>
      <Row live title={lines().title} desc={lines().detail}>
        <span classList={{ dot: true, [`tone-${lines().tone}`]: true }} />
      </Row>
      <Row title="A model of yours" desc={chosen() ? OWN_MODEL_ON : OWN_MODEL} act="model.own">
        <div class="row-line">
          <Show when={chosen()}>
            <Act ref={goes} class="btn btn-ghost" can={!asking()} onClick={() => props.takeOff()}>
              Take it off
            </Act>
          </Show>
          <Act ref={another} class="btn btn-secondary" can={!asking()} onClick={() => void choose()}>
            {chosen() ? "Choose another…" : "Choose…"}
          </Act>
        </div>
      </Row>
      <Show when={!props.brief || fromFolder()}>
        <Row title="His model's folder" desc="A model named fritz.vrm in it is his too, while none is chosen above." act="model.folder">
          <Act class="btn btn-secondary" onClick={() => props.openFolder()}>
            Open
          </Act>
        </Row>
      </Show>
      <Show when={!props.brief || amiss()}>
        <Row title="Load it again" desc="After you've put a model in place, changed it, or taken it away." act="model.load">
          <Act ref={goes} class="btn btn-secondary" onClick={() => props.reload()}>
            Load
          </Act>
        </Row>
      </Show>
    </>
  );
}
