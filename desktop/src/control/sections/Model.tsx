/**
 * The Model rows: which model he wears, its folder, and loading it again.
 * Settings › Model shows them, and so does the first run's "His look".
 */
import type { JSX } from "solid-js";
import type { ModelInfo } from "../api";
import { Act, Row } from "../layout";
import { modelLines } from "../view";

export interface ModelRowsProps {
  /** null until the shell has said. */
  model: ModelInfo | null;
  openFolder(): void;
  reload(): void;
}

export function ModelRows(props: ModelRowsProps): JSX.Element {
  const lines = () => modelLines(props.model);
  return (
    <>
      <Row title={lines().title} desc={lines().detail}>
        <span classList={{ dot: true, [`tone-${lines().tone}`]: true }} />
      </Row>
      <Row title="His model's folder" desc="Where a model of yours goes, named fritz.vrm." act="model.folder">
        <Act class="btn btn-secondary" onClick={() => props.openFolder()}>
          Open
        </Act>
      </Row>
      <Row title="Load it again" desc="After you've put a model in place, or taken yours away." act="model.load">
        <Act class="btn btn-secondary" onClick={() => props.reload()}>
          Load
        </Act>
      </Row>
    </>
  );
}
