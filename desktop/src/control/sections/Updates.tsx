/**
 * Settings › About › Newer versions (plan 19, I8): whether there is one,
 * and *Update*, which the shell does (updates.rs): it fetches the new
 * version, checks it, and puts it in once he has finished speaking. Nothing
 * is fetched unasked. A copy his installer didn't put here can't be updated
 * so, and is only shown where the new versions are.
 */
import { Show, type JSX } from "solid-js";
import { Toggle } from "../../divora/components/Toggle";
import type { UpdateStatus } from "../api";
import { Row } from "../layout";
import { updateLine } from "../view";

export interface UpdatesProps {
  /** null until the shell has said. */
  status: UpdateStatus | null;
  /** Why the shell couldn't say, or wouldn't do it, said on the row. */
  unread: string | null;
  /** Whether he looks once a day; null until the settings are read. */
  daily: boolean | null;
  setDaily(on: boolean): void;
  look(): void;
  update(): void;
  /** His releases page, in the browser. */
  open(): void;
}

export function Updates(props: UpdatesProps): JSX.Element {
  const stage = () => props.status?.stage;
  const found = () => stage() === "found";
  const still = () => found() || stage() === "idle" || stage() === "newest";
  return (
    <>
      <Row id="about-updates" title="Newer versions" desc={updateLine(props.status)} alert={props.unread ?? props.status?.failed}>
        <div class="row-line">
          {/* A release that was taken back, or built again, fails each time:
              looking again is the way on. */}
          <Show
            when={found() && props.status?.failed}
            fallback={
              <button type="button" class="btn btn-secondary" onClick={() => props.open()}>
                {props.status?.version ? "What's new" : "Releases"}
              </button>
            }
          >
            <button type="button" class="btn btn-secondary" onClick={() => props.look()}>
              Look again
            </button>
          </Show>
          <Show when={props.status?.available}>
            <button
              type="button"
              class={found() ? "btn btn-primary" : "btn btn-secondary"}
              disabled={!still()}
              onClick={() => (found() ? props.update() : props.look())}
            >
              {props.status?.version ? `Update to ${props.status.version}` : "Look now"}
            </button>
          </Show>
        </div>
      </Row>
      <Show when={props.status?.available}>
        <Row
          title="Look for one once a day"
          desc="He asks GitHub which version is the newest, and tells it nothing of you or this PC. He only says so here and in the tray: nothing is fetched until you press Update."
        >
          <Toggle
            ariaLabel="Look for a newer version once a day"
            on={props.daily ?? false}
            disabled={props.daily === null}
            onChange={(on) => props.setDaily(on)}
          />
        </Row>
      </Show>
    </>
  );
}
