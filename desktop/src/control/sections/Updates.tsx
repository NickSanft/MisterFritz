/**
 * Settings › About › Newer versions (plan 19, I8; plan 22, R31): whether
 * there is one and what is new in it, and the shell's three things to do
 * about it (updates.rs): fetch it, stop, and restart him as it. Fetched, it
 * goes in as he is quit too, unless they have that off. Nothing is fetched
 * unasked. A copy his installer didn't put here can't be updated so, and is
 * only shown where the new versions are.
 */
import { createMemo, For, Show, type JSX } from "solid-js";
import { Toggle } from "../../divora/components/Toggle";
import whatsNew from "../../shared/whats-new.json";
import type { UpdateStatus } from "../api";
import { Act, Row } from "../layout";
import { updateLine, updateShare, updateTitle } from "../view";

export interface UpdatesProps {
  /** null until the shell has said. */
  status: UpdateStatus | null;
  /** Why the shell couldn't say, or wouldn't do it, said on the row. */
  unread: string | null;
  /** Whether he looks once a day, and whether one that is here goes in as
   * he is quit; null until the settings are read. */
  daily: boolean | null;
  setDaily(on: boolean): void;
  onQuit: boolean | null;
  setOnQuit(on: boolean): void;
  /** He runs his own brain, which goes with him. */
  hosted: boolean;
  look(): void;
  fetch(): void;
  stop(): void;
  restart(): void;
  /** His releases page, in the browser. */
  open(): void;
}

export function Updates(props: UpdatesProps): JSX.Element {
  const stage = () => props.status?.stage;
  const found = () => stage() === "found";
  const ready = () => stage() === "ready";
  /** What *Cancel* stops. */
  const going = () => stage() === "fetching" || stage() === "waiting";
  const still = () => found() || ready() || stage() === "idle" || stage() === "newest";
  /** What is new, in the newer one if there is one, else in this. */
  const news = () => (props.status?.version ? { version: props.status.version, notes: props.status.notes } : whatsNew);
  /** Open with a newer one's as it comes, and as they leave it after. */
  const newer = createMemo(() => Boolean(props.status?.version));
  let line: HTMLDivElement | undefined;
  // Each button becomes another when it has been pressed: the second click
  // of two isn't for that one, nor is what a held Enter presses.
  const once = (press: () => void) => (e: MouseEvent) => {
    if (e.detail <= 1) press();
  };
  const held = (e: KeyboardEvent) => {
    if (e.repeat && e.key === "Enter") e.preventDefault();
  };
  const act = () => (found() ? props.fetch() : ready() ? props.restart() : props.look());
  // A release that was taken back, or built again, fails each time: looking
  // again is the way on.
  const again = () => (found() || ready()) && Boolean(props.status?.failed);
  // A button that goes as it is pressed takes the keyboard's place with it:
  // to the title, since a second Enter on the one beside Cancel would begin
  // again what it stops.
  const toTitle = () => line?.closest(".row")?.querySelector<HTMLElement>(".row-title")?.focus({ preventScroll: true });
  const beside = () => {
    if (!going()) return props.open();
    props.stop();
    toTitle();
  };
  const anew = () => {
    props.look();
    toTitle();
  };
  return (
    <>
      <Row
        live
        id="about-updates"
        title={updateTitle(props.status)}
        desc={updateLine(props.status, { onQuit: props.onQuit ?? true, hosted: props.hosted })}
        alert={props.unread ?? props.status?.failed}
        act="updates"
      >
        <div class="row-line" ref={line} onKeyDown={held}>
          <Show when={again()}>
            <Act class="btn btn-secondary" can onClick={once(anew)}>
              Look again
            </Act>
          </Show>
          <Act class="btn btn-secondary" can={!props.status?.stopping} onClick={once(beside)}>
            {going() ? "Cancel" : props.status?.version && !props.status.notes.length ? "What's new" : "Releases"}
          </Act>
          <Show when={props.status?.available}>
            <Act class={found() || ready() ? "btn btn-primary" : "btn btn-secondary"} can={still()} onClick={once(act)}>
              {ready() || stage() === "waiting" || stage() === "updating"
                ? "Restart now"
                : props.status?.version
                  ? `Update to ${props.status.version}`
                  : "Look now"}
            </Act>
          </Show>
        </div>
      </Row>
      <Show when={updateShare(props.status) !== null}>
        <div
          class="fetching"
          role="progressbar"
          aria-label={updateTitle(props.status)}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.floor(updateShare(props.status)! * 100)}
          style={{ "--share": `${updateShare(props.status)! * 100}%` }}
        />
      </Show>
      <Show when={news().notes.length}>
        <details class="fold" open={newer()}>
          <summary>New in {news().version}</summary>
          <ul class="news">
            <For each={news().notes}>{(line) => <li>{line}</li>}</For>
          </ul>
        </details>
      </Show>
      <Show when={props.status?.available}>
        <Row
          title="Look for one once a day"
          desc="He asks GitHub which version is the newest, and tells it nothing of you or this PC. He only says so here and in the tray: nothing is fetched until you press Update."
          act="updates.look"
        >
          <Toggle
            ariaLabel="Look for a newer version once a day"
            on={props.daily ?? false}
            disabled={props.daily === null}
            onChange={(on) => props.setDaily(on)}
          />
        </Row>
        <Row
          title="Put it in when you quit"
          desc="One he has fetched goes in as you quit Fritz from his menu, which says so, and he stays closed after. Never as Windows shuts down."
          act="updates.onQuit"
        >
          <Toggle
            ariaLabel="Put a newer version in when you quit"
            on={props.onQuit ?? false}
            disabled={props.onQuit === null}
            onChange={(on) => props.setOnQuit(on)}
          />
        </Row>
      </Show>
    </>
  );
}
