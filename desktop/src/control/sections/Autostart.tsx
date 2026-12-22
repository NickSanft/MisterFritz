/**
 * Start with Windows: one row, a switch for the Startup folder's shortcut
 * (the shell's autostart.rs). Settings › Fritz shows it, and so does the
 * first run's last step, where it starts off. The switch follows the
 * shell's word, never the click: on only once the shortcut is there. It
 * can't be used while Task Manager has him off, which is undone there.
 */
import type { JSX } from "solid-js";
import { Toggle } from "../../divora/components/Toggle";
import type { AutostartStatus } from "../api";
import { Row } from "../layout";
import { autostartLine } from "../view";

export interface StartWithWindowsProps {
  /** null until the shell has said. */
  status: AutostartStatus | null;
  /** Why the shell couldn't say, said on the row. */
  unread?: string | null;
  /** Turn it on or off. */
  set(on: boolean): void;
}

export function StartWithWindows(props: StartWithWindowsProps): JSX.Element {
  return (
    <Row id="fritz-autostart" title="Start with Windows" desc={autostartLine(props.status)} alert={props.unread} act="autostart">
      <Toggle
        ariaLabel="Start with Windows"
        on={props.status?.state === "on"}
        disabled={!props.status || props.status.state === "offInTaskManager"}
        onChange={(on) => props.set(on)}
      />
    </Row>
  );
}
