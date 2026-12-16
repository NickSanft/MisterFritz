/**
 * Settings › Voice (plan 17 PR 21): whether his voice is in his folder, and
 * *Fetch his voice* while it isn't. The shell fetches it (voice_fetch.rs),
 * each file checked against its pin before it is kept, and says how it
 * goes; a failure names the file and why, and the button offers it again.
 * The same goes for what he hears with (hearing.rs), where Fritz runs his
 * brain: one the owner runs has its own.
 */
import { Show, type JSX } from "solid-js";
import type { HearingStatus, VoiceStatus } from "../api";
import { Row, Section } from "../layout";
import { hearingLine, voiceLine } from "../view";

export interface FetchProps<Status> {
  /** null until the shell has said. */
  status: Status | null;
  /** Why the shell couldn't say, or wouldn't fetch, said on the row. */
  unread?: string | null;
  fetch(): void;
  /** Beside another button that matters more. */
  quiet?: boolean;
}
export type VoiceProps = FetchProps<VoiceStatus>;
export type HearingProps = FetchProps<HearingStatus>;

/** One thing he fetches, and whether it is here. */
function Fetched(props: FetchProps<VoiceStatus | HearingStatus> & { title: string; line: string; here: boolean; label: string }): JSX.Element {
  const failed = () => props.status?.failed ?? null;
  // A fetch starts with the last one's failure cleared.
  const alert = () => props.unread ?? (failed() ? `The last fetch stopped: ${failed()}` : null);
  return (
    <Row title={props.title} desc={props.line} alert={alert()}>
      <Show when={props.status && !props.here}>
        <button
          type="button"
          class={props.quiet ? "btn btn-secondary" : "btn btn-primary"}
          disabled={props.status?.fetching != null}
          aria-label={failed() ? `${props.label}: fetch again` : undefined}
          onClick={() => props.fetch()}
        >
          {failed() ? "Fetch again" : props.label}
        </button>
      </Show>
    </Row>
  );
}

/** Whether his voice is here, with the button that fetches it. */
export function FetchHisVoice(props: VoiceProps): JSX.Element {
  return (
    <Fetched {...props} title="His voice" line={voiceLine(props.status)} here={props.status?.installed === true} label="Fetch his voice" />
  );
}

/** Whether his brain can hear, with the button that fetches what it needs. */
export function LetHimHear(props: HearingProps): JSX.Element {
  return (
    <Fetched {...props} title="His hearing" line={hearingLine(props.status)} here={props.status?.here === true} label="Let him hear you" />
  );
}

export function Voice(props: VoiceProps & { /** null where Fritz runs no brain. */ hearing: HearingProps | null }): JSX.Element {
  return (
    <Section
      id="voice"
      sigil="speaking"
      eyebrow="Voice"
      title="His voice"
      desc="Kokoro speaks for him on this PC, with espeak-ng and ONNX Runtime."
    >
      <FetchHisVoice {...props} />
      <Show when={props.hearing}>{(hearing) => <LetHimHear {...hearing()} />}</Show>
    </Section>
  );
}
