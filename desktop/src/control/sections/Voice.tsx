/**
 * Settings › Voice (plan 17 PR 21): whether his voice is in his folder, and
 * *Fetch his voice* while it isn't. The shell fetches it (voice_fetch.rs),
 * each file checked against its pin before it is kept, and says how it
 * goes; a failure names the file and why, and the button offers it again.
 */
import { Show, type JSX } from "solid-js";
import type { VoiceStatus } from "../api";
import { Row, Section } from "../layout";
import { voiceLine } from "../view";

export interface VoiceProps {
  /** null until the shell has said. */
  status: VoiceStatus | null;
  /** Why the shell couldn't say, or wouldn't fetch, said on the row. */
  unread?: string | null;
  /** Fetch his voice. */
  fetch(): void;
  /** Beside another button that matters more. */
  quiet?: boolean;
}

/** Whether his voice is here, with the button that fetches it. */
export function FetchHisVoice(props: VoiceProps): JSX.Element {
  const failed = () => props.status?.failed ?? null;
  // A fetch starts with the last one's failure cleared.
  const alert = () => props.unread ?? (failed() ? `The last fetch stopped: ${failed()}` : null);
  return (
    <Row title="His voice" desc={voiceLine(props.status)} alert={alert()}>
      <Show when={props.status && !props.status.installed}>
        <button
          type="button"
          class={props.quiet ? "btn btn-secondary" : "btn btn-primary"}
          disabled={props.status?.fetching != null}
          onClick={() => props.fetch()}
        >
          {failed() ? "Fetch again" : "Fetch his voice"}
        </button>
      </Show>
    </Row>
  );
}

export function Voice(props: VoiceProps): JSX.Element {
  return (
    <Section
      id="voice"
      sigil="speaking"
      eyebrow="Voice"
      title="His voice"
      desc="Kokoro speaks for him on this PC, with espeak-ng and ONNX Runtime."
    >
      <FetchHisVoice {...props} />
    </Section>
  );
}
