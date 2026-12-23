/**
 * Settings › Voice (plan 17 PR 21): whether his voice is in his folder, and
 * *Fetch his voice* while it isn't. The shell fetches it (voice_fetch.rs),
 * each file checked against its pin before it is kept, and says how it
 * goes; a failure names the file and why, and the button offers it again.
 * The same goes for what he hears with (hearing.rs), where Fritz runs his
 * brain: one the owner runs has its own.
 *
 * Then how he sounds and what he hears with (plan 22, R32): the voice he
 * speaks in, with a line to choose it by (audition.ts), and whether he
 * reads typed answers aloud, both once his voice is here; the microphone,
 * with a try of it (microphone.ts); and Microphone off, the tray's own.
 */
import { createEffect, createMemo, For, Show, type JSX } from "solid-js";
import { Toggle } from "../../divora/components/Toggle";
import { VOICE_DEFAULT, VOICES, type ControlSettings, type HearingStatus, type VoiceStatus } from "../api";
import type { Audition } from "../audition";
import { Act, Row, Section } from "../layout";
import type { Microphone } from "../microphone";
import { HEARD_LINES, hearingLine, MIC_OFF_DESC, microphoneLine, readTypedLine, soundsLine, TRYING_SAID, voiceLine, type Change } from "../view";

export interface FetchProps<Status> {
  /** null until the shell has said. */
  status: Status | null;
  /** Why the shell couldn't say, said on the row. */
  unread?: string | null;
  /** What its row's failures go by (failures.ts): why it wouldn't fetch. */
  act?: string;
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
    <Row title={props.title} desc={props.line} alert={alert()} act={props.act}>
      <Show when={props.status && !props.here}>
        <Act
          class={props.quiet ? "btn btn-secondary" : "btn btn-primary"}
          can={props.status?.fetching == null}
          aria-label={failed() ? `${props.label}: fetch again` : undefined}
          onClick={() => props.fetch()}
        >
          {failed() ? "Fetch again" : props.label}
        </Act>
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

export interface SoundProps {
  /** Null until the settings have loaded. */
  audio: ControlSettings["audio"] | null;
  /** Kept by the shell, or refused, by the time it is over. */
  set(path: Change, value: unknown): Promise<unknown>;
  /** Microphone off, or on again. */
  mute(on: boolean): void;
  mic: Microphone;
  audition: Audition;
}

/** What was picked, asked of the shell; the list goes back to what he has
 * if it wasn't kept. */
async function picked(select: HTMLSelectElement, kept: Promise<unknown>, his: () => string): Promise<void> {
  await kept;
  select.value = his();
}

/** The voice he speaks in, and a line in it. */
function HowHeSounds(props: SoundProps): JSX.Element {
  /** As the shell has it: one he hasn't is George's. */
  const voice = () => (VOICES.some((v) => v.id === props.audio?.ttsVoice) ? props.audio!.ttsVoice : VOICE_DEFAULT);
  const saying = () => props.audition.now();
  return (
    <Row title="How he sounds" desc={soundsLine(saying())} act="audio.ttsVoice" failed={props.audition.why()}>
      <div class="row-line">
        <select
          class="field pick"
          aria-label="How he sounds"
          disabled={!props.audio}
          value={voice()}
          onChange={(e) => {
            props.audition.forget();
            void picked(e.currentTarget, props.set("audio.ttsVoice", e.currentTarget.value), voice);
          }}
        >
          <For each={VOICES}>{(v) => <option value={v.id}>{v.name}</option>}</For>
        </select>
        <Act
          class="btn btn-secondary"
          can={props.audio !== null}
          onClick={() => {
            if (saying()) return props.audition.stop();
            // He'd be heard by the microphone, tried just now.
            props.mic.stop();
            void props.audition.hear(voice());
          }}
        >
          {saying() ? "Stop" : "Hear him"}
        </Act>
      </div>
    </Row>
  );
}

/** Windows' own choice, as the select has it: no device's name. */
const OWN = "";

/** The microphone he hears the owner with, and a try of it. */
function YourMicrophone(props: SoundProps): JSX.Element {
  const list = () => props.mic.list();
  const saved = () => props.audio?.inputDevice ?? null;
  /** Those there are, and the one he is set to, there or not. */
  const names = createMemo(() => {
    const now = list()?.names ?? [];
    return saved() === null || now.includes(saved()!) ? now : [saved()!, ...now];
  });
  const gone = (name: string) => list() !== null && !list()!.names.includes(name);
  const muted = () => props.audio?.muted === true;
  const trying = () => props.mic.trying();
  const own = () => (list()?.default ? `Windows' own choice (${list()!.default})` : "Windows' own choice");
  const his = () => saved() ?? OWN;
  let select!: HTMLSelectElement;
  // Once its choices are there, which JSX's `value` would come before.
  createEffect(() => (select.value = his()));
  return (
    <Row
      title="Your microphone"
      desc={microphoneLine(list(), saved(), muted(), trying())}
      alert={props.mic.unread()}
      act="audio.inputDevice"
      outcome={trying() ? TRYING_SAID : props.mic.heard() && HEARD_LINES[props.mic.heard()!]}
      unseen={trying()}
      failed={props.mic.why()}
    >
      <div class="row-line mic">
        <select
          class="field pick"
          ref={select}
          aria-label="Your microphone"
          disabled={!props.audio}
          onChange={() => {
            props.mic.stop();
            props.mic.forget();
            void picked(select, props.set("audio.inputDevice", select.value === OWN ? null : select.value), his);
          }}
        >
          <option value={OWN}>{own()}</option>
          <For each={names()}>{(name) => <option value={name}>{gone(name) ? `${name} (not connected)` : name}</option>}</For>
        </select>
        <Act
          class="btn btn-secondary"
          can={trying() || (!muted() && props.audio !== null && (list()?.names.length ?? 0) > 0)}
          onClick={() => {
            if (trying()) return props.mic.stop();
            props.audition.stop();
            void props.mic.start();
          }}
        >
          {trying() ? "Stop" : "Try it"}
        </Act>
        <Show when={trying()}>
          <div class="mic-meter" aria-hidden="true">
            <div class="mic-level" style={{ "clip-path": `inset(0 ${((1 - props.mic.level().level) * 100).toFixed(1)}% 0 0)` }} />
            <Show when={props.mic.level().peak > 0.02}>
              <div class="mic-peak" style={{ left: `calc(${(props.mic.level().peak * 100).toFixed(1)}% - 1px)` }} />
            </Show>
          </div>
        </Show>
      </div>
    </Row>
  );
}

export function Voice(props: VoiceProps & SoundProps & { /** null where Fritz runs no brain. */ hearing: HearingProps | null }): JSX.Element {
  return (
    <Section
      id="voice"
      line="His voice, and yours"
      desc="He speaks with a voice made on this PC. Your microphone opens only while you hold push-to-talk, or try it here."
    >
      <FetchHisVoice status={props.status} unread={props.unread} act={props.act} fetch={() => props.fetch()} />
      <Show when={props.status?.installed}>
        <HowHeSounds {...props} />
        <Row title="Read typed answers aloud" desc={readTypedLine(props.hearing !== null)} act="audio.readTyped">
          <Toggle
            ariaLabel="Read typed answers aloud"
            on={props.audio?.readTyped ?? false}
            disabled={!props.audio}
            onChange={(on) => void props.set("audio.readTyped", on)}
          />
        </Row>
      </Show>
      <Show when={props.hearing}>{(hearing) => <LetHimHear {...hearing()} />}</Show>
      <YourMicrophone {...props} />
      <Row title="Microphone off" desc={MIC_OFF_DESC} act="audio.muted">
        <Toggle ariaLabel="Microphone off" on={props.audio?.muted ?? false} disabled={!props.audio} onChange={(on) => props.mute(on)} />
      </Row>
    </Section>
  );
}
