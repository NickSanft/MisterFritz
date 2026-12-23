/**
 * Settings › Voice's *Hear him*: a line of his in the voice chosen, made by
 * the shell and played here, so it can be heard with his window closed, or
 * while he is busy. One at a time: another, or *Stop*, ends it.
 *
 * The audio is opened for the line and closed after it. A line that hasn't
 * ended a little after it should have isn't being played at all (there is
 * no speaker, say), which is told rather than waited for.
 */
import { createSignal, type Accessor } from "solid-js";
import type { BufferLike, SourceLike } from "../avatar/speech";
import { browserClock, type Clock } from "../shared/clock";
import { TTS_SAMPLE_RATE, type Spoken } from "../shared/spoken";
import { hearVoice } from "./api";

/** The part of an AudioContext used here (a test passes its own). */
export interface AuditionOut {
  readonly destination: unknown;
  createBuffer(channels: number, length: number, rate: number): BufferLike;
  createBufferSource(): SourceLike;
  close(): Promise<void>;
}

export interface AuditionDeps {
  voice(id: string): Promise<Spoken>;
  audio(): AuditionOut;
  clock: Clock;
}

const browserDeps = (): AuditionDeps => ({ voice: hearVoice, audio: () => new AudioContext(), clock: browserClock });

/** Being made (the first takes a few seconds, as his voice is loaded), or
 * played; or neither. */
export type Saying = "making" | "playing" | null;

export interface Audition {
  now: Accessor<Saying>;
  /** Why he couldn't be heard the last time he was asked, until the next. */
  why: Accessor<string | null>;
  hear(voice: string): Promise<void>;
  stop(): void;
  /** Stop, and why he couldn't be heard is old news. */
  forget(): void;
}

/** How long past its end a line may still be playing. */
export const STALL_MS = 2_000;
export const UNPLAYED = "Couldn't have him heard: Windows isn't playing it. Is there a speaker, and is it on?";

export function createAudition(deps: AuditionDeps = browserDeps()): Audition {
  const [now, setNow] = createSignal<Saying>(null);
  const [why, setWhy] = createSignal<string | null>(null);
  /** Counted at every start and stop: what comes back for another is dropped. */
  let turn = 0;
  let end: (() => void) | null = null;

  const stop = (): void => {
    turn += 1;
    end?.();
    end = null;
    setNow(null);
  };
  const failed = (said: string): void => {
    stop();
    setWhy(said);
  };

  const play = (samples: Float32Array<ArrayBuffer>, mine: number): void => {
    const out = deps.audio();
    let src: SourceLike | null = null;
    let watch: unknown = null;
    end = () => {
      deps.clock.clearTimeout(watch);
      if (src) {
        src.onended = null;
        try {
          src.stop();
        } catch {
          // Over by itself.
        }
      }
      out.close().catch(() => {});
    };
    const buffer = out.createBuffer(1, samples.length, TTS_SAMPLE_RATE);
    buffer.copyToChannel(samples, 0);
    src = out.createBufferSource();
    src.buffer = buffer;
    src.connect(out.destination);
    src.onended = () => mine === turn && stop();
    watch = deps.clock.setTimeout(() => mine === turn && failed(UNPLAYED), buffer.duration * 1000 + STALL_MS);
    src.start();
    setNow("playing");
  };

  return {
    now,
    why,
    forget: () => {
      stop();
      setWhy(null);
    },
    hear: async (voice) => {
      stop();
      setWhy(null);
      const mine = turn;
      setNow("making");
      const got = await deps.voice(voice);
      if (mine !== turn) return;
      if ("why" in got) return failed(`Couldn't have him heard: ${got.why}`);
      try {
        play(got.samples, mine);
      } catch {
        failed(UNPLAYED);
      }
    },
    stop,
  };
}
