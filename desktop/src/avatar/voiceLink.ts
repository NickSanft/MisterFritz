/**
 * His voice in the shell (kokoro_tts.rs, plan 14 PR 10): whether its files
 * are installed, and one of his sentences spoken, by the names the shell
 * has (wire.fixture.json). What comes back is 24 kHz mono samples, ready
 * for an AudioBuffer, which speech.ts plays.
 */
import { invoke } from "@tauri-apps/api/core";
import { spokenBy, type Spoken } from "../shared/spoken";
import fixture from "./wire.fixture.json";

export { TTS_SAMPLE_RATE, type Spoken } from "../shared/spoken";

export const TTS_READY_CMD = "tts_ready";
export const TTS_SYNTHESIZE_CMD = "tts_synthesize";
/** The longest text the shell speaks at once, in characters (a sentence
 * from the brain is far below it). */
export const TTS_MAX_CHARS: number = fixture.voice.maxChars;

type Call = (cmd: string, args: Record<string, unknown>) => Promise<unknown>;

export const ttsSynthesizeArgs = (text: string) => ({ text });

/** Whether his voice is installed: false when the shell says not, or can't
 * say. */
export async function voiceReady(call: Call = invoke): Promise<boolean> {
  try {
    return (await call(TTS_READY_CMD, {})) === true;
  } catch (e) {
    console.warn(`avatar: ${TTS_READY_CMD} failed`, e);
    return false;
  }
}

/** `text` spoken by the shell. */
export const speakSentence = (text: string, call: Call = invoke): Promise<Spoken> =>
  spokenBy(() => call(TTS_SYNTHESIZE_CMD, ttsSynthesizeArgs(text)));
