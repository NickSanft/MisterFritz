/**
 * What the shell gives back when it is asked to speak a line of his
 * (kokoro_tts.rs): 24 kHz mono samples, ready for an AudioBuffer. For his
 * page, which plays his sentences, and Settings, which plays a voice to
 * choose it by.
 */

/** Kokoro's rate, which every sample the shell gives is at (the wire
 * fixture holds both sides to it). */
export const TTS_SAMPLE_RATE = 24_000;

/** A line of his, spoken: its samples, or why not in the shell's words. */
export type Spoken = { samples: Float32Array<ArrayBuffer> } | { why: string };

/** What `ask` got from the shell. Its answer is raw f32 little-endian (an
 * ArrayBuffer, as `ipc::Response` gives it); Windows on x86 and ARM is
 * little-endian, so a Float32Array reads it as it is. */
export async function spokenBy(ask: () => Promise<unknown>): Promise<Spoken> {
  try {
    const got = await ask();
    if (!(got instanceof ArrayBuffer) || got.byteLength === 0 || got.byteLength % 4 !== 0) {
      return { why: "his voice gave back no sound" };
    }
    return { samples: new Float32Array(got) };
  } catch (e) {
    return { why: typeof e === "string" && e.trim() !== "" ? e : "his voice failed" };
  }
}
