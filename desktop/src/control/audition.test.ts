/**
 * *Hear him* (plan 22, R32): one line of his at a time, its audio opened
 * for it and closed after, and a line that isn't being played told of.
 */
import { describe, expect, it, vi } from "vitest";
import { TTS_SAMPLE_RATE, type Spoken } from "../shared/spoken";
import { FakeClock } from "../shared/testClock";
import { createAudition, STALL_MS, UNPLAYED, type AuditionOut } from "./audition";

/** Two seconds of him. */
const LINE = new Float32Array(TTS_SAMPLE_RATE * 2);

class Out implements AuditionOut {
  readonly destination = "the speakers";
  closed = 0;
  sources: { buffer: unknown; onended: ((ev: Event) => unknown) | null; to: unknown; started: number; stopped: number }[] = [];
  copied: Float32Array[] = [];
  constructor(private readonly broken = false) {}
  createBuffer(channels: number, length: number, rate: number) {
    if (this.broken) throw new Error("no device");
    expect([channels, rate]).toEqual([1, TTS_SAMPLE_RATE]);
    return { duration: length / rate, copyToChannel: (s: Float32Array<ArrayBuffer>) => void this.copied.push(s) };
  }
  createBufferSource() {
    const s = {
      buffer: null as unknown, onended: null as ((ev: Event) => unknown) | null, to: null as unknown, started: 0, stopped: 0,
      connect: (to: unknown) => (s.to = to),
      start: () => void (s.started += 1),
      stop: () => void (s.stopped += 1),
    };
    this.sources.push(s);
    return s;
  }
  close() {
    this.closed += 1;
    return Promise.resolve();
  }
}

function harness(broken = false) {
  const outs: Out[] = [];
  const asked: { id: string; answer: (s: Spoken) => void }[] = [];
  const clock = new FakeClock();
  const audition = createAudition({
    voice: (id) => new Promise((answer) => asked.push({ id, answer })),
    audio: () => {
      const out = new Out(broken);
      outs.push(out);
      return out;
    },
    clock,
  });
  const settle = () => new Promise((r) => setTimeout(r, 0));
  return { outs, asked, clock, audition, settle };
}

describe("Hear him", () => {
  it("makes the line, plays it, and closes its audio after", async () => {
    const h = harness();
    expect(h.audition.now()).toBeNull();
    void h.audition.hear("af_heart");
    expect(h.audition.now()).toBe("making");
    expect(h.asked.map((a) => a.id)).toEqual(["af_heart"]);
    expect(h.outs, "none opened until there is something to play").toHaveLength(0);
    h.asked[0]!.answer({ samples: LINE });
    await h.settle();
    expect(h.audition.now()).toBe("playing");
    const [out] = h.outs as [Out];
    const src = out.sources[0]!;
    expect([src.to, src.started, out.copied[0]]).toEqual([out.destination, 1, LINE]);
    src.onended!(new Event("ended"));
    expect(h.audition.now()).toBeNull();
    expect(out.closed).toBe(1);
    expect(h.audition.why()).toBeNull();
    expect(h.clock.pending, "nothing left waiting").toBe(0);
  });

  it("stops at once, and one after another", async () => {
    const h = harness();
    void h.audition.hear("af_heart");
    h.audition.stop();
    expect(h.audition.now()).toBeNull();
    h.asked[0]!.answer({ samples: LINE });
    await h.settle();
    expect(h.outs, "one stopped as it was made is never played").toHaveLength(0);
    void h.audition.hear("af_heart");
    h.asked[1]!.answer({ samples: LINE });
    await h.settle();
    void h.audition.hear("bf_emma");
    expect(h.audition.now()).toBe("making");
    expect([h.outs[0]!.sources[0]!.stopped, h.outs[0]!.closed]).toEqual([1, 1]);
    expect(h.outs[0]!.sources[0]!.onended).toBeNull();
    h.asked[2]!.answer({ samples: LINE });
    await h.settle();
    expect(h.audition.now()).toBe("playing");
    h.audition.stop();
    expect([h.audition.now(), h.outs[1]!.closed, h.clock.pending]).toEqual([null, 1, 0]);
  });

  it("says why he can't be heard, until he is asked again", async () => {
    const h = harness();
    void h.audition.hear("af_heart");
    h.asked[0]!.answer({ why: "his voice isn't installed" });
    await h.settle();
    expect(h.audition.now()).toBeNull();
    expect(h.audition.why()).toBe("Couldn't have him heard: his voice isn't installed");
    void h.audition.hear("af_heart");
    expect(h.audition.why()).toBeNull();
    h.asked[1]!.answer({ why: "his voice isn't installed" });
    await h.settle();
    h.audition.forget();
    expect(h.audition.why(), "old news").toBeNull();
    void h.audition.hear("af_heart");
    h.audition.forget();
    expect(h.audition.now()).toBeNull();
    h.asked[2]!.answer({ why: "late" });
    await h.settle();
    expect(h.audition.why()).toBeNull();
  });

  it("says when Windows isn't playing it, rather than wait", async () => {
    const h = harness();
    void h.audition.hear("af_heart");
    h.asked[0]!.answer({ samples: LINE });
    await h.settle();
    h.clock.advance(2_000 + STALL_MS - 1);
    expect(h.audition.now()).toBe("playing");
    h.clock.advance(1);
    expect([h.audition.now(), h.audition.why(), h.outs[0]!.closed]).toEqual([null, UNPLAYED, 1]);
  });

  it("says so when no audio can be opened, and lets go of what was", async () => {
    const h = harness(true);
    void h.audition.hear("af_heart");
    h.asked[0]!.answer({ samples: LINE });
    await h.settle();
    expect([h.audition.now(), h.audition.why(), h.outs[0]!.closed]).toEqual([null, UNPLAYED, 1]);
    const none = createAudition({
      voice: async () => ({ samples: LINE }),
      audio: vi.fn(() => {
        throw new Error("no device");
      }),
      clock: h.clock,
    });
    await none.hear("af_heart");
    expect([none.now(), none.why()]).toEqual([null, UNPLAYED]);
  });
});
