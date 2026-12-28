/**
 * The bubble's arithmetic: the motion spec, its appearing, holding and
 * going (moved only by the tick), where it sits, its text, and the colours
 * it may use (AA on its own panel, in every mood and theme).
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { COMBOS, contrast, token } from "../shared/testContrast";
import {
  CROSSFADE_MS, FADE_MS, HOLD_MAX_MS, HOLD_MS, MATERIALISE_BLUR_FROM_PX, MATERIALISE_MS, MATERIALISE_SCALE_FROM,
  LONGER, easeOutCubic, holdMs, opacityMs, smoothstep, transformMs,
} from "../shared/motion";
import type { WordsStay } from "../shared/settings";
import {
  BUBBLE_MAX_WIDTH, BubbleClock, CROWN_CLEARANCE_M, EDGE, FALLBACK_HEIGHT, GAP, HEAD_CLEARANCE_M, HIDDEN, MIN_BAND, TAIL_DEPTH,
  anchorAbove, charCount, layout, plainText, type Envelope,
} from "./bubble";
import { ARRANGE_TOLD } from "./announce";
import { SIGN_GAP, SIGN_SIZE } from "./BubbleView";

const FRAME = 1000 / 30;

/** Tick `clock` for `ms` in frames, returning every envelope. */
function frames(clock: BubbleClock, ms: number, motion: number, hovered = false): Envelope[] {
  const out: Envelope[] = [];
  for (let t = 0; t < ms - 1e-9; t += FRAME) out.push(clock.tick(Math.min(FRAME, ms - t), hovered, motion));
  return out;
}

/** The ms from the first frame until `pred` holds, his words staying as
 * `stay` says. */
function until(
  clock: BubbleClock, motion: number, pred: (e: Envelope) => boolean, hovered = false, limit = 60_000, stay?: WordsStay,
): number {
  let t = 0;
  for (; t < limit; t += FRAME) {
    if (pred(clock.tick(FRAME, hovered, motion, stay))) return t + FRAME;
  }
  return Number.POSITIVE_INFINITY;
}

describe("the motion spec", () => {
  it("moves for 400 ms × motion, and none at functional", () => {
    expect(transformMs(MATERIALISE_MS, 1)).toBe(400);
    expect(transformMs(MATERIALISE_MS, 0.6)).toBeCloseTo(240);
    expect(transformMs(MATERIALISE_MS, 0)).toBe(0);
    expect(transformMs(MATERIALISE_MS, Number.NaN)).toBe(0);
  });

  it("never changes opacity in under 330 ms", () => {
    expect(CROSSFADE_MS).toBe(330);
    for (const m of [0, 0.2, 0.6, 1, -1, Number.NaN]) expect(opacityMs(MATERIALISE_MS, m)).toBeGreaterThanOrEqual(330);
    expect(opacityMs(FADE_MS, 1)).toBe(600);
  });

  it("holds 6 s, longer for a long reply, never past 30 s", () => {
    expect(holdMs(0)).toBe(HOLD_MS);
    expect(holdMs(40)).toBe(6000);
    expect(holdMs(200)).toBe(10_000);
    expect(holdMs(100_000)).toBe(HOLD_MAX_MS);
    expect(holdMs(Number.NaN)).toBe(HOLD_MS);
    expect(holdMs(200, "briefly")).toBe(10_000);
  });

  /** His words stay (plan 22, R14): Longer, three times Briefly; Until I
   * clear them, for ever, which turns the time limit off (WCAG 2.2.1). */
  it("holds three times as long at Longer, and for ever until cleared", () => {
    expect(LONGER).toBe(3);
    expect(holdMs(0, "longer")).toBe(18_000);
    expect(holdMs(200, "longer")).toBe(30_000);
    expect(holdMs(100_000, "longer")).toBe(90_000);
    expect(holdMs(Number.NaN, "longer")).toBe(18_000);
    for (const chars of [0, 200, 100_000, Number.NaN]) expect(holdMs(chars, "untilCleared")).toBe(Infinity);
    // A reminder's least, three times as long too.
    expect(holdMs(20, "briefly", 30_000)).toBe(30_000);
    expect(holdMs(20, "longer", 30_000)).toBe(90_000);
    expect(holdMs(1000, "briefly", 10_000)).toBe(30_000);
    expect(holdMs(20, "untilCleared", 30_000)).toBe(Infinity);
  });

  it("eases from 0 to 1, never past", () => {
    for (const ease of [easeOutCubic, smoothstep]) {
      expect(ease(0)).toBe(0);
      expect(ease(1)).toBe(1);
      expect(ease(-1)).toBe(0);
      expect(ease(2)).toBe(1);
      let last = -1;
      for (let t = 0; t <= 1; t += 0.05) {
        expect(ease(t)).toBeGreaterThanOrEqual(last);
        last = ease(t);
      }
    }
  });
});

describe("the bubble's clock", () => {
  it("is hidden until shown, and moves only when ticked", () => {
    const c = new BubbleClock();
    expect(c.tick(FRAME, false, 1)).toEqual(HIDDEN);
    c.show();
    expect(c.showing).toBe(true);
    // No tick, no time: however long the wait, the next frame is the first.
    const first = c.tick(FRAME, false, 1);
    expect(first.opacity).toBeLessThan(0.1);
    expect(first.scale).toBeLessThan(0.7);
  });

  it("at full motion, materialises from 0.6 and 8 px over 400 ms", () => {
    const c = new BubbleClock();
    c.show();
    const seen = frames(c, MATERIALISE_MS + FRAME, 1);
    expect(seen[0].scale).toBeGreaterThanOrEqual(MATERIALISE_SCALE_FROM);
    expect(seen[0].scale).toBeLessThan(0.75);
    expect(seen[0].blurPx).toBeGreaterThan(5);
    expect(seen[0].blurPx).toBeLessThanOrEqual(MATERIALISE_BLUR_FROM_PX);
    const at = Math.ceil(MATERIALISE_MS / FRAME) - 1;
    expect(seen[at].scale).toBeCloseTo(1, 6);
    expect(seen[at].blurPx).toBeCloseTo(0, 6);
    expect(seen[at].opacity).toBeCloseTo(1, 6);
    expect(seen[at - 2].scale).toBeLessThan(1);
  });

  it("with no motion, only crossfades, over at least 330 ms", () => {
    const c = new BubbleClock();
    c.show();
    const seen = frames(c, 500, 0);
    for (const e of seen) {
      expect(e.scale).toBe(1);
      expect(e.blurPx).toBe(0);
    }
    const full = seen.findIndex((e) => e.opacity >= 1);
    expect((full + 1) * FRAME).toBeGreaterThanOrEqual(CROSSFADE_MS);
    expect(seen[0].opacity).toBeLessThan(0.1);
  });

  it("at ambient motion, moves for 240 ms and fades in over 330", () => {
    const c = new BubbleClock();
    c.show();
    const seen = frames(c, 400, 0.6);
    const settled = seen.findIndex((e) => e.scale >= 1);
    expect((settled + 1) * FRAME).toBeGreaterThanOrEqual(240);
    expect((settled + 1) * FRAME).toBeLessThan(240 + FRAME + 1);
    const full = seen.findIndex((e) => e.opacity >= 1);
    expect((full + 1) * FRAME).toBeGreaterThanOrEqual(330);
    expect((full + 1) * FRAME).toBeLessThan(330 + FRAME + 1);
  });

  it("only ever grows while it materialises", () => {
    for (const m of [0, 0.6, 1]) {
      const c = new BubbleClock();
      c.show();
      const seen = frames(c, 600, m);
      for (let i = 1; i < seen.length; i++) {
        expect(seen[i].opacity).toBeGreaterThanOrEqual(seen[i - 1].opacity);
        expect(seen[i].scale).toBeGreaterThanOrEqual(seen[i - 1].scale);
        expect(seen[i].blurPx).toBeLessThanOrEqual(seen[i - 1].blurPx);
      }
    }
  });

  it("stays while the turn runs, holds once it ends, then fades away", () => {
    const c = new BubbleClock();
    c.show();
    frames(c, 60_000, 1);
    expect(c.tick(FRAME, false, 1).opacity, "a turn that runs a minute stays up").toBe(1);
    c.end(10);
    const held = until(c, 1, (e) => e.opacity < 1);
    expect(held).toBeGreaterThanOrEqual(HOLD_MS);
    expect(held).toBeLessThan(HOLD_MS + 3 * FRAME);
    const fade = until(c, 1, (e) => !e.visible);
    expect(fade).toBeGreaterThanOrEqual(FADE_MS - 2 * FRAME);
    expect(fade).toBeLessThan(FADE_MS + 2 * FRAME);
    expect(c.showing).toBe(false);
  });

  it("stands while it comes in, shows and holds; not while it fades, unless brought back", () => {
    const c = new BubbleClock();
    expect(c.standing, "hidden").toBe(false);
    c.show();
    expect(c.standing, "coming in").toBe(true);
    frames(c, 500, 1);
    expect(c.standing, "shown").toBe(true);
    c.end(0);
    frames(c, HOLD_MS - 2 * FRAME, 1);
    expect(c.standing, "holding").toBe(true);
    until(c, 1, (e) => e.opacity < 1);
    expect(c.standing, "fading").toBe(false);
    c.tick(FRAME, true, 1);
    expect(c.standing, "the cursor brings it back").toBe(true);
    c.tick(FRAME, false, 1);
    expect(c.standing, "and it fades again").toBe(false);
    until(c, 1, (e) => !e.visible);
    expect(c.standing, "gone").toBe(false);
    c.show();
    frames(c, 500, 1);
    c.end(0);
    frames(c, HOLD_MS + FRAME, 1);
    expect(c.standing, "a later fade starts on its own, whatever the last one was").toBe(false);
  });

  it("a fade begun after one the cursor brought back stands no frame longer", () => {
    const c = new BubbleClock();
    c.show();
    frames(c, 500, 1);
    c.end(0);
    until(c, 1, (e) => e.opacity < 1);
    c.tick(FRAME, true, 1);
    expect(c.standing, "brought back").toBe(true);
    // A new turn, while it was being brought back.
    c.show();
    frames(c, 500, 1);
    c.end(0);
    let at = -1;
    for (let i = 0; i < 1000 && at < 0; i++) {
      const e = c.tick(FRAME, false, 1);
      if (!c.standing) at = e.opacity;
    }
    expect(at, "it stops standing the frame its fade begins, still wholly up").toBe(1);
  });

  it("fades with opacity only", () => {
    const c = new BubbleClock();
    c.show();
    frames(c, 500, 1);
    c.end(0);
    frames(c, HOLD_MS, 1);
    for (const e of frames(c, FADE_MS - 2 * FRAME, 1)) {
      expect(e.scale).toBe(1);
      expect(e.blurPx).toBe(0);
    }
  });

  it("holds a long reply longer", () => {
    const c = new BubbleClock();
    c.show();
    frames(c, 500, 1);
    c.end(400);
    expect(until(c, 1, (e) => e.opacity < 1)).toBeGreaterThanOrEqual(holdMs(400));
  });

  it("holds as his words stay, a change counting at once", () => {
    const up = (least = 0) => {
      const c = new BubbleClock();
      c.show();
      frames(c, 500, 1);
      c.end(0, least);
      return c;
    };
    // Longer: three times Briefly's.
    const left = until(up(), 1, (e) => e.opacity < 1, false, 60_000, "longer");
    expect(left).toBeGreaterThanOrEqual(18_000 - FRAME);
    expect(left).toBeLessThan(18_000 + 3 * FRAME);
    // Until cleared: an hour, and still up, a reminder's too.
    for (const least of [0, 30_000]) {
      const c = up(least);
      for (let i = 0; i < 60; i++) expect(c.tick(60_000, false, 1, "untilCleared").opacity).toBe(1);
      expect(c.standing).toBe(true);
      expect(c.moving).toBe(false);
      // Briefly again: the hour is past its hold, so it fades now.
      expect(c.tick(FRAME, false, 1, "briefly").opacity).toBe(1);
      expect(c.standing, "fading at the next frame").toBe(false);
    }
    // Cleared: Never mind, or a new turn.
    const kept = up();
    kept.tick(600_000, false, 1, "untilCleared");
    kept.dismiss();
    expect(until(kept, 1, (e) => !e.visible, false, 60_000, "untilCleared")).toBeLessThan(FADE_MS + 2 * FRAME);
    const next = up();
    next.tick(600_000, false, 1, "untilCleared");
    next.show();
    frames(next, 500, 1);
    next.end(0);
    expect(until(next, 1, (e) => e.opacity < 1)).toBeLessThan(HOLD_MS + 3 * FRAME);
    // Longer chosen mid-hold lengthens the hold under way.
    const mid = up();
    frames(mid, HOLD_MS - 1000, 1);
    const rest = until(mid, 1, (e) => e.opacity < 1, false, 60_000, "longer");
    expect(rest).toBeGreaterThanOrEqual(18_000 - HOLD_MS + 1000 - 2 * FRAME);
  });

  it("an ended turn still materialises in full before its hold", () => {
    const c = new BubbleClock();
    c.show();
    c.end(0);
    const up = until(c, 1, (e) => e.opacity >= 1);
    expect(up).toBeGreaterThanOrEqual(MATERIALISE_MS - FRAME);
    expect(until(c, 1, (e) => e.opacity < 1)).toBeGreaterThanOrEqual(HOLD_MS);
  });

  it("holds while the cursor is over him, and comes back while it fades", () => {
    const c = new BubbleClock();
    c.show();
    frames(c, 500, 1);
    c.end(0);
    frames(c, HOLD_MS - 1000, 1);
    // Hovered for a minute: no time passes on the hold.
    for (const e of frames(c, 60_000, 1, true)) expect(e.opacity).toBe(1);
    // The second it had left, and no less.
    const left = until(c, 1, (e) => e.opacity < 1);
    expect(left).toBeGreaterThanOrEqual(1000 - FRAME);
    expect(left).toBeLessThan(1000 + 3 * FRAME);
    frames(c, 200, 1);
    const fading = c.tick(FRAME, false, 1).opacity;
    expect(fading).toBeLessThan(1);
    const back = frames(c, 600, 1, true);
    expect(back.at(-1)!.opacity).toBe(1);
    expect(back[0].opacity, "eased back, not snapped").toBeLessThan(1);
  });

  it("moves as it comes, goes or is brought back, and not while it stands", () => {
    const c = new BubbleClock();
    const until = (stop: () => boolean, hovered = false) => {
      for (let i = 0; i < 5000 && !stop(); i++) c.tick(10, hovered, 1);
      expect(stop()).toBe(true);
    };
    expect(c.moving).toBe(false);
    c.show();
    expect(c.moving, "coming in").toBe(true);
    until(() => !c.moving);
    expect(c.tick(10, false, 1).opacity).toBe(1);
    c.end(10);
    c.tick(10, false, 1);
    expect(c.moving, "holding").toBe(false);
    let opacity = 1;
    for (let i = 0; i < 5000 && !c.moving; i++) opacity = c.tick(10, false, 1).opacity;
    expect(opacity, "from before it has begun to fade").toBe(1);
    expect(c.moving).toBe(true);
    for (let i = 0; i < 10; i++) c.tick(10, false, 1);
    expect(c.tick(10, true, 1).opacity, "going").toBeLessThan(1);
    expect(c.moving, "on its way back").toBe(true);
    until(() => !c.moving, true);
    expect(c.tick(10, true, 1).opacity, "brought back").toBe(1);
    c.tick(10, false, 1);
    expect(c.moving, "going again").toBe(true);
    until(() => !c.moving);
    expect(c.showing).toBe(false);
  });

  it("stays up for a new turn asked while it shows, and comes back if it was fading", () => {
    const c = new BubbleClock();
    c.show();
    frames(c, 500, 1);
    c.end(0);
    frames(c, HOLD_MS + 200, 1);
    const fading = c.tick(FRAME, false, 1);
    expect(fading.opacity).toBeLessThan(1);
    c.show();
    const next = frames(c, 600, 1);
    expect(next[0].opacity).toBeGreaterThan(0.3);
    expect(next[0].scale, "no second materialise").toBe(1);
    expect(next.at(-1)!.opacity).toBe(1);
    frames(c, 60_000, 1);
    expect(c.tick(FRAME, false, 1).opacity, "held until the new turn ends").toBe(1);
  });

  /** Never mind (plan 22, R15): it fades now, from where it is, and the
   * cursor over him (where his menu was) doesn't bring it back. */
  it("fades at once when sent away, the cursor bringing it back no more", () => {
    for (const ended of [false, true]) {
      const c = new BubbleClock();
      c.show();
      frames(c, 500, 1);
      if (ended) c.end(400);
      c.dismiss();
      expect(c.standing, "not standing once sent away").toBe(false);
      expect(c.moving).toBe(true);
      const out = frames(c, FADE_MS + 3 * FRAME, 1, true);
      expect(out[0].opacity, "fading from the first frame, hovered").toBeLessThan(1);
      for (let i = 1; i < out.length; i++) expect(out[i].opacity).toBeLessThanOrEqual(out[i - 1].opacity);
      expect(c.showing, "gone within the fade").toBe(false);
      // The next bubble is like any other: the cursor holds it.
      c.show();
      frames(c, 500, 1);
      c.end(0);
      until(c, 1, (e) => e.opacity < 1);
      c.tick(FRAME, true, 1);
      expect(c.standing, "brought back").toBe(true);
    }
  });

  it("a new turn while it fades away is a bubble like any other", () => {
    const c = new BubbleClock();
    c.show();
    frames(c, 500, 1);
    c.dismiss();
    frames(c, FADE_MS / 3, 1);
    expect(c.showing, "still fading").toBe(true);
    c.show();
    expect(c.standing, "coming in again").toBe(true);
    frames(c, 500, 1);
    c.end(0);
    until(c, 1, (e) => e.opacity < 1);
    c.tick(FRAME, true, 1);
    expect(c.standing, "the cursor brings this one back").toBe(true);
  });

  it("sent away while it comes in, fades from where it was", () => {
    const c = new BubbleClock();
    c.show();
    const mid = frames(c, 100, 1).at(-1)!.opacity;
    c.dismiss();
    const next = c.tick(FRAME, false, 1).opacity;
    expect(next).toBeLessThan(mid);
    // Sent away while hidden: nothing to do, and a show after is a show.
    const h = new BubbleClock();
    h.dismiss();
    expect(h.showing).toBe(false);
    h.show();
    expect(h.standing).toBe(true);
    // Reset after a dismiss leaves no trace.
    c.reset();
    c.show();
    frames(c, 500, 1);
    c.end(0);
    until(c, 1, (e) => e.opacity < 1);
    c.tick(FRAME, true, 1);
    expect(c.standing).toBe(true);
  });

  it("reset hides it at once", () => {
    const c = new BubbleClock();
    c.show();
    frames(c, 500, 1);
    c.reset();
    expect(c.tick(FRAME, false, 1)).toEqual(HIDDEN);
  });

  it("takes a bad frame time as none", () => {
    const c = new BubbleClock();
    c.show();
    for (const dt of [Number.NaN, -50, Number.NEGATIVE_INFINITY]) expect(c.tick(dt, false, 1).opacity).toBe(0);
  });
});

describe("where the bubble sits", () => {
  const view = { width: 340, height: 640 };

  it("over his head: its tail GAP above the point, centred on it", () => {
    const at = layout({ x: 170, y: 200 }, view, 200);
    expect(at.fallback).toBe(false);
    expect(at.top).toBeNull();
    // The panel's bottom edge the tail's depth above the tip.
    expect(at.bottom).toBe(640 - (200 - GAP - TAIL_DEPTH));
    expect(at.left).toBe(70);
    expect(at.tailX).toBe(100);
    expect(at.maxHeight).toBe(200 - GAP - TAIL_DEPTH - EDGE);
    expect(at.maxWidth).toBe(Math.min(BUBBLE_MAX_WIDTH, view.width - 2 * EDGE));
  });

  it("kept inside both edges, its tail still pointing at him", () => {
    const left = layout({ x: 20, y: 200 }, view, 200);
    expect(left.left).toBe(EDGE);
    expect(left.tailX).toBe(16);
    const right = layout({ x: 330, y: 200 }, view, 200);
    expect(right.left).toBe(340 - EDGE - 200);
    expect(right.tailX).toBe(200 - 16);
    const narrow = layout({ x: 170, y: 200 }, view, 20);
    expect(narrow.tailX).toBe(10);
  });

  it("is never wider than 300, or than the window allows", () => {
    expect(layout({ x: 170, y: 200 }, view, 9999).maxWidth).toBe(300);
    const small = layout({ x: 60, y: 200 }, { width: 120, height: 640 }, 9999);
    expect(small.maxWidth).toBe(120 - 2 * EDGE);
    expect(small.left).toBe(EDGE);
    expect(layout({ x: 0, y: 200 }, { width: 10, height: 640 }, 50).maxWidth).toBe(0);
    // Its text larger, it is as much wider, still inside the window.
    expect(layout({ x: 400, y: 200 }, { width: 800, height: 640 }, 9999, 1.3).maxWidth).toBe(390);
    expect(layout({ x: 170, y: 200 }, view, 9999, 1.3).maxWidth).toBe(340 - 2 * EDGE);
  });

  it("falls back to the top of the window, over him, when there's no room over his head", () => {
    const low = layout({ x: 170, y: MIN_BAND + GAP + TAIL_DEPTH + EDGE - 1 }, view, 200);
    expect(low.fallback).toBe(true);
    expect(low.top).toBe(EDGE);
    expect(low.bottom).toBeNull();
    expect(low.maxHeight).toBe(Math.round(640 * FALLBACK_HEIGHT));
    expect(layout({ x: 170, y: MIN_BAND + GAP + TAIL_DEPTH + EDGE }, view, 200).fallback).toBe(false);
    // Larger text needs more room for as many lines.
    const over = GAP + TAIL_DEPTH + EDGE;
    expect(layout({ x: 170, y: MIN_BAND * 1.3 + over - 1 }, view, 200, 1.3).fallback).toBe(true);
    expect(layout({ x: 170, y: MIN_BAND * 1.3 + over }, view, 200, 1.3).fallback).toBe(false);
  });

  it("never sits below the window's bottom edge", () => {
    const deep = layout({ x: 170, y: 9000 }, view, 200);
    expect(deep.bottom).toBe(EDGE);
    expect(deep.maxHeight).toBe(640 - 2 * EDGE);
  });

  /** It points over his hair, however tall: never below the model's own
   * top. The tail in bubble.css reaches TAIL_DEPTH below the panel. */
  it("points over the top of the model, and draws its tail to that depth", () => {
    expect(anchorAbove(0.1)).toBe(HEAD_CLEARANCE_M);
    expect(anchorAbove(0.234)).toBeCloseTo(0.234 + CROWN_CLEARANCE_M, 9);
    expect(anchorAbove(Number.NaN)).toBe(HEAD_CLEARANCE_M);
    const css = readFileSync(fileURLToPath(new URL("./bubble.css", import.meta.url)), "utf8");
    const after = /\.bubble::after \{([^}]*)\}/.exec(css)![1];
    const size = Number(/width:\s*(\d+)px/.exec(after)![1]);
    const below = -Number(/bottom:\s*(-?\d+)px/.exec(after)![1]) - 1; // from the border's outer edge
    expect(after).toMatch(/rotate\(45deg\)/);
    // A square turned 45° reaches half its diagonal past its centre.
    expect(TAIL_DEPTH).toBeCloseTo(below - size / 2 + (size * Math.SQRT2) / 2, 0);
  });

  it("copes with a head it can't place", () => {
    const at = layout({ x: Number.NaN, y: Number.NaN }, view, Number.NaN);
    expect(at.fallback).toBe(true);
    expect(Number.isFinite(at.left)).toBe(true);
  });
});

describe("a link in the reply", () => {
  // test_widgets.py's test_a_link_shows_its_host, case for case.
  it("shows its words and its host, the host alone, or its words alone", () => {
    for (const [md, want] of [
      ["[BBC](https://www.bbc.co.uk/news)", "BBC (bbc.co.uk)"],
      ["[example.com](https://example.com/rain)", "example.com"],
      ["[](https://x.example/a)", "x.example"],
      ["[docs](/relative/path)", "docs"],
      ["[mail me](mailto:a@b.example)", "mail me"],
      ["[files](ftp://files.example/x)", "files"],
      ["[x](https://user:pw@evil.example/y)", "x (evil.example)"],
      ["[x](HTTPS://Up.Example:8080/p)", "x (Up.Example)"],
      ["[x](<https://a.example/b c>)", "x (a.example)"],
      ["[x](https://a.example \"Title\")", "x (a.example)"],
      ["[x]( https://a.example/b)", "x (a.example)"],
      ["![logo](https://a.example/l.png)", "logo"],
      ["[a](https://a.example) and [b](https://b.example)", "a (a.example) and b (b.example)"],
      ["[paypal.com](https://pal.com)", "paypal.com (pal.com)"],
      ["[Visit example.com.](https://example.com)", "Visit example.com."],
      ["[www.bbc.co.uk](https://www.bbc.co.uk)", "www.bbc.co.uk"],
      ["[EXAMPLE.COM](https://example.com)", "EXAMPLE.COM"],
      ["[example.com.evil](https://example.com)", "example.com.evil (example.com)"],
      ["[forecast](https://evil.example\\@weather.gov/)", "forecast (evil.example)"],
      ["[w](httpſ://example.com/x)", "w"],
    ] as const) {
      expect(plainText(md), md).toBe(want);
    }
  });

  it("shows its whole address for What he said, which opens it", () => {
    expect(plainText("See [the forecast](https://example.com/x).", "address")).toBe("See the forecast (https://example.com/x).");
    expect(plainText("[https://a.example/b](https://a.example/b)", "address")).toBe("https://a.example/b");
    expect(plainText("[https://a.example/b](https://a.example/b)")).toBe("https://a.example/b");
    expect(plainText('[x](<https://a.example/b> "T")', "address")).toBe("x (https://a.example/b)");
    expect(plainText("[](https://x.example/a)", "address")).toBe("https://x.example/a");
    expect(plainText("[docs](/rel) and ![logo](https://a.example/l.png)", "address")).toBe("docs and logo");
    expect(plainText("`[x](https://a.example)` stays code", "address")).toBe("[x](https://a.example) stays code");
    // Whole: bold's and italic's marks taken off after leave it be.
    expect(plainText("[docs](https://docs.python.org/3/ref.html#object.__init__) and __more__", "address")).toBe("docs (https://docs.python.org/3/ref.html#object.__init__) and more");
    expect(plainText("*see* [a](https://a.example/*x*) and `c`", "address")).toBe("see a (https://a.example/*x*) and c");
    expect(plainText("[__https://a.example/b__](https://a.example/b)", "address")).toBe("https://a.example/b (https://a.example/b)");
    // The words alone only when they are the address.
    expect(plainText("[https://a.example/b-c](https://a.example/b)", "address")).toBe("https://a.example/b-c (https://a.example/b)");
  });
});

describe("the reply as plain text", () => {
  it("takes Markdown's marks off and keeps the words, emoji and lines", () => {
    expect(plainText("**Good** evening, *sir*.")).toBe("Good evening, sir.");
    expect(plainText("__Very__ well.")).toBe("Very well.");
    expect(plainText("Run `ollama ps` now.")).toBe("Run ollama ps now.");
    expect(plainText("## Today\nRain, then sun ☀️")).toBe("Today\nRain, then sun ☀️");
    expect(plainText("See [the forecast](https://example.com/x).")).toBe("See the forecast (example.com).");
    expect(plainText("```python\nprint(1)\n```\nDone.")).toBe("print(1)\nDone.");
    expect(plainText("Line one\n\nLine two")).toBe("Line one\n\nLine two");
  });

  it("leaves what only looks like a mark", () => {
    expect(plainText("2 * 3 * 4")).toBe("2 * 3 * 4");
    expect(plainText("snake_case_name")).toBe("snake_case_name");
    expect(plainText("snake*case*name")).toBe("snake*case*name");
    expect(plainText("Try:\n```ollama ps```")).toBe("Try:\nollama ps");
    expect(plainText("Use ``a`b`` here")).toBe("Use a`b here");
    expect(plainText("Wrap it in triple backticks (```) to format it.")).toBe("Wrap it in triple backticks (```) to format it.");
    expect(plainText("x ```` y and ``foo```")).toBe("x ```` y and ``foo```");
    // A fence closes only on backticks alone, as many or more: the block
    // shows the fences inside it, as written.
    expect(plainText("````markdown\n```python\nprint(__name__)\n```\n````\nDone.")).toBe("```python\nprint(__name__)\n```\nDone.");
    expect(plainText("To open a block, write:\n````\n```python\n````\nThen **close** it.")).toBe("To open a block, write:\n```python\nThen close it.");
    expect(plainText("```python\n**x**\n```python\n**y**\n```\nDone.")).toBe("**x**\n```python\n**y**\nDone.");
    // A list item's fence: its marker stays.
    expect(plainText("1. ```bash\n   rm -f *.tmp\n   ```\n2. Then **restart** Fritz.")).toBe("1.\n   rm -f *.tmp\n2. Then restart Fritz.");
    expect(plainText("- ```bash\n  ollama ps\n  ```\n- And **that** is all.")).toBe("-\n  ollama ps\n- And that is all.");
    // Code's padding: a space each side, when both have one.
    expect(plainText("Wrap it like `` `this` ``, sir.")).toBe("Wrap it like `this`, sir.");
    expect(plainText("Type a backtick (`` ` ``) here.")).toBe("Type a backtick (`) here.");
    expect(plainText("Spaces: `  ` and ` a`.")).toBe("Spaces:    and  a.");
    // Code keeps every character: its marks are no marks.
    expect(plainText("Define `__init__` on the class.")).toBe("Define __init__ on the class.");
    expect(plainText("Delete the `*.tmp` files and the `*.log` files.")).toBe("Delete the *.tmp files and the *.log files.");
    expect(plainText("`**` raises and `**kwargs` gathers.")).toBe("** raises and **kwargs gathers.");
    expect(plainText("```python\ndef __init__(self):\n    **x\n```\nDone.")).toBe("def __init__(self):\n    **x\nDone.");
    expect(plainText("**see `x`** and [`y`](https://a.example)")).toBe("see x and y (a.example)");
    // A fence never closed is none: what follows is text.
    expect(plainText("Open\n```\n**not code**")).toBe("Open\nnot code");
    expect(plainText("1. Run this: ```bash\n   ollama ps\n   ```\n2. Then **restart** Fritz.")).toBe("1. Run this: ```bash\n   ollama ps\n2. Then restart Fritz.");
    expect(plainText("1. ```bash\n   ollama ps\n2. Then **restart** Fritz.")).toBe("1.\n   ollama ps\n2. Then restart Fritz.");
    // A ~~~ fence is a fence: a ``` in it is code.
    expect(plainText("To open one, type:\n~~~\n```python\n~~~\nThen **close** it.")).toBe("To open one, type:\n```python\nThen close it.");
    expect(plainText("To open a block, type:\n~~~\n```python\n~~~\nWrite your **code**, then close it with:\n~~~\n```\n~~~\nThat is **all**."))
      .toBe("To open a block, type:\n```python\nWrite your code, then close it with:\n```\nThat is all.");
    expect(plainText("~~~\n**not code**")).toBe("not code");
    // Only its own character closes a fence: no ~~~ closes, so it is none.
    expect(plainText("~~~\n**a**\n```\n```")).toBe("a");
    // A list item's fence ends with the item.
    expect(plainText("1. Run this: ```bash\n   ollama ps\n   ```\n2. Then **restart** Fritz:\n   ```bash\n   fritz restart\n   ```\n3. **Done**."))
      .toBe("1. Run this: ```bash\n   ollama ps\n2. Then restart Fritz:\n   fritz restart\n3. Done.");
    expect(plainText("1. ```bash\n   a **b**\n\n   **c**\n   ```\n2. **d**")).toBe("1.\n   a **b**\n\n   **c**\n2. d");
    // A link's words hold no "[", its address one level of brackets.
    expect(plainText("[a [b](https://x.example) c")).toBe("[a b (x.example) c");
    expect(plainText("[Mars](https://en.wikipedia.org/wiki/Mars_(planet)) is red")).toBe("Mars (en.wikipedia.org) is red");
    // A reply holding the private characters a code span waits behind
    // (none does) is taken as it comes, never with code put in their place.
    const [open, close] = [String.fromCharCode(0xe000), String.fromCharCode(0xe001)];
    expect(plainText(`a${open}0${close} \`b\``)).toBe(`a${open}0${close} b`);
    // JavaScript's white space, which the brain's port goes by: a BOM is
    // space; NEL and the separators U+001C-U+001F aren't.
    const [bom, nel, us] = [String.fromCharCode(0xfeff), String.fromCharCode(0x85), String.fromCharCode(0x1f)];
    expect(plainText(`**${bom}Note:** keep it`)).toBe(`**${bom}Note:** keep it`);
    expect(plainText(`__a${nel}__ b`)).toBe(`a${nel} b`);
    expect(plainText(`**done${us}** sir`)).toBe(`done${us} sir`);
    expect(plainText("#hashtag and C#")).toBe("#hashtag and C#");
    expect(plainText("a**b")).toBe("a**b");
    expect(plainText("**unclosed")).toBe("**unclosed");
  });

  it("counts characters as a reader does", () => {
    expect(charCount("abc")).toBe(3);
    expect(charCount("😀😀")).toBe(2);
    expect(charCount("")).toBe(0);
  });
});

// ── Its colours: AA on its own panel ────────────────────────────────────────

const CSS = readFileSync(fileURLToPath(new URL("./bubble.css", import.meta.url)), "utf8");
const VIEW_TS = readFileSync(fileURLToPath(new URL("./BubbleView.ts", import.meta.url)), "utf8");

describe("the bubble's colours", () => {
  it("are AA (4.5:1) on its opaque panel in every mood and theme", () => {
    for (const [name, selectors] of Object.entries(COMBOS)) {
      const panel = token("--surface-2", selectors);
      for (const text of ["--text-hi", "--text-mid"]) {
        const ratio = contrast(token(text, selectors), panel);
        expect(ratio, `${text} on ${name}`).toBeGreaterThanOrEqual(4.5);
      }
    }
  });

  it("has every size of its text follow Text size, and no other page's sheet does", () => {
    const at = (p: string) => readFileSync(fileURLToPath(new URL(p, import.meta.url)), "utf8");
    const sizes = [...at("./bubble.css").matchAll(/^\s*font(?:-size)?:(.*)$/gm)].map((m) => m[1]!);
    expect(sizes).toHaveLength(5);
    for (const s of sizes) expect(s).toMatch(/calc\(var\(--t-(body|xs)\) \* var\(--text-scale\)\)/);
    // The shell zooms those pages, and the cards are scaled whole.
    for (const p of ["../control/control.css", "../shared/fritz.css", "../shared/plate.css", "../prompt/prompt.css", "../tour/panel.css", "../said/said.css", "../wallpaper/widgets/widgets.css"]) {
      expect(at(p), p).not.toContain("--text-scale");
    }
    for (const [page, line] of [["./main.ts", "bubble.setText(textScale(t));"], ["./main.ts", 'document.getElementById("hint")!.style.setProperty("--text-scale", String(textScale(t)));'], ["../wallpaper/main.ts", "widgets.setText(textScale(t));"]] as const) {
      const src = at(page);
      expect(src.slice(src.indexOf("await watchTheme("), src.indexOf("await watchTheme(") + 700), page).toContain(line);
    }
  });

  it("never uses the dimmer text tokens, which fail there", () => {
    const lo = Math.min(...Object.values(COMBOS).map((s) => contrast(token("--text-lo", s), token("--surface-2", s))));
    expect(lo, "why --text-lo is kept out").toBeLessThan(4.5);
    const rules = CSS.replace(/\/\*[\s\S]*?\*\//g, "");
    expect(rules).not.toMatch(/--text-lo\b/);
    expect(rules).not.toMatch(/--text-dim\b/);
    expect(rules).toMatch(/background:\s*var\(--surface-2\)/);
  });

  /** Plan 22, R35: a still card, in Arrange alone, that he is dragged by. */
  it("have Arrange say what can be done, on a card like his bubble's, and out of the pointer's way", () => {
    const html = readFileSync(fileURLToPath(new URL("../../avatar.html", import.meta.url)), "utf8");
    const card = html.match(/<div id="hint" class="arrange-hint" aria-hidden="true">(.*)<\/div>/)?.[1] ?? "";
    const parts = [...card.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1]!);
    expect(parts).toEqual(["Drag to move", "corner to resize", "Esc to set him down"]);
    // A screen reader is told the same, as it begins.
    expect(ARRANGE_TOLD.toLowerCase()).toBe(`arranging fritz: ${parts.join(", ").toLowerCase()}.`);
    const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
    expect(main).toContain(`  if (next.mode === "arrange" && was?.mode !== "arrange") {
    lastBeat = 0; // beat at once
    void announce({ words: ARRANGE_TOLD, logged: false });
  }`);
    const rules = CSS.replace(/\/\*[\s\S]*?\*\//g, "");
    const hint = rules.match(/\n\.arrange-hint \{[^}]*\}/)?.[0] ?? "";
    for (const rule of [/display:\s*none/, /pointer-events:\s*none/, /background:\s*var\(--surface-2\)/, /color:\s*var\(--text-hi\)/]) expect(hint).toMatch(rule);
    expect(rules).toMatch(/body\.arranging \.arrange-hint \{\s*display:\s*block;\s*\}/);
    // Small, the last of them alone: the way out.
    expect(rules).toMatch(/@media \(max-width: 200px\) \{\s*\.arrange-hint span:not\(:last-child\) \{\s*display:\s*none;/);
  });

  it("give the signs the panel's own plate, a colour that passes on it, and no input", () => {
    const rules = CSS.replace(/\/\*[\s\S]*?\*\//g, "");
    const sign = rules.match(/\n\.sign \{[^}]*\}/)?.[0] ?? "";
    expect(sign).toMatch(/background:\s*var\(--surface-2\)/);
    expect(sign).toMatch(/color:\s*var\(--text-mid\)/);
    expect(sign).toMatch(/display:\s*none/);
    expect(sign).toMatch(/flex:\s*none/);
    const both = rules.match(/\.bubble-signs,\s*\.signs \{[^}]*\}/)?.[0] ?? "";
    expect(both).toMatch(/pointer-events:\s*none/);
    expect(both).toMatch(/display:\s*none/);
    // What signAt places by (SIGN_SIZE and SIGN_GAP).
    expect(rules).toMatch(/\n\.signs \.sign \{[^}]*width:\s*26px[^}]*height:\s*26px/);
    expect(rules).toMatch(/\}\s*\.signs \{[^}]*gap:\s*6px/);
    expect([SIGN_SIZE, SIGN_GAP]).toEqual([26, 6]);
  });

  it("draw the meter as DivoraVoice's, inside the panel's column, hidden until he listens", () => {
    const rules = CSS.replace(/\/\*[\s\S]*?\*\//g, "");
    expect(rules).toMatch(
      /\.hmeter-level \{[^}]*background: linear-gradient\(90deg, var\(--success\) 0%, var\(--success\) 60%, var\(--warning\) 82%, var\(--danger\) 100%\)/,
    );
    expect(rules).toMatch(/\.hmeter-peak \{[^}]*background: var\(--text-hi\);[^}]*box-shadow: var\(--meter-peak-glow\)/);
    expect(rules).toMatch(/\.hmeter \{[^}]*overflow: hidden/);
    expect(rules).toMatch(/\.bubble-meter \{[^}]*display: none/);
    // Never wider than its column, its border inside its width (his page has
    // no box-sizing reset, as DivoraVoice's has): his window may be narrow.
    expect(rules).toMatch(/\.bubble-meter \{[^}]*max-width: 100%/);
    expect(rules).toMatch(/\.bubble-meter \{[^}]*box-sizing: border-box/);
    expect(VIEW_TS).toMatch(/"hmeter bubble-meter", content\)/);
  });

  it("are set as text only, never as markup", () => {
    const code = VIEW_TS.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
    expect(code).not.toMatch(/innerHTML|outerHTML|insertAdjacentHTML|document\.write/);
    expect(code).toMatch(/textContent/);
  });

  /** One clipped column holds all it says, so nothing spills past the
   * panel; the top fade never takes more than a third of what shows. */
  it("keep everything it says inside the panel", () => {
    // Measured in the font it is drawn in, the first bubble too.
    const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8");
    expect(main).toContain("void document.fonts.load(getComputedStyle(bubble.element).font);");
    const rules = CSS.replace(/\/\*[\s\S]*?\*\//g, "");
    expect(rules).toMatch(/\.bubble-clip \{[^}]*overflow:\s*hidden/);
    expect(rules).toMatch(/\.bubble-clip \{[^}]*min-height:\s*0/);
    expect(rules).toMatch(/\.bubble-clip \{[^}]*justify-content:\s*flex-end/);
    expect(rules).toMatch(/\.bubble-content \{[^}]*flex:\s*none/);
    expect(rules).toMatch(/\.bubble-clip\.clipped \{[^}]*#000 min\(2\.2em, 33%\)/);
    // A reminder keeps its beginning, and fades at its foot.
    expect(rules).toMatch(/\.bubble-clip\.from-top \{[^}]*justify-content:\s*flex-start/);
    expect(rules).toMatch(/\.bubble-clip\.from-top\.clipped \{[^}]*linear-gradient\(to top, transparent 0, #000 min\(2\.2em, 33%\)\)/);
    expect(rules).toMatch(/\.bubble-clip\.from-top \.bubble-note \{[^}]*visibility:\s*hidden/);
    expect(rules).toMatch(/\.bubble-rest \{[^}]*flex:\s*none/);
    expect(VIEW_TS).toMatch(/"bubble-note bubble-rest", root\)/);
    expect(VIEW_TS).toMatch(/"bubble-content", clip\)/);
    for (const row of ["bubble-progress", "bubble-text", "bubble-apology", "bubble-note"]) {
      expect(VIEW_TS, row).toMatch(new RegExp(`"${row}", content\\)`));
    }
  });

  it("take no input", () => {
    expect(CSS).toMatch(/\.bubble \{[^}]*pointer-events:\s*none/);
    expect(VIEW_TS).not.toMatch(/tabIndex|tabindex|focus\(|addEventListener/);
  });
});
