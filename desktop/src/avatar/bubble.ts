/**
 * The speech bubble's arithmetic, kept pure: where it sits over his head,
 * how it appears, holds and goes (the shared motion spec), and the reply as
 * plain text. BubbleView.ts writes it into the page.
 *
 * The bubble's clock is moved only by the paced loop's tick, never by the
 * wall: parked, or with the display off, the loop stops, and so does the
 * bubble, so a reply that came while he was out of sight is still there to
 * read when he is back.
 */
import {
  FADE_MS, MATERIALISE_BLUR_FROM_PX, MATERIALISE_MS, MATERIALISE_SCALE_FROM, easeOutCubic, holdMs, opacityMs,
  smoothstep, transformMs,
} from "../shared/motion";
import type { WordsStay } from "../shared/settings";

/** The widest the bubble grows, in CSS pixels, its text at its first size. */
export const BUBBLE_MAX_WIDTH = 300;
/** Kept this far inside the window's edges. */
export const EDGE = 8;
/** Its tail's tip this far above the point over his head. */
export const GAP = 6;
/** How far the tail reaches below the panel (bubble.css: a 12-pixel square,
 * turned 45°, centred on the panel's bottom edge, reaches 8.5). */
export const TAIL_DEPTH = 8;
/** Below this much room over his head, its text at its first size, it sits
 * at the top of the window instead, over him. */
export const MIN_BAND = 64;
/** The point the bubble points at: this far above his head bone at least,
 * in metres, and never lower than CROWN_CLEARANCE_M over the top of the
 * model (his hair). */
export const HEAD_CLEARANCE_M = 0.2;
export const CROWN_CLEARANCE_M = 0.02;

/** How far over his head bone the bubble points, for a model whose crown
 * is `crownAboveHead` metres over it. */
export function anchorAbove(crownAboveHead: number): number {
  return Number.isFinite(crownAboveHead) ? Math.max(HEAD_CLEARANCE_M, crownAboveHead + CROWN_CLEARANCE_M) : HEAD_CLEARANCE_M;
}
/** The share of the window the bubble may take when it sits over him: most
 * of it, since only a small window has no room over his head. At Windows'
 * largest text (225%) his first window is 151 by 284 CSS pixels, where 0.4
 * showed the last 50 or so letters of an answer. */
export const FALLBACK_HEIGHT = 0.7;
/** The tail keeps this far from the bubble's corners. */
const TAIL_INSET = 16;

export interface BubbleLayout {
  left: number;
  /** One of `top` and `bottom` is set: `bottom` (from the window's bottom
   * edge) over his head, `top` when it falls back to the top of the window. */
  top: number | null;
  bottom: number | null;
  maxWidth: number;
  maxHeight: number;
  /** Where the tail is, across the bubble. */
  tailX: number;
  fallback: boolean;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

/** Where a bubble `measuredWidth` wide goes, in a window `view` big, for
 * his head at `anchor` (CSS pixels on the page), its text `text` times
 * larger than at first (Settings › Appearance › Text size). */
export function layout(
  anchor: { x: number; y: number },
  view: { width: number; height: number },
  measuredWidth: number,
  text = 1,
): BubbleLayout {
  const maxWidth = Math.max(0, Math.min(BUBBLE_MAX_WIDTH * text, view.width - 2 * EDGE));
  const width = clamp(Number.isFinite(measuredWidth) ? measuredWidth : maxWidth, 0, maxWidth);
  const ax = Number.isFinite(anchor.x) ? anchor.x : view.width / 2;
  const ay = Number.isFinite(anchor.y) ? anchor.y : 0;
  const left = clamp(ax - width / 2, EDGE, Math.max(EDGE, view.width - EDGE - width));
  const tailX = width < 2 * TAIL_INSET ? width / 2 : clamp(ax - left, TAIL_INSET, width - TAIL_INSET);
  // Its tail's tip GAP above the point over his head (the panel the tail's
  // depth above that), never below the window's bottom edge; it may grow up
  // to the top edge.
  const tip = Math.min(ay - GAP - TAIL_DEPTH, view.height - EDGE);
  const band = tip - EDGE;
  if (band < MIN_BAND * text) {
    return {
      left, top: EDGE, bottom: null, maxWidth,
      maxHeight: Math.max(0, Math.round(view.height * FALLBACK_HEIGHT)), tailX, fallback: true,
    };
  }
  return { left, top: null, bottom: view.height - tip, maxWidth, maxHeight: band, tailX, fallback: false };
}

/** What the bubble looks like this frame. */
export interface Envelope {
  visible: boolean;
  opacity: number;
  scale: number;
  blurPx: number;
}

export const HIDDEN: Envelope = Object.freeze({ visible: false, opacity: 0, scale: 1, blurPx: 0 });

type Stage = "hidden" | "in" | "shown" | "hold" | "out";

/**
 * The bubble's appearing, holding and going, advanced only by `tick`:
 * - `show()`: a turn began. It materialises (scale 0.6 to 1 and blur 8 px
 *   to none over 400 ms × motion; opacity over at least 330 ms), or, when
 *   already up, stays up for the new turn.
 * - `end(chars, least)`: the turn is over. Once fully in, it holds
 *   `holdMs(chars, stay, least)`, as his words stay when `tick` is given
 *   them (a change of the setting counts at once, for a bubble holding
 *   too); the hold paused while the cursor is over him; then it fades,
 *   opacity only. Kept until cleared, it holds until the next `show()` or
 *   `dismiss()`. The cursor coming back over him while
 *   it fades brings it back.
 * - `dismiss()`: Never mind (plan 22, R15). It fades now, from where it is,
 *   and the cursor over him (where his menu was) doesn't bring it back;
 *   the next `show()` is a bubble like any other.
 * - `reset()`: gone at once.
 */
export class BubbleClock {
  private stage: Stage = "hidden";
  /** Opacity's progress, 0 to 1 (eased when drawn). */
  private o = 0;
  /** The materialise's progress, 0 to 1. */
  private p = 0;
  private ended = false;
  /** The reply's length, and the least it holds, from `end`. */
  private chars = 0;
  private least = 0;
  private held = 0;
  /** Fading, and the cursor over him bringing it back. */
  private back = false;
  /** Sent away (`dismiss`): the cursor brings it back no more, until the
   * next `show()`. */
  private sent = false;

  get showing(): boolean {
    return this.stage !== "hidden";
  }

  /** Up and not going: coming in, shown, holding, or brought back by the
   * cursor while it fades. Not while it fades on its own, or once it has
   * gone: his face for the reply goes with it. */
  get standing(): boolean {
    return this.stage === "out" ? this.back : this.stage !== "hidden";
  }

  /** Coming in, going, or on its way back: not while it stands there, which
   * the cursor may have it do all night. */
  get moving(): boolean {
    return this.stage === "in" || (this.stage === "out" && !(this.back && this.o >= 1));
  }

  show(): void {
    this.ended = false;
    this.held = 0;
    this.sent = false;
    if (this.stage === "hidden") {
      this.o = 0;
      this.p = 0;
    }
    this.stage = "in";
  }

  end(chars: number, least = 0): void {
    this.ended = true;
    this.chars = chars;
    this.least = least;
    this.held = 0;
    if (this.stage === "shown") this.stage = "hold";
  }

  dismiss(): void {
    if (this.stage === "hidden") return;
    this.ended = true;
    this.sent = true;
    this.back = false;
    this.stage = "out";
  }

  reset(): void {
    this.stage = "hidden";
    this.o = 0;
    this.p = 0;
    this.ended = false;
    this.held = 0;
    this.back = false;
  }

  tick(dtMs: number, hovered: boolean, motion: number, stay: WordsStay = "briefly"): Envelope {
    const dt = Number.isFinite(dtMs) ? Math.max(0, dtMs) : 0;
    switch (this.stage) {
      case "hidden":
        return HIDDEN;
      case "in": {
        const moveMs = transformMs(MATERIALISE_MS, motion);
        this.o = Math.min(1, this.o + dt / opacityMs(MATERIALISE_MS, motion));
        this.p = moveMs === 0 ? 1 : Math.min(1, this.p + dt / moveMs);
        if (this.o >= 1 && this.p >= 1) this.stage = this.ended ? "hold" : "shown";
        break;
      }
      case "shown":
        break;
      case "hold":
        if (!hovered) this.held += dt;
        if (this.held >= holdMs(this.chars, stay, this.least)) {
          this.stage = "out";
          this.back = false;
        }
        break;
      case "out":
        this.back = hovered && !this.sent;
        this.o = this.back
          ? Math.min(1, this.o + dt / opacityMs(MATERIALISE_MS, motion))
          : Math.max(0, this.o - dt / opacityMs(FADE_MS, motion));
        if (this.o <= 0) {
          this.reset();
          return HIDDEN;
        }
        break;
    }
    const e = easeOutCubic(this.p);
    return {
      visible: true,
      opacity: smoothstep(this.o),
      scale: MATERIALISE_SCALE_FROM + (1 - MATERIALISE_SCALE_FROM) * e,
      blurPx: MATERIALISE_BLUR_FROM_PX * (1 - e),
    };
  }
}

/** A code fence's opening line: three backticks or tildes or more and a
 * language (a backtick fence's holding no backtick), nothing after; after
 * a list item's marker, if any ("1. ```bash"). */
const OPENER = /^([ \t]*(?:(?:[-*+]|[0-9]+[.)])[ \t]+)?)(`{3,}|~{3,})([^\n]*)$/;
/** A fence's closing line: its character alone (CommonMark closes a fence
 * only so, with as many as opened it or more). */
const CLOSER = /^[ \t]*(`{3,}|~{3,})[ \t\r]*$/;
/** A line of nothing but white space, which a list item's code goes on
 * through. */
const BLANK = /^[ \t\r]*$/;
/** Code: a run of backticks closed by a run of the same length, neither
 * run touching another backtick (a lone "```" in a sentence is no code). */
const CODE = /(?<!`)(`+)(?!`)([^\n]+?)(?<!`)\1(?!`)/g;
/** Where a code span waits while the marks around it are taken off: its
 * number between two characters of Unicode's private use area, which no
 * reply holds. */
const OPEN = String.fromCharCode(0xe000);
const CLOSE = String.fromCharCode(0xe001);
const KEPT = new RegExp(`${OPEN}(\\d+)${CLOSE}`, "g");

/** How a link shows: its words and the address's host, "the forecast
 * (example.com)", as the bubble has room for; or its words and the whole
 * address, for What he said, which opens it. */
export type Links = "host" | "address";

/** A link: an image's mark, its words (no "["), and its address, which
 * holds one level of brackets ("Mars_(planet)") and no more, so each "["
 * and "(" is tried once, not to the line's end. */
const LINK = /(!?)\[([^[\]\n]*)\]\(((?:[^()\n]|\([^()\n]*\))*)\)/g;
/** An http or https address's start (perhaps in <>, after spaces), its
 * user name and password passed over, and its host, which a backslash ends
 * as a browser reads it ("evil.example\@weather.gov" is evil.example's); the
 * rest of it, to a space or a ">", for the whole. */
const HOST = /^[ \t]*<?https?:\/\/(?:[^\/?#@<> \t\n\r\f\v\\]*@)?([^\/?#:<> \t\n\r\f\v\\]+)/i;
const ADDRESS = /^[ \t]*<?(https?:\/\/[^<> \t\n\r\f\v]+)/i;
/** A run of a host's letters, digits, dots and hyphens in a link's words. */
const NAME = /[A-Za-z0-9.-]+/g;

const asciiLower = (s: string): string => s.replace(/[A-Z]/g, (c) => c.toLowerCase());

/** Whether `words` name `host` whole: one of their runs of letters, digits,
 * dots and hyphens is it, the run's last dots off, ASCII's case aside
 * ("Visit example.com." does; "paypal.com" doesn't name pal.com). */
function names(words: string, host: string): boolean {
  const h = asciiLower(host);
  return (words.match(NAME) ?? []).some((run) => asciiLower(run.replace(/\.+$/, "")) === h);
}

/** A link's words as the bubble shows them: an image's words alone; a
 * link's, then its host in brackets ("www." off), unless the words name it
 * already; the host alone for a link with no words. An address that isn't
 * http or https with a host leaves the words alone. The brain's
 * widgets._link is this, rule for rule. With `links` "address", the whole
 * address in place of the host, unless the words are it, set aside by
 * `keep` so the marks taken off after (bold's "__", italic's "*") leave it
 * whole. */
function linked(bang: string, words: string, address: string, links: Links, keep: (s: string) => string): string {
  if (bang) return words;
  const host = HOST.exec(address)?.[1];
  if (!host) return words;
  if (links === "address") {
    const url = ADDRESS.exec(address)![1]!;
    if (words === url) return keep(url);
    return words === "" ? keep(url) : `${words} (${keep(url)})`;
  }
  const shown = host.startsWith("www.") && host.length > 4 ? host.slice(4) : host;
  if (words === "") return shown;
  return names(words, shown) || names(words, host) ? words : `${words} (${shown})`;
}

/** The marks of a line outside a fence, other than code; `keep` sets aside
 * what they must leave alone. */
function unmark(line: string, links: Links, keep: (s: string) => string = (s) => s): string {
  return line
    .replace(/^[ \t]{0,3}#{1,6}[ \t]+/, "")
    .replace(LINK, (_all, bang: string, words: string, address: string) => linked(bang, words, address, links, keep))
    .replace(/\*\*(?=\S)([^*\n]*?\S)\*\*/g, "$1")
    .replace(/__(?=\S)([^_\n]*?\S)__/g, "$1")
    .replace(/(^|[^*\w])\*(?=\S)([^*\n]*?\S)\*(?![*\w])/g, "$1$2");
}

/** A code span's words: a space taken off each end when both ends have
 * one and it isn't all spaces, as Markdown writes code that begins or ends
 * with a backtick (`` `x` ``). */
function codeOf(code: string): string {
  return code.length >= 2 && code.startsWith(" ") && code.endsWith(" ") && /[^ ]/.test(code) ? code.slice(1, -1) : code;
}

/** A line outside a fence as text: its code spans set aside first, so
 * what is in them ("`__init__`", "`*.tmp`") keeps every character, then
 * the other marks taken off, then the code put back without its
 * backticks. A line holding the private characters itself (none does)
 * has its marks taken off around the code instead. */
function plainLine(line: string, links: Links): string {
  const code = (_all: string, _run: string, c: string): string => codeOf(c);
  if (line.includes(OPEN) || line.includes(CLOSE)) return unmark(line, links).replace(CODE, code);
  const kept: string[] = [];
  const back = (s: string): string => s.replace(KEPT, (_all, i: string) => kept[Number(i)] ?? "");
  const keep = (s: string): string => `${OPEN}${kept.push(back(s)) - 1}${CLOSE}`;
  const set = line.replace(CODE, (_all, _run: string, c: string) => keep(codeOf(c)));
  return back(unmark(set, links, keep));
}

/**
 * The reply as the bubble shows it: Markdown's marks taken off (bold,
 * italic, headings, code's backticks, code fences' own lines; a link shows
 * its words and its host, or its whole address as `links` says), the
 * words, emoji and line breaks kept, and code (in a fenced block, of
 * backticks or tildes, or in backticks) as it was written. A fence closes
 * as CommonMark closes one, so a block may show fences of its own; an
 * indented fence is a list item's, and ends with the item (a line indented
 * less); an opener after a list item's marker keeps the marker. A fence
 * that is never closed is none: its line goes and what follows is read as
 * text. Indented code (four spaces) isn't read as code here. The text is
 * only ever set as text, never as markup. The brain's widgets.plain is this, rule for rule, for his
 * desk's card.
 */
export function plainText(s: string, links: Links = "host"): string {
  const lines = s.split("\n");
  // The most backticks, and the most tildes, of any closing line from each
  // line on: a fence opens only where a line will close it.
  const ticks = new Array<number>(lines.length + 1).fill(0);
  const tildes = new Array<number>(lines.length + 1).fill(0);
  for (let i = lines.length - 1; i >= 0; i--) {
    const run = CLOSER.exec(lines[i]!)?.[1] ?? "";
    ticks[i] = Math.max(ticks[i + 1]!, run.startsWith("`") ? run.length : 0);
    tildes[i] = Math.max(tildes[i + 1]!, run.startsWith("~") ? run.length : 0);
  }
  // The open fence: its character, its length, and the column it opened
  // at. Indented, it is a list item's, and a line indented less (the next
  // item) ends the item and the fence with it.
  let fence: { mark: string; length: number; column: number } | null = null;
  const out: string[] = [];
  lines.forEach((line, i) => {
    if (fence) {
      const run = CLOSER.exec(line)?.[1];
      if (run && run[0] === fence.mark && run.length >= fence.length) {
        fence = null;
        return;
      }
      if (fence.column === 0 || BLANK.test(line) || /^[ \t]*/.exec(line)![0].length >= fence.column) {
        out.push(line);
        return;
      }
      fence = null;
    }
    const open = OPENER.exec(line);
    if (open && !(open[2]![0] === "`" && open[3]!.includes("`"))) {
      const run = open[2]!;
      if ((run[0] === "`" ? ticks : tildes)[i + 1]! >= run.length) {
        fence = { mark: run[0]!, length: run.length, column: open[1]!.length };
      }
      // A list item's marker stays; the fence's line goes.
      const marker = open[1]!.trimEnd();
      if (marker.trim()) out.push(marker);
      return;
    }
    out.push(plainLine(line, links));
  });
  return out.join("\n");
}

/** Characters as a reader counts them (code points, so an emoji is one). */
export function charCount(s: string): number {
  return [...s].length;
}
