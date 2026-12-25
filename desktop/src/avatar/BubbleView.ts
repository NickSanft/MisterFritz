/**
 * The speech bubble on the avatar's page: plain DOM, painted from the paced
 * loop's tick (bubble.css has no motion of its own).
 *
 * - Text is only ever written as text (`textContent`): the reply is the
 *   model's output, never trusted as markup.
 * - Everything it says sits in one clipped column, anchored at the bottom:
 *   when there is more than fits over his head, the oldest lines go off the
 *   top, inside the panel, and the newest (the apology, the note) stay. A
 *   reminder keeps its beginning instead, and its note is in a line under
 *   it that says where the rest is, unless that would leave hardly any of it.
 * - A style is written only when its value changed, and the text only when
 *   the turn's `revision` did; the bubble is measured only then (or when the
 *   window's width changes), so a held bubble costs the page nothing.
 * - It takes no input: `pointer-events: none`, nothing focusable, so Arrange
 *   drags through it and it never steals a click from the desktop.
 * - While push-to-talk is muted (Microphone off), the muted
 *   sign shows over his head the whole time: in the bubble's corner while
 *   it shows, else on its own where the bubble's tail would point. While he
 *   has been without his brain a while (adrift.ts), a struck-through link
 *   does the same; and while he is to be quiet (quiet.ts), a "zZ". Beside
 *   each other when more than one does.
 * - While he thinks and nothing of the reply has come, "…"; after
 *   `COUNT_AFTER_S`, a line that counts the seconds ("Considering… 7 s"),
 *   written again only when its second changes (plan 22, R17).
 * - What the brain heard you say (a spoken turn's `stt`) shows over the
 *   reply, in quotes, smaller (PR 10); so does what you typed, cut short
 *   (plan 22, R7).
 * - While he listens, DivoraVoice's level meter shows under *Listening…*:
 *   shown or hidden with the turn (so the bubble is measured as ever), its
 *   level and cap moved at every paint (meter.ts). The seconds left are
 *   counted beside it once they are few, and a line under it says when he
 *   hardly hears, or that Esc throws it away (hearing.ts), each written only
 *   as it changes.
 *
 * Lifted in part from DivoraVoiceMod (MIT, Copyright (c) 2026 Divora
 * Contributors) at 62ed6a5: the `muted` sigil's marks, in `mutedSigil`,
 * from src/components/Sigil.tsx; and `HMeter`'s three elements (a level and
 * a cap in a track), from src/components/Meters.tsx. See
 * desktop/LICENSES/DivoraVoiceMod.txt. The rest is Fritz's own.
 */
import { EDGE, GAP, layout, plainText, type Envelope } from "./bubble";
import type { Heard, Hears } from "./hearing";
import type { MeterView } from "./meter";
import { PICTURES_PLACE } from "./pictures";
import { isReminder, type TurnView } from "./state";

/** What the bubble shows, worked out from the turn (pure, for the tests). */
export interface BubbleText {
  /** What was asked, quoted: as the brain heard it, or as it was typed. */
  heard: string | null;
  progress: string | null;
  body: string;
  apology: string | null;
  note: string | null;
}

/** Shown while he thinks and nothing of the reply has come yet. */
export const THINKING = "…";

/** After this many seconds of thinking with nothing of the reply, the line
 * counts them. */
export const COUNT_AFTER_S = 3;

/** The thinking line once it counts. */
export const counting = (s: number): string => `Considering… ${s} s`;

/** The whole seconds the thinking line shows, `waitedMs` after the turn
 * began to wait (null: not known): only while it would say "…", for
 * COUNT_AFTER_S or more; else null, a bare "…". Pure. */
export function thinkingFor(v: TurnView, waitedMs: number | null): number | null {
  if (waitedMs === null || !Number.isFinite(waitedMs)) return null;
  if (v.ended || v.phase === "listening" || v.reply.trim() !== "") return null;
  const s = Math.floor(waitedMs / 1000);
  return s >= COUNT_AFTER_S ? s : null;
}

/** Under a reminder there is no room for all of; and at the end of an answer
 * a screen reader isn't told all of. */
export const THE_REST = "The rest is in What he said.";
/** That line shows only where it leaves this much for the words: three lines
 * at their first size (CSS pixels). */
export const WORDS_ROOM = 60;

/** That the note he left is where it can't be seen (plan 22, R28). */
export const BEHIND = "I've left a note on my desk card, behind your windows";

/** What his note says of a turn's pictures (plan 22, R33): that they came,
 * until the shell has said how many it kept in Pictures › Mister Fritz. */
export function picturesNote(pictures: number, kept: number | null): string {
  const n = pictures === 1 ? "1 picture" : `${pictures} pictures`;
  if (kept === null) return `${n} came with this`;
  if (kept >= pictures) return `${n}, kept in ${PICTURES_PLACE}`;
  if (kept > 0) return `${n}; ${kept} kept in ${PICTURES_PLACE}`;
  return `${n} came with this, but I couldn't keep ${pictures === 1 ? "it" : "them"}`;
}

/** Shown while push-to-talk is held and he listens. */
export const LISTENING = "Listening…";

/** That, once the seconds he can go on for are few. */
export const lasting = (s: number): string => `${LISTENING} ${s} s left`;

/** His note on a clip cut off at the longest he can take in: what was said
 * after isn't in it. */
export const FULL = "That's as much as I can take in at once";

/** His note on a clip the brain heard nothing in, when it was too quiet. */
export const TOO_QUIET: Record<Exclude<Heard, "well">, string> = {
  faint: "I could hardly hear you: try your microphone in Settings › Voice",
  nothing: "No sound reached me: try your microphone in Settings › Voice",
};

/** A turn that ended with nothing at all to show (the model said nothing):
 * a line of his own rather than an empty bubble. */
export const NOTHING_TO_SAY = "I find I have nothing whatsoever to say on the matter, sir. Do try again.";

/** The most of a typed question the bubble says back, which has room for a
 * few lines: enough to know it by. One he heard shows whole, as it may not
 * be what was said. */
export const ASKED_MAX = 80;

/** `text` in one line of at most `ASKED_MAX` characters, cut after a word
 * if one ends in its later half. Pure. */
export function askedShort(text: string): string {
  const all = [...text.trim().replace(/\s+/g, " ")];
  if (all.length <= ASKED_MAX) return all.join("");
  const cut = all.slice(0, ASKED_MAX - 1);
  const word = cut.lastIndexOf(" ");
  return `${cut.slice(0, word >= ASKED_MAX / 2 ? word : undefined).join("").trimEnd()}…`;
}

/** `count`: the seconds the thinking line counts (`thinkingFor`), if any.
 * `hears`: what he can say of what he hears, while he listens. */
export function bubbleText(v: TurnView, count: number | null = null, hears: Hears | null = null): BubbleText {
  const reply = plainText(v.reply);
  const notes: string[] = [];
  if (v.gathered + v.more > 1) notes.push(v.quieted ? "While I kept quiet" : "While you were away");
  if (v.late !== null) notes.push(`A reminder from ${v.late}`);
  if (v.more > 0) notes.push(`${v.more} more to come`);
  if (v.interrupted) notes.push("Interrupted");
  if (v.pictures > 0) notes.push(picturesNote(v.pictures, v.kept));
  if (v.behind) notes.push(BEHIND);
  let body = reply;
  if (reply.trim() === "") {
    if (listens(v)) body = hears === null || hears.left === null ? LISTENING : lasting(hears.left);
    else if (!v.ended) body = count === null ? THINKING : counting(count);
    else body = v.apology === null && notes.length === 0 ? NOTHING_TO_SAY : "";
  }
  // Of what was asked, not of his answer: it may still have been nothing.
  if (v.silent && v.clip !== null && v.clip.heard !== "well") notes.unshift(TOO_QUIET[v.clip.heard]);
  if (v.clip?.full) notes.unshift(FULL);
  if (listens(v) && hears !== null && hears.line !== null) notes.push(hears.line);
  const note = notes.length ? notes.join(" · ") : null;
  const asked = v.heard?.trim() || askedShort(v.asked ?? "");
  const heard = asked === "" ? null : `“${asked}”`;
  return { heard, progress: v.ended ? null : v.progress, body, apology: v.apology, note };
}

/** The signs over his head: none unless said. */
export interface Signs {
  /** Push-to-talk is muted. */
  muted?: boolean;
  /** He has been without his brain a while (adrift.ts). */
  adrift?: boolean;
  /** He is to be quiet (quiet.ts). */
  quiet?: boolean;
}

export interface Bubble {
  readonly element: HTMLElement;
  /** The signs shown on their own, while no bubble shows. */
  readonly signs: HTMLElement;
  /** Its text `scale` times larger than at first, from its next paint. */
  setText(scale: number): void;
  /** Whether all of the reminder `v` would show, over his head at `anchor` in
   * a window `view` big: laid out out of sight, so to be asked seldom. */
  fits(v: TurnView, anchor: { x: number; y: number }, view: { width: number; height: number }): boolean;
  /** Draw `v` as `env` says, over his head at `anchor`, in a window `view`
   * big (CSS pixels), with the `signs` that show, `meter` on the
   * meter while he listens (empty without it) and what he can say of it,
   * and the thinking line counting from `waitedMs` (how long the turn has
   * waited, if known). */
  paint(
    v: TurnView,
    env: Envelope,
    anchor: { x: number; y: number },
    view: { width: number; height: number },
    signs?: Signs,
    meter?: (MeterView & Partial<Hears>) | null,
    waitedMs?: number | null,
  ): void;
}

const SVG_NS = "http://www.w3.org/2000/svg";

/** A sigil of the set (src/divora/sigils/Sigil.tsx) built as DOM, as his
 * page has no Solid: `marks` in a group stroked as the set's are. */
function sigil(doc: Document, size: number, group: Record<string, string>, marks: [string, Record<string, string>][]): SVGSVGElement {
  const make = (tag: string, attrs: Record<string, string>): SVGElement => {
    const e = doc.createElementNS(SVG_NS, tag) as SVGElement;
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    return e;
  };
  const svg = make("svg", {
    width: String(size),
    height: String(size),
    viewBox: "0 0 24 24",
    class: "sigil",
    "aria-hidden": "true",
  }) as SVGSVGElement;
  const g = make("g", { fill: "none", stroke: "currentColor", "stroke-width": "1.5", "stroke-linecap": "round", ...group });
  for (const [tag, attrs] of marks) g.appendChild(make(tag, attrs));
  svg.appendChild(g);
  return svg;
}

/** DivoraVoice's `muted`, a circle struck through. Its marks are the
 * Sigil's own (mutedSign.test.tsx), as `unlinkedSigil`'s are. */
export const mutedSigil = (doc: Document, size: number): SVGSVGElement =>
  sigil(doc, size, {}, [
    ["circle", { cx: "12", cy: "12", r: "7" }],
    ["path", { d: "M7 7 L17 17" }],
  ]);

/** Fritz's own `unlinked`, a chain come apart and struck through. */
export const unlinkedSigil = (doc: Document, size: number): SVGSVGElement =>
  sigil(doc, size, { "stroke-linejoin": "round" }, [
    ["path", { d: "M11.31 16.57 L8.34 19.54 A2.75 2.75 0 0 1 4.46 15.66 L7.43 12.69" }],
    ["path", { d: "M12.69 7.43 L15.66 4.46 A2.75 2.75 0 0 1 19.54 8.34 L16.57 11.31" }],
    ["path", { d: "M7 7 L17 17" }],
  ]);

/** Fritz's own `quiet`, a small z and a great one. */
export const quietSigil = (doc: Document, size: number): SVGSVGElement =>
  sigil(doc, size, { "stroke-linejoin": "round" }, [
    ["path", { d: "M4.5 13.5 L10 13.5 L4.5 19.5 L10 19.5" }],
    ["path", { d: "M12.5 4.5 L19.5 4.5 L12.5 12.5 L19.5 12.5" }],
  ]);

/** The signs, in the order they stand: without his brain first, then the
 * microphone's, then his quiet's. */
const SIGNS: readonly (readonly [keyof Signs, (doc: Document, size: number) => SVGSVGElement])[] = [
  ["adrift", unlinkedSigil],
  ["muted", mutedSigil],
  ["quiet", quietSigil],
];

/** A sign on its own: its plate's side, and the room between two (CSS
 * pixels; bubble.css's `.signs`). */
export const SIGN_SIZE = 26;
export const SIGN_GAP = 6;

/** Where the signs stand on their own, `count` of them in a row: centred
 * over `anchor`, their bottom `GAP` above it, where the bubble's tail would
 * end, and `EDGE` inside the window, as the bubble keeps (pure, for the
 * tests). */
export function signAt(
  anchor: { x: number; y: number },
  view: { width: number; height: number },
  count = 1,
): { left: number; top: number } {
  const across = count * SIGN_SIZE + (count - 1) * SIGN_GAP;
  const ax = Number.isFinite(anchor.x) ? anchor.x : view.width / 2;
  const ay = Number.isFinite(anchor.y) ? anchor.y : 0;
  const within = (v: number, size: number, room: number) => Math.min(Math.max(v, EDGE), Math.max(EDGE, room - size - EDGE));
  return { left: within(ax - across / 2, across, view.width), top: within(ay - GAP - SIGN_SIZE, SIGN_SIZE, view.height) };
}

/** Whether the turn is his listening: the meter shows. */
const listens = (v: TurnView): boolean => v.phase === "listening" && !v.ended;
const clamp01 = (n: number): number => (Number.isFinite(n) ? Math.min(1, Math.max(0, n)) : 0);

const round = (v: number, places = 0): string => {
  const f = 10 ** places;
  return String(Math.round(v * f) / f);
};

export function createBubble(doc: Document, parent: HTMLElement = doc.body): Bubble {
  const el = (tag: string, cls: string, into: HTMLElement): HTMLElement => {
    const e = doc.createElement(tag);
    e.className = cls;
    into.appendChild(e);
    return e;
  };
  const root = el("div", "bubble", parent);
  const clip = el("div", "bubble-clip", root);
  const content = el("div", "bubble-content", clip);
  const heard = el("div", "bubble-heard", content);
  const progress = el("div", "bubble-progress", content);
  el("span", "orb", progress);
  const progressText = el("span", "bubble-progress-text", progress);
  const text = el("div", "bubble-text", content);
  const meter = el("div", "hmeter bubble-meter", content);
  const meterLevel = el("div", "hmeter-level", meter);
  const meterPeak = el("div", "hmeter-peak", meter);
  const apology = el("div", "bubble-apology", content);
  el("span", "orb warn", apology);
  const apologyText = el("span", "bubble-apology-text", apology);
  const note = el("div", "bubble-note", content);
  const rest = el("div", "bubble-note bubble-rest", root);
  /** The signs' row, each on its plate. */
  const plates = (into: HTMLElement, size: number): [keyof Signs, HTMLElement][] =>
    SIGNS.map(([name, drawn]) => {
      const plate = el("div", `sign sign-${name}`, into);
      plate.appendChild(drawn(doc, size));
      return [name, plate];
    });
  const corner = el("div", "bubble-signs", root);
  const cornerRow = plates(corner, 14);
  const signs = el("div", "signs", parent);
  const signsRow = plates(signs, 16);

  const written = new Map<string, string>();
  const style = (e: HTMLElement, name: string, prop: string, value: string): void => {
    const key = `${name}:${prop}`;
    if (written.get(key) === value) return;
    written.set(key, value);
    e.style.setProperty(prop, value);
  };
  const flags = new Map<string, boolean>();
  const toggle = (e: HTMLElement, name: string, cls: string, on: boolean): void => {
    const key = `${name}.${cls}`;
    if (flags.get(key) === on) return;
    flags.set(key, on);
    e.classList.toggle(cls, on);
  };
  /** A row shown as `display` with `value` in `span`, or hidden. */
  const row = (e: HTMLElement, name: string, display: string, span: HTMLElement, value: string | null): void => {
    style(e, name, "display", value === null || value === "" ? "none" : display);
    if (value !== null && span.textContent !== value) span.textContent = value;
  };

  let revision = -1;
  /** The seconds the thinking line last showed (null: none), and what he
   * last said of what he hears. */
  let counted: number | null = null;
  let heardLast: Hears = { left: null, line: null };
  let measuredFor = -1;
  let width = 0;
  let clipFor = "";
  /** The line under a cut reminder shows. */
  let under = false;
  /** How much larger its text is (Settings › Appearance › Text size). */
  let textSize = 1;
  style(root, "root", "display", "none");
  style(corner, "corner", "display", "none");
  style(rest, "rest", "display", "none");
  style(signs, "signs", "display", "none");
  /** Show the signs that are on in `e`, or none; how many are. */
  const showSigns = (e: HTMLElement, name: string, row: [keyof Signs, HTMLElement][], on: Signs): number => {
    let count = 0;
    for (const [sign, plate] of row) {
      const shown = on[sign] === true;
      style(plate, `${name}.${sign}`, "display", shown ? "flex" : "none");
      if (shown) count += 1;
    }
    style(e, name, "display", count > 0 ? "flex" : "none");
    return count;
  };

  /** Whether there is more than its room shows. */
  const over = (all: HTMLElement, shown: HTMLElement): boolean => all.offsetHeight > shown.clientHeight + 1;

  return {
    element: root,
    signs,
    fits(v, anchor, view) {
      const probe = root.cloneNode(true) as HTMLElement;
      const part = (cls: string) => probe.querySelector(`.${cls}`) as HTMLElement;
      const { body, note: under } = bubbleText(v);
      for (const cls of ["bubble-heard", "bubble-progress", "bubble-meter", "bubble-apology", "bubble-rest"]) part(cls).style.display = "none";
      for (const [cls, value] of [["bubble-text", body], ["bubble-note", under]] as const) {
        part(cls).style.display = value ? "block" : "none";
        part(cls).textContent = value;
      }
      const room = layout(anchor, view, Number.POSITIVE_INFINITY, textSize);
      Object.assign(probe.style, { display: "flex", visibility: "hidden", maxWidth: `${round(room.maxWidth)}px`, maxHeight: `${round(room.maxHeight)}px` });
      parent.appendChild(probe);
      const fit = !over(part("bubble-content"), part("bubble-clip"));
      probe.remove();
      return fit;
    },
    setText(scale) {
      if (scale === textSize) return;
      textSize = scale;
      style(root, "root", "--text-scale", String(scale));
      // Its width and what fits in it are measured anew.
      measuredFor = -1;
      clipFor = "";
    },
    paint(v, env, anchor, view, on = {}, meter_ = null, waitedMs = null) {
      if (!env.visible) {
        style(root, "root", "display", "none");
        const count = showSigns(signs, "signs", signsRow, on);
        if (count > 0) {
          const at = signAt(anchor, view, count);
          style(signs, "signs", "left", `${round(at.left)}px`);
          style(signs, "signs", "top", `${round(at.top)}px`);
        }
        return;
      }
      style(signs, "signs", "display", "none");
      showSigns(corner, "corner", cornerRow, on);
      style(root, "root", "display", "flex");
      const count = thinkingFor(v, waitedMs);
      const hears: Hears = { left: meter_?.left ?? null, line: meter_?.line ?? null };
      const fresh = v.revision !== revision || count !== counted || hears.left !== heardLast.left || hears.line !== heardLast.line;
      if (fresh) {
        revision = v.revision;
        counted = count;
        heardLast = hears;
        const t = bubbleText(v, count, hears);
        row(heard, "heard", "block", heard, t.heard);
        row(progress, "progress", "flex", progressText, t.progress);
        row(text, "text", "block", text, t.body);
        style(meter, "meter", "display", listens(v) ? "block" : "none");
        row(apology, "apology", "flex", apologyText, t.apology);
        row(note, "note", "block", note, t.note);
      }
      if (listens(v)) {
        const m = meter_ ?? { level: 0, peak: 0 };
        style(meterLevel, "meterLevel", "width", `${round(clamp01(m.level) * 100, 1)}%`);
        // DivoraVoice's cap shows above 2%.
        style(meterPeak, "meterPeak", "display", m.peak > 0.02 ? "block" : "none");
        style(meterPeak, "meterPeak", "left", `calc(${round(clamp01(m.peak) * 100, 1)}% - 1px)`);
      }
      // Its widest and tallest first, then its own width as laid out in that.
      const room = layout(anchor, view, Number.POSITIVE_INFINITY, textSize);
      style(root, "root", "max-width", `${round(room.maxWidth)}px`);
      style(root, "root", "max-height", `${round(room.maxHeight)}px`);
      if (fresh || measuredFor !== view.width) {
        measuredFor = view.width;
        // Without the line that was under the last.
        under = false;
        style(rest, "rest", "display", "none");
        width = root.offsetWidth;
      }
      let at = layout(anchor, view, width, textSize);
      // The oldest lines fade out at the top only when there are more than
      // fit: looked at again when the text (a revision, the thinking line's
      // count, or what he hears), the room or the width changes.
      const clipKey = `${revision}:${counted}:${heardLast.left}:${heardLast.line}:${round(at.maxHeight)}:${view.width}`;
      if (clipKey !== clipFor) {
        clipFor = clipKey;
        // The line under it takes some of its room: without it first.
        style(rest, "rest", "display", "none");
        const clipped = over(content, clip);
        const fromTop = clipped && isReminder(v.turnId);
        toggle(clip, "clip", "clipped", clipped);
        toggle(clip, "clip", "from-top", fromTop);
        const had = under;
        under = fromTop;
        if (fromTop) {
          row(rest, "rest", "block", rest, [bubbleText(v).note, THE_REST].filter((s) => s !== null).join(" · "));
          if (clip.clientHeight < WORDS_ROOM * textSize) {
            under = false;
            style(rest, "rest", "display", "none");
          }
        }
        // That line may be the widest there is.
        if (under || had) {
          width = root.offsetWidth;
          at = layout(anchor, view, width, textSize);
        }
      }
      toggle(root, "root", "no-tail", at.fallback);
      style(root, "root", "left", `${round(at.left)}px`);
      style(root, "root", "top", at.top === null ? "auto" : `${round(at.top)}px`);
      style(root, "root", "bottom", at.bottom === null ? "auto" : `${round(at.bottom)}px`);
      style(root, "root", "--tail-x", `${round(at.tailX)}px`);
      style(root, "root", "opacity", round(env.opacity, 3));
      style(root, "root", "transform", env.scale >= 1 ? "none" : `scale(${round(env.scale, 3)})`);
      style(root, "root", "filter", env.blurPx <= 0.05 ? "none" : `blur(${round(env.blurPx, 2)}px)`);
    },
  };
}
