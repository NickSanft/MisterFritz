// @vitest-environment jsdom
/**
 * The bubble in a page: what it shows of a turn, written as text only, and
 * written (and measured) only when something changed.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { EDGE, GAP, HIDDEN, layout, type Envelope } from "./bubble";
import {
  ASKED_MAX, askedShort,
  COUNT_AFTER_S, FULL, LISTENING, NOTHING_TO_SAY, TOO_QUIET, lasting, SIGN_GAP, SIGN_SIZE, THINKING, bubbleText, counting, createBubble, picturesNote, signAt, THE_REST, thinkingFor,
} from "./BubbleView";
import { INITIAL, type TurnView } from "./state";

const SHOWN: Envelope = { visible: true, opacity: 1, scale: 1, blurPx: 0 };
const VIEW = { width: 340, height: 640 };
const HEAD = { x: 170, y: 200 };
const turn = (more: Partial<TurnView> = {}): TurnView => ({
  ...INITIAL, turnId: "t1", phase: "thinking", ended: false, revision: 1, ...more,
});

let widthReads = 0;
beforeEach(() => {
  document.body.innerHTML = "";
  widthReads = 0;
  // jsdom lays nothing out: a bubble is 200 px wide, and its text fits.
  vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockImplementation(function (this: HTMLElement) {
    if (this.classList.contains("bubble")) widthReads++;
    return 200;
  });
});
afterEach(() => vi.restoreAllMocks());

function mount() {
  const b = createBubble(document);
  const q = (sel: string) => b.element.querySelector(sel) as HTMLElement;
  return { b, root: b.element, q };
}

describe("what the bubble shows of a turn", () => {
  it("says he is listening while push-to-talk is held", () => {
    expect(bubbleText({ ...INITIAL, turnId: "ptt-1", phase: "listening", ended: false }).body).toBe(LISTENING);
    expect(bubbleText({ ...INITIAL, turnId: "ptt-1", phase: "transcribing", ended: false }).body).toBe(THINKING);
  });

  it("what the brain heard, in quotes, over the reply", () => {
    expect(bubbleText(turn()).heard).toBeNull();
    expect(bubbleText(turn({ heard: "  what time is it " })).heard).toBe("“what time is it”");
    expect(bubbleText(turn({ heard: "   " })).heard).toBeNull();
    expect(bubbleText(turn({ heard: "x", ended: true, reply: "Half past nine." })).heard).toBe("“x”");
    const { b, q } = mount();
    b.paint(turn({ heard: "what time is it", revision: 2 }), SHOWN, HEAD, VIEW);
    const heard = q(".bubble-heard");
    expect(heard.style.display).toBe("block");
    expect(heard.textContent).toBe("“what time is it”");
    expect(heard.nextElementSibling?.className, "first, over the rest").toBe("bubble-progress");
    b.paint(turn({ heard: null, revision: 3 }), SHOWN, HEAD, VIEW);
    expect(heard.style.display).toBe("none");
  });

  it("what was typed, said back the same way, cut short (plan 22, R7)", () => {
    expect(bubbleText(turn({ asked: "What time\n is it?  " })).heard).toBe("“What time is it?”");
    expect(bubbleText(turn({ asked: "What time is it?", ended: true, reply: "Half past nine." })).heard).toBe("“What time is it?”");
    expect(bubbleText(turn({ asked: " \n " })).heard).toBeNull();
    // What he heard is said as he heard it, whole.
    const long = "word ".repeat(40).trim();
    expect(bubbleText(turn({ asked: "typed", heard: long })).heard).toBe(`“${long}”`);
    expect(bubbleText(turn({ asked: long })).heard).toBe(`“${askedShort(long)}”`);
  });

  it("cuts a long question after a word, or through one too long to end", () => {
    expect(askedShort("x".repeat(ASKED_MAX))).toBe("x".repeat(ASKED_MAX));
    expect(askedShort("x".repeat(ASKED_MAX + 1))).toBe(`${"x".repeat(ASKED_MAX - 1)}…`);
    expect(askedShort("word ".repeat(40))).toBe(`${"word ".repeat(15).trim()}…`);
    // A space in its first half alone would leave too little of it.
    expect(askedShort(`Look at ${"x".repeat(100)}`)).toBe(`Look at ${"x".repeat(ASKED_MAX - 9)}…`);
    // By the character, never half of one.
    expect(askedShort("🎩".repeat(ASKED_MAX + 5))).toBe(`${"🎩".repeat(ASKED_MAX - 1)}…`);
  });

  it("an ellipsis while he thinks, the reply as it comes", () => {
    expect(bubbleText(turn()).body).toBe(THINKING);
    expect(bubbleText(turn({ reply: "**Good** evening" })).body).toBe("Good evening");
  });

  /** Never an empty bubble: a turn that ended with nothing to show says so
   * in his words; one with an apology or a note shows those alone. */
  it("a line of his own for a reply with nothing in it", () => {
    expect(bubbleText(turn({ ended: true })).body).toBe(NOTHING_TO_SAY);
    expect(bubbleText(turn({ ended: true, reply: "```\n```" })).body).toBe(NOTHING_TO_SAY);
    expect(bubbleText(turn({ ended: true, reply: "  \n " })).body).toBe(NOTHING_TO_SAY);
    expect(bubbleText(turn({ ended: true, apology: "Forgive me, sir." })).body).toBe("");
    expect(bubbleText(turn({ ended: true, interrupted: true })).body).toBe("");
    expect(bubbleText(turn({ ended: true, pictures: 1 })).body).toBe("");
    expect(bubbleText(turn({ ended: false, reply: " " })).body).toBe(THINKING);
  });

  it("the progress while the turn runs; the apology; a note for what it can't show", () => {
    expect(bubbleText(turn({ progress: "🌐 Looking" })).progress).toBe("🌐 Looking");
    expect(bubbleText(turn({ progress: "🌐 Looking", ended: true })).progress).toBeNull();
    expect(bubbleText(turn({ apology: "Forgive me, sir." })).apology).toBe("Forgive me, sir.");
    expect(bubbleText(turn()).note).toBeNull();
    expect(bubbleText(turn({ interrupted: true })).note).toBe("Interrupted");
    const reminder = { turnId: "reminder-1", ended: true, reply: "Time for tea, sir." };
    expect(bubbleText(turn(reminder))).toEqual({ heard: null, progress: null, body: "Time for tea, sir.", apology: null, note: null });
    expect(bubbleText(turn({ ...reminder, late: "3:00 PM" })).note).toBe("A reminder from 3:00 PM");
    // Plan 22, R13: gathered, they say so; one alone doesn't.
    expect(bubbleText(turn({ ...reminder, gathered: 3 })).note).toBe("While you were away");
    expect(bubbleText(turn({ ...reminder, gathered: 1 })).note).toBeNull();
    // Plan 22, R16: those that waited for his quiet to end.
    expect(bubbleText(turn({ ...reminder, gathered: 3, quieted: true })).note).toBe("While I kept quiet");
    expect(bubbleText(turn({ ...reminder, gathered: 1, quieted: true })).note).toBeNull();
    // Those there was no room for are to come, of one alone too (no. 36).
    expect(bubbleText(turn({ ...reminder, gathered: 3, more: 2 })).note).toBe("While you were away · 2 more to come");
    expect(bubbleText(turn({ ...reminder, gathered: 1, more: 1, late: "3:00 PM", quieted: true })).note).toBe("While I kept quiet · A reminder from 3:00 PM · 1 more to come");
    // Plan 22, R28: where the note he left is, when it can't be seen.
    expect(bubbleText(turn({ reply: "Noted, sir.", behind: true }))).toMatchObject({
      body: "Noted, sir.", note: "I've left a note on my desk card, behind your windows",
    });
    expect(bubbleText(turn({ behind: true, interrupted: true })).note).toBe("Interrupted · I've left a note on my desk card, behind your windows");
    // Plan 22, R33: that they came, then where they were kept.
    expect(bubbleText(turn({ pictures: 1 })).note).toBe("1 picture came with this");
    expect(bubbleText(turn({ pictures: 1, kept: 1 })).note).toBe("1 picture, kept in Pictures › Mister Fritz");
    expect(bubbleText(turn({ pictures: 3, interrupted: true, kept: 3 })).note).toBe("Interrupted · 3 pictures, kept in Pictures › Mister Fritz");
  });

  it("says how many of his pictures were kept, and where", () => {
    expect(picturesNote(1, null)).toBe("1 picture came with this");
    expect(picturesNote(2, null)).toBe("2 pictures came with this");
    expect(picturesNote(2, 2)).toBe("2 pictures, kept in Pictures › Mister Fritz");
    expect(picturesNote(3, 1)).toBe("3 pictures; 1 kept in Pictures › Mister Fritz");
    expect(picturesNote(1, 0)).toBe("1 picture came with this, but I couldn't keep it");
    expect(picturesNote(4, 0)).toBe("4 pictures came with this, but I couldn't keep them");
  });
});

describe("the bubble in the page", () => {
  it("is hidden until its envelope says otherwise, and takes no input", () => {
    const { root } = mount();
    expect(root.parentElement).toBe(document.body);
    expect(root.style.display).toBe("none");
    expect(root.querySelector("input, button, [tabindex], a")).toBeNull();
  });

  it("writes the turn as text, never markup", () => {
    const { b, root, q } = mount();
    b.paint(turn({ reply: '<img src=x onerror="alert(1)"> <b>hi</b>', progress: "<i>p</i>" }), SHOWN, HEAD, VIEW);
    expect(root.style.display).toBe("flex");
    expect(q(".bubble-text").textContent).toBe('<img src=x onerror="alert(1)"> <b>hi</b>');
    expect(root.querySelector("img, b, i")).toBeNull();
    expect(q(".bubble-progress").style.display).toBe("flex");
    expect(q(".bubble-progress-text").textContent).toBe("<i>p</i>");
    expect(q(".bubble-apology").style.display).toBe("none");
    expect(q(".bubble-note").style.display).toBe("none");
  });

  it("shows the apology and the note when there are some, and hides an empty reply", () => {
    const { b, q } = mount();
    b.paint(turn({ ended: true, apology: "I lost my connection, sir.", interrupted: true }), SHOWN, HEAD, VIEW);
    expect(q(".bubble-text").style.display).toBe("none");
    // All of it in the one clipped column, inside the panel.
    expect(q(".bubble-clip .bubble-content .bubble-apology")).not.toBeNull();
    expect(q(".bubble-clip .bubble-content .bubble-note")).not.toBeNull();
    expect(q(".bubble-apology").style.display).toBe("flex");
    expect(q(".bubble-apology-text").textContent).toBe("I lost my connection, sir.");
    expect(q(".bubble-note").style.display).toBe("block");
    expect(q(".bubble-note").textContent).toBe("Interrupted");
  });

  it("sits over his head and draws its envelope", () => {
    const { b, root } = mount();
    b.paint(turn({ reply: "Hi" }), { visible: true, opacity: 0.5, scale: 0.8, blurPx: 3.2 }, HEAD, VIEW);
    expect(root.style.left).toBe("70px");
    expect(root.style.bottom).toBe(`${640 - 186}px`);
    expect(root.style.top).toBe("auto");
    expect(root.style.maxWidth).toBe("300px");
    expect(root.style.maxHeight).toBe("178px");
    expect(root.style.getPropertyValue("--tail-x")).toBe("100px");
    expect(root.style.opacity).toBe("0.5");
    expect(root.style.transform).toBe("scale(0.8)");
    expect(root.style.filter).toBe("blur(3.2px)");
    expect(root.classList.contains("no-tail")).toBe(false);
    b.paint(turn({ reply: "Hi" }), SHOWN, HEAD, VIEW);
    expect(root.style.transform).toBe("none");
    expect(root.style.filter).toBe("none");
  });

  it("over him at the top of the window, with no tail, when there's no room over his head", () => {
    const { b, root } = mount();
    b.paint(turn(), SHOWN, { x: 170, y: 40 }, VIEW);
    expect(root.style.top).toBe("8px");
    expect(root.style.bottom).toBe("auto");
    expect(root.classList.contains("no-tail")).toBe(true);
  });

  it("writes nothing when nothing changed, and measures only a new revision", () => {
    const { b, root } = mount();
    const v = turn({ reply: "Good evening" });
    b.paint(v, SHOWN, HEAD, VIEW);
    expect(widthReads).toBe(1);
    const writes = vi.spyOn(root.style, "setProperty");
    for (let i = 0; i < 30; i++) b.paint(v, SHOWN, HEAD, VIEW);
    expect(writes).not.toHaveBeenCalled();
    expect(widthReads).toBe(1);
    // A new revision is written and measured once.
    const text = root.querySelector(".bubble-text")!;
    b.paint({ ...v, reply: "Good evening, sir.", revision: 2 }, SHOWN, HEAD, VIEW);
    expect(text.textContent).toBe("Good evening, sir.");
    expect(widthReads).toBe(2);
    // A reply changed without a revision isn't looked at.
    b.paint({ ...v, reply: "something else", revision: 2 }, SHOWN, HEAD, VIEW);
    expect(text.textContent).toBe("Good evening, sir.");
    // He moved: only where it sits is written.
    writes.mockClear();
    b.paint({ ...v, revision: 2 }, SHOWN, { x: 171, y: 201 }, VIEW);
    expect(writes.mock.calls.map((c) => c[0]).sort()).toEqual(["bottom", "left", "max-height"]);
  });

  it("is measured again, and its clipping looked at again, when the window's width changes", () => {
    const { b, q } = mount();
    let contentHeight = 40;
    vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockImplementation(function (this: HTMLElement) {
      return this.classList.contains("bubble-content") ? contentHeight : 0;
    });
    vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockImplementation(function (this: HTMLElement) {
      return this.classList.contains("bubble-clip") ? 100 : 0;
    });
    b.paint(turn(), SHOWN, HEAD, VIEW);
    expect(q(".bubble-clip").classList.contains("clipped")).toBe(false);
    // Narrower, the same text wraps to more lines than fit.
    contentHeight = 160;
    b.paint(turn(), SHOWN, HEAD, { width: 200, height: 640 });
    expect(widthReads).toBe(2);
    expect(q(".bubble-clip").classList.contains("clipped")).toBe(true);
    // Nothing changed: not looked at again.
    contentHeight = 40;
    b.paint(turn(), SHOWN, HEAD, { width: 200, height: 640 });
    expect(q(".bubble-clip").classList.contains("clipped")).toBe(true);
    // The thinking line's count changes the text with no new revision.
    b.paint(turn(), SHOWN, HEAD, { width: 200, height: 640 }, {}, null, 3000);
    expect(q(".bubble-clip").classList.contains("clipped")).toBe(false);
    // So does each of the two things he says of what he hears.
    const hearing = (more: object) =>
      b.paint(turn({ turnId: "ptt-1", phase: "listening", revision: 2 }), SHOWN, HEAD, { width: 200, height: 640 }, {}, { level: 0.5, peak: 0.5, ...more });
    hearing({});
    contentHeight = 160;
    hearing({ line: "I can hardly hear you" });
    expect(q(".bubble-clip").classList.contains("clipped")).toBe(true);
    contentHeight = 40;
    hearing({ line: "I can hardly hear you", left: 5 });
    expect(q(".bubble-clip").classList.contains("clipped")).toBe(false);
  });

  /** How tall the column and its room are, in jsdom, which lays nothing out:
   * 20 px a line, the note's too, and 100 px of room, less the line under. */
  function lines(under = 20) {
    const shown = (e: Element | null) => e !== null && (e as HTMLElement).style.display !== "none";
    const count = (e: Element | null) => (shown(e) ? (e!.textContent ?? "").split("\n").length : 0);
    vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockImplementation(function (this: HTMLElement) {
      return 20 * (count(this.querySelector(".bubble-text")) + count(this.querySelector(".bubble-note")));
    });
    vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockImplementation(function (this: HTMLElement) {
      return shown(this.parentElement!.querySelector(".bubble-rest")) ? 100 - under : 100;
    });
  }
  const reminder = (n: number, more: Partial<TurnView> = {}) =>
    turn({ turnId: "reminder-1", ended: true, reply: Array.from({ length: n }, (_, i) => `R${i}`).join("\n"), ...more });

  it("keeps the beginning of a reminder there is no room for, and says where the rest is", () => {
    const { b, q } = mount();
    lines();
    const now = () => [q(".bubble-clip").className, q(".bubble-rest").style.display, q(".bubble-rest").textContent];
    b.paint(reminder(5), SHOWN, HEAD, VIEW);
    expect(now()).toEqual(["bubble-clip", "none", ""]);
    b.paint(reminder(6, { revision: 2 }), SHOWN, HEAD, VIEW);
    expect(now()).toEqual(["bubble-clip clipped from-top", "block", THE_REST]);
    // Its note would be cut with the end of it.
    b.paint(reminder(6, { revision: 3, late: "3:00 PM" }), SHOWN, HEAD, VIEW);
    expect(now()).toEqual(["bubble-clip clipped from-top", "block", `A reminder from 3:00 PM · ${THE_REST}`]);
    // Looked at again, the line that is there isn't what takes the room.
    b.paint(reminder(5, { revision: 4 }), SHOWN, HEAD, VIEW);
    expect(now().slice(0, 2)).toEqual(["bubble-clip", "none"]);
    // An answer keeps its end, as ever.
    b.paint(turn({ reply: "1\n2\n3\n4\n5\n6", revision: 5 }), SHOWN, HEAD, VIEW);
    expect(now().slice(0, 2)).toEqual(["bubble-clip clipped", "none"]);
  });

  it("is placed by its width with that line and without, never by another's", () => {
    const { b, root, q } = mount();
    lines();
    // The line under it is the widest thing there is.
    vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockImplementation(() => (q(".bubble-rest").style.display === "block" ? 300 : 100));
    const left = () => parseFloat(root.style.left);
    b.paint(reminder(6), SHOWN, HEAD, VIEW);
    expect(left()).toBe(HEAD.x - 150);
    b.paint(reminder(1, { revision: 2 }), SHOWN, HEAD, VIEW);
    expect(left()).toBe(HEAD.x - 50);
    // More room, and it isn't needed: the same turn, narrower again.
    b.paint(reminder(6, { revision: 3 }), SHOWN, HEAD, VIEW);
    expect(left()).toBe(HEAD.x - 150);
    vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(200);
    b.paint(reminder(6, { revision: 3 }), SHOWN, { ...HEAD, y: HEAD.y + 100 }, VIEW);
    expect([left(), q(".bubble-rest").style.display]).toEqual([HEAD.x - 50, "none"]);
  });

  it("gives its words what little room there is, before the line under them", () => {
    const { b, q } = mount();
    lines(41);
    b.paint(reminder(6), SHOWN, HEAD, VIEW);
    expect([q(".bubble-clip").className, q(".bubble-rest").style.display]).toEqual(["bubble-clip clipped from-top", "none"]);
    lines(40);
    b.paint(reminder(6, { revision: 2 }), SHOWN, HEAD, VIEW);
    expect(q(".bubble-rest").style.display).toBe("block");
    // At a larger text size three lines take more.
    b.setText(1.5);
    b.paint(reminder(6, { revision: 3 }), SHOWN, HEAD, VIEW);
    expect(q(".bubble-rest").style.display).toBe("none");
  });

  it("says whether it has room for a reminder, whatever shows meanwhile, and leaves nothing behind", () => {
    const { b, root, q } = mount();
    lines();
    const page = () => document.body.innerHTML;
    const [hidden] = [page()];
    expect([b.fits(reminder(5), HEAD, VIEW), b.fits(reminder(6), HEAD, VIEW)]).toEqual([true, false]);
    expect(b.fits(reminder(5, { gathered: 5 }), HEAD, VIEW), "with its note").toBe(false);
    expect(page()).toBe(hidden);
    b.paint(turn({ heard: "What now?", reply: "Eight o'clock.", progress: "Looking", apology: "Forgive me." }), SHOWN, HEAD, VIEW);
    const shown = page();
    expect([b.fits(reminder(5), HEAD, VIEW), b.fits(reminder(6), HEAD, VIEW)]).toEqual([true, false]);
    expect([page(), root.isConnected, q(".bubble-text").textContent]).toEqual([shown, true, "Eight o'clock."]);
  });

  it("asks after the room with the bubble's own widest and tallest, out of sight, its text as large", () => {
    const { b } = mount();
    b.setText(1.5);
    let seen: CSSStyleDeclaration | null = null;
    vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockImplementation(function (this: HTMLElement) {
      seen = (this.closest(".bubble") as HTMLElement).style;
      return 0;
    });
    b.fits(reminder(1), HEAD, VIEW);
    const at = layout(HEAD, VIEW, Infinity, 1.5);
    expect([seen!.visibility, seen!.display, seen!.maxWidth, seen!.maxHeight, seen!.getPropertyValue("--text-scale")])
      .toEqual(["hidden", "flex", `${at.maxWidth}px`, `${at.maxHeight}px`, "1.5"]);
  });

  it("takes a larger text size, its width and what fits measured anew, and its widest with it", () => {
    const { b, root } = mount();
    const wide = { width: 900, height: 640 };
    b.paint(turn({ reply: "Good evening." }), SHOWN, HEAD, wide);
    expect(root.style.maxWidth).toBe("300px");
    expect(root.style.getPropertyValue("--text-scale"), "the sheet's own").toBe("");
    const reads = widthReads;
    b.setText(1);
    b.paint(turn({ reply: "Good evening." }), SHOWN, HEAD, wide);
    expect(widthReads, "the size it had").toBe(reads);
    b.setText(1.3);
    b.paint(turn({ reply: "Good evening." }), SHOWN, HEAD, wide);
    expect(root.style.getPropertyValue("--text-scale")).toBe("1.3");
    expect(root.style.maxWidth).toBe("390px");
    expect(widthReads).toBe(reads + 1);
    b.setText(1);
    b.paint(turn({ reply: "Good evening." }), SHOWN, HEAD, wide);
    expect([root.style.getPropertyValue("--text-scale"), root.style.maxWidth]).toEqual(["1", "300px"]);
  });

  it("goes when its envelope does, and comes back as it was", () => {
    const { b, root, q } = mount();
    b.paint(turn({ reply: "Hi" }), SHOWN, HEAD, VIEW);
    b.paint(turn({ reply: "Hi" }), HIDDEN, HEAD, VIEW);
    expect(root.style.display).toBe("none");
    b.paint(turn({ reply: "Hi" }), SHOWN, HEAD, VIEW);
    expect(root.style.display).toBe("flex");
    expect(q(".bubble-text").textContent).toBe("Hi");
  });
});

/** Plan 22, R17: a wait says something. */
describe("the thinking line that counts", () => {
  it("counts whole seconds once he has thought three with nothing of the reply", () => {
    expect(COUNT_AFTER_S).toBe(3);
    expect(counting(7)).toBe("Considering… 7 s");
    const v = turn();
    expect(thinkingFor(v, null)).toBeNull();
    expect(thinkingFor(v, 2999)).toBeNull();
    expect(thinkingFor(v, 3000)).toBe(3);
    expect(thinkingFor(v, 7999)).toBe(7);
    expect(thinkingFor(v, Number.NaN)).toBeNull();
    expect(thinkingFor(v, Number.POSITIVE_INFINITY)).toBeNull();
    // Only while it would say "…": not once a word has come, it has ended,
    // or he listens; while push-to-talk's words are turned into text, yes.
    expect(thinkingFor(turn({ reply: "Well" }), 9000)).toBeNull();
    expect(thinkingFor(turn({ reply: "  " }), 9000)).toBe(9);
    expect(thinkingFor(turn({ ended: true }), 9000)).toBeNull();
    expect(thinkingFor(turn({ turnId: "ptt-1", phase: "listening" }), 9000)).toBeNull();
    expect(thinkingFor(turn({ turnId: "ptt-1", phase: "transcribing" }), 9000)).toBe(9);
  });

  it("says it in place of the bare ellipsis, the progress kept over it", () => {
    expect(bubbleText(turn(), null).body).toBe(THINKING);
    expect(bubbleText(turn(), 4).body).toBe("Considering… 4 s");
    const t = bubbleText(turn({ progress: "Looking it up" }), 12);
    expect([t.progress, t.body]).toEqual(["Looking it up", "Considering… 12 s"]);
    // A count never stands in for a reply, listening, or a line of his own.
    expect(bubbleText(turn({ reply: "Well" }), 4).body).toBe("Well");
    expect(bubbleText(turn({ turnId: "ptt-1", phase: "listening" }), 4).body).toBe(LISTENING);
    expect(bubbleText(turn({ ended: true }), 4).body).toBe(NOTHING_TO_SAY);
  });

  it("is written again only when its second changes, and measured then", () => {
    const { b, root } = mount();
    const v = turn();
    const text = root.querySelector(".bubble-text")!;
    b.paint(v, SHOWN, HEAD, VIEW, {}, null, 0);
    expect(text.textContent).toBe(THINKING);
    expect(widthReads).toBe(1);
    // Every frame of the next three seconds but the one that starts the count.
    for (let ms = 33; ms < 3000; ms += 33) b.paint(v, SHOWN, HEAD, VIEW, {}, null, ms);
    expect(text.textContent).toBe(THINKING);
    expect(widthReads).toBe(1);
    b.paint(v, SHOWN, HEAD, VIEW, {}, null, 3000);
    expect(text.textContent).toBe("Considering… 3 s");
    expect(widthReads).toBe(2);
    for (let ms = 3033; ms < 4000; ms += 33) b.paint(v, SHOWN, HEAD, VIEW, {}, null, ms);
    expect(widthReads).toBe(2);
    b.paint(v, SHOWN, HEAD, VIEW, {}, null, 4000);
    expect(text.textContent).toBe("Considering… 4 s");
    expect(widthReads).toBe(3);
    // The reply's first word ends it, with the new revision.
    b.paint({ ...v, reply: "Indeed", revision: 2 }, SHOWN, HEAD, VIEW, {}, null, 4100);
    expect(text.textContent).toBe("Indeed");
  });
});

describe("the signs over his head", () => {
  const shown = (e: Element) =>
    [...e.children].filter((c) => (c as HTMLElement).style.display === "flex").map((c) => c.className);

  it("show on their own while no bubble shows, and in the bubble's corner while one does", () => {
    const { b, root, q } = mount();
    const corner = q(".bubble-signs");
    b.paint(turn(), HIDDEN, HEAD, VIEW, { muted: true });
    expect(root.style.display).toBe("none");
    expect(b.signs.style.display).toBe("flex");
    expect(b.signs.className).toBe("signs");
    expect(shown(b.signs)).toEqual(["sign sign-muted"]);
    expect(b.signs.parentElement).toBe(document.body);
    expect(signAt(HEAD, VIEW)).toEqual({ left: HEAD.x - SIGN_SIZE / 2, top: HEAD.y - GAP - SIGN_SIZE });
    expect([b.signs.style.left, b.signs.style.top]).toEqual([`${HEAD.x - SIGN_SIZE / 2}px`, `${HEAD.y - GAP - SIGN_SIZE}px`]);
    b.paint(turn(), SHOWN, HEAD, VIEW, { muted: true });
    expect(b.signs.style.display).toBe("none");
    expect(corner.style.display).toBe("flex");
    expect(shown(corner)).toEqual(["sign sign-muted"]);
    expect(corner.parentElement).toBe(root);
    b.paint(turn(), SHOWN, HEAD, VIEW, {});
    expect(corner.style.display).toBe("none");
    b.paint(turn(), HIDDEN, HEAD, VIEW, {});
    expect(b.signs.style.display).toBe("none");
    // None is the default: a page that never says so shows none.
    b.paint(turn(), HIDDEN, HEAD, VIEW);
    expect(b.signs.style.display).toBe("none");
  });

  it("say he is without his brain, alone or beside the microphone's, centred together", () => {
    const { b, q } = mount();
    const corner = q(".bubble-signs");
    b.paint(turn(), HIDDEN, HEAD, VIEW, { adrift: true });
    expect(shown(b.signs)).toEqual(["sign sign-adrift"]);
    expect(b.signs.style.left).toBe(`${HEAD.x - SIGN_SIZE / 2}px`);
    b.paint(turn(), HIDDEN, HEAD, VIEW, { adrift: true, muted: true });
    expect(shown(b.signs)).toEqual(["sign sign-adrift", "sign sign-muted"]);
    expect(b.signs.style.left).toBe(`${HEAD.x - SIGN_SIZE - SIGN_GAP / 2}px`);
    expect(b.signs.style.top).toBe(`${HEAD.y - GAP - SIGN_SIZE}px`);
    b.paint(turn(), SHOWN, HEAD, VIEW, { adrift: true, muted: true });
    expect(shown(corner)).toEqual(["sign sign-adrift", "sign sign-muted"]);
    // His brain is back: the microphone's stays.
    b.paint(turn(), SHOWN, HEAD, VIEW, { adrift: false, muted: true });
    expect(shown(corner)).toEqual(["sign sign-muted"]);
    // Each is its own sigil.
    for (const at of [b.signs, corner]) {
      expect(at.querySelectorAll(".sign-adrift svg path")).toHaveLength(3);
      expect(at.querySelectorAll(".sign-muted svg circle")).toHaveLength(1);
    }
  });

  it("say he is to be quiet, last of the three, the row centred still", () => {
    const { b, q } = mount();
    const corner = q(".bubble-signs");
    b.paint(turn(), HIDDEN, HEAD, VIEW, { quiet: true });
    expect(shown(b.signs)).toEqual(["sign sign-quiet"]);
    expect(b.signs.style.left).toBe(`${HEAD.x - SIGN_SIZE / 2}px`);
    b.paint(turn(), HIDDEN, HEAD, VIEW, { quiet: true, muted: true, adrift: true });
    expect(shown(b.signs)).toEqual(["sign sign-adrift", "sign sign-muted", "sign sign-quiet"]);
    expect(b.signs.style.left).toBe(`${HEAD.x - 1.5 * SIGN_SIZE - SIGN_GAP}px`);
    b.paint(turn(), SHOWN, HEAD, VIEW, { quiet: true, muted: false });
    expect(shown(corner)).toEqual(["sign sign-quiet"]);
    b.paint(turn(), SHOWN, HEAD, VIEW, { quiet: false });
    expect(corner.style.display).toBe("none");
    for (const at of [b.signs, corner]) expect(at.querySelectorAll(".sign-quiet svg path")).toHaveLength(2);
  });

  it("follow his head on their own, kept inside the window as the bubble is", () => {
    const { b } = mount();
    b.paint(turn(), HIDDEN, HEAD, VIEW, { muted: true });
    b.paint(turn(), HIDDEN, { x: 100, y: 300 }, VIEW, { muted: true });
    expect([b.signs.style.left, b.signs.style.top]).toEqual([`${100 - SIGN_SIZE / 2}px`, `${300 - GAP - SIGN_SIZE}px`]);
    expect(signAt({ x: 0, y: 0 }, VIEW)).toEqual({ left: EDGE, top: EDGE });
    expect(signAt({ x: 9999, y: 9999 }, VIEW)).toEqual({ left: VIEW.width - SIGN_SIZE - EDGE, top: VIEW.height - SIGN_SIZE - EDGE });
    expect(signAt({ x: Number.NaN, y: Number.NaN }, VIEW)).toEqual({ left: VIEW.width / 2 - SIGN_SIZE / 2, top: EDGE });
    // Two: the whole row inside.
    const two = 2 * SIGN_SIZE + SIGN_GAP;
    expect(signAt({ x: 0, y: 0 }, VIEW, 2)).toEqual({ left: EDGE, top: EDGE });
    expect(signAt({ x: 9999, y: 9999 }, VIEW, 2)).toEqual({ left: VIEW.width - two - EDGE, top: VIEW.height - SIGN_SIZE - EDGE });
  });

  it("are pictures only: no text, nothing a reader is told, no input", () => {
    const { b, q } = mount();
    for (const sign of [b.signs, q(".bubble-signs")]) {
      expect(sign.textContent).toBe("");
      expect([...sign.querySelectorAll("svg")].map((s) => s.getAttribute("aria-hidden"))).toEqual(["true", "true", "true"]);
      expect(sign.querySelector("button, a, input, [tabindex]")).toBeNull();
    }
  });
});

describe("the meter while he listens", () => {
  const listening = (revision = 1) => turn({ turnId: "ptt-1", phase: "listening", revision });
  const level = (q: (s: string) => HTMLElement) => q(".hmeter-level").style.width;

  it("shows under Listening…, its level and cap moved at every paint, the bubble not measured again", () => {
    const { b, q } = mount();
    b.paint(listening(), SHOWN, HEAD, VIEW, {}, { level: 0.5, peak: 0.75 });
    expect(q(".bubble-text").textContent).toBe(LISTENING);
    expect(q(".bubble-meter").style.display).toBe("block");
    expect(q(".bubble-meter").classList.contains("hmeter")).toBe(true);
    expect(level(q)).toBe("50%");
    expect(q(".hmeter-peak").style.display).toBe("block");
    expect(q(".hmeter-peak").style.left).toBe("calc(75% - 1px)");
    const reads = widthReads;
    b.paint(listening(), SHOWN, HEAD, VIEW, {}, { level: 0.123, peak: 0.75 });
    expect(level(q)).toBe("12.3%");
    expect(widthReads, "the meter's moves aren't measured").toBe(reads);
  });

  it("is empty with no level yet, and keeps its cap hidden at 2% or less, as DivoraVoice's", () => {
    const { b, q } = mount();
    b.paint(listening(), SHOWN, HEAD, VIEW, {}, null);
    expect(level(q)).toBe("0%");
    expect(q(".hmeter-peak").style.display).toBe("none");
    b.paint(listening(), SHOWN, HEAD, VIEW, {}, { level: 0.01, peak: 0.02 });
    expect(q(".hmeter-peak").style.display).toBe("none");
    b.paint(listening(), SHOWN, HEAD, VIEW, {}, { level: Number.NaN, peak: 7 });
    expect(level(q)).toBe("0%");
    expect(q(".hmeter-peak").style.left).toBe("calc(100% - 1px)");
  });

  /** What he hears of the owner (plan 22, R32; hearing.ts says when). */
  it("the seconds left beside it, and a line under it, written and measured only as they change", () => {
    const { b, q } = mount();
    const paint = (left: number | null, line: string | null, level_ = 0.5) =>
      b.paint(listening(), SHOWN, HEAD, VIEW, {}, { level: level_, peak: 0.75, left, line });
    paint(null, null);
    expect([q(".bubble-text").textContent, q(".bubble-note").style.display]).toEqual([LISTENING, "none"]);
    let reads = widthReads;
    paint(null, "I can hardly hear you", 0.1);
    expect(q(".bubble-note").textContent).toBe("I can hardly hear you");
    expect(q(".bubble-note").style.display).toBe("block");
    expect(widthReads).toBe(reads + 1);
    paint(5, "Esc throws this away");
    expect(q(".bubble-text").textContent).toBe("Listening… 5 s left");
    expect(q(".bubble-note").textContent).toBe("Esc throws this away");
    paint(4, "Esc throws this away");
    expect(q(".bubble-text").textContent).toBe(lasting(4));
    reads = widthReads;
    paint(4, "Esc throws this away", 0.2);
    expect(level(q)).toBe("20%");
    expect(widthReads, "only the meter moved").toBe(reads);
    paint(null, null);
    expect([q(".bubble-text").textContent, q(".bubble-note").style.display]).toEqual([LISTENING, "none"]);
    // Gone with the listening, whatever is still said of it.
    b.paint(turn({ turnId: "t1", revision: 2 }), SHOWN, HEAD, VIEW, {}, { level: 0.5, peak: 0.5, left: 3, line: "Esc throws this away" });
    expect([q(".bubble-text").textContent, q(".bubble-note").style.display]).toEqual([THINKING, "none"]);
  });

  it("a clip cut off says so with the answer, and a quiet one only when nothing was heard in it", () => {
    const full = { full: true, heard: "well" as const };
    expect(bubbleText(turn({ clip: full }))).toMatchObject({ body: THINKING, note: FULL });
    expect(bubbleText(turn({ clip: full, reply: "Quite so.", ended: true, pictures: 1, kept: 1 })).note).toMatch(new RegExp(`^${FULL} · 1 picture`));
    expect(bubbleText(turn({ clip: full, ended: true })), "it was still nothing").toMatchObject({ body: NOTHING_TO_SAY, note: FULL });
    for (const heard of ["faint", "nothing"] as const) {
      const clip = { full: false, heard };
      expect(bubbleText(turn({ clip })).note).toBeNull();
      expect(bubbleText(turn({ clip, reply: "Quite so.", ended: true })).note, "he heard after all").toBeNull();
      const deaf = turn({ clip, silent: true, apology: "I heard nothing at all, sir.", ended: true });
      expect(bubbleText(deaf)).toMatchObject({ body: "", apology: "I heard nothing at all, sir.", note: TOO_QUIET[heard] });
      expect(bubbleText({ ...deaf, silent: false }).note, "his transcriber failed").toBeNull();
      expect(bubbleText({ ...deaf, clip: { full: true, heard } }).note).toBe(`${FULL} · ${TOO_QUIET[heard]}`);
    }
    const deaf = turn({ clip: { full: false, heard: "well" }, silent: true, apology: "I could not make out a word of that, sir.", ended: true });
    expect(bubbleText(deaf).note, "loud enough").toBeNull();
  });

  it("goes with the listening: hidden for any other turn, and once it ends", () => {
    const { b, q } = mount();
    b.paint(turn({ reply: "Hi" }), SHOWN, HEAD, VIEW, {}, { level: 0.5, peak: 0.5 });
    expect(q(".bubble-meter").style.display).toBe("none");
    b.paint(listening(2), SHOWN, HEAD, VIEW, {}, { level: 0.5, peak: 0.5 });
    expect(q(".bubble-meter").style.display).toBe("block");
    b.paint({ ...listening(3), phase: "transcribing" }, SHOWN, HEAD, VIEW, {}, { level: 0.5, peak: 0.5 });
    expect(q(".bubble-meter").style.display).toBe("none");
    b.paint({ ...listening(4), ended: true }, SHOWN, HEAD, VIEW, {}, { level: 0.9, peak: 0.9 });
    expect(q(".bubble-meter").style.display).toBe("none");
    expect(level(q), "nothing moved once it ended").toBe("50%");
  });
});
