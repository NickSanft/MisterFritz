/**
 * His hop to a card (hop.ts), on the page as main.ts runs it: the real
 * commands over a fake `invoke`, the real dissolve, a frame at a time, and
 * the shell's statuses as the overlay machine would send them.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as THREE from "three";
import { beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));
import { invoke } from "@tauri-apps/api/core";
import type { ActName } from "./acts";
import { DISSOLVE_S, Dissolve } from "./dissolve";
import { ASK_S, BEGIN_S, CARD_LOOK, GESTURE, GONE_FRAMES, Hop, LAY, SHOWN_FRAMES, WAIT_S, markOf } from "./hop";
import {
  PRESENCE_CMD,
  VISIT_CMD,
  VISIT_HOME_CMD,
  askVisit,
  sendPresence,
  sendVisitHome,
  type Side,
  type VisitStage,
  type VisitStatus,
} from "./status";

const FRAME = 1 / 30;
const INSTANCE = 4;
/** Frames for the dissolve to go all the way, or come back. */
const DISSOLVE_FRAMES = Math.ceil(DISSOLVE_S / FRAME) + 1;

const settle = () => new Promise<void>((r) => setTimeout(r, 0));
const visit = (gen: number, stage: VisitStage, moved = false, side: Side = "left", card = "desk"): VisitStatus =>
  ({ gen, card, side, stage, moved });
const desk = (at: string | null) => ({ last: null, note: at === null ? null : { text: "Milk.", at } });

/** The avatar page, as far as his hop goes. */
class Page {
  readonly dissolve = new Dissolve(new THREE.Mesh(new THREE.BoxGeometry(), new THREE.MeshBasicMaterial()));
  readonly hop = new Hop({
    visit: (card) => askVisit(INSTANCE, card),
    presence: (gen, shown) => void sendPresence(INSTANCE, gen, shown),
    home: (gen) => void sendVisitHome(INSTANCE, gen),
  });
  turn: string | null = "t1";
  live = true;
  place: string | null = null;
  motion = 1;
  canVanish = true;
  doing: ActName | null = null;
  show = false;
  /** What the shell was sent, in order. */
  readonly sent: [string, unknown][] = [];
  /** Each frame as main.ts asks before drawing it: none of him in it, and
   * the hop's `leaving` and `firstGone` (render.ts's `magenta`). */
  readonly drawn: { vanished: boolean; leaving: boolean; firstGone: boolean }[] = [];
  /** Why the shell refuses a visit; none, it grants it. */
  refuse: string | null = null;
  /** Answers to visits held back, to give when a test says. */
  hold = false;
  readonly held: (() => void)[] = [];

  constructor() {
    vi.mocked(invoke).mockImplementation(async (cmd: string, args?: unknown) => {
      this.sent.push([cmd, args]);
      if (cmd === VISIT_CMD && this.hold) {
        const why = this.refuse;
        await new Promise<void>((r) => this.held.push(r));
        if (why !== null) throw why;
        return null;
      }
      if (cmd === VISIT_CMD && this.refuse !== null) throw this.refuse;
      return null;
    });
  }

  /** One frame, as main.ts draws it. */
  frame(): void {
    const d = this.dissolve;
    const way = this.motion >= 1 ? "dissolve" : "fade";
    if (this.hop.takeSnap()) d.jump(false);
    if (this.hop.gone) d.out(way);
    else d.back(way);
    d.tick(FRAME);
    this.drawn.push({ vanished: d.vanished, leaving: this.hop.leaving, firstGone: this.hop.firstGone });
    this.hop.tick({
      dt: FRAME,
      turn: this.turn,
      live: this.live,
      place: this.place,
      motion: this.motion,
      canVanish: this.canVanish,
      vanished: d.vanished,
      whole: d.whole,
      doing: this.doing,
      show: this.show,
    });
  }

  frames(n: number): void {
    for (let i = 0; i < n; i++) this.frame();
  }

  /** Frames until `done`, at most `most`; how many it took. */
  until(done: () => boolean, most = 400): number {
    for (let i = 1; i <= most; i++) {
      this.frame();
      if (done()) return i;
    }
    throw new Error("never");
  }

  /** The commands sent since the last look, by name and arguments. */
  take(): [string, unknown][] {
    return this.sent.splice(0);
  }

  /** Asked for `card` (default the desk) and granted visit `gen`. */
  async granted(gen = 7, card = "desk"): Promise<void> {
    this.place = card;
    this.frame();
    await settle();
    expect(this.take()).toEqual([[VISIT_CMD, { instance: INSTANCE, card }]]);
    this.hop.status(visit(gen, "granted", false, "left", card));
  }

  /** On to the card: gone, moved there, shown. */
  async atCard(gen = 7, side: Side = "left"): Promise<void> {
    await this.granted(gen);
    this.until(() => this.sent.length > 0);
    this.take();
    this.hop.status(visit(gen, "leaving", true, side));
    this.until(() => this.sent.length > 0);
    this.take();
    this.hop.status(visit(gen, "atCard", false, side));
  }
}

let page: Page;
beforeEach(() => {
  vi.mocked(invoke).mockReset();
  page = new Page();
});

describe("his hop to a card", () => {
  it("goes, is moved, comes back at the card, lays what he placed on it, and comes home the same way", async () => {
    page.hop.heard("desk", desk("12:00"));
    await page.granted(7);
    // Gone first: nothing is sent while any of him is drawn, nor until six
    // frames have been drawn with none of him.
    expect(page.hop.gone).toBe(true);
    const vanishing = page.until(() => page.dissolve.vanished);
    expect(vanishing).toBeGreaterThan(DISSOLVE_FRAMES - 3);
    expect(page.sent).toEqual([]);
    page.frames(GONE_FRAMES - 2);
    expect(page.sent, "five frames of nothing").toEqual([]);
    page.frame();
    expect(page.take()).toEqual([[PRESENCE_CMD, { instance: INSTANCE, gen: 7, shown: false }]]);
    page.frames(5);
    expect(page.sent, "once").toEqual([]);

    // Cloaked and on his way; once moved, two frames of nothing there, and he
    // may be seen.
    page.hop.status(visit(7, "leaving"));
    page.frames(10);
    expect(page.sent, "not until the move is done").toEqual([]);
    page.hop.status(visit(7, "leaving", true, "right"));
    page.frames(SHOWN_FRAMES - 1);
    expect(page.sent).toEqual([]);
    page.frame();
    expect(page.take()).toEqual([[PRESENCE_CMD, { instance: INSTANCE, gen: 7, shown: true }]]);
    expect(page.dissolve.vanished, "still none of him until the shell has uncloaked him").toBe(true);

    // Uncloaked: he comes back, his eyes on the card.
    page.hop.status(visit(7, "atCard", false, "right"));
    expect(page.hop.gone).toBe(false);
    expect(page.hop.look).toEqual(CARD_LOOK.right);
    page.frame();
    expect(page.dissolve.vanished).toBe(false);
    page.hop.heard("desk", desk("12:01"));
    page.frame();
    expect(page.hop.gesture, "not until he is whole").toBeNull();
    page.until(() => page.dissolve.whole);
    page.frame();
    expect(page.hop.gesture, "his hand toward the card's side").toBe(LAY.right);
    expect(page.hop.busy).toBe(true);
    page.doing = LAY.right;
    page.frames(60);
    expect([page.hop.gesture, page.hop.gone, page.sent]).toEqual([LAY.right, false, []]);
    page.doing = null;
    page.frame();
    expect(page.hop.gesture).toBeNull();

    // Home: gone, six frames, home; moved, two frames, shown; then back.
    page.frame();
    expect(page.hop.gone).toBe(true);
    expect(page.hop.look, "his eyes leave the card as he goes").toBeNull();
    page.until(() => page.sent.length > 0);
    expect(page.take()).toEqual([[VISIT_HOME_CMD, { instance: INSTANCE, gen: 7 }]]);
    expect(page.dissolve.vanished).toBe(true);
    page.hop.status(visit(7, "returning", false, "right"));
    page.frames(10);
    expect(page.sent).toEqual([]);
    page.hop.status(visit(7, "returning", true, "right"));
    page.frames(SHOWN_FRAMES);
    expect(page.take()).toEqual([[PRESENCE_CMD, { instance: INSTANCE, gen: 7, shown: true }]]);
    page.frames(10);
    expect(page.sent, "once").toEqual([]);
    expect(page.dissolve.vanished, "until the shell says it is over").toBe(true);
    page.hop.status(null);
    expect(page.hop.takeSnap(), "as he asked: he comes back, not all at once").toBe(false);
    page.frame();
    expect(page.dissolve.whole).toBe(false);
    page.until(() => page.dissolve.whole);
    expect([page.hop.busy, page.hop.gone, page.hop.look]).toEqual([false, false, null]);
    page.frames(30);
    expect(page.sent, "once a turn").toEqual([]);
  });

  it("lays it on the card at once if what he placed came before he did, and once only", async () => {
    page.hop.heard("desk", desk("12:00"));
    page.place = "desk";
    page.frame();
    page.hop.heard("desk", desk("12:01"));
    await settle();
    page.take();
    page.hop.status(visit(2, "granted"));
    page.until(() => page.sent.length > 0);
    page.hop.status(visit(2, "leaving", true));
    page.until(() => page.sent.length > 1);
    page.take();
    page.hop.status(visit(2, "atCard"));
    const frames = page.until(() => page.hop.gesture !== null);
    expect(frames).toBeLessThanOrEqual(DISSOLVE_FRAMES + 1);
    expect(page.hop.gesture).toBe(LAY.left);
    page.doing = LAY.left;
    page.frame();
    page.doing = null;
    page.frame();
    page.frame();
    expect([page.hop.gesture, page.hop.gone]).toEqual([null, true]);
    page.frames(40);
    expect(page.hop.gesture, "once").toBeNull();
  });

  it("goes home without his gesture if the card shows nothing new in time", async () => {
    page.hop.heard("desk", desk("12:00"));
    await page.atCard(3);
    const waited = page.until(() => page.hop.gone);
    expect(waited * FRAME).toBeCloseTo(WAIT_S, 1);
    expect(page.hop.gesture).toBeNull();
    page.until(() => page.sent.length > 0);
    expect(page.take()).toEqual([[VISIT_HOME_CMD, { instance: INSTANCE, gen: 3 }]]);
    // A note too late: he is on his way.
    page.hop.heard("desk", desk("12:05"));
    page.frames(30);
    expect([page.hop.gesture, page.hop.gone]).toEqual([null, true]);
  });

  it("snaps over a card he only shows, with nothing placed, once he is whole", async () => {
    page.hop.heard("desk", desk("12:00"));
    page.show = true;
    await page.atCard(4);
    expect(page.hop.gesture, "not until he is whole").toBeNull();
    const frames = page.until(() => page.hop.gesture !== null);
    expect(page.dissolve.whole).toBe(true);
    expect(frames * FRAME).toBeLessThan(WAIT_S);
    page.doing = GESTURE;
    page.frame();
    page.doing = null;
    page.frame();
    page.until(() => page.sent.length > 0);
    expect(page.take()).toEqual([[VISIT_HOME_CMD, { instance: INSTANCE, gen: 4 }]]);
    expect(page.hop.gesture, "once").toBeNull();
  });

  it("goes for a card never heard from, and for any card's change", async () => {
    await page.atCard(5);
    page.frames(10);
    page.hop.heard("weather", { now: 1 });
    page.until(() => page.dissolve.whole);
    page.frame();
    expect(page.hop.gesture, "another card's").toBeNull();
    page.hop.heard("desk", desk("09:00"));
    page.frame();
    expect(page.hop.gesture, "his desk's first").toBe(LAY.left);
    expect(markOf("desk", desk("09:00"))).toBe("09:00");
    expect(markOf("desk", desk(null))).toBe("");
    expect(markOf("desk", null)).toBe("");
    expect(markOf("weather", { now: 1 })).not.toBe(markOf("weather", { now: 2 }));
  });

  it("does it where he stands when the shell won't let him go, once a turn", async () => {
    // Nothing done where he stands yet, for no turn either.
    expect(page.hop.stayedFor(null)).toBe(false);
    page.refuse = "a fullscreen app covers the primary monitor";
    page.place = "desk";
    page.frame();
    await settle();
    expect(page.take()).toEqual([[VISIT_CMD, { instance: INSTANCE, card: "desk" }]]);
    page.frame();
    expect([page.hop.gesture, page.hop.gone, page.hop.busy]).toEqual([GESTURE, false, true]);
    page.doing = GESTURE;
    page.frames(20);
    expect(page.hop.busy, "busy while he snaps where he stands").toBe(true);
    page.doing = null;
    page.frame();
    expect([page.hop.gesture, page.hop.busy]).toEqual([null, false]);
    page.frames(30);
    expect([page.sent, page.hop.gesture], "once a turn").toEqual([[], null]);
    expect(page.dissolve.whole).toBe(true);
    // Refused for this turn alone: the tour's hop says so.
    expect(page.hop.stayedFor(page.turn)).toBe(true);
    expect(page.hop.stayedFor("t2")).toBe(false);
    expect(page.hop.stayedFor(null)).toBe(false);
    // The next turn may go.
    page.turn = "t2";
    page.refuse = null;
    page.frame();
    await settle();
    expect(page.take()).toEqual([[VISIT_CMD, { instance: INSTANCE, card: "desk" }]]);
  });

  it("gives his gesture up if it can't begin", async () => {
    page.refuse = "there's no room beside that card";
    page.place = "desk";
    page.frame();
    await settle();
    page.frame();
    expect(page.hop.gesture).toBe(GESTURE);
    const frames = page.until(() => page.hop.gesture === null);
    expect(frames * FRAME).toBeCloseTo(BEGIN_S, 1);
  });

  it("does nothing with no motion, and snaps where he stands where he can't vanish", async () => {
    page.motion = 0;
    page.place = "desk";
    page.frames(5);
    await settle();
    expect([page.sent, page.hop.gesture, page.hop.busy]).toEqual([[], null, false]);
    expect(page.hop.stayedFor(page.turn), "nothing done where he stands: nothing done").toBe(false);
    page.motion = 1;
    page.frames(5);
    expect(page.sent, "nor later that turn").toEqual([]);
    page.turn = "t2";
    page.canVanish = false;
    page.frame();
    await settle();
    expect([page.sent, page.hop.gesture]).toEqual([[], GESTURE]);
    // Done where he stands: the tour's hop says it fell back.
    expect([page.hop.stayedFor("t2"), page.hop.stayedFor("t1")]).toEqual([true, false]);
  });

  it("asks only while the turn is on, and only for a card", async () => {
    page.place = null;
    page.frames(3);
    page.place = "desk";
    page.live = false;
    page.frames(3);
    page.turn = null;
    page.live = true;
    page.frames(3);
    await settle();
    expect(page.sent).toEqual([]);
  });

  it("comes back from where he had got to when the visit ends before he has gone", async () => {
    await page.granted(9);
    page.frames(8);
    const part = page.dissolve.whole;
    expect(part).toBe(false);
    page.hop.status(null);
    expect(page.hop.takeSnap()).toBe(false);
    expect([page.hop.gone, page.hop.busy]).toEqual([false, false]);
    page.frame();
    expect(page.dissolve.whole, "not all at once").toBe(false);
    page.until(() => page.dissolve.whole);
    expect(page.sent).toEqual([]);
  });

  it("is whole at once when the shell ends the visit after he has gone", async () => {
    for (const end of [visit(1, "leaving"), visit(1, "leaving", true), visit(1, "atCard"), visit(1, "returning")]) {
      page = new Page();
      await page.granted(1);
      page.until(() => page.sent.length > 0);
      page.take();
      page.hop.status(end);
      page.frames(3);
      page.hop.status(null);
      page.frame();
      expect([page.dissolve.whole, page.hop.busy], end.stage).toEqual([true, false]);
    }
    // Before his shown at home was sent, too.
    page = new Page();
    await page.atCard(1);
    page.hop.status(visit(1, "returning", true));
    page.frame();
    page.hop.status(null);
    page.frame();
    expect(page.dissolve.whole).toBe(true);
  });

  it("goes home when a new turn begins", async () => {
    // Before he has gone, at once: the visit just ends.
    await page.granted(1);
    page.frames(3);
    page.turn = "t2";
    page.frame();
    expect(page.take()).toEqual([[VISIT_HOME_CMD, { instance: INSTANCE, gen: 1 }]]);
    page.frames(3);
    expect(page.sent, "once").toEqual([]);
    page.hop.status(null);
    page.until(() => page.dissolve.whole);

    // Gone, and on his way: at once too.
    page = new Page();
    await page.granted(2);
    page.until(() => page.sent.length > 0);
    page.take();
    page.hop.status(visit(2, "leaving", true));
    page.turn = "t2";
    page.frame();
    expect(page.take()).toEqual([[VISIT_HOME_CMD, { instance: INSTANCE, gen: 2 }]]);

    // At the card: he goes as he would, without his gesture.
    page = new Page();
    page.hop.heard("desk", desk("1"));
    await page.atCard(3);
    page.until(() => page.dissolve.whole);
    page.hop.heard("desk", desk("2"));
    page.turn = "t2";
    page.frame();
    expect([page.hop.gone, page.hop.gesture]).toEqual([true, null]);
    page.until(() => page.sent.length > 0);
    expect(page.take()).toEqual([[VISIT_HOME_CMD, { instance: INSTANCE, gen: 3 }]]);
    page.hop.status(visit(3, "returning", true));
    page.frames(SHOWN_FRAMES);
    expect(page.take()).toEqual([[PRESENCE_CMD, { instance: INSTANCE, gen: 3, shown: true }]]);
  });

  it("sends a visit not his home, once", () => {
    page.hop.status(visit(11, "atCard"));
    page.hop.status(visit(11, "atCard", true));
    expect(vi.mocked(invoke).mock.calls).toEqual([[VISIT_HOME_CMD, { instance: INSTANCE, gen: 11 }]]);
    expect(page.hop.busy).toBe(false);
  });

  it("knows what the card showed as the tool's notice came, though the card changed before he asked", async () => {
    page.hop.heard("desk", desk("12:00"));
    page.hop.placing("t1", "desk");
    page.hop.heard("desk", desk("12:01"));
    page.place = "desk";
    await page.atCard(6);
    page.until(() => page.hop.gesture !== null, DISSOLVE_FRAMES + 2);
    // Another turn's, or another card's, notice is no word on this one.
    for (const [turn, card] of [["t0", "desk"], ["t1", "clock"], [null, "desk"], ["t1", null]] as const) {
      const other = new Page();
      other.hop.heard("desk", desk("12:00"));
      other.hop.placing(turn, card);
      other.hop.heard("desk", desk("12:01"));
      await other.atCard(6);
      other.frames(DISSOLVE_FRAMES + 2);
      expect(other.hop.gesture, `${turn} ${card}`).toBeNull();
    }
  });

  it("lets his gesture go when another turn begins, so it isn't counted as that one's", async () => {
    page.refuse = "the display is off";
    page.place = "desk";
    page.frame();
    await settle();
    page.frame();
    expect(page.hop.gesture).toBe(GESTURE);
    page.turn = "t2";
    page.place = null;
    page.frame();
    expect([page.hop.gesture, page.hop.busy]).toEqual([null, false]);
  });

  it("knows the frames a move to the card might carry, with the cloak and without", async () => {
    await page.granted(7);
    page.until(() => page.sent.length > 0);
    expect(page.take()).toEqual([[PRESENCE_CMD, { instance: INSTANCE, gen: 7, shown: false }]]);
    const none = page.drawn.map((d) => d.vanished);
    const first = none.indexOf(true);
    expect(first).toBeGreaterThan(1);
    expect(page.drawn.length, "six frames with none of him, the last of them before it is sent").toBe(first + GONE_FRAMES);
    // With the cloak: from the one he says it on until the move.
    expect(page.drawn.map((d) => d.vanished && d.leaving)).toEqual(none.map((_, i) => i === first + GONE_FRAMES - 1));
    // Without: the first frame with none of him, alone.
    expect(page.drawn.map((d) => d.vanished && d.firstGone)).toEqual(none.map((_, i) => i === first));
    page.drawn.splice(0);
    page.frames(2);
    page.hop.status(visit(7, "leaving"));
    page.frames(3);
    expect(page.drawn.every((d) => d.vanished && d.leaving && !d.firstGone), "cloaked, not yet moved").toBe(true);
    page.hop.status(visit(7, "leaving", true));
    expect(page.hop.leaving, "moved").toBe(false);
    page.until(() => page.sent.length > 0);
    page.take();
    page.hop.status(visit(7, "atCard"));
    expect(page.hop.leaving).toBe(false);
    page.hop.status(visit(7, "returning"));
    expect(page.hop.leaving, "nor on the way home").toBe(false);

    // Sent home before the move: none.
    const other = new Page();
    await other.granted(3);
    other.until(() => other.dissolve.vanished);
    other.frames(GONE_FRAMES);
    expect(other.hop.leaving).toBe(true);
    other.turn = "t2";
    other.frame();
    expect([other.hop.leaving, other.hop.firstGone]).toEqual([false, false]);
    const early = new Page();
    await early.granted(4);
    early.frame();
    expect(early.hop.firstGone).toBe(true);
    early.turn = "t2";
    early.frame();
    expect(early.hop.firstGone, "sent home before he has gone").toBe(false);
  });

  it("lets go of an answer that comes after he has stopped waiting for it", async () => {
    page.hold = true;
    page.refuse = "the display is off";
    page.place = "desk";
    page.frame();
    await settle();
    page.until(() => !page.hop.busy);
    page.held.splice(0).forEach((r) => r());
    await settle();
    page.frames(3);
    expect([page.hop.gesture, page.hop.busy]).toEqual([null, false]);
  });

  it("begins each visit afresh", async () => {
    // A snap where he stands, then a visit: he lays it on the card still.
    page.refuse = "there's no room beside that card";
    page.place = "desk";
    page.frame();
    await settle();
    page.doing = GESTURE;
    page.frames(3);
    page.doing = null;
    page.frames(2);
    expect(page.hop.busy).toBe(false);
    page.refuse = null;
    page.turn = "t2";
    page.take();
    page.hop.heard("desk", desk("1"));
    await page.atCard(2);
    page.hop.heard("desk", desk("2"));
    page.until(() => page.hop.gesture !== null, DISSOLVE_FRAMES + 2);
    expect(page.hop.gesture).toBe(LAY.left);
    page.doing = LAY.left;
    page.frame();
    page.doing = null;
    page.until(() => page.sent.length > 0);
    page.hop.status(visit(2, "returning", true));
    page.until(() => page.sent.length > 1);
    page.hop.status(null);
    page.take();
    // And the next one sends all it did again.
    page.turn = "t3";
    await page.granted(3);
    page.until(() => page.sent.length > 0);
    expect(page.take()).toEqual([[PRESENCE_CMD, { instance: INSTANCE, gen: 3, shown: false }]]);
    page.hop.status(visit(3, "leaving", true));
    page.until(() => page.sent.length > 0);
    expect(page.take()).toEqual([[PRESENCE_CMD, { instance: INSTANCE, gen: 3, shown: true }]]);
  });

  it("stops waiting for a visit the shell never says is on", async () => {
    page.place = "desk";
    page.frame();
    await settle();
    expect(page.hop.busy).toBe(true);
    const frames = page.until(() => !page.hop.busy);
    expect(frames * FRAME).toBeCloseTo(ASK_S, 1);
    page.turn = "t2";
    page.frame();
    await settle();
    expect(page.take().map(([cmd]) => cmd)).toEqual([VISIT_CMD, VISIT_CMD]);
  });

  it("fades rather than dissolves below rich motion", async () => {
    page.motion = 0.6;
    await page.granted(1);
    page.until(() => page.sent.length > 0);
    expect(page.take()).toEqual([[PRESENCE_CMD, { instance: INSTANCE, gen: 1, shown: false }]]);
  });
});

/** The page's own part, which no test runs: read as it is written. */
describe("his page's hop", () => {
  const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");
  const of = (from: string, to: string) => main.slice(main.indexOf(from), main.indexOf(to, main.indexOf(from)));
  const tick = of("const loop = new PacedLoop(", "}, FPS);");

  it("sends what the hop asks, with this window's number", () => {
    expect(main).toContain("const hop = new Hop({\n  visit: (card) => askVisit(instance, card),\n" +
      "  presence: (gen, shown) => void sendPresence(instance, gen, shown),\n  home: (gen) => void sendVisitHome(instance, gen),\n});");
    expect(main).toContain('companion.on("widget", (frame) => hop.heard(frame.name, frame.payload));');
  });

  it("tells it what a card shows as a tool's notice says it will place something there", () => {
    const apply = of("function apply(", "\n}\n");
    const told = apply.indexOf("if (turn.place !== was.place) hop.placing(turn.turnId, turn.place);");
    expect(told).toBeGreaterThan(apply.indexOf("if (turn === was) return;"));
  });

  it("offers no shape while none of him is drawn, and his shape again once some is", () => {
    expect(tick).toContain("  const vanished = dissolve?.vanished ?? false;\n  wisps.group.visible = burst.group.visible = !vanished;\n" +
      "  if (vanished !== goneNow) {\n    goneNow = vanished;\n    offerShape();\n  }\n");
    expect(of("function offerShape(", "\n}\n")).toContain("shapeNow(a !== null && !contextLost && !goneNow, () =>");
    expect(main.split("goneNow = vanished").length - 1).toBe(1);
  });

  it("tells it every status of this window's, as it comes", () => {
    const on = of("function onStatus(", "\n}\n");
    expect(on.indexOf("hop.status(next.visit);")).toBeGreaterThan(on.indexOf("if (!next || next.instance !== instance) return;"));
  });

  it("has him go or come back before he is drawn, and counts the frame once it is", () => {
    const order = ["direct(dt, actor);", "actor?.update(dt);", "vanish(dt);", "wisps.group.visible = burst.group.visible = !vanished;",
      "renderer.render(scene, camera);", "hits.keep();", "hop.tick({"];
    const at = order.map((s) => tick.indexOf(s));
    expect(at.every((i) => i >= 0), JSON.stringify(at)).toBe(true);
    expect([...at].sort((a, b) => a - b)).toEqual(at);
    const told = of("  hop.tick({", "  });");
    for (const said of ["turn: rehearsal ? rehearsed : (tour.turn ?? turn.turnId),", "live: rehearsal ? true : tour.active || !turn.ended,",
      'place: rehearsal ? "desk" : tour.active ? tour.place : quiet ? null : turn.place,', "show: tour.active,", "motion: motionFactor,",
      "canVanish: dissolve !== null,", "vanished,", "whole: dissolve?.whole ?? true,", "doing: director.current,"]) {
      expect(told).toContain(said);
    }
    const vanish = of("function vanish(", "\n}\n");
    expect(vanish).toContain("  if (hop.takeSnap()) d.jump(false);\n  d.follow(hop.gone || tourLeaving, motionFactor);\n  d.tick(dt);");
    expect(main.split("vanish(dt)").length - 1).toBe(1);
  });

  it("has his eyes on the card while he is at it, and his gesture before any other work", () => {
    expect(tick).toContain("const look = hop.look ?? (cursorFrame && lookFor(cursorFrame, actor));\n    if (look) actor.setLook(look);");
    expect(of("function direct(", "\n}\n")).toContain("work: hop.gesture ?? work ?? (tour.active ? tour.act : bubbleClock.standing ? turn.act : null),");
  });

  it("makes his dissolve for each model before he is drawn, and lets the old one go first", () => {
    const load = of("async function loadActor(", "\n}\n");
    const order = ["dissolve?.dispose();", "dissolve = null;", "scene.remove(old.vrm.scene);", "dress(next);",
      "scene.add(next.vrm.scene);", "dissolve = dissolveFor(next);", "if (hop.gone || tourLeaving) dissolve?.jump(true);", "fit();",
      "await reportLoaded("];
    const at = order.map((s) => load.indexOf(s));
    expect(at.every((i) => i >= 0), JSON.stringify(at)).toBe(true);
    expect([...at].sort((a, b) => a - b)).toEqual(at);
    const made = of("function dissolveFor(", "\n}\n");
    expect(made).toContain("d = new Dissolve(a.vrm.scene, isGlyph);\n    d.glow(accent());\n    d.compile(renderer, scene, camera);\n    return d;");
    expect(made).toContain("d?.dispose();");
    expect(of("const dress = ", "\n};")).toContain("dissolve?.glow(accent());");
  });
});
