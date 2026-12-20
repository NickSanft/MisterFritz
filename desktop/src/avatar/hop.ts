/**
 * His hop to a card (plans/18-fritz-model.md, M7): when a tool he calls
 * places something on one of the cards behind the icons (the act `place`,
 * naming the card), he goes there, sees it done, and comes home. The shell
 * owns where he is (overlay_machine.rs's visit, carried out by
 * overlay_windows.rs); this page owns how he looks meanwhile, and says when
 * none of him is drawn and when he may be seen again.
 *
 * - He asks (`avatar_visit`), once a turn, while it is on. Refused, he does
 *   it where he stands: a snap of his fingers, his second hands off and back.
 * - Granted, he dissolves (a fade below rich motion), and once GONE_FRAMES
 *   frames have been drawn with nothing of him he says he has vanished
 *   (`avatar_presence`): the shell cloaks his window and moves it. Six, so
 *   the shell's two waits for the compositor are covered without a cloak.
 * - Moved, SHOWN_FRAMES more frames with nothing of him there, and he says
 *   he is shown: the shell uncloaks him, and only then does he come back,
 *   his eyes on the card.
 * - Once the card shows what he placed (his desk, its note's new `at`; any
 *   other card, any change) and he is whole, he lays it there: held up, laid
 *   on the card and pressed down, his hand toward its side of the screen
 *   (`LAY`).
 *   What it showed before is taken as the tool's notice comes (`placing`):
 *   the card's new frame follows it within milliseconds, long before he
 *   asks.
 *   If it shows nothing new within WAIT_S of his arrival (the tool refused,
 *   say), he goes home without. On a visit only to show a card (the tour,
 *   plan 20), nothing is placed: he snaps over it once he is whole.
 * - Home the same way: gone, the frames, `avatar_visit_home`, moved, the
 *   frames, shown, back.
 * - A new turn sends him home: before he has gone, the visit just ends.
 * - The visit ended by the shell (a timeout, a park, Arrange, a new scale):
 *   before he had gone, he comes back from where he had got to; after, the
 *   shell has him home already, and he is whole at once.
 * - With no motion there is no hop and no snap. Nor is there a hop where
 *   he can't vanish (a model the dissolve can't be made for): he snaps where
 *   he stands.
 *
 * Kept pure: main.ts says how things stand after each frame and as each
 * status comes, and sends what this asks.
 */
import type { ActName } from "./acts";
import type { Gaze } from "./look";
import type { Side, VisitStatus } from "./status";

/** Frames drawn with nothing of him before he says he has vanished. */
export const GONE_FRAMES = 6;
/** Frames drawn with nothing of him where he was moved to, before he says
 * he may be seen there. */
export const SHOWN_FRAMES = 2;
/** Seconds at the card for it to show what he placed. */
export const WAIT_S = 3;
/** Seconds for the shell to say a visit it granted is on. */
export const ASK_S = 3;
/** What he does where he stands when he can't go, and over a card he only
 * shows. */
export const GESTURE: ActName = "snap";
/** What he does over a card he has put something on, by the card's side of
 * the screen. */
export const LAY: Readonly<Record<Side, ActName>> = Object.freeze({ left: "lay_left", right: "lay_right" });
/** Seconds for it to begin, or it isn't played (no room, no clips). */
export const BEGIN_S = 0.5;
/** Where his eyes go at the card: to its side, and down to it. */
export const CARD_LOOK: Readonly<Record<Side, Gaze>> = Object.freeze({
  left: Object.freeze({ yaw: -25, pitch: -12 }),
  right: Object.freeze({ yaw: 25, pitch: -12 }),
});

/** What the hop asks of the shell. */
export interface HopSends {
  /** May he go to `card`? Null if so, else why not. */
  visit(card: string): Promise<string | null>;
  /** None of him is drawn, or he may be seen again. */
  presence(gen: number, shown: boolean): void;
  /** Home now. */
  home(gen: number): void;
}

/** How things stood as the frame just drawn was drawn. */
export interface HopFrame {
  dt: number;
  /** The turn shown, whether it is still on, and the card a tool of it
   * places something on, if one does. */
  turn: string | null;
  live: boolean;
  place: string | null;
  /** The theme's motion, 0 to 1. */
  motion: number;
  /** He can vanish: the dissolve could be made for his model. */
  canVanish: boolean;
  /** None of him was drawn; all of him was. */
  vanished: boolean;
  whole: boolean;
  /** The act he is at. */
  doing: ActName | null;
  /** The turn's visit only shows the card (the tour): nothing is to be
   * placed on it. */
  show?: boolean;
}

/** What a card shows that he would have placed: his desk's note's time,
 * any other card's whole payload. */
export function markOf(card: string, payload: unknown): string {
  if (card === "desk") {
    const note = (payload as { note?: { at?: unknown } | null } | null)?.note;
    return typeof note?.at === "string" ? note.at : "";
  }
  return JSON.stringify(payload) ?? "";
}

export class Hop {
  /** The card asked for, until the shell's word on it. */
  private asking: { card: string; since: number } | null = null;
  /** His visit, as the shell last said it. */
  private visit: VisitStatus | null = null;
  /** The turn he last asked for, and the turn he went for. */
  private askedFor: string | null = null;
  private turn: string | null = null;
  /** What has been sent for this visit. */
  private readonly sent = new Set<"gone" | "atCard" | "home" | "back">();
  /** Visits not his, told to end. */
  private readonly ended = new Set<number>();
  private homeward = false;
  private snapNext = false;
  /** Frames drawn with nothing of him, in a row; of those, since the shell
   * said this leg's move was done. */
  private goneFrames = 0;
  private shownFrames = 0;
  /** Seconds at the card. */
  private atS = 0;
  /** What each card last showed, and what the card he went to showed as he
   * asked. */
  private readonly marks = new Map<string, string>();
  private before: string | undefined;
  /** What a card showed as a tool of a turn began placing something on it. */
  private placedOn: { turn: string; card: string; mark: string | undefined } | null = null;
  /** His gesture: which, asked for, the turn it is for, and whether he has
   * begun it. */
  private gesturing: { act: ActName; t: number; turn: string | null; begun: boolean } | null = null;
  /** He has made it over this visit's card, or can't. */
  private gestured = false;
  /** The turn whose visit he did where he stands. */
  private stayed: string | null = null;

  constructor(private readonly sends: HopSends) {}

  /** None of him is to be drawn: all through a visit but at the card,
   * where he is until he goes home. */
  get gone(): boolean {
    const v = this.visit;
    return v !== null && (v.stage !== "atCard" || this.homeward);
  }

  /** From the frame he will say he has vanished on (it is the last of
   * `GONE_FRAMES`, drawn before `tick` sends it) until the shell has moved
   * his window to the card: the frames a move might carry there (render.ts's
   * `magenta`). Asked before the frame is drawn. */
  get leaving(): boolean {
    const v = this.visit;
    if (v === null || v.moved || this.homeward) return false;
    return v.stage === "leaving" || (v.stage === "granted" && this.goneFrames >= GONE_FRAMES - 1);
  }

  /** Before the first frame with none of him is drawn as he leaves for the
   * card: the earliest of `GONE_FRAMES` (render.ts's `magenta` without the
   * cloak). True from his dissolve's first frame; main.ts asks it with the
   * frame's own `vanished`. */
  get firstGone(): boolean {
    const v = this.visit;
    return v !== null && v.stage === "granted" && !this.homeward && this.goneFrames === 0;
  }

  /** Whether he is to be whole at once, this frame: once. */
  takeSnap(): boolean {
    const snap = this.snapNext;
    this.snapNext = false;
    return snap;
  }

  /** The act he is to do for it. */
  get gesture(): ActName | null {
    return this.gesturing?.act ?? null;
  }

  /** Where his eyes are to go: to the card, while he is at it. */
  get look(): Gaze | null {
    const v = this.visit;
    return v !== null && v.stage === "atCard" && !this.homeward ? CARD_LOOK[v.side] : null;
  }

  /** A hop, or a gesture for one, is under way. */
  get busy(): boolean {
    return this.asking !== null || this.visit !== null || this.gesturing !== null;
  }

  /** A tool of turn `turn` places something on `card`: its notice has just
   * come, before anything it changes. */
  placing(turn: string | null, card: string | null): void {
    if (turn !== null && card !== null) this.placedOn = { turn, card, mark: this.marks.get(card) };
  }

  /** A widget the brain sent. */
  heard(card: string, payload: unknown): void {
    this.marks.set(card, markOf(card, payload));
  }

  /** Turn `turn`'s visit was done where he stands, or will be: the shell
   * refused it, or his model can't vanish (the tour's hop says it fell
   * back). Never with no motion, where there is none. */
  stayedFor(turn: string | null): boolean {
    return turn !== null && this.stayed === turn;
  }

  /** The visit in the shell's status, as it changes. */
  status(v: VisitStatus | null): void {
    if (v !== null) {
      if (this.asking !== null && this.visit === null) {
        this.asking = null;
        this.begin(v);
        return;
      }
      if (this.visit !== null && v.gen === this.visit.gen) {
        if (v.stage !== this.visit.stage || v.moved !== this.visit.moved) this.shownFrames = 0;
        if (v.stage === "atCard" && this.visit.stage !== "atCard") this.atS = 0;
        this.visit = v;
        return;
      }
      // Not his: a visit he didn't ask for, or doesn't know any more.
      if (!this.ended.has(v.gen)) {
        this.ended.add(v.gen);
        this.sends.home(v.gen);
      }
      return;
    }
    const was = this.visit;
    if (was === null) return;
    // Before he had gone, he comes back from where he had got to; home as
    // he asked, he comes back; else the shell has him home already.
    const smooth = was.stage === "granted" || (was.stage === "returning" && this.sent.has("back"));
    if (!smooth) this.snapNext = true;
    this.visit = null;
    this.homeward = false;
    this.gesturing = null;
  }

  /** After each frame drawn. */
  tick(f: HopFrame): void {
    this.goneFrames = f.vanished ? this.goneFrames + 1 : 0;
    if (this.asking !== null && (this.asking.since += f.dt) >= ASK_S) this.asking = null;
    if ((this.asking !== null || this.visit !== null) && f.turn !== this.turn) this.homeward = true;
    if (this.asking === null && this.visit === null && f.live && f.place !== null && f.turn !== null && f.turn !== this.askedFor) {
      this.askedFor = f.turn;
      if (f.motion > 0) {
        if (f.canVanish) this.ask(f.place, f.turn);
        else {
          this.stayed = f.turn;
          this.play(f.turn);
        }
      }
    }
    this.carryOn(f);
    const v = this.visit;
    if (v !== null) this.leg(v, f);
  }

  private ask(card: string, turn: string): void {
    const asking = { card, since: 0 };
    this.asking = asking;
    this.turn = turn;
    const p = this.placedOn;
    this.before = p !== null && p.turn === turn && p.card === card ? p.mark : this.marks.get(card);
    const answered = (why: string | null) => {
      if (this.asking !== asking) return;
      if (why === null) return; // the status says it is on
      this.asking = null;
      this.stayed = turn;
      this.play(turn);
    };
    this.sends.visit(card).then(answered, (e: unknown) => answered(e instanceof Error ? e.message : String(e)));
  }

  private begin(v: VisitStatus): void {
    this.visit = v;
    this.sent.clear();
    this.homeward = false;
    this.goneFrames = 0;
    this.shownFrames = 0;
    this.atS = 0;
    this.gestured = false;
  }

  /** His gesture, `act`, where he is, for turn `turn`. */
  private play(turn: string | null, act: ActName = GESTURE): void {
    this.gesturing = { act, t: 0, turn, begun: false };
  }

  /** His gesture, as it goes. */
  private carryOn(f: HopFrame): void {
    const g = this.gesturing;
    if (g === null) return;
    // Not for another turn: the director would count it as that one's.
    if (f.turn !== g.turn) {
      this.gesturing = null;
      this.gestured = true;
      return;
    }
    g.t += f.dt;
    if (f.doing === g.act) g.begun = true;
    else if (g.begun || g.t >= BEGIN_S) {
      this.gesturing = null;
      this.gestured = true;
    }
  }

  /** Where the visit has got to, and what he does for it. */
  private leg(v: VisitStatus, f: HopFrame): void {
    const send = (what: "gone" | "atCard" | "home" | "back", go: () => void) => {
      if (this.sent.has(what)) return;
      this.sent.add(what);
      go();
    };
    const shown = () => {
      this.shownFrames = v.moved && f.vanished ? this.shownFrames + 1 : 0;
      return this.shownFrames >= SHOWN_FRAMES;
    };
    switch (v.stage) {
      case "granted":
        if (this.homeward) send("home", () => this.sends.home(v.gen));
        else if (this.goneFrames >= GONE_FRAMES) send("gone", () => this.sends.presence(v.gen, false));
        return;
      case "leaving":
        if (this.homeward) send("home", () => this.sends.home(v.gen));
        else if (shown()) send("atCard", () => this.sends.presence(v.gen, true));
        return;
      case "atCard":
        this.atS += f.dt;
        if (!this.homeward) {
          const placed = f.show === true || this.marks.get(v.card) !== this.before;
          if (this.gestured) this.homeward = true;
          else if (this.gesturing === null) {
            if (placed && f.whole) this.play(f.turn, f.show === true ? GESTURE : LAY[v.side]);
            else if (this.atS >= WAIT_S) this.homeward = true;
          }
        }
        if (this.homeward && this.goneFrames >= GONE_FRAMES) send("home", () => this.sends.home(v.gen));
        return;
      case "returning":
        if (shown()) send("back", () => this.sends.presence(v.gen, true));
        return;
    }
  }
}
