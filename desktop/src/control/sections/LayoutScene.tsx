/**
 * What Settings › Layout's small copy of the screen shows of the study
 * itself (plan 22, R27): the cards as the study draws them, words and all,
 * by its own code (wallpaper/widgets/Widgets.tsx) on a page of its size,
 * drawn small; and Fritz where he stands, his window and his circle's ring.
 * All of it is for the eye: the chips say what each card is and where, and
 * take the pointer and the keys.
 */
import { createEffect, createMemo, createSignal, onCleanup, Show, type JSX } from "solid-js";
import { Adrift } from "../../avatar/adrift";
import { radiusFor } from "../../wallpaper/circle";
import { WIDGETS, cardScale, type Place, type WidgetName } from "../../wallpaper/widgets/layout";
import type { Cards } from "../../shared/settings";
import type { ClockFormat } from "../../wallpaper/widgets/text";
import { Widgets } from "../../wallpaper/widgets/Widgets";
import type { CardWords, LayoutView } from "../api";

/** The cards' titles, in the study's CSS pixels (--t-h3): the least of a
 * card there is to read, by which it is told from the others. */
export const TITLE_PX = 16;
/** The least a title may be drawn at, in CSS pixels, before the chips bear
 * their names instead. */
export const LEAST_TITLE_PX = 5.5;

/** How many times smaller than on the screen the copy draws the study, for
 * a copy `width` CSS pixels across; null with no screen or no copy to go
 * by. Pure. */
export function smallBy(view: LayoutView | null, width: number): number | null {
  return view?.work && view.page && width > 0 ? (width * view.page.dpr) / view.work.width : null;
}

/** Whether the title of a card `scale` times its size can be read on a copy
 * that draws the study `by` times smaller. Pure. */
export function readable(view: LayoutView | null, by: number | null, scale: number): boolean {
  if (!view?.page || by === null) return false;
  return TITLE_PX * cardScale(view.page.height, view.page.text) * scale * by >= LEAST_TITLE_PX;
}

/** Fritz on the copy, in percent of it: his window, and his ring's middle
 * and how far across it is; null while he isn't there. Pure. */
export function himOn(view: LayoutView | null): { left: number; top: number; width: number; height: number; x: number; y: number; ring: number } | null {
  const { work, page, him } = view ?? {};
  if (!work || !page || !him) return null;
  const [w, h] = [100 / work.width, 100 / work.height];
  return {
    left: him.left * w, top: him.top * h, width: him.width * w, height: him.height * h,
    x: him.x * w, y: him.y * h, ring: 2 * radiusFor(him.height / page.dpr) * page.dpr * w,
  };
}

/** Fritz's window, which is over the cards, and his ring while the study
 * draws it, which is under them. */
export function HimOnCopy(props: { view: LayoutView | null; ring: boolean }): JSX.Element {
  return (
    <Show when={himOn(props.view)}>
      {(him) => (
        <>
          <Show when={props.ring}>
            <div class="layout-ring" aria-hidden="true" style={{ left: `${him().x}%`, top: `${him().y}%`, width: `${him().ring}%` }} />
          </Show>
          <div
            class="layout-him"
            aria-hidden="true"
            style={{ left: `${him().left}%`, top: `${him().top}%`, width: `${him().width}%`, height: `${him().height}%` }}
          >
            Fritz
          </div>
        </>
      )}
    </Show>
  );
}

export interface CardsProps {
  view: LayoutView;
  /** How many times smaller they are drawn (`smallBy`). */
  by: number;
  /** Their place in the copy's stack, among the chips. */
  layer: number;
  /** The cards' own places, those not saved yet too. */
  places: Partial<Record<WidgetName, Place>>;
  /** Those saved, by which the study draws each large or small: one on its
   * way here changes no card's size until it is there. */
  settled: Partial<Record<WidgetName, Place>>;
  /** Which the owner has, and how much some say. */
  cards: Cards;
  words: CardWords;
  /** Whether he has his brain; null until the shell has said. */
  online: boolean | null;
  askKey: string | null;
  format: ClockFormat;
  /** The page's clock, brought up to date now and again. */
  tick: number;
}

/** The cards, as the study draws them with these places and words. */
export function CardsOnCopy(props: CardsProps): JSX.Element {
  // He is without his brain after as long as the study takes to say so.
  const adrift = new Adrift(performance.now());
  const [away, setAway] = createSignal(false);
  let later: ReturnType<typeof setTimeout> | undefined;
  const look = (): void => {
    clearTimeout(later);
    const now = performance.now();
    setAway(adrift.at(now));
    const left = adrift.untilAdrift(now);
    if (left !== null) later = setTimeout(look, left + 50);
  };
  createEffect(() => {
    adrift.heard(props.online === true, performance.now());
    look();
  });
  onCleanup(() => clearTimeout(later));
  const lit = createMemo(() => Object.fromEntries(WIDGETS.map((n) => {
    const h = props.words[n];
    return [n, h !== undefined && !away() && (h.ttlS === 0 || props.tick - h.at < h.ttlS * 1000)];
  })));
  const page = () => props.view.page!;
  const work = () => props.view.work!;
  return (
    <div
      class="layout-cards"
      aria-hidden="true"
      inert
      style={{ width: `${work().width / page().dpr}px`, height: `${work().height / page().dpr}px`, transform: `scale(${props.by})`, "z-index": props.layer }}
    >
      <Widgets
        screen={{ primary: true, work: { x: 0, y: 0, ...work() }, icons: props.view.icons }}
        saved={props.places}
        settled={props.settled}
        cards={props.cards}
        heard={props.words}
        lit={lit()}
        away={away()}
        askKey={props.askKey}
        tick={props.tick}
        dpr={page().dpr}
        height={page().height}
        text={page().text}
        format={props.format}
      />
    </div>
  );
}
