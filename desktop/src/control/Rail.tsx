/**
 * The list of Settings' sections down its side (plan 22, R10), in groups,
 * by their plain names: a click goes to a section, and the one being read
 * is marked as the page scrolls. In a narrow window only the sigils show,
 * each with its name as its tooltip and to a screen reader (control.css).
 */
import { createSignal, createUniqueId, For, onCleanup, onMount, type Accessor, type JSX } from "solid-js";
import { Sigil } from "../divora/sigils/Sigil";
import { SECTIONS, type SectionId, type Spot } from "./api";
import { Goes } from "./layout";
import { GROUPS, NAMED, reading, sectionOf } from "./places";

export function Rail(props: {
  /** The ones on the page. */
  sections: readonly SectionId[];
  at: SectionId;
  go(to: SectionId): void;
}): JSX.Element {
  const id = createUniqueId();
  return (
    <nav class="rail" aria-label="Settings' sections">
      <For each={GROUPS}>
        {(group, i) => (
          <div class="rail-group">
            <div class="rail-name" id={`${id}-${i()}`}>
              {group.name}
            </div>
            <ul aria-labelledby={`${id}-${i()}`}>
              <For each={group.sections.filter((s) => props.sections.includes(s))}>
                {(s) => (
                  <li>
                    <button
                      type="button"
                      class="rail-item"
                      title={NAMED[s].name}
                      aria-current={props.at === s ? "true" : undefined}
                      onClick={() => props.go(s)}
                    >
                      <Sigil name={NAMED[s].sigil} size={16} />
                      <span class="rail-label">{NAMED[s].name}</span>
                    </button>
                  </li>
                )}
              </For>
            </ul>
          </div>
        )}
      </For>
    </nav>
  );
}

/** The sections in one page, their list beside them, and the way to any of
 * them for the links among their rows. */
export function Sections(props: { going: Going; sections: readonly SectionId[]; children: JSX.Element }): JSX.Element {
  // Another size of window has another section in its upper third.
  const sized = () => props.going.scrolled();
  onMount(() => window.addEventListener("resize", sized));
  onCleanup(() => window.removeEventListener("resize", sized));
  return (
    <Goes.Provider value={props.going.go}>
      <div class="settings">
        <Rail sections={props.sections} at={props.going.at()} go={props.going.go} />
        <main class="sections" ref={props.going.view} onScroll={props.going.scrolled}>
          {props.children}
        </main>
      </div>
    </Goes.Provider>
  );
}

export interface Going {
  /** The section being read. */
  at: Accessor<SectionId>;
  /** Go to a place: it comes to the top of the view, and its heading (or
   * its row's title) takes the focus, so a keyboard or Narrator carries on
   * from there. A place that isn't on the page is its section's, and a
   * section that isn't (one only the brain Fritz runs has) is Brain's,
   * where that is chosen. */
  go(to: Spot): void;
  /** The scroller, as it is made. */
  view(el: HTMLElement): void;
  /** It was scrolled, or its height changed. */
  scrolled(): void;
}

/** Where the page is, and the way to its places. */
export function createGoing(): Going {
  const [at, setAt] = createSignal<SectionId>(SECTIONS[0]);
  let view: HTMLElement | undefined;
  /** Where a jump left the view. What it went to stays marked until the
   * view moves from there: near the page's end a section can't come to the
   * top, and what is there instead isn't what the owner asked for. */
  let held: number | null = null;
  return {
    at,
    go(to) {
      const there = [to, sectionOf(to), "brain"].map((id) => view?.querySelector<HTMLElement>(`#${id}`)).find(Boolean);
      if (!view || !there) return;
      // Never smoothly: motion here follows the theme, and this is a jump,
      // not a flourish.
      there.scrollIntoView({ block: "start" });
      there.querySelector<HTMLElement>('[tabindex="-1"]')?.focus({ preventScroll: true });
      held = view.scrollTop;
      setAt(sectionOf(there.id as Spot));
    },
    view(el) {
      view = el;
      held = null;
      setAt(SECTIONS[0]);
    },
    scrolled() {
      if (!view) return;
      if (held !== null && Math.abs(view.scrollTop - held) < 1) return;
      held = null;
      const from = view.getBoundingClientRect().top;
      const tops = SECTIONS.map((s) => (view!.querySelector(`#${s}`)?.getBoundingClientRect().top ?? Infinity) - from);
      setAt(SECTIONS[reading(tops, view.clientHeight, view.scrollHeight - view.clientHeight - view.scrollTop)]);
    },
  };
}
