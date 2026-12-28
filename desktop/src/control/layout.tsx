/**
 * The control window's page shape, after DivoraVoice's Settings: a section
 * is a sigil, its plain name, his line for it and one that says more, then
 * a panel of rows, each a label (and a line saying more) with its control
 * on the right.
 */
import { createContext, createEffect, createMemo, createSignal, createUniqueId, For, on, onCleanup, onMount, Show, splitProps, useContext, type JSX } from "solid-js";
import { Sigil } from "../divora/sigils/Sigil";
import type { AnchorId, SectionId, Spot } from "./api";
import type { Failures } from "./failures";
import { FMark } from "../shared/FMark";
import { plainly } from "./notes";
import { begins, mentions, NAMED } from "./places";

/** The way to a place in Settings, for what is drawn among its sections.
 * The first run gives none: its links would end it halfway. */
export const Goes = createContext<(to: Spot) => void>();

/** Words as they are, but that "Settings › Voice" among them goes there,
 * where there is a way to go. */
export function Linked(props: { text: string }): JSX.Element {
  const go = useContext(Goes);
  if (!go) return <>{props.text}</>;
  // The same words said again draw nothing anew: a link keeps the focus.
  const text = createMemo(() => props.text);
  return (
    <For each={mentions(text())}>
      {(piece) =>
        typeof piece === "string" ? (
          piece
        ) : (
          <button type="button" class="goes" onClick={() => go(piece.to)}>
            {piece.said}
          </button>
        )
      }
    </For>
  );
}

/** What went wrong lately, for the rows to say their own (failures.ts). */
export const Failing = createContext<Failures>();

/** What a section asks for by itself and was refused, each for the row it
 * was pressed on (Row's `failed`): kept as the others are, until it is tried
 * again or the window is closed. */
export function createRefusals<What extends string>(): {
  said(what: What): string | null;
  /** `why` is null as it is tried, and once it went through. */
  say(what: What, why: string | null): void;
} {
  type Said = Partial<Record<What, string | null>>;
  const [all, setAll] = createSignal<Said>({});
  const failures = useContext(Failing);
  createEffect(on(() => failures?.closed(), () => setAll({}), { defer: true }));
  return {
    said: (what) => all()[what] ?? null,
    say: (what, why) => void setAll((was) => ({ ...was, [what]: why }) as Said),
  };
}

/** A row's title and its line (while it has one), by their ids, for the
 * buttons on it. */
const OnRow = createContext<{ title: string; desc(): string }>();

/**
 * A row's button (plan 22, R23). It is described by its row's title, so
 * what is read out is "Open, Fritz's logs", but for one whose own label says
 * it all. While it can't be pressed (`can` is false) it is unavailable
 * rather than disabled: the focus can still come to it, or stay on it, and
 * its row's line, which says what it waits for, is read out with it, or its
 * own `title`, where that is what says so.
 */
export function Act(
  props: Omit<JSX.ButtonHTMLAttributes<HTMLButtonElement>, "type" | "disabled" | "aria-disabled" | "aria-describedby" | "onClick"> & {
    can?: boolean;
    /** Its row's line says something new to whoever comes to it: read out
     * with it though it can be pressed. */
    reads?: boolean;
    onClick(e: MouseEvent & { currentTarget: HTMLButtonElement }): void;
  },
): JSX.Element {
  const [own, rest] = splitProps(props, ["can", "reads", "onClick"]);
  const row = useContext(OnRow);
  const waits = () => own.can === false;
  const says = () => [rest["aria-label"] ? "" : row?.title, (waits() && !rest.title) || own.reads ? row?.desc() : ""].filter(Boolean).join(" ");
  return (
    <button
      {...rest}
      type="button"
      aria-disabled={waits() || undefined}
      aria-describedby={says() || undefined}
      onClick={(e) => waits() || own.onClick(e)}
    />
  );
}

/** What went wrong, the plain sentence first (notes.ts). */
export function Plainly(props: { text: string }): JSX.Element {
  const said = createMemo(() => plainly(props.text));
  return (
    <>
      <b class="note-plain">
        <Linked text={said().plain} />
      </b>
      <Show when={said().why}>
        {(why) => (
          <>
            {" "}
            <span class="note-why">
              <Linked text={why()} />
            </span>
          </>
        )}
      </Show>
    </>
  );
}

function Alert(props: { id?: string; text: string }): JSX.Element {
  return (
    <div class="note row-alert" role="alert" id={props.id}>
      <Sigil name="warning" size={14} class="note-sigil" />
      <span>
        <Plainly text={props.text} />
      </span>
    </div>
  );
}

export function Row(props: {
  title: string;
  desc?: string;
  /** Said in place of `desc`, as an alert: what is wrong with this row. */
  alert?: string | null;
  /** What it does, by the name its failures go by: one is said under its
   * line until it is tried again (failures.ts). */
  act?: string;
  /** What went wrong doing it, where its section keeps that (createRefusals):
   * said under its line too, which may be what its button waits for. */
  failed?: string | null;
  /** The title says how something goes: a change of it is read out. */
  live?: boolean;
  /** What came of what its button did, under its line: read out as it
   * comes. Given (null before there is any) by a row that has one. */
  outcome?: string | null;
  /** It is there to be read out alone: the row shows it some other way. */
  unseen?: boolean;
  /** Greyed: it waits for a row before it. */
  waiting?: boolean;
  /** A place to go to: its title takes the focus on arriving. */
  id?: AnchorId;
  children?: JSX.Element;
}): JSX.Element {
  const id = createUniqueId();
  const says = { title: `${id}-title`, desc: `${id}-desc` };
  const failures = useContext(Failing);
  createEffect(() => {
    if (props.act && failures) onCleanup(failures.shows(props.act));
  });
  return (
    <div class="row" classList={{ waiting: props.waiting === true }} id={props.id}>
      <div class="row-text">
        <div class="row-title" id={says.title} aria-live={props.live ? "polite" : undefined} tabindex={props.id ? -1 : undefined}>
          {props.title}
        </div>
        <Show
          when={props.alert}
          fallback={
            <Show when={props.desc}>
              <div class="row-desc" id={says.desc}>
                <Linked text={props.desc!} />
              </div>
            </Show>
          }
        >
          {(said) => <Alert id={says.desc} text={said()} />}
        </Show>
        <Show when={props.outcome !== undefined}>
          <div class="row-outcome" classList={{ unseen: props.unseen === true }} role="status">
            {props.outcome}
          </div>
        </Show>
        <Show when={failures?.said(props.act) ?? props.failed}>{(said) => <Alert text={said()} />}</Show>
      </div>
      <OnRow.Provider value={{ title: says.title, desc: () => (props.alert || props.desc ? says.desc : "") }}>
        <div class="row-control">{props.children}</div>
      </OnRow.Provider>
    </div>
  );
}

/** How soon after a question shows a click is still the hand that asked. */
const SAME_HAND_MS = 500;

/**
 * Tells an answer to a question from the click that asked it. A question
 * shows where its button was, so the second half of a double-click there
 * may land on the act, and answered it unread. That half counts as a second
 * click, or, where the hand moved between the two, comes too soon to be an
 * answer. A key, or a screen reader's press, counts no clicks: it is always
 * meant, for the focus has gone to the way back by then.
 */
export function createAnswer(): { shown(): void; meant(e: MouseEvent): boolean } {
  let since = -Infinity;
  return {
    shown: () => {
      since = performance.now();
    },
    meant: (e) => e.detail === 0 || (e.detail === 1 && e.timeStamp - since >= SAME_HAND_MS),
  };
}

/**
 * A row that asks before something hard to undo (plan 22, R8), shown in
 * place of what it asks about, as Discord's owner check asks: what will
 * happen, then the way back and the act. The way back takes the focus as
 * it shows, so a second Enter or Space keeps things as they are, and Esc
 * presses it too; the question and what follows are the group's name and
 * description, read out with it. A double-click on what asked is no answer.
 */
export function Confirm(props: {
  title: string;
  desc: string;
  /** The way back's words, and the act's. */
  keep: string;
  act: string;
  /** The act loses something (a key, a token): the danger button. */
  danger?: boolean;
  /** A second act, with more lost, after the first: its words. */
  also?: string;
  onKeep(): void;
  onAct(): void;
  onAlso?(): void;
}): JSX.Element {
  const id = createUniqueId();
  let back: HTMLButtonElement | undefined;
  const answer = createAnswer();
  onMount(() => {
    answer.shown();
    back?.focus();
  });
  return (
    <div
      class="row confirm"
      role="group"
      aria-labelledby={`${id}-title`}
      aria-describedby={`${id}-desc`}
      onKeyDown={(e) => {
        if (e.key !== "Escape") return;
        e.preventDefault();
        e.stopPropagation();
        props.onKeep();
      }}
    >
      <div class="row-text">
        <div class="row-title" id={`${id}-title`}>
          {props.title}
        </div>
        <div class="row-desc" id={`${id}-desc`}>
          {props.desc}
        </div>
      </div>
      <div class="row-control">
        <div class="row-line">
          <button ref={back} type="button" class="btn btn-secondary" onClick={() => props.onKeep()}>
            {props.keep}
          </button>
          <button type="button" class={props.danger ? "btn btn-danger" : "btn btn-primary"} onClick={(e) => answer.meant(e) && props.onAct()}>
            {props.act}
          </button>
          <Show when={props.also}>
            <button type="button" class={props.danger ? "btn btn-danger" : "btn btn-primary"} onClick={(e) => answer.meant(e) && props.onAlso?.()}>
              {props.also}
            </button>
          </Show>
        </div>
      </div>
    </div>
  );
}

/** Which sections' Advanced this window had open, in its page's own
 * storage: how the window was left is no setting of his. */
export const ADVANCED_KEY = "fritz.advanced";

function openOnes(): unknown[] {
  try {
    const kept: unknown = JSON.parse(localStorage.getItem(ADVANCED_KEY) ?? "[]");
    return Array.isArray(kept) ? kept : [];
  } catch {
    return [];
  }
}

const ADVANCED = "Advanced";

/** A section's rows for whoever looks after him rather than talks to him
 * (plan 22, R21): closed until it's opened, and then left as it was. What
 * goes wrong is never said here alone. */
export function Advanced(props: { id: SectionId; children: JSX.Element }): JSX.Element {
  const keep = (open: boolean): void => {
    const others = openOnes().filter((id) => id !== props.id);
    try {
      localStorage.setItem(ADVANCED_KEY, JSON.stringify(open ? [...others, props.id] : others));
    } catch {
      // Not kept, it is closed the next time.
    }
  };
  return (
    <details class="fold" open={openOnes().includes(props.id)} onToggle={(e) => keep(e.currentTarget.open)}>
      <summary aria-label={`${ADVANCED}, ${NAMED[props.id].name}`}>{ADVANCED}</summary>
      {props.children}
    </details>
  );
}

export function Section(props: {
  id: SectionId;
  /** His line for it, under its plain name. */
  line: string;
  desc: string;
  children: JSX.Element;
  /** What comes after its panel, in panels of its own. */
  more?: JSX.Element;
  /** Keys for the section as a whole, wherever in it the focus is. */
  onKeyDown?(e: KeyboardEvent): void;
  onKeyUp?(e: KeyboardEvent): void;
}): JSX.Element {
  return (
    <section class="section" id={props.id} onKeyDown={(e) => props.onKeyDown?.(e)} onKeyUp={(e) => props.onKeyUp?.(e)}>
      <Show when={begins(props.id)}>
        {(group) => (
          <div class="group-rule" aria-hidden="true">
            <Show when={group().sigil} fallback={<FMark size={24} as="disc" />}>
              {(sigil) => <Sigil name={sigil()} size={20} />}
            </Show>
          </div>
        )}
      </Show>
      <div class="section-head">
        <Sigil name={NAMED[props.id].sigil} size={19} class="section-sigil" />
        <h2 tabindex="-1">{NAMED[props.id].name}</h2>
        <p class="section-line">{props.line}</p>
      </div>
      <p class="section-desc">{props.desc}</p>
      <div class="panel">{props.children}</div>
      {props.more}
    </section>
  );
}
