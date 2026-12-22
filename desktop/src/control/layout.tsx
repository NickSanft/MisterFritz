/**
 * The control window's page shape, after DivoraVoice's Settings: a section
 * is a sigil, its plain name, his line for it and one that says more, then
 * a panel of rows, each a label (and a line saying more) with its control
 * on the right.
 */
import { createContext, createMemo, createUniqueId, For, onMount, Show, useContext, type JSX } from "solid-js";
import { Sigil } from "../divora/sigils/Sigil";
import type { AnchorId, SectionId, Spot } from "./api";
import { mentions, NAMED } from "./places";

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

export function Row(props: {
  title: string;
  desc?: string;
  /** Said in place of `desc`, as an alert: what went wrong on this row. */
  alert?: string | null;
  /** The title says how something goes: a change of it is read out. */
  live?: boolean;
  /** Greyed: it waits for a row before it. */
  waiting?: boolean;
  /** A place to go to: its title takes the focus on arriving. */
  id?: AnchorId;
  children?: JSX.Element;
}): JSX.Element {
  return (
    <div class="row" classList={{ waiting: props.waiting === true }} id={props.id}>
      <div class="row-text">
        <div class="row-title" aria-live={props.live ? "polite" : undefined} tabindex={props.id ? -1 : undefined}>
          {props.title}
        </div>
        <Show
          when={props.alert}
          fallback={
            <Show when={props.desc}>
              <div class="row-desc">
                <Linked text={props.desc!} />
              </div>
            </Show>
          }
        >
          {(said) => (
            <div class="row-desc row-alert" role="alert">
              <Sigil name="warning" size={13} class="row-alert-sigil" />
              <span>
                <Linked text={said()} />
              </span>
            </div>
          )}
        </Show>
      </div>
      <div class="row-control">{props.children}</div>
    </div>
  );
}

/**
 * A row that asks before something hard to undo (plan 22, R8), shown in
 * place of what it asks about, as Discord's owner check asks: what will
 * happen, then the way back and the act. The way back takes the focus as
 * it shows, so a second Enter or Space keeps things as they are, and Esc
 * presses it too; the question and what follows are the group's name and
 * description, read out with it.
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
  onMount(() => back?.focus());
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
          <button type="button" class={props.danger ? "btn btn-danger" : "btn btn-primary"} onClick={() => props.onAct()}>
            {props.act}
          </button>
          <Show when={props.also}>
            <button type="button" class={props.danger ? "btn btn-danger" : "btn btn-primary"} onClick={() => props.onAlso?.()}>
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
}): JSX.Element {
  return (
    <section class="section" id={props.id}>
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
