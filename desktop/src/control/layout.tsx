/**
 * The control window's page shape, DivoraVoice's Settings: a section is a
 * sigil, an eyebrow, a title and a line, then a panel of rows, each a label
 * (and a line saying more) with its control on the right.
 */
import { createUniqueId, onMount, Show, type JSX } from "solid-js";
import { Sigil, type SigilName } from "../divora/sigils/Sigil";
import type { SectionId } from "./api";

export function Row(props: {
  title: string;
  desc?: string;
  /** Said in place of `desc`, as an alert: what went wrong on this row. */
  alert?: string | null;
  /** The title says how something goes: a change of it is read out. */
  live?: boolean;
  /** Greyed: it waits for a row before it. */
  waiting?: boolean;
  children?: JSX.Element;
}): JSX.Element {
  return (
    <div class="row" classList={{ waiting: props.waiting === true }}>
      <div class="row-text">
        <div class="row-title" aria-live={props.live ? "polite" : undefined}>
          {props.title}
        </div>
        <Show
          when={props.alert}
          fallback={
            <Show when={props.desc}>
              <div class="row-desc">{props.desc}</div>
            </Show>
          }
        >
          {(said) => (
            <div class="row-desc row-alert" role="alert">
              <Sigil name="warning" size={13} class="row-alert-sigil" />
              {said()}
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

export function Section(props: {
  id: SectionId;
  sigil?: SigilName;
  eyebrow: string;
  title: string;
  desc: string;
  children: JSX.Element;
  /** What comes after its panel, in panels of its own. */
  more?: JSX.Element;
}): JSX.Element {
  return (
    <section class="section" id={props.id}>
      <div class="section-head">
        <Show when={props.sigil}>
          {(name) => <Sigil name={name()} size={19} class="section-sigil" />}
        </Show>
        <div>
          <div class="eyebrow">{props.eyebrow}</div>
          <h2>{props.title}</h2>
        </div>
      </div>
      <p class="section-desc">{props.desc}</p>
      <div class="panel">{props.children}</div>
      {props.more}
    </section>
  );
}
