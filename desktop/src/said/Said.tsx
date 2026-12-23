/**
 * What he said (plans/22-desktop-ux-research.md, R3): this session's last
 * twenty exchanges, oldest first, in a window of its own, so a reply that
 * faded from his bubble can be read again or copied. The shell keeps them,
 * in memory only (src-tauri/src/said.rs).
 *
 * Dragged by its header; Close or Esc hides it and gives the keyboard
 * back. Read by a screen reader as a log: what arrives is said as it
 * comes. Nothing in it moves.
 */
import { For, Show, createEffect, createSignal, on, onCleanup, onMount, type Accessor } from "solid-js";
import type { Entry } from "./api";
import { COPIED, COPY, CUT, EMPTY, TITLE, asideOf, copyOf, kindOf, piecesOf, replyOf, timeOf } from "./view";

/** How long Copied shows on the button, in milliseconds. */
export const COPIED_MS = 1500;
/** Within this much of the end, the list follows what comes. */
const NEAR_END_PX = 48;

export interface SaidProps {
  entries: Accessor<readonly Entry[]>;
  close: () => void;
  copy: (text: string) => Promise<void>;
  /** A link's click: the shell opens it in the owner's browser. */
  open: (url: string) => void;
}

/** `text` with each web link in it as a link, its address as its words, so
 * where it goes is what it says. A click asks the shell; the window itself
 * never goes anywhere. */
function Linked(props: { text: string; open: (url: string) => void }) {
  return (
    <For each={piecesOf(props.text)}>
      {(p) =>
        typeof p === "string" ? (
          p
        ) : (
          <a
            class="said-link"
            href={p.url}
            onClick={(e) => {
              e.preventDefault();
              props.open(p.url);
            }}
          >
            {p.url}
          </a>
        )
      }
    </For>
  );
}

export function Said(props: SaidProps) {
  const [copied, setCopied] = createSignal<number | null>(null);
  let list: HTMLOListElement | undefined;
  let timer: ReturnType<typeof setTimeout> | undefined;

  // At the end already (or closed and opened again), the newest comes into
  // view; reading back up, it stays where it is.
  let atEnd = true;
  const onScroll = () => {
    if (list) atEnd = list.scrollHeight - list.scrollTop - list.clientHeight < NEAR_END_PX;
  };

  // Closed, it opens again at the end, where what came meanwhile is.
  const close = () => {
    atEnd = true;
    if (list) list.scrollTop = list.scrollHeight;
    props.close();
  };
  const keydown = (e: KeyboardEvent) => {
    if (e.key === "Escape" && !e.repeat) {
      e.preventDefault();
      close();
    }
  };
  onMount(() => window.addEventListener("keydown", keydown));
  onCleanup(() => {
    window.removeEventListener("keydown", keydown);
    clearTimeout(timer);
  });

  createEffect(
    on(
      () => props.entries().length && props.entries()[props.entries().length - 1]?.n,
      () => {
        if (list && atEnd) list.scrollTop = list.scrollHeight;
      },
    ),
  );

  const copy = (e: Entry) => {
    void props.copy(copyOf(e)).then(
      () => {
        setCopied(e.n);
        clearTimeout(timer);
        timer = setTimeout(() => setCopied(null), COPIED_MS);
      },
      () => undefined,
    );
  };

  return (
    <main class="said">
      <header class="said-head" data-tauri-drag-region>
        <h1 class="said-title" data-tauri-drag-region>
          {TITLE}
        </h1>
        <button type="button" class="said-close" onClick={close}>
          Close
        </button>
      </header>
      <Show when={props.entries().length === 0}>
        <p class="said-empty">{EMPTY}</p>
      </Show>
      {/* There from the start: a screen reader reads what comes to a live
          region, not one that comes with its first words already in it. */}
      <ol class="said-list" role="log" aria-live="polite" aria-label={TITLE} ref={list} onScroll={onScroll}>
        <For each={props.entries()}>
          {(e) => (
            <li class="said-entry" classList={{ "is-cut": e.cut, [`is-${e.kind}`]: true }}>
              <div class="said-meta">
                <time dateTime={new Date(e.at).toISOString()}>{timeOf(e.at)}</time>
                <Show when={kindOf(e)}>{(k) => <span class="said-kind">{k()}</span>}</Show>
                <Show when={e.cut}>
                  <span class="said-cut">{CUT}</span>
                </Show>
                <button type="button" class="said-copy" aria-label={`${COPY}, ${timeOf(e.at)}`} onClick={() => copy(e)}>
                  {copied() === e.n ? COPIED : COPY}
                </button>
              </div>
              <Show when={e.asked}>
                {(a) => (
                  <p class="said-asked">
                    <Linked text={a()} open={props.open} />
                  </p>
                )}
              </Show>
              <Show when={replyOf(e)}>
                {(r) => (
                  <p class="said-reply">
                    <Linked text={r()} open={props.open} />
                  </p>
                )}
              </Show>
              <Show when={e.apology}>
                {(a) => (
                  <p class="said-apology">
                    <Linked text={a()} open={props.open} />
                  </p>
                )}
              </Show>
              <Show when={asideOf(e)}>
                {(s) => (
                  <p class="said-aside">
                    <Linked text={s()} open={props.open} />
                  </p>
                )}
              </Show>
            </li>
          )}
        </For>
      </ol>
    </main>
  );
}
