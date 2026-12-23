/**
 * Settings › Voice's microphone: which there are, and a try of the one
 * chosen, to see that he hears. The shell opens it (audio_in.rs's
 * `try_out`), for ten seconds at most, and says how loud it hears the owner
 * as it goes and how well once it is over; none of what it hears is kept,
 * or comes here.
 */
import { createSignal, type Accessor } from "solid-js";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { LevelMeter, type MeterView } from "../avatar/meter";
import { MIC_LEVEL_EVENT, microphones, parseMicLevel, stopTrying, tryMicrophone, type Heard, type Microphones } from "./api";

const EMPTY: MeterView = { level: 0, peak: 0 };

export interface Microphone {
  /** null until the shell has said. */
  list: Accessor<Microphones | null>;
  /** Why it couldn't. */
  unread: Accessor<string | null>;
  read(): void;
  trying: Accessor<boolean>;
  /** What the meter shows, while it is tried. */
  level: Accessor<MeterView>;
  /** How well he heard, the last time; null before, or when it was stopped
   * before that could be told. */
  heard: Accessor<Heard | null>;
  /** Why it couldn't be tried, the last time. */
  why: Accessor<string | null>;
  start(): Promise<void>;
  /** End the try, if one is on. */
  stop(): void;
  /** What the last came to is about another microphone, or old news. */
  forget(): void;
  /** Hear the shell's levels. */
  hear(): Promise<UnlistenFn>;
}

const said = (e: unknown): string => (typeof e === "string" ? e : String(e));

export function createMicrophone(): Microphone {
  const [list, setList] = createSignal<Microphones | null>(null);
  const [unread, setUnread] = createSignal<string | null>(null);
  const [trying, setTrying] = createSignal(false);
  const [level, setLevel] = createSignal<MeterView>(EMPTY);
  const [heard, setHeard] = createSignal<Heard | null>(null);
  const [why, setWhy] = createSignal<string | null>(null);
  /** The asks of `read`, and the tries: only the latest's answer counts. */
  let asks = 0;
  let tries = 0;
  let meter = new LevelMeter();

  const forget = (): void => {
    setHeard(null);
    setWhy(null);
  };
  return {
    list,
    unread,
    read: () => {
      const mine = ++asks;
      void microphones().then(
        (m) => {
          if (mine !== asks) return;
          setUnread(null);
          if (m) setList(m);
        },
        (e: unknown) => mine === asks && setUnread(`Couldn't tell which microphones there are: ${said(e)}`),
      );
    },
    trying,
    level,
    heard,
    why,
    start: async () => {
      if (trying()) return;
      const mine = ++tries;
      forget();
      meter = new LevelMeter();
      setLevel(EMPTY);
      setTrying(true);
      try {
        const h = await tryMicrophone();
        if (mine === tries) setHeard(h);
      } catch (e) {
        if (mine === tries) setWhy(`Couldn't try it: ${said(e)}`);
      } finally {
        setTrying(false);
      }
    },
    stop: () => {
      if (trying()) void stopTrying().catch(() => {});
    },
    forget: () => {
      // One still on is of the microphone it was begun with.
      tries += 1;
      forget();
    },
    hear: () =>
      listen<unknown>(MIC_LEVEL_EVENT, (e) => {
        const l = parseMicLevel(e.payload);
        if (l === null || !trying()) return;
        const at = performance.now();
        meter.hear(1, l, at);
        setLevel(meter.view(1, at));
      }),
  };
}
