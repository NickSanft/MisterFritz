/**
 * How far he is set up, kept for the window: his models go on downloading
 * whichever step shows, or none. Each answer of the shell's is read here,
 * and a late one never undoes what it has said since.
 *
 * His bot's token passes through `check` on its way to the shell. Nothing
 * here keeps it.
 */
import { createSignal, type Accessor } from "solid-js";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import {
  BRING_STATUS_EVENT, SETUP_MODELS_EVENT, brainAlreadyHere, bringOver, bringStatus, checkDiscord, chooseSetting, failure, findPlace, forgetDiscord, getModels, keepDiscord,
  lookToBring, openHisChat, openHisPanel, openHisSettings, openPage, parseBringStatus, parseSetupModels, setOllamaMemory, setupOllama, setupStatus, stopModels, type Bot,
  type BringStatus, type Choice, type Failed, type Mind, type Page, type Place, type SetupModels, type SetupOllama, type SetupStatus,
} from "./setup";

export interface SetupStore {
  /** How it all stands; null before the shell has said. */
  status: Accessor<SetupStatus | null>;
  /** Why the shell couldn't say. */
  unread: Accessor<string | null>;
  /** Ask it again. */
  read(): Promise<void>;
  /** Ollama, as it was found last; null while it isn't. */
  ollama: Accessor<SetupOllama | null>;
  /** Why it wasn't; null before the first look. */
  noOllama: Accessor<Failed | null>;
  /** Look for it, unless somebody is looking. */
  look(): Promise<void>;
  /** Have it hold less of this PC's memory for old prompts, or no longer;
   * null once that is so, else why it isn't. */
  sparing(on: boolean): Promise<string | null>;
  /** How far his models are, anew as they go. */
  models: Accessor<SetupModels | null>;
  /** Get those for `mind`; null once it has begun, else why it didn't. */
  get(mind: Mind, pictures: boolean): Promise<string | null>;
  stop(): Promise<string | null>;
  /** Whose bot `token` is, or with none, whose the one he has is. */
  check(token: string | null): Promise<{ bot: Bot } | { failed: Failed }>;
  /** Keep the token just checked; null once it is, else why it isn't. */
  keep(owner: string | null): Promise<string | null>;
  forget(): Promise<string | null>;
  open(page: Page): Promise<string | null>;
  /** Set one of his settings; null once it is, else why it isn't. One after
   * another, in the order they were chosen; one with a newer choice of the
   * same setting queued behind it is passed over (null), since each starts
   * his brain again (plan 22, R9). */
  choose(choice: Choice): Promise<string | null>;
  /** Once the last of them is kept, or refused, and read back. */
  settled(): Promise<unknown>;
  /** The places called `name`. */
  findPlace(name: string): Promise<{ places: Place[] } | { failed: Failed }>;
  /** Open his settings file, or his panel; null once it is, else why not. */
  openSettings(): Promise<string | null>;
  openPanel(): Promise<string | null>;
  openChat(): Promise<string | null>;
  /** Whether a brain the owner runs answers on this PC; null till asked. */
  another: Accessor<boolean | null>;
  lookForAnother(): Promise<void>;
  /** How bringing over what he knows stands; null before the shell has said. */
  bring: Accessor<BringStatus | null>;
  readBring(): Promise<void>;
  /** Have the owner choose the folder he was run from; null once what is
   * there is known, or nothing was chosen, else why it isn't. */
  findHim(): Promise<string | null>;
  /** Bring over what was found; null once that has begun, else why not. */
  bringHim(): Promise<string | null>;
  /** Hear how his models go, and his being brought over, until the answer
   * is called. */
  hear(): Promise<UnlistenFn>;
}

export function createSetup(): SetupStore {
  const [status, setStatus] = createSignal<SetupStatus | null>(null);
  const [unread, setUnread] = createSignal<string | null>(null);
  const [ollama, setOllama] = createSignal<SetupOllama | null>(null);
  const [noOllama, setNoOllama] = createSignal<Failed | null>(null);
  const [models, setModels] = createSignal<SetupModels | null>(null);
  const [another, setAnother] = createSignal<boolean | null>(null);
  const [bring, setBring] = createSignal<BringStatus | null>(null);
  /** What was heard of his models, and the reads asked for, counted: an
   * answer from before either is old. */
  let heard = 0;
  let reads = 0;
  /** What was said of his being brought over, counted alike. */
  let told = 0;
  /** The last setting being changed: the next waits for it, so that what
   * was chosen last is what stays. */
  let choosing: Promise<unknown> = Promise.resolve();
  let settled: Promise<unknown> = choosing;
  /** Each setting's newest choice, by its count. */
  const newest = new Map<string, number>();
  let chosen = 0;
  let looking: Promise<void> | null = null;
  let asking: Promise<void> | null = null;

  const read = async (): Promise<void> => {
    const [events, mine] = [heard, (reads += 1)];
    try {
      const s = await setupStatus();
      if (mine !== reads) return;
      setUnread(s ? null : "Fritz didn't say how far he is set up.");
      if (!s) return;
      setStatus(s);
      if (events === heard) setModels(s.models);
    } catch (e) {
      if (mine === reads) setUnread(failure(e).say);
    }
  };

  const look = (): Promise<void> => {
    looking ??= (async () => {
      try {
        const o = await setupOllama();
        setOllama(o);
        setNoOllama(o ? null : { why: "broken", say: "Fritz didn't say whether Ollama is here." });
      } catch (e) {
        setOllama(null);
        setNoOllama(failure(e));
      } finally {
        looking = null;
      }
    })();
    return looking;
  };

  const took = (m: SetupModels): void => {
    const mine = (heard += 1);
    if (m.running) {
      setModels(m);
      // With all he thinks with here he is set to it, whatever comes after.
      if (m.doing === "ready") void read();
      return;
    }
    // He may think with others now, and Ollama has more of them. Said once
    // that is read, so nothing says in between that they are still to get.
    void look();
    void read().then(() => {
      if (mine === heard) setModels(m);
    });
  };

  /** What came of `act`: null, or the shell's words for why not. */
  const done = (act: () => Promise<unknown>): Promise<string | null> =>
    act().then(() => null, (e: unknown) => failure(e).say);

  /** The shell's answer of how his being brought over stands, unless it
   * has said more since it was asked. */
  const standing = async (ask: () => Promise<BringStatus | null>): Promise<void> => {
    const before = told;
    const s = await ask();
    if (!s || before !== told) return;
    told += 1;
    setBring(s);
  };

  return {
    status,
    unread,
    read,
    ollama,
    noOllama,
    look,
    sparing: (on) =>
      done(async () => {
        const memory = await setOllamaMemory(on);
        if (memory) setOllama((o) => o && { ...o, memory });
        else await look();
      }),
    models,
    get: (mind, pictures) =>
      done(async () => {
        const events = heard;
        const m = await getModels(mind, pictures);
        if (m && events === heard) took(m);
      }),
    stop: () => done(stopModels),
    check: async (token) => {
      try {
        const bot = await checkDiscord(token);
        return bot ? { bot } : { failed: { why: "broken", say: "Fritz didn't say whose bot that is. Try again." } };
      } catch (e) {
        return { failed: failure(e) };
      }
    },
    keep: async (owner) => {
      const why = await done(() => keepDiscord(owner));
      await read();
      return why;
    },
    forget: async () => {
      const why = await done(forgetDiscord);
      await read();
      return why;
    },
    open: (page) => done(() => openPage(page)),
    choose: (choice) => {
      const [setting, count] = [Object.keys(choice)[0] ?? "", (chosen += 1)];
      newest.set(setting, count);
      const mine = choosing.then(() => (newest.get(setting) === count ? done(() => chooseSetting(choice)) : null));
      choosing = mine;
      const whole = mine.then(async (why) => {
        await read();
        return why;
      });
      settled = whole;
      return whole;
    },
    settled: () => settled,
    findPlace: async (name) => {
      try {
        const places = await findPlace(name);
        return places ? { places } : { failed: { why: "broken", say: "Fritz didn't say where that is. Try again." } };
      } catch (e) {
        return { failed: failure(e) };
      }
    },
    openSettings: () => done(openHisSettings),
    openPanel: () => done(openHisPanel),
    openChat: () => done(openHisChat),
    another,
    lookForAnother: () =>
      (asking ??= brainAlreadyHere()
        .catch(() => false)
        .then((is) => {
          setAnother(is);
          asking = null;
        })),
    bring,
    readBring: () => standing(bringStatus).catch(() => {}),
    findHim: () => done(() => standing(lookToBring)),
    bringHim: () => done(() => standing(bringOver)),
    hear: async () => {
      const each = await Promise.all([
        listen<unknown>(SETUP_MODELS_EVENT, (e) => {
          const m = parseSetupModels(e.payload);
          if (m) took(m);
        }),
        listen<unknown>(BRING_STATUS_EVENT, (e) => {
          const s = parseBringStatus(e.payload);
          if (!s) return;
          told += 1;
          setBring(s);
        }),
      ]);
      return () => each.forEach((stop) => stop());
    },
  };
}
