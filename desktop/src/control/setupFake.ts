/** A setup store for tests: what it says is set by hand, and what is asked
 * of it is counted. */
import { createSignal } from "solid-js";
import { vi } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import {
  parseBringStatus, parsePlaces, parseSetupOllama, parseSetupStatus, type Bot, type BringStatus, type Failed, type Place, type SetupModels, type SetupOllama, type SetupStatus,
} from "./setup";
import type { SetupStore } from "./setupStore";

export const SAMPLES = fixture.setupSamples;
export const STATUS = parseSetupStatus(SAMPLES.fresh)!;
export const DONE = parseSetupStatus(SAMPLES.done)!;
export const OLLAMA = parseSetupOllama(SAMPLES.ollama)!;
export const PARIS = parsePlaces(SAMPLES.places)![0];
const { none, notHis, found, bringing, brought } = fixture.bringSamples;
export const BRING = {
  none: parseBringStatus(none)!, notHis: parseBringStatus(notHis)!, found: parseBringStatus(found)!,
  bringing: parseBringStatus(bringing)!, brought: parseBringStatus(brought)!,
};

export function fakeSetup(more: { status?: SetupStatus | null; ollama?: SetupOllama | null; noOllama?: Failed | null; another?: boolean | null } = {}) {
  const [status, setStatus] = createSignal<SetupStatus | null>(more.status === undefined ? STATUS : more.status);
  const [unread, setUnread] = createSignal<string | null>(null);
  const [ollama, setOllama] = createSignal<SetupOllama | null>(more.ollama === undefined ? OLLAMA : more.ollama);
  const [noOllama, setNoOllama] = createSignal<Failed | null>(more.noOllama ?? null);
  const [models, setModels] = createSignal<SetupModels | null>(status()?.models ?? null);
  const [another, setAnother] = createSignal<boolean | null>(more.another === undefined ? false : more.another);
  const [bring, setBring] = createSignal<BringStatus | null>(null);
  const store = {
    status, unread, ollama, noOllama, models, another, bring,
    readBring: vi.fn(async () => {}),
    findHim: vi.fn(async (): Promise<string | null> => null),
    bringHim: vi.fn(async (): Promise<string | null> => null),
    read: vi.fn(async () => {}),
    look: vi.fn(async () => {}),
    sparing: vi.fn(async (): Promise<string | null> => null),
    get: vi.fn(async (): Promise<string | null> => null),
    stop: vi.fn(async (): Promise<string | null> => null),
    check: vi.fn(async (): Promise<{ bot: Bot } | { failed: Failed }> => ({ failed: { why: "refused", say: "No." } })),
    keep: vi.fn(async (): Promise<string | null> => null),
    forget: vi.fn(async (): Promise<string | null> => null),
    open: vi.fn(async (): Promise<string | null> => null),
    choose: vi.fn(async (): Promise<string | null> => null),
    settled: vi.fn(async (): Promise<unknown> => null),
    findPlace: vi.fn(async (): Promise<{ places: Place[] } | { failed: Failed }> => ({ places: [PARIS] })),
    openSettings: vi.fn(async (): Promise<string | null> => null),
    openPanel: vi.fn(async (): Promise<string | null> => null),
    openChat: vi.fn(async (): Promise<string | null> => null),
    lookForAnother: vi.fn(async () => {}),
    hear: vi.fn(async () => () => {}),
  };
  return { store: store as typeof store & SetupStore, setStatus, setUnread, setOllama, setNoOllama, setModels, setAnother, setBring };
}
