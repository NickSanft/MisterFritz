/** A setup store for tests: what it says is set by hand, and what is asked
 * of it is counted. */
import { createSignal } from "solid-js";
import { vi } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import { parseSetupOllama, parseSetupStatus, type Bot, type Failed, type SetupModels, type SetupOllama, type SetupStatus } from "./setup";
import type { SetupStore } from "./setupStore";

export const SAMPLES = fixture.setupSamples;
export const STATUS = parseSetupStatus(SAMPLES.fresh)!;
export const DONE = parseSetupStatus(SAMPLES.done)!;
export const OLLAMA = parseSetupOllama(SAMPLES.ollama)!;

export function fakeSetup(more: { status?: SetupStatus | null; ollama?: SetupOllama | null; noOllama?: Failed | null; another?: boolean | null } = {}) {
  const [status, setStatus] = createSignal<SetupStatus | null>(more.status === undefined ? STATUS : more.status);
  const [unread, setUnread] = createSignal<string | null>(null);
  const [ollama, setOllama] = createSignal<SetupOllama | null>(more.ollama === undefined ? OLLAMA : more.ollama);
  const [noOllama, setNoOllama] = createSignal<Failed | null>(more.noOllama ?? null);
  const [models, setModels] = createSignal<SetupModels | null>(status()?.models ?? null);
  const [another, setAnother] = createSignal<boolean | null>(more.another === undefined ? false : more.another);
  const store = {
    status, unread, ollama, noOllama, models, another,
    read: vi.fn(async () => {}),
    look: vi.fn(async () => {}),
    get: vi.fn(async (): Promise<string | null> => null),
    stop: vi.fn(async (): Promise<string | null> => null),
    check: vi.fn(async (): Promise<{ bot: Bot } | { failed: Failed }> => ({ failed: { why: "refused", say: "No." } })),
    keep: vi.fn(async (): Promise<string | null> => null),
    forget: vi.fn(async (): Promise<string | null> => null),
    open: vi.fn(async (): Promise<string | null> => null),
    lookForAnother: vi.fn(async () => {}),
    hear: vi.fn(async () => () => {}),
  };
  return { store: store as typeof store & SetupStore, setStatus, setUnread, setOllama, setNoOllama, setModels, setAnother };
}
