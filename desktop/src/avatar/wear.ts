/**
 * Which model he wears, in order (plans/18-fritz-model.md, Load order): the
 * owner's own, if there is one; his own body, which ships with the app; and
 * the placeholder, the last resort, if even that won't load. Each step is
 * tried whole, the file read and then parsed, so a broken file is passed
 * over like a missing one.
 */
import { ARMS, HIS_ARMS, VrmActor } from "./VrmActor";
import { vrmFetchError, type Wearing } from "./status";

/** The models that ship with the app, in public/. */
export type Shipped = Exclude<Wearing, "export">;

/** One of them, as the app has it. */
export async function shipped(name: Shipped): Promise<ArrayBuffer> {
  const r = await fetch(`/${name}.vrm`);
  if (!r.ok) throw new Error(`/${name}.vrm: ${r.status}`);
  return r.arrayBuffer();
}

export interface Sources<T> {
  /** The owner's model; rejects with "none" when there isn't one. */
  owners(): Promise<ArrayBuffer>;
  shipped(name: Shipped): Promise<ArrayBuffer>;
  load(bytes: ArrayBuffer, as: Wearing): Promise<T>;
}

export interface Worn<T> {
  model: T;
  wearing: Wearing;
  /** Why he isn't in the model meant for him: the owner's, when there is
   * one, else his own body. null when he is. */
  error: string | null;
}

/** A model's body: his own hangs his arms as it was made to. */
export function loadAs(bytes: ArrayBuffer, as: Wearing, random?: () => number): Promise<VrmActor> {
  return VrmActor.load(bytes, random, as === "fritz" ? HIS_ARMS : ARMS);
}

const said = (e: unknown) => (e instanceof Error ? e.message : String(e));

export async function wear<T>(from: Sources<T>): Promise<Worn<T>> {
  let error: string | null = null;
  let owners: ArrayBuffer | null = null;
  try {
    owners = await from.owners();
  } catch (e) {
    error = vrmFetchError(e); // null: there's none, which is no error
  }
  if (owners) {
    try {
      return { model: await from.load(owners, "export"), wearing: "export", error: null };
    } catch (e) {
      console.error("avatar: couldn't load the owner's model; trying his own body", e);
      error = said(e);
    }
  }
  try {
    return { model: await from.load(await from.shipped("fritz"), "fritz"), wearing: "fritz", error };
  } catch (e) {
    console.error("avatar: couldn't load his own body; using the placeholder", e);
    error ??= said(e);
  }
  return { model: await from.load(await from.shipped("placeholder"), "placeholder"), wearing: "placeholder", error };
}
