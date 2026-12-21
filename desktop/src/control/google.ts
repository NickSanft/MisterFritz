/**
 * Settings › Google's client (plan 25, W4): what the window checks before
 * it asks the shell to keep one, as the shell checks it again (google.rs;
 * the wire fixture's googleClientChecks holds both to the same samples),
 * and the file Google offers as a client is made, read for its ID and its
 * secret and nothing else.
 */

/** How every Google client's ID ends. */
export const ID_END = ".apps.googleusercontent.com";
/** The longest of each that is taken: an address's longest. */
const MOST = 254;
/** The largest file read for a client: Google's is under a kilobyte. */
export const CLIENT_FILE_MOST = 64 * 1024;

/** A Google client's ID: its project's number and a name, in letters,
 * digits and dashes, then ID_END. */
export const isClientId = (id: string): boolean =>
  id.length <= MOST && id.endsWith(ID_END) && /^[A-Za-z0-9-]+$/.test(id.slice(0, -ID_END.length));

/** A client's secret as Google makes them: letters, digits, - and _. */
export const isClientSecret = (secret: string): boolean =>
  secret.length >= 8 && secret.length <= MOST && /^[A-Za-z0-9_-]+$/.test(secret);

/** An address: a name, one @, and a domain with a dot inside it, in what
 * his settings file keeps as it is. */
export function isAddress(address: string): boolean {
  const at = address.indexOf("@");
  const domain = address.slice(at + 1);
  return (
    at > 0 &&
    address.length <= MOST &&
    !domain.includes("@") &&
    domain.includes(".") &&
    !domain.startsWith(".") &&
    !domain.endsWith(".") &&
    /^[\x21-\x7e]+$/.test(address) &&
    !/["'`\\#$]/.test(address)
  );
}

/** What a client's file gave, or why it gave nothing. */
export type FromFile = { id: string; secret: string } | { why: string };

export const NOT_A_CLIENTS_FILE = "That isn't the file Google offers as a client is made (client_secret_….json).";
export const A_WEB_CLIENT = "That is a Web application's client: make one of type Desktop app.";
export const NO_SECRET_IN_IT = "It holds no secret Fritz can take. Google gives one only as a client is made: make another, and download its file then.";

/** The ID and secret in the text of Google's `client_secret_….json`, a
 * Desktop app's (`installed`); nothing else of it is kept. */
export function clientFromFile(text: string): FromFile {
  let v: unknown;
  try {
    v = JSON.parse(text);
  } catch {
    return { why: NOT_A_CLIENTS_FILE };
  }
  const o = v !== null && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
  const installed = o?.installed;
  if (installed === null || typeof installed !== "object" || Array.isArray(installed)) {
    return { why: o && "web" in o ? A_WEB_CLIENT : NOT_A_CLIENTS_FILE };
  }
  const { client_id: id, client_secret: secret } = installed as Record<string, unknown>;
  if (typeof id !== "string" || !isClientId(id)) return { why: NOT_A_CLIENTS_FILE };
  if (typeof secret !== "string" || !isClientSecret(secret)) return { why: NO_SECRET_IN_IT };
  return { id, secret };
}
