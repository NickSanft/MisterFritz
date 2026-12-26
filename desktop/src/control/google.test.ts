import { describe, expect, it } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import { CMD, GOOGLE_PARTS_EVENT, GOOGLE_SIGN_IN_EVENT, args, parseGoogleAccount, parseGoogleClient, parseGooglePartsStatus } from "./api";
import {
  A_WEB_CLIENT, CLIENT_FILE_MOST, ID_END, NO_SECRET_IN_IT, NOT_A_CLIENTS_FILE, clientFromFile, isAddress, isClientId, isClientSecret,
} from "./google";
import { PAGES } from "./setup";
import { googlePartsLine } from "./view";

const AN_ID = fixture.googleClientSamples.set.id;
const A_SECRET = "GOCSPX-abcdefghijklmnopqrstu-wxYz";
/** Google's file for a Desktop app's client, as it is downloaded. */
const googlesFile = (installed: Record<string, unknown>) =>
  JSON.stringify({
    installed: {
      project_id: "fritz-123456",
      auth_uri: "https://accounts.google.com/o/oauth2/auth",
      token_uri: "https://oauth2.googleapis.com/token",
      redirect_uris: ["http://localhost"],
      ...installed,
    },
  });

describe("Settings › Google's wire", () => {
  it("reads, fetches, stops and removes his Google parts by the shell's commands, strictly", () => {
    const c = fixture.commands;
    for (const [cmd, name] of [
      [CMD.googlePartsStatus, c.googlePartsStatus],
      [CMD.fetchGoogleParts, c.fetchGoogleParts],
      [CMD.stopGoogleParts, c.stopGoogleParts],
      [CMD.removeGoogleParts, c.removeGoogleParts],
      [CMD.googleClient, c.googleClient],
    ] as const) {
      expect(cmd).toBe(name.name);
      expect(name.args).toEqual([]);
    }
    expect(GOOGLE_PARTS_EVENT).toBe(fixture.events.googleParts);
    for (const good of Object.values(fixture.googlePartsSamples)) expect(parseGooglePartsStatus(good)).toEqual(good);
    const none = fixture.googlePartsSamples.none;
    const { anything: _, ...noAnything } = none;
    for (const bad of [
      null, { ...none, here: 1 }, { ...none, size: 1.5 }, { ...none, extra: true }, { here: false, failed: null, size: 0 },
      noAnything, { ...none, anything: "yes" },
    ]) {
      expect(parseGooglePartsStatus(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  it("signs in, switches and forgets by the shell's commands, and reads its word strictly", () => {
    const c = fixture.commands;
    for (const name of ["googleAccount", "signInToGoogle", "openGoogleSignIn", "stopGoogleSignIn", "setGoogleEnabled", "forgetGoogle"] as const) {
      expect(CMD[name], name).toBe(c[name].name);
    }
    expect(Object.keys(args.setGoogleEnabled(true))).toEqual(c.setGoogleEnabled.args);
    expect(args.setGoogleEnabled(false)).toEqual({ on: false });
    expect(Object.keys(args.forgetGoogle(true))).toEqual(c.forgetGoogle.args);
    expect(args.forgetGoogle(false)).toEqual({ clientToo: false });
    expect(GOOGLE_SIGN_IN_EVENT).toBe(fixture.events.googleSignIn);
    for (const good of Object.values(fixture.googleAccountSamples)) expect(parseGoogleAccount(good)).toEqual(good);
    const { failed, out } = fixture.googleAccountSamples;
    for (const bad of [
      null,
      [],
      { ...out, signedIn: "yes" },
      { ...out, enabled: null },
      { ...out, signingIn: 1 },
      { ...out, linked: undefined },
      { ...out, said: 3 },
      { ...out, notAllowed: undefined },
      { ...out, notAllowed: "Gmail" },
      { ...out, notAllowed: ["Gmail", 1] },
      { ...out, toForget: null },
      { ...out, extra: true },
      { ...out, failed: "timeout" },
      { ...failed, failed: { why: "timeout" } },
      { ...failed, failed: { ...failed.failed, more: 1 } },
      { ...failed, failed: { why: 1, say: "x" } },
      { ...failed, failed: { why: "x", say: null } },
    ]) {
      expect(parseGoogleAccount(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  it("reads and keeps his Google client by the shell's commands, strictly", () => {
    const c = fixture.commands;
    expect(CMD.setGoogleClient).toBe(c.setGoogleClient.name);
    expect(Object.keys(args.setGoogleClient(AN_ID, null, "owner@example.com"))).toEqual(c.setGoogleClient.args);
    expect(args.setGoogleClient(AN_ID, null, "a@b.c")).toEqual({ id: AN_ID, secret: null, address: "a@b.c" });
    for (const good of Object.values(fixture.googleClientSamples)) expect(parseGoogleClient(good)).toEqual(good);
    const set = fixture.googleClientSamples.set;
    for (const bad of [
      null,
      [],
      { ...set, id: 1 },
      { ...set, secretEnds: false },
      { ...set, address: undefined },
      { ...set, secret: "whole" },
      { id: null, address: null },
    ]) {
      expect(parseGoogleClient(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  it("opens Google Cloud's pages and the README's by name", () => {
    expect([...PAGES]).toEqual(fixture.setupPages);
    for (const page of ["googleGuards", "googleOwnBrain", "googlePersonal", "googleStart", "googleAudience", "googleClients", "gmailApi", "calendarApi", "driveApi"]) {
      expect(PAGES).toContain(page);
    }
  });

  it("says how his Google parts stand", () => {
    const { none, fetching, failed, here } = fixture.googlePartsSamples;
    expect(googlePartsLine(null)).toBe("Not known yet.");
    expect(googlePartsLine(none)).toBe(
      "Not here yet. What he reads Google with isn't in his installer. Fetching them takes about 44.7 MB from PyPI, once, and each is checked before it is kept.",
    );
    expect(googlePartsLine(failed)).toMatch(/ about 0\.6 MB /);
    expect(googlePartsLine(fetching)).toBe("Fetching workspace_mcp-2.8.0-py3-none-any.whl: 44.0 MB of 44.7 MB.");
    expect(googlePartsLine(here)).toBe("Here. He takes them up as he next starts.");
    expect(googlePartsLine({ ...failed, size: 0 })).toMatch(/ They are fetched already, and have only to be unpacked\.$/);
  });
});

describe("a Google client's checks", () => {
  it("are the shell's, by the same samples", () => {
    const checks = fixture.googleClientChecks;
    for (const [kind, take] of [
      ["ids", isClientId],
      ["secrets", isClientSecret],
      ["addresses", isAddress],
    ] as const) {
      for (const good of checks[kind].good) expect(take(good), `${kind}: ${good}`).toBe(true);
      for (const bad of checks[kind].bad) expect(take(bad), `${kind}: ${bad}`).toBe(false);
    }
    expect(isClientId(`${"1".repeat(254 - ID_END.length)}${ID_END}`)).toBe(true);
    expect(isClientId(`${"1".repeat(255 - ID_END.length)}${ID_END}`)).toBe(false);
    expect(isClientSecret("a".repeat(254)) && !isClientSecret("a".repeat(255))).toBe(true);
    const long = (n: number) => `${"a".repeat(n - "@example.com".length)}@example.com`;
    expect(isAddress(long(254)) && !isAddress(long(255))).toBe(true);
  });
});

describe("Google's file for a client", () => {
  it("gives its ID and secret, and nothing else of it", () => {
    const got = clientFromFile(googlesFile({ client_id: AN_ID, client_secret: A_SECRET }));
    expect(got).toEqual({ id: AN_ID, secret: A_SECRET });
    expect(Object.keys(got)).toEqual(["id", "secret"]);
  });

  it("says why when it is some other file, or a client of another kind", () => {
    for (const text of ["", "{", "null", "[]", '"installed"', "{}", '{"installed": null}', '{"installed": []}', '{"installed": "x"}']) {
      expect(clientFromFile(text), text).toEqual({ why: NOT_A_CLIENTS_FILE });
    }
    expect(clientFromFile(JSON.stringify({ web: { client_id: AN_ID, client_secret: A_SECRET } }))).toEqual({ why: A_WEB_CLIENT });
    expect(clientFromFile(googlesFile({ client_id: "1234.example.com", client_secret: A_SECRET }))).toEqual({ why: NOT_A_CLIENTS_FILE });
    expect(clientFromFile(googlesFile({ client_secret: A_SECRET }))).toEqual({ why: NOT_A_CLIENTS_FILE });
    expect(clientFromFile(googlesFile({ client_id: AN_ID }))).toEqual({ why: NO_SECRET_IN_IT });
    expect(clientFromFile(googlesFile({ client_id: AN_ID, client_secret: "" }))).toEqual({ why: NO_SECRET_IN_IT });
    expect(clientFromFile(googlesFile({ client_id: AN_ID, client_secret: 12345678 }))).toEqual({ why: NO_SECRET_IN_IT });
    expect(CLIENT_FILE_MOST).toBe(65_536);
  });
});
