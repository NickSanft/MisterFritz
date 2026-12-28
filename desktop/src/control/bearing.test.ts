import { describe, expect, it } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import { parseStatus, type AvatarStatus } from "../avatar/status";
import { parseCompanionStatus } from "../shared/link";
import type { LinkStatus } from "../shared/companion";
import { FITTING, bearing } from "./bearing";

const HERE: AvatarStatus = { ...parseStatus(fixture.statusSamples.arranging)!, mode: "locked", phase: "painted" };
const AWAY: AvatarStatus = { ...HERE, parked: true };
const SHUT = parseStatus(fixture.statusSamples.closed)!;
const link = (more: Partial<LinkStatus> = {}): LinkStatus => ({ ...parseCompanionStatus(fixture.companionStatusSamples.online)!, local: true, ...more });

describe("how he stands, on his name bar", () => {
  it("is on duty, and where, with the prompt to open", () => {
    expect(bearing(link(), HERE, true, false)).toEqual({
      face: { ring: "whole", hidden: false, muted: false }, line: "On duty, on this PC", loud: false, fits: "ask",
    });
    expect(bearing(link({ local: false }), HERE, true, false).line).toBe("On duty");
    expect(bearing(link({ local: false }), HERE, true, true)).toMatchObject({ face: { muted: true }, line: "On duty, microphone off" });
    // Being arranged is on duty too.
    expect(bearing(link(), { ...HERE, mode: "arrange" }, true, false).fits).toBe("ask");
  });

  it("is one press from being seen again, hidden or with his window closed", () => {
    expect(bearing(link(), AWAY, true, true)).toEqual({
      face: { ring: "whole", hidden: true, muted: true }, line: "On duty, out of sight", loud: false, fits: "show",
    });
    expect(bearing(link(), SHUT, true, false)).toEqual({
      face: { ring: "whole", hidden: true, muted: false }, line: "His window is closed", loud: false, fits: "show",
    });
  });

  it("has nothing to be asked while he has no models, which is where the button goes", () => {
    const none = bearing(link(), HERE, true, false, true);
    expect(none).toEqual({ face: { ring: "whole", hidden: false, muted: false }, line: "He has no models yet", loud: false, fits: "models" });
    expect(FITTING.models).toBe("See to it");
    expect(bearing(link(), AWAY, true, false, true)).toMatchObject({ face: { hidden: true }, line: "He has no models yet", fits: "models" });
    // Trouble with his brain comes first.
    expect(bearing(link({ link: "offline", reason: "unreachable" }), HERE, true, false, true)).toMatchObject({ line: "Can't reach his brain", fits: "try" });
  });

  it("says what the shell says of him, when that is wrong", () => {
    expect(bearing(link(), { ...HERE, error: "Fritz stopped responding." }, true, false)).toMatchObject({ line: "Fritz stopped responding.", fits: "ask" });
  });

  it("has a dotted ring while it isn't known, or is on its way, and nothing to press", () => {
    for (const [l, a, t] of [[null, HERE, true], [link(), null, true], [link(), HERE, null], [link({ link: "connecting" }), HERE, true], [link({ link: "offline", host: "starting" }), HERE, true], [link({ link: "offline", host: "stopping" }), HERE, true]] as const) {
      expect(bearing(l, a, t, false), JSON.stringify([l?.link, l?.host, t])).toMatchObject({ face: { ring: "dotted" }, loud: false, fits: null });
    }
    expect(bearing(link({ link: "connecting" }), AWAY, true, false).fits).toBe("show");
    // His brain on its way speaks before his closed window does.
    expect(bearing(link({ link: "offline", host: "starting" }), SHUT, true, false)).toMatchObject({ face: { ring: "dotted", hidden: true }, line: "His brain is starting…" });
  });

  it("has a broken ring for each trouble, loud, with what mends it first", () => {
    const wrong = (more: Partial<LinkStatus>, token = true, avatar = HERE) => {
      const b = bearing(link(more), avatar, token, false);
      expect([b.face.ring, b.loud], JSON.stringify(more)).toEqual(["broken", true]);
      return [b.line, FITTING[b.fits!]];
    };
    expect(wrong({ link: "offline", reason: "unreachable", retryIn: 3 })).toEqual(["Can't reach his brain", "Try now"]);
    expect(wrong({ link: "offline", reason: "quiet" })).toEqual(["His brain stopped answering", "Try now"]);
    expect(wrong({ link: "offline", reason: "full" })).toEqual(["His brain has all the desks it allows", "Try now"]);
    expect(wrong({ link: "offline", reason: "unreachable", host: "waiting" })).toEqual(["His brain stopped", "Start it now"]);
    expect(wrong({ link: "offline", reason: "unreachable", host: "failed" })).toEqual(["His brain isn't running", "Start it now"]);
    // What the last link said of a code is nothing to the brain Fritz runs.
    expect(wrong({ link: "refused", reason: "token", host: "failed" })).toEqual(["His brain isn't running", "Start it now"]);
    expect(wrong({ link: "refused", reason: "token" })).toEqual(["His brain refused the access code", "Enter it"]);
    expect(wrong({ link: "refused", reason: "version" })).toEqual(["His brain speaks another version", "See why"]);
    expect(wrong({ link: "refused", reason: "hello" })).toEqual(["His brain couldn't read his hello", "See why"]);
    expect(wrong({ link: "unconfigured" }, false)).toEqual(["He needs his brain's access code", "Enter it"]);
    // Hidden as well: his brain comes first.
    expect(wrong({ link: "offline", reason: "unreachable" }, true, AWAY)).toEqual(["Can't reach his brain", "Try now"]);
  });

  it("uses the tray's words for everything but being on duty, and is broken where the tray counts him out", () => {
    for (const row of fixture.linkTitleSamples) {
      const l = link({ link: row.link as LinkStatus["link"], reason: row.reason as LinkStatus["reason"], host: row.host as LinkStatus["host"] });
      const b = bearing(l, row.open ? HERE : SHUT, !(row.link === "unconfigured" && !row.host), false);
      expect(b.line, JSON.stringify(row)).toBe(row.title === "Connected" ? "On duty, on this PC" : row.title);
      // tray.rs's `reach`, but for a brain with no code yet: no trouble to
      // the tray, for nothing is being tried.
      const out = row.host ? ["waiting", "failed"].includes(row.host) : row.open && ["offline", "refused"].includes(row.link);
      expect(b.face.ring === "broken", JSON.stringify(row)).toBe(out || row.title === "He needs his brain's access code");
    }
  });
});
