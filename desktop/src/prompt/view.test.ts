import { describe, expect, it } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import type { AvatarStatus } from "../avatar/status";
import type { LinkStatus } from "../shared/companion";
import { HOST_TITLES, connectionLines, parseCompanionStatus } from "../shared/link";
import { ASKING, HIDDEN, WAITING_PLACEHOLDER, WINDOW_CLOSED, face, keysLine, lineFor, namesKeys, status, waitingLine, type PromptStatus } from "./view";

const WAITING_LINE = waitingLine(null);

const shown: AvatarStatus = {
  open: true,
  phase: "painted",
  instance: 1,
  mode: "locked",
  arrangeGen: 0,
  canArrange: true,
  fit: false,
  parked: false,
  error: null,
  visit: null,
};
const online: LinkStatus = {
  link: "online", reason: null, retryIn: null, identity: "nick-pc", displayName: null, threadId: null, serverCaps: ["text"],
};
const samples = Object.entries(fixture.companionStatusSamples).map(([name, s]) => [name, parseCompanionStatus(s)!] as const);

describe("the prompt waiting for a click", () => {
  it("waits only while it hasn't the keyboard", () => {
    expect(face(true, false)).toBe("waiting");
    expect(face(true, true)).toBe("typing");
    expect(face(false, false)).toBe("typing");
    expect(face(false, true)).toBe("typing");
  });

  it("says a refusal first, then the question asked, then the ask for a click, then the status", () => {
    const ok: PromptStatus = { tone: "ok", text: "Connected", rule: true, local: false };
    const wait: PromptStatus = { tone: "wait", text: "Connecting…", rule: false, local: false };
    const bad: PromptStatus = { tone: "bad", text: WINDOW_CLOSED, rule: false, local: false };
    expect(lineFor(ok, "Not connected to his brain.", true, "waiting")).toEqual({ text: "Not connected to his brain.", alert: true, waiting: false });
    expect(lineFor(ok, null, true, "waiting")).toEqual({ text: ASKING, alert: false, waiting: false });
    expect(lineFor(ok, null, false, "waiting")).toEqual({ text: WAITING_LINE, alert: false, waiting: true });
    expect(lineFor(wait, null, false, "waiting").text).toBe(WAITING_LINE);
    // With the prompt's key, it is named.
    expect(lineFor(ok, null, false, "waiting", "Ctrl+Alt+F").text).toBe(waitingLine("Ctrl+Alt+F"));
    expect(lineFor(ok, null, false, "typing", "Ctrl+Alt+F").text).toBe("Connected");
    // He can't be asked: the status says why, not the ask for a click.
    expect(lineFor(bad, null, false, "waiting")).toEqual({ text: WINDOW_CLOSED, alert: false, waiting: false });
    expect(lineFor(ok, null, false, "typing")).toEqual({ text: "Connected", alert: false, waiting: false });
  });

  it("asks in words", () => {
    expect(WAITING_PLACEHOLDER).toBe("Click here to type…");
    // Plan 22, R18: the click it waits for, or the prompt's key, named as
    // Settings › Hotkeys names it (the Windows key as Win).
    expect(WAITING_LINE).toBe("Click once to type. Anywhere else closes it.");
    expect(waitingLine("Ctrl+Alt+F")).toBe("Click once to type, or press Ctrl+Alt+F. Anywhere else closes it.");
    expect(waitingLine("Super+Shift+Space")).toBe("Click once to type, or press Win+Shift+Space. Anywhere else closes it.");
  });
});

describe("the field's keys", () => {
  it("are named, ↑'s once there is a question for it (plan 22, R7)", () => {
    expect(keysLine(false)).toBe("Enter asks · Shift+Enter new line");
    expect(keysLine(true)).toBe("Enter asks · Shift+Enter new line · ↑ last question");
  });

  it("have the line only with nothing typed and nothing else to say", () => {
    const ok: PromptStatus = { tone: "ok", text: "Connected", rule: true, local: false };
    const plain = { ...ok, plain: true };
    expect(namesKeys(plain, null, false, "typing", true)).toBe(true);
    expect(namesKeys(plain, null, false, "typing", false), "something typed").toBe(false);
    expect(namesKeys(ok, null, false, "typing", true), "his status says more").toBe(false);
    expect(namesKeys(plain, "No.", false, "typing", true), "a refusal").toBe(false);
    expect(namesKeys(plain, null, true, "typing", true), "asking").toBe(false);
    expect(namesKeys(plain, null, false, "waiting", true), "it wants a click").toBe(false);
  });
});

describe("what the prompt says", () => {
  it("says every link in words, the control window's own", () => {
    expect(samples.length).toBeGreaterThan(4);
    for (const [name, s] of samples) {
      const got = status(s, shown);
      expect(got.text, name).not.toBe("");
      const tokenPresent = s.link !== "unconfigured";
      expect(got.text, name).toBe(connectionLines(s, shown, tokenPresent, "").title);
    }
  });

  it("says how the brain Fritz runs stands, amber while it will answer by itself, red once it failed (plan 22, R4)", () => {
    const sample = (name: keyof typeof fixture.companionStatusSamples, host: LinkStatus["host"]): LinkStatus => {
      const s = parseCompanionStatus(fixture.companionStatusSamples[name]);
      if (!s) throw new Error(name);
      return { ...s, host };
    };
    for (const name of ["offline", "connecting", "unconfigured", "refused", "online"] as const) {
      for (const h of ["starting", "stopping", "waiting"] as const) {
        expect(status(sample(name, h), shown), `${name} ${h}`).toEqual({ tone: "wait", text: HOST_TITLES[h], rule: false, local: false, hold: true });
      }
      expect(status(sample(name, "failed"), shown), name).toEqual({ tone: "bad", text: "His brain isn't running", rule: false, local: false, hold: true });
    }
    expect(status(sample("offline", "starting"), { ...shown, open: false }).text).toBe(WINDOW_CLOSED);
    expect(status(sample("offline", null), shown).hold).toBeUndefined();
  });

  it("keeps the brain's state on a prompt waiting for a click, as he can't be asked yet (plan 22, R4)", () => {
    const starting: PromptStatus = { tone: "wait", text: HOST_TITLES.starting, rule: false, local: true, hold: true };
    expect(lineFor(starting, null, false, "waiting")).toEqual({ text: HOST_TITLES.starting, alert: false, waiting: false });
    // Connecting is a moment: the ask for a click still shows.
    const connecting: PromptStatus = { tone: "wait", text: "Connecting…", rule: false, local: true };
    expect(lineFor(connecting, null, false, "waiting").waiting).toBe(true);
    // A refusal and his question still come first.
    expect(lineFor(starting, "Not connected to his brain.", false, "waiting").text).toBe("Not connected to his brain.");
    expect(lineFor(starting, null, true, "waiting").text).toBe(ASKING);
  });

  it("is LOCAL only when the shell says the brain is on this PC", () => {
    expect(status({ ...online, local: true }, shown).local).toBe(true);
    expect(status(online, shown).local).toBe(false);
    expect(status(null, shown).local).toBe(false);
    expect(status({ ...online, local: true }, { ...shown, open: false }).local).toBe(true);
    expect(status({ ...online, link: "offline", local: true }, shown).local).toBe(true);
  });

  it("can be asked only while online, the rule under it saying so", () => {
    for (const [name, s] of samples) {
      const got = status(s, shown);
      const tone = s.link === "online" ? "ok" : s.link === "connecting" ? "wait" : "bad";
      expect(got.tone, name).toBe(tone);
      expect(got.rule, name).toBe(s.link === "online");
    }
  });

  it("says when nothing is heard yet, and waits", () => {
    expect(status(null, null)).toEqual({ tone: "wait", text: "Asking how he's connected…", rule: false, local: false });
    expect(status(null, shown).tone).toBe("wait");
  });

  it("says he needs his token, with none", () => {
    const none: LinkStatus = { ...online, link: "unconfigured", identity: null };
    expect(status(none, shown)).toEqual({ tone: "bad", text: "He needs his brain's access code", rule: false, local: false });
  });

  it("says his window is closed in the shell's words, whatever the link", () => {
    for (const phase of ["closed", "closing"] as const) {
      expect(status(online, { ...shown, phase })).toEqual({ tone: "bad", text: WINDOW_CLOSED, rule: false, local: false });
    }
    expect(status(online, { ...shown, open: false }).text).toBe(WINDOW_CLOSED);
    expect(status(null, { ...shown, open: false }).text).toBe(WINDOW_CLOSED);
    expect(WINDOW_CLOSED).toBe("His window is closed: show him first.");
  });

  it("says his answer waits while he is hidden", () => {
    expect(status(online, { ...shown, parked: true })).toEqual({ tone: "ok", text: HIDDEN, rule: true, local: false });
    expect(status(online, shown)).toEqual({ tone: "ok", text: "Connected", rule: true, local: false, plain: true });
    expect(status(online, null).text).toBe("Connected");
  });
});
