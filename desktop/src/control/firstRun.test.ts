import { describe, expect, it } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import type { LinkStatus } from "../shared/companion";
import type { ModelInfo } from "./api";
import {
  beenTo, HERE_STEPS, hereLines, leftAt, promises, readyLines, STEP_TITLES, stepAfter, stepBefore, stepIn, stepLine, stepsWith, thinksHere, WIZARD_STEPS,
} from "./firstRun";
import { DONE, OLLAMA, STATUS } from "./setupFake";

const link = (name: keyof typeof fixture.companionStatusSamples): LinkStatus =>
  fixture.companionStatusSamples[name] as LinkStatus;
const WEARING: ModelInfo = {
  from: "folder", path: "C:\\data\\avatar\\fritz.vrm", found: true, bytes: 1, tooBig: false,
  wearing: "export", loadError: null, changed: false,
};
const HELD = { prompt: "Ctrl+Alt+F", arrange: "Ctrl+Alt+A", park: "Ctrl+Alt+H", ptt: "Ctrl+Alt+V" };

describe("the first run's steps", () => {
  it("are his brain, his look, his keys, then summoning him", () => {
    expect([...WIZARD_STEPS]).toEqual(["brain", "look", "keys", "ready"]);
    expect(WIZARD_STEPS.map((s) => STEP_TITLES[s])).toEqual(
      ["Connect his brain", "Choose his look", "Learn his keys", "Summon him"],
    );
  });

  it("go forward and back, and stop at either end", () => {
    expect(stepAfter("brain")).toBe("look");
    expect(stepAfter("look")).toBe("keys");
    expect(stepAfter("keys")).toBe("ready");
    expect(stepAfter("ready")).toBeNull();
    expect(stepBefore("ready")).toBe("keys");
    expect(stepBefore("look")).toBe("brain");
    expect(stepBefore("brain")).toBeNull();
  });

  it("say where the run stands", () => {
    expect(stepLine("brain")).toBe("Step 1 of 4: Connect his brain");
    expect(stepLine("ready")).toBe("Step 4 of 4: Summon him");
  });
});

/** Plan 19, I4. */
describe("the first run's steps, when Fritz runs his brain", () => {
  it("are four more, after the brain: his models, Discord, his owner, and Guild Wars 2", () => {
    expect([...HERE_STEPS]).toEqual(["brain", "models", "discord", "you", "gw2", "look", "keys", "ready"]);
    expect(HERE_STEPS.filter((s) => WIZARD_STEPS.includes(s))).toEqual([...WIZARD_STEPS]);
    const walked = ["brain" as (typeof HERE_STEPS)[number] | null];
    while (walked.at(-1)) walked.push(stepAfter(walked.at(-1)!, HERE_STEPS));
    expect(walked).toEqual([...HERE_STEPS, null]);
    expect(stepBefore("look", HERE_STEPS)).toBe("gw2");
    expect(stepBefore("brain", HERE_STEPS)).toBeNull();
    expect(stepLine("models", HERE_STEPS)).toBe("Step 2 of 8: Fetch his models");
    expect(stepLine("discord", HERE_STEPS)).toBe("Step 3 of 8: Put him on Discord");
    expect(stepLine("you", HERE_STEPS)).toBe("Step 4 of 8: Tell him about you");
    expect(stepLine("ready", HERE_STEPS)).toBe("Step 8 of 8: Summon him");
  });

  it("go back to the nearest before one that isn't there", () => {
    const noGw2 = HERE_STEPS.filter((s) => s !== "gw2");
    expect(stepIn("gw2", noGw2)).toBe("you");
    expect(stepIn("gw2", HERE_STEPS)).toBe("gw2");
    expect(stepIn("you", WIZARD_STEPS)).toBe("brain");
    expect(stepIn("keys", WIZARD_STEPS)).toBe("keys");
    expect(stepIn("brain", [])).toBe("brain");
  });

  it("are his own with a brain he runs, Guild Wars 2's while the owner plays it", () => {
    expect(stepsWith(true, true)).toEqual([...HERE_STEPS]);
    expect(stepsWith(true, false)).toEqual(HERE_STEPS.filter((s) => s !== "gw2"));
    expect(stepsWith(false, true)).toEqual([...WIZARD_STEPS]);
  });

  it("have all been to, up to where they were left", () => {
    expect(beenTo("brain")).toEqual(["brain"]);
    expect(beenTo("you")).toEqual(["brain", "models", "discord", "you"]);
    expect(beenTo("ready")).toEqual([...HERE_STEPS]);
  });

  it("are taken up where they were left, when there is such a one", () => {
    expect(HERE_STEPS.map(leftAt)).toEqual([...HERE_STEPS]);
    for (const at of [null, undefined, "", "wardrobe"]) expect(leftAt(at), String(at)).toBeNull();
  });

  it("have names the shell keeps", () => {
    // settings.rs keeps 1 to 20 letters and digits, and forgets the rest.
    for (const s of HERE_STEPS) expect(s).toMatch(/^[a-z0-9]{1,20}$/i);
  });

  it("say at the last what he has to think with, and whether he's on Discord", () => {
    const said = (more: Partial<typeof STATUS>, running = false) =>
      hereLines({ ...STATUS, mind: null, token: "no", bot: null, ...more }, { ...STATUS.models, running }, null);
    expect(hereLines(null, null, null)).toEqual([]);
    expect(said({})).toEqual([
      { text: "No models were fetched for him here. Without any, he can't answer.", tone: "warn", step: "models" },
      { text: "He isn't on Discord. He can be, if you want him to.", tone: "quiet", step: "discord" },
    ]);
    expect(said({ mind: "large" })[0]).toEqual({ text: "He has his models.", tone: "ok" });
    expect(said({ own: "qwen3:30b" })[0]).toEqual({ text: "He has his models.", tone: "ok" });
    expect(said({}, true)[0]).toEqual({ text: expect.stringMatching(/still coming/), tone: "warn", step: "models" });
    // With some to think with already, he needn't wait for his eyes.
    expect(said({ mind: "large" }, true)[0]).toEqual({ text: "He has his models, and more are coming.", tone: "ok" });
    expect(said({ token: "yes" })[1]).toEqual({ text: "He has a bot on Discord.", tone: "ok" });
    expect(said({ token: "yes", bot: DONE.bot })[1]).toEqual({ text: `His bot on Discord is ${DONE.bot!.bot}.`, tone: "ok" });
    expect(said({ token: "unreadable" })[1]).toEqual({ text: expect.stringMatching(/pasted again/), tone: "warn", step: "discord" });
  });
});

/** Plan 28, F20: each promise as it is, or not made. */
describe("what he promises on the first run's last page", () => {
  const mind = { ...DONE, mind: "gemma" as const, own: null, eyes: null };
  const here = { ...OLLAMA, memory: OLLAMA.memory ?? { on: false, his: false, theirs: [] } };

  it("is that his mind is on this PC, where it is known to be", () => {
    expect(thinksHere(true, mind, here)).toBe(true);
    expect(promises(true, true).map((p) => p.title)).toEqual(
      ["His mind runs on this PC", "He never takes your keyboard", "He is quiet when you are busy"],
    );
  });

  it("isn't, where that isn't known", () => {
    expect(thinksHere(false, mind, here), "a brain of the owner's").toBe(false);
    expect(thinksHere(true, null, here), "before he is asked").toBe(false);
    expect(thinksHere(true, mind, null), "with no word from Ollama").toBe(false);
    expect(thinksHere(true, mind, { ...here, memory: null }), "with Ollama on another PC").toBe(false);
    expect(thinksHere(true, { ...mind, mind: null, own: "somebody/theirs:120b" }, here), "with models of theirs").toBe(false);
    expect(thinksHere(true, { ...mind, eyes: "qwen3-vl:235b-cloud" }, here), "with eyes on Ollama's own servers").toBe(false);
    expect(thinksHere(true, { ...mind, eyes: "llava:latest" }, here)).toBe(true);
    const [first, ...rest] = promises(false, true);
    expect(`${first.title} ${first.text}`).not.toMatch(/this PC/);
    expect(rest).toEqual(promises(true, true).slice(1));
  });

  it("aren't, by himself, quiet when the owner is busy once that is turned off", () => {
    const [mindful, keys, quiet] = promises(true, false);
    expect([mindful, keys]).toEqual(promises(true, true).slice(0, 2));
    expect(quiet.title).toBe("He is quiet when you say so");
    expect(quiet.text).toMatch(/turned off, in Settings › Fritz\.$/);
  });
});

describe("what the first run's last step says", () => {
  it("all set: connected, his model, his prompt key", () => {
    expect(readyLines(link("online"), WEARING, HELD, true, true)).toEqual([
      { text: "He's connected to his brain.", tone: "ok" },
      { text: "He wears your model.", tone: "ok" },
      { text: "Press Ctrl+Alt+F in any app, or double-click him, to ask him something.", tone: "ok" },
      { text: "Right-click him, or his icon by the clock, for his menu.", desc: expect.stringMatching(/behind the \^ beside the clock/), tone: "ok" },
    ]);
  });

  it("names no click on him while clicks on him aren't his", () => {
    const [, , key, menu] = readyLines(link("online"), WEARING, HELD, true, false);
    expect(key.text).toBe("Press Ctrl+Alt+F in any app to ask him something.");
    expect(menu.text).toBe("Right-click his icon by the clock for his menu.");
  });

  it("what still needs seeing to, and where", () => {
    const [noToken, placeholder, noKey] = readyLines(link("unconfigured"), { ...WEARING, found: false, wearing: "placeholder" },
      { ...HELD, prompt: null }, false, true);
    expect(noToken).toEqual({ text: "He has no access code yet, so he can't reach his brain.", tone: "warn", step: "brain" });
    expect(placeholder).toEqual(
      { text: "His own body didn't load, so he wears the placeholder.", tone: "warn", step: "look" },
    );
    expect(noKey).toEqual({ text: "His prompt key isn't working: pick another.", tone: "warn", step: "keys" });
    // A token, but not connected: its step says why.
    expect(readyLines(link("refused"), WEARING, HELD, true, true)[0]).toEqual(
      { text: "He isn't connected to his brain yet.", tone: "warn", step: "brain" },
    );
    // Before the shell says whether there is a token, no token is claimed.
    expect(readyLines(null, WEARING, HELD, null, true)[0]).toEqual(
      { text: "He isn't connected to his brain yet.", tone: "warn", step: "brain" },
    );
  });

  it("his own body is nothing to see to, unless a model is there that he isn't in", () => {
    const own = { ...WEARING, found: false, bytes: null, wearing: "fritz" } as const;
    expect(readyLines(link("online"), own, HELD, true, true)[1]).toEqual({ text: "He wears his own body.", tone: "ok" });
    expect(readyLines(link("online"), { ...own, found: true }, HELD, true, true)[1]).toEqual(
      { text: "He wears his own body until yours is loaded.", tone: "quiet", step: "look" },
    );
    expect(readyLines(link("online"), { ...own, from: "setting" }, HELD, true, true)[1]).toEqual(
      { text: "He wears his own body, for your model isn't where you chose it.", tone: "warn", step: "look" },
    );
  });

  it("a model not yet loaded, or the shell yet to say, isn't claimed", () => {
    // A new export there, or the old one gone: he still wears the last one.
    for (const m of [{ ...WEARING, changed: true }, { ...WEARING, found: false, changed: true }]) {
      expect(readyLines(link("online"), m, HELD, true, true)[1]).toEqual(
        { text: "He wears the model he loaded last, until it's loaded again.", tone: "quiet", step: "look" },
      );
    }
    for (const m of [null, { ...WEARING, wearing: null }, { ...WEARING, found: false, bytes: null, wearing: null }]) {
      expect(readyLines(link("online"), m, HELD, true, true)[1]).toEqual({ text: "What he wears is in Settings › Model.", tone: "quiet" });
    }
    expect(readyLines(link("online"), WEARING, null, true, true)[2]).toEqual({ text: "His keys are in Settings › Hotkeys.", tone: "quiet" });
  });

  it("calls the Windows key Win", () => {
    expect(readyLines(link("online"), WEARING, { ...HELD, prompt: "Ctrl+Super+F" }, true, true)[2].text)
      .toBe("Press Ctrl+Win+F in any app, or double-click him, to ask him something.");
  });
});
