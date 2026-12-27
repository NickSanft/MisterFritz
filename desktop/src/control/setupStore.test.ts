import { beforeEach, describe, expect, it, vi } from "vitest";
import fixture from "../avatar/wire.fixture.json";

const shell = vi.hoisted(() => ({
  answers: {} as Record<string, (args: Record<string, unknown>) => unknown>,
  calls: [] as { cmd: string; args: unknown }[],
  heard: null as ((e: { payload: unknown }) => void) | null,
  heardBring: null as ((e: { payload: unknown }) => void) | null,
  unheard: [] as string[],
}));
vi.mock("@tauri-apps/api/core", () => ({
  invoke: async (cmd: string, args: Record<string, unknown> = {}) => {
    shell.calls.push({ cmd, args });
    return shell.answers[cmd]?.(args);
  },
}));
vi.mock("@tauri-apps/api/event", () => ({
  listen: async (event: string, heard: typeof shell.heard) => {
    if (event === "bring:status") shell.heardBring = heard;
    else shell.heard = heard;
    return () => void shell.unheard.push(event);
  },
}));
import { createSetup } from "./setupStore";

const { fresh, done, downloading, ollama, bot } = fixture.setupSamples;
const settle = () => new Promise((r) => setTimeout(r, 0));
const asked = (cmd: string) => shell.calls.filter((c) => c.cmd === cmd);
const later = () => {
  let answer: (v: unknown) => void = () => {};
  return { promise: new Promise((r) => (answer = r)), answer: (v: unknown) => answer(v) };
};

beforeEach(() => {
  shell.answers = { setup_status: () => fresh, setup_ollama: () => ollama };
  shell.calls = [];
});

describe("the setup store", () => {
  it("reads how it stands, and says when it can't", async () => {
    const s = createSetup();
    expect(s.status()).toBeNull();
    await s.read();
    expect(s.status()?.advised).toBe(fresh.advised);
    expect(s.models()?.running).toBe(false);
    expect(s.unread()).toBeNull();
    shell.answers.setup_status = () => {
      throw { why: "refused", say: "His settings can't be read." };
    };
    await s.read();
    expect(s.unread()).toBe("His settings can't be read.");
    expect(s.status()).not.toBeNull();
    shell.answers.setup_status = () => ({ odd: true });
    await s.read();
    expect(s.unread()).toMatch(/didn't say/);
    shell.answers.setup_status = () => done;
    await s.read();
    expect(s.unread()).toBeNull();
  });

  it("has Ollama hold less, and says how that stands or why it can't", async () => {
    const [none, theirs, his] = fixture.ollamaMemorySamples;
    const s = createSetup();
    await s.look();
    expect(s.ollama()?.memory).toEqual(none);
    shell.answers.setup_ollama_memory = () => his;
    expect(await s.sparing(true)).toBeNull();
    expect(asked("setup_ollama_memory").map((c) => c.args)).toEqual([{ on: true }]);
    expect(s.ollama()).toEqual({ ...ollama, memory: his });
    shell.answers.setup_ollama_memory = () => {
      throw "Windows didn't let Fritz take away LLAMA_ARG_CACHE_RAM: Access is denied.";
    };
    expect(await s.sparing(false)).toMatch(/Access is denied/);
    expect(s.ollama()?.memory).toEqual(his);
    // An answer that is none has it looked at again.
    shell.answers.setup_ollama_memory = () => "odd";
    shell.answers.setup_ollama = () => ({ ...ollama, memory: theirs });
    expect(await s.sparing(false)).toBeNull();
    expect(s.ollama()?.memory).toEqual(theirs);
  });

  it("keeps the newest read, whichever answers last", async () => {
    const s = createSetup();
    const old = later();
    shell.answers.setup_status = () => old.promise;
    const first = s.read();
    shell.answers.setup_status = () => done;
    await s.read();
    old.answer(fresh);
    await first;
    expect(s.status()?.token).toBe(done.token);
    // Nor does one that fails late say that nothing is known.
    let fail: (e: unknown) => void = () => {};
    shell.answers.setup_status = () => new Promise((_, no) => (fail = no));
    const failing = s.read();
    shell.answers.setup_status = () => done;
    await s.read();
    fail("too late");
    await failing;
    expect(s.unread()).toBeNull();
  });

  it("looks for Ollama once at a time, and says why it wasn't found", async () => {
    const s = createSetup();
    await Promise.all([s.look(), s.look()]);
    expect(asked("setup_ollama")).toHaveLength(1);
    expect(s.ollama()?.version).toBe(ollama.version);
    shell.answers.setup_ollama = () => {
      throw { why: "no_ollama", say: "Ollama isn't answering." };
    };
    await s.look();
    expect(s.ollama()).toBeNull();
    expect(s.noOllama()).toEqual({ why: "no_ollama", say: "Ollama isn't answering." });
    shell.answers.setup_ollama = () => "odd";
    await s.look();
    expect(s.noOllama()?.why).toBe("broken");
  });

  it("follows a download by what the shell says, whatever answers late", async () => {
    const s = createSetup();
    await s.hear();
    const start = later();
    shell.answers.setup_models = () => start.promise;
    const got = s.get("large", true);
    expect(asked("setup_models").map((c) => c.args)).toEqual([{ mind: "large", pictures: true }]);
    shell.heard!({ payload: downloading });
    expect(s.models()?.running).toBe(true);
    const at = s.models();
    // Its first answer, from before.
    start.answer({ ...downloading, model: null, doing: null, done: null, total: null });
    expect(await got).toBeNull();
    expect(s.models()).toBe(at);
    // A read from before it, likewise.
    const read = later();
    shell.answers.setup_status = () => read.promise;
    const reading = s.read();
    shell.heard!({ payload: { ...downloading, done: 7 } });
    read.answer(fresh);
    await reading;
    expect(s.models()?.done).toBe(7);
    shell.heard!({ payload: { odd: true } });
    expect(s.models()?.done).toBe(7);
  });

  it("takes the first answer when nothing has been heard", async () => {
    const s = createSetup();
    shell.answers.setup_models = () => downloading;
    expect(await s.get("large", false)).toBeNull();
    expect(s.models()?.running).toBe(true);
    shell.answers.setup_models = () => {
      throw { why: "busy", say: "He is getting them already." };
    };
    expect(await s.get("large", false)).toBe("He is getting them already.");
  });

  it("says it has ended once it knows what he thinks with", async () => {
    const s = createSetup();
    await s.hear();
    shell.heard!({ payload: downloading });
    const read = later();
    shell.answers.setup_status = () => read.promise;
    shell.heard!({ payload: done.models });
    await settle();
    expect(s.models()?.running).toBe(true);
    expect(asked("setup_ollama")).toHaveLength(1);
    read.answer(done);
    await settle();
    expect(s.models()?.running).toBe(false);
    expect(s.status()?.mind).toBe(done.mind);
  });

  /** The shell sets him to think with what is here while his eyes still
   * come (setup.rs). */
  it("asks how he stands as each of them is ready, and goes on following", async () => {
    const s = createSetup();
    await s.hear();
    shell.answers.setup_status = () => ({ ...done, models: { ...downloading, done: 1 } });
    shell.heard!({ payload: downloading });
    await settle();
    expect(asked("setup_status")).toHaveLength(0);
    shell.heard!({ payload: { ...downloading, doing: "ready", done: null, total: null } });
    shell.heard!({ payload: { ...downloading, done: 9 } });
    await settle();
    expect(asked("setup_status")).toHaveLength(1);
    expect([s.status()?.mind, s.models()?.running, s.models()?.done]).toEqual([done.mind, true, 9]);
  });

  it("says it has ended, though the shell can't say the rest", async () => {
    const s = createSetup();
    await s.hear();
    shell.answers.setup_status = () => {
      throw "no";
    };
    shell.heard!({ payload: downloading });
    shell.heard!({ payload: done.models });
    await settle();
    expect(s.models()?.running).toBe(false);
  });

  it("an end that a new download overtook says nothing", async () => {
    const s = createSetup();
    await s.hear();
    const read = later();
    shell.answers.setup_status = () => read.promise;
    shell.heard!({ payload: downloading });
    shell.heard!({ payload: done.models });
    shell.heard!({ payload: { ...downloading, done: 9 } });
    read.answer(done);
    await settle();
    expect(s.models()?.running).toBe(true);
    expect(s.models()?.done).toBe(9);
  });

  it("checks, keeps and forgets a token, and reads what came of it", async () => {
    const s = createSetup();
    shell.answers.check_discord = () => bot;
    expect(await s.check("a-token")).toEqual({ bot: expect.objectContaining({ bot: bot.bot }) });
    expect(await s.check(null)).toHaveProperty("bot");
    expect(asked("check_discord").map((c) => c.args)).toEqual([{ token: "a-token" }, { token: null }]);
    shell.answers.check_discord = () => "odd";
    expect(await s.check("x")).toEqual({ failed: expect.objectContaining({ why: "broken" }) });
    shell.answers.check_discord = () => {
      throw { why: "refused", say: "Discord refused the token." };
    };
    expect(await s.check("x")).toEqual({ failed: { why: "refused", say: "Discord refused the token." } });
    shell.answers.setup_status = () => done;
    expect(await s.keep("223456789012345678")).toBeNull();
    expect(asked("keep_discord").map((c) => c.args)).toEqual([{ owner: "223456789012345678" }]);
    expect(s.status()?.token).toBe("yes");
    shell.answers.setup_status = () => fresh;
    expect(await s.forget()).toBeNull();
    expect(s.status()?.token).toBe("no");
    shell.answers.keep_discord = () => {
      throw { why: "refused", say: "Check it first." };
    };
    expect(await s.keep(null)).toBe("Check it first.");
  });

  it("changes his settings one after another, and reads them after each", async () => {
    const s = createSetup();
    const first = later();
    shell.answers.setup_choose = () => first.promise;
    const one = s.choose({ unit: "celsius" });
    const two = s.choose({ gw2: false });
    await settle();
    // The second waits: what is chosen last is what stays.
    expect(asked("setup_choose").map((c) => c.args)).toEqual([{ choice: { unit: "celsius" } }]);
    shell.answers.setup_choose = () => {
      throw { why: "refused", say: "His settings file couldn't be changed." };
    };
    first.answer(null);
    expect(await one).toBeNull();
    expect(await two).toBe("His settings file couldn't be changed.");
    expect(asked("setup_choose").map((c) => c.args)).toEqual([{ choice: { unit: "celsius" } }, { choice: { gw2: false } }]);
    // Settled once the last is kept and read back, whichever it is.
    const slow = later();
    shell.answers.setup_choose = () => null;
    shell.answers.setup_status = () => slow.promise;
    void s.choose({ gw2: true });
    let settled = false;
    void s.settled().then(() => (settled = true));
    await settle();
    expect(settled).toBe(false);
    slow.answer(fresh);
    await settle();
    expect(settled).toBe(true);
    // One refused holds up none after it.
    shell.answers.setup_choose = () => null;
    shell.answers.setup_status = () => done;
    expect(await s.choose({ gw2: true })).toBeNull();
    expect(s.status()?.choices).toEqual(done.choices);
  });

  it("passes over a choice of a setting chosen again before it was sent, since each starts him again", async () => {
    const s = createSetup();
    const first = later();
    shell.answers.setup_choose = () => first.promise;
    const one = s.choose({ timeZone: "Europe/Paris" });
    await settle();
    const two = s.choose({ timeZone: "Europe/Oslo" });
    const three = s.choose({ unit: "celsius" });
    const four = s.choose({ timeZone: "Asia/Tokyo" });
    shell.answers.setup_choose = () => null;
    first.answer(null);
    // Passed over, it says nothing went wrong: the newer one is kept.
    expect(await Promise.all([one, two, three, four])).toEqual([null, null, null, null]);
    expect(asked("setup_choose").map((c) => c.args)).toEqual([
      { choice: { timeZone: "Europe/Paris" } },
      { choice: { unit: "celsius" } },
      { choice: { timeZone: "Asia/Tokyo" } },
    ]);
    // Chosen once more after the rest, it is sent again.
    expect(await s.choose({ timeZone: "Europe/Oslo" })).toBeNull();
    expect(asked("setup_choose").at(-1)?.args).toEqual({ choice: { timeZone: "Europe/Oslo" } });
  });

  it("finds a town, or says why not", async () => {
    const s = createSetup();
    shell.answers.find_place = () => fixture.setupSamples.places;
    expect(await s.findPlace("Paris")).toEqual({ places: fixture.setupSamples.places });
    expect(asked("find_place").map((c) => c.args)).toEqual([{ name: "Paris" }]);
    shell.answers.find_place = () => [{ name: "Paris" }];
    expect(await s.findPlace("Paris")).toEqual({ failed: expect.objectContaining({ why: "broken" }) });
    shell.answers.find_place = () => {
      throw { why: "no_places", say: "Open-Meteo can't be reached." };
    };
    expect(await s.findPlace("Paris")).toEqual({ failed: { why: "no_places", say: "Open-Meteo can't be reached." } });
  });

  it("opens his settings file, his panel and the web chat, or says why not", async () => {
    const s = createSetup();
    expect(await s.openSettings()).toBeNull();
    expect(asked("open_his_settings")).toHaveLength(1);
    expect(asked("open_his_panel")).toHaveLength(0);
    shell.answers.open_his_panel = () => {
      throw "He isn't running.";
    };
    expect(await s.openPanel()).toBe("He isn't running.");
    expect(asked("open_his_panel")).toHaveLength(1);
    expect(asked("open_his_chat")).toHaveLength(0);
    expect(await s.openChat()).toBeNull();
    expect(asked("open_his_chat")).toHaveLength(1);
  });

  it("follows his being brought over by what the shell says, whatever answers late", async () => {
    const { none, found, bringing, brought } = fixture.bringSamples;
    const s = createSetup();
    const stop = await s.hear();
    shell.answers.bring_status = () => none;
    await s.readBring();
    expect(s.bring()).toEqual(none);
    shell.answers.look_to_bring = () => found;
    expect(await s.findHim()).toBeNull();
    expect(s.bring()).toEqual(found);
    // Over before its beginning is answered.
    const late = later();
    shell.answers.bring_over = () => late.promise;
    const begun = s.bringHim();
    shell.heardBring!({ payload: bringing });
    expect(s.bring()).toEqual(bringing);
    shell.heardBring!({ payload: { odd: true } });
    expect(s.bring()).toEqual(bringing);
    shell.heardBring!({ payload: brought });
    late.answer(bringing);
    expect(await begun).toBeNull();
    expect(s.bring()).toEqual(brought);
    for (const [cmd, act] of [["look_to_bring", s.findHim], ["bring_over", s.bringHim]] as const) {
      shell.answers[cmd] = () => {
        throw "No.";
      };
      expect(await act()).toBe("No.");
    }
    shell.answers.bring_status = () => {
      throw "No.";
    };
    await s.readBring();
    expect(s.bring()).toEqual(brought);
    shell.answers.bring_status = () => ({ odd: true });
    await s.readBring();
    expect(s.bring()).toEqual(brought);
    // Two asked at once: the first answer is the later word.
    const slow = later();
    shell.answers.bring_status = () => slow.promise;
    const old = s.readBring();
    shell.answers.bring_status = () => found;
    await s.readBring();
    slow.answer(none);
    await old;
    expect(s.bring()).toEqual(found);
    stop();
    expect(shell.unheard.sort()).toEqual(["bring:status", "setup:models"]);
  });

  it("asks once at a time whether a brain is here, and takes no answer for a no", async () => {
    const s = createSetup();
    expect(s.another()).toBeNull();
    shell.answers.brain_already_here = () => true;
    await Promise.all([s.lookForAnother(), s.lookForAnother()]);
    expect(asked("brain_already_here")).toHaveLength(1);
    expect(s.another()).toBe(true);
    shell.answers.brain_already_here = () => {
      throw "no";
    };
    await s.lookForAnother();
    expect(s.another()).toBe(false);
  });

  it("opens the pages, and stops a download", async () => {
    const s = createSetup();
    expect(await s.open("ollama")).toBeNull();
    expect(await s.stop()).toBeNull();
    expect(asked("open_page").map((c) => c.args)).toEqual([{ which: "ollama" }]);
    expect(asked("stop_setup_models")).toHaveLength(1);
    shell.answers.open_page = () => {
      throw "no browser";
    };
    expect(await s.open("ollama")).toMatch(/no browser/);
  });
});
