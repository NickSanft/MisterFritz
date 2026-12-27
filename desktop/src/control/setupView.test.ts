import { describe, expect, it } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import { MINDS, needs, type Mind, type SetupModels, type SetupOllama, type SetupStatus } from "./setup";
import { BRING, DONE, OLLAMA, PARIS, STATUS } from "./setupFake";
import {
  MIND_LABEL, bringLine, bringingLine, bytesSaid, cardLine, discordLine, fetchRow, foundLine, halfHere, isDiscordId, learnedLine, mindLine, mindOf, modelsLine, ownerLine, placeName, sightRow, sparingRow, SPARING, toGet, zonesByRegion,
} from "./setupView";

const IDLE: SetupModels = { running: false, names: [], model: null, doing: null, done: null, total: null, failed: null, finished: false };
const EMPTY: SetupOllama = {
  version: "0.40.22",
  models: [["gemma4-fritz", 8_022e6], ["gpt-oss", 13_793e6], ["llama3.2", 2_019e6], ["llava", 4_733e6], ["mxbai-embed-large", 670e6]].map(
    ([name, download]) => ({ name: name as string, ready: false, download: download as number }),
  ),
  memory: null,
};
const ready = (...names: string[]): SetupOllama => ({
  ...EMPTY, models: EMPTY.models.map((m) => (names.includes(m.name) ? { ...m, ready: true, download: 0 } : m)),
});
const FRESH: SetupStatus = { ...STATUS, advised: "large", mind: null };

/** Plan 19, I5. */
describe("what Settings says of how he is set up", () => {
  it("names a place, or where it is", () => {
    expect(placeName(PARIS)).toBe("Paris, Île-de-France, France");
    expect(placeName({ name: "", latitude: -33.87, longitude: 151.2 })).toBe("-33.87, 151.2");
  });

  it("puts the zones by their part of the world, each once", () => {
    expect(zonesByRegion(["America/Argentina/Buenos_Aires", "Europe/Paris", "America/Port_of_Spain", "UTC"])).toEqual([
      {
        region: "America",
        zones: [
          { name: "America/Argentina/Buenos_Aires", label: "Argentina, Buenos Aires" },
          { name: "America/Port_of_Spain", label: "Port of Spain" },
        ],
      },
      { region: "Europe", zones: [{ name: "Europe/Paris", label: "Paris" }] },
      { region: "Other", zones: [{ name: "UTC", label: "UTC" }] },
    ]);
    const all = Intl.supportedValuesOf("timeZone");
    expect(zonesByRegion(all).flatMap((r) => r.zones.map((z) => z.name)).sort()).toEqual([...all].sort());
  });

  it("says what he thinks with, and what is coming", () => {
    const said = (mind: Mind | null, running = false) => modelsLine({ ...STATUS, mind }, { ...STATUS.models, running }, null);
    expect(said("gemma")).toBe("He thinks with Gemma 4.");
    expect(said("large")).toBe("He thinks with gpt-oss.");
    expect(said("both")).toBe("He thinks with gpt-oss, and llama3.2 does what is quick.");
    expect(said("small")).toBe("He thinks with llama3.2.");
    expect(said("small", true)).toBe("He thinks with llama3.2. More are coming.");
    expect(said(null)).toMatch(/^None were fetched.*can't answer\.$/);
    expect(said(null, true)).toMatch(/can't answer\. Some are coming\.$/);
    expect(modelsLine({ ...STATUS, mind: "large" }, null, null)).toBe("He thinks with gpt-oss.");
    // Named by the owner, by hand: he isn't without any.
    const own = { ...STATUS, mind: null, own: "qwen3:30b" };
    expect(modelsLine(own, null, null)).toBe("He thinks with qwen3:30b, as his settings say.");
    expect(modelsLine(own, { ...STATUS.models, running: true }, null)).toBe("He thinks with qwen3:30b, as his settings say. More are coming.");
    // Named once for everybody, llava looks where Gemma 4 could.
    expect(modelsLine({ ...STATUS, mind: "gemma", eyes: "llava" }, null, null))
      .toBe("He thinks with Gemma 4. llava still looks at his pictures: Change has Gemma 4 do it.");
    expect(modelsLine({ ...STATUS, mind: "large", eyes: "llava" }, null, null)).toBe("He thinks with gpt-oss.");
    expect(modelsLine({ ...STATUS, mind: "gemma", eyes: "qwen3-vl" }, null, null)).toBe("He thinks with Gemma 4.");
    // He takes it where his settings name none, and Ollama had it already.
    const unnamed = { ...STATUS, mind: null, own: null };
    const both = ready("gemma4-fritz", "mxbai-embed-large");
    expect(modelsLine(unnamed, null, both)).toBe("He thinks with Gemma 4.");
    expect(modelsLine(unnamed, { ...STATUS.models, running: true }, both)).toBe("He thinks with Gemma 4. More are coming.");
    for (const some of [ready("gemma4-fritz"), ready("mxbai-embed-large", "gpt-oss"), EMPTY]) {
      expect(modelsLine(unnamed, null, some)).toMatch(/can't answer\.$/);
    }
    expect(modelsLine(own, null, both)).toMatch(/with qwen3:30b,/);
    expect(modelsLine({ ...STATUS, mind: "small" }, null, both)).toBe("He thinks with llama3.2.");
  });

  it("says whether he is on Discord", () => {
    expect(discordLine({ ...STATUS, token: "no" })).toMatch(/isn't there/);
    expect(discordLine({ ...STATUS, token: "unreadable" })).toMatch(/can't be read any more: paste it again/);
    expect(discordLine({ ...STATUS, token: "yes", bot: null })).toBe("He has a bot there.");
    expect(discordLine(DONE)).toBe(`His bot there is ${DONE.bot!.bot}.`);
  });
});

describe("what setup says of this PC", () => {
  it("says what is in the folder he was run from, and what becomes of it", () => {
    const found = BRING.found.found!;
    expect(foundLine(found)).toBe(
      "C:\\his\\MisterFritz: 12 conversations and 1 document, 121 MB in all, last used on December 3, 2025. His Discord bot comes too. "
      + "Some of it is otherwise here: He hears with the processor. He isn't on Telegram.",
    );
    expect(foundLine({ ...found, conversations: 1, documents: 2000, discord: false, missed: [], running: true })).toMatch(
      /: 1 conversation and 2,000 documents, .* December 3, 2025\. He is running from there now: stop him there first\.$/,
    );
  });

  it("says how far bringing him over is", () => {
    expect(bringLine(null)).toEqual(bringLine(BRING.found));
    expect(bringLine(BRING.none).detail).toMatch(/fritz\.db in it.* It is left as it is\.$/);
    expect(bringLine(BRING.brought).title).toBe("He is brought over");
    expect(bringLine(BRING.brought).detail).toMatch(/set aside in his folder, under backups\.$/);
    expect(bringingLine(BRING.found)).toMatchObject({ title: "Bring him over", share: null });
    expect(bringingLine(BRING.found).detail).toMatch(/set aside.*Don't start the other one after that/);
    expect(bringingLine(BRING.bringing)).toEqual({ title: "Bringing him over", detail: "61 MB of 121 MB (50%).", share: 0.5 });
    expect(bringingLine({ ...BRING.bringing, bringing: { done: 0, total: 0 } }).share).toBe(0);
    expect(bringingLine({ ...BRING.bringing, bringing: { done: 5, total: 4 } }).share).toBe(1);
  });

  it("says sizes as a download's are said", () => {
    expect([13_793e6, 1e9, 999_999_999, 670e6, 1].map(bytesSaid)).toEqual(["13.8 GB", "1.0 GB", "1000 MB", "670 MB", "1 MB"]);
  });

  it("names the card, and says when he'd think slowly", () => {
    expect(cardLine({ name: "NVIDIA GeForce RTX 5080 Laptop GPU", memory: 16_780_361_728 })).toBe("Your NVIDIA GeForce RTX 5080 Laptop GPU has 16 GB.");
    // A 16 GB card that keeps some to itself is a 16 GB card still.
    expect(cardLine({ name: "Card", memory: 15.6 * 2 ** 30 })).toBe("Your Card has 16 GB.");
    expect(cardLine({ name: "Intel Graphics", memory: 128 * 2 ** 20 })).toMatch(/^Your Intel Graphics has no memory of its own.*slowly/);
    expect(cardLine(null)).toMatch(/^No graphics card was found.*slowly/);
  });

  it("says what each choice is, which suits the card, and that the small one is less able", () => {
    const said = (advised: Mind, gb = 16) => MINDS.map((m) => mindLine({ ...FRESH, advised, card: { name: "Card", memory: gb * 2 ** 30 } }, m));
    expect(said("gemma")).toEqual([
      expect.stringMatching(/^Your Card has 16 GB\. Gemma 4 .*him at his best\. It suits this card\.$/),
      expect.stringMatching(/gpt-oss .*slower than Gemma 4.* It suits this card\.$/),
      expect.stringMatching(/It wants a card with 24 GB\.$/),
      expect.stringMatching(/less able with it\.$/),
    ]);
    // What a card holds suits it, whatever was advised.
    expect(said("gemma", 12)[1]).toMatch(/It wants a card with 16 GB\.$/);
    expect(said("gemma", 24)[2]).toMatch(/It suits this card\.$/);
    expect(said("small", 8)).toEqual([
      expect.stringMatching(/It wants a card with 12 GB\.$/),
      expect.stringMatching(/It wants a card with 16 GB\.$/),
      expect.stringMatching(/It wants a card with 24 GB\.$/),
      expect.stringMatching(/less able with it\. It suits this card\.$/),
    ]);
    expect(said("gemma", 16)[3]).toMatch(/less able with it\.$/);
    // Advised for want of a card, or on one with no memory, nothing suits it.
    expect(said("small", 0.1)[3]).toMatch(/less able with it\.$/);
    expect(mindLine({ ...FRESH, advised: "small", card: null }, "small")).toMatch(/^No graphics card was found.*less able with it\.$/);
  });

  it("knows the choice a download was for, pictures or not", () => {
    for (const m of MINDS) for (const p of [true, false]) expect(mindOf(needs(m, p))).toBe(m);
    expect(mindOf([])).toBeNull();
    expect(mindOf(["llava"])).toBeNull();
  });

  it("counts what is still to get", () => {
    expect(toGet(null, ["gpt-oss"])).toBeNull();
    expect(toGet(EMPTY, needs("gemma", false))).toEqual({ bytes: 8_692e6, ready: false });
    expect(toGet(EMPTY, needs("large", false))).toEqual({ bytes: 14_463e6, ready: false });
    expect(toGet(ready("mxbai-embed-large"), needs("large", false))).toEqual({ bytes: 13_793e6, ready: false });
    expect(toGet(ready("mxbai-embed-large", "gpt-oss"), needs("large", false))).toEqual({ bytes: 0, ready: true });
    // Downloaded, and not made yet: nothing to get, and not ready.
    const there = { ...EMPTY, models: EMPTY.models.map((m) => ({ ...m, download: 0 })) };
    expect(toGet(there, needs("large", false))).toEqual({ bytes: 0, ready: false });
    // One it says nothing of can't be ready.
    expect(toGet({ ...EMPTY, models: [] }, needs("large", false))!.ready).toBe(false);
  });

  it("knows a Discord account's number from a name", () => {
    expect(["223456789012345678", "123456789012345", "12345678901234567890"].every(isDiscordId)).toBe(true);
    expect(["nick", "", "12345678901234", "123456789012345678901", "2234567890123456 8", "+23456789012345678"].some(isDiscordId)).toBe(false);
  });

  it("says where what he learned goes: along the first time, and never again", () => {
    expect(learnedLine(null, "2")).toBe("What he learned of you at this desk goes to that account.");
    expect(learnedLine("1", "2")).toBe("What he has learned so far stays with the account before it, 1.");
    expect(learnedLine("2", "2")).toBe("");
  });

  it("says who his owner is there", () => {
    const bot = { bot: "Fritz", applicationId: "1", owner: { id: "223456789012345678", name: "Nick" }, public: false };
    expect(ownerLine("223456789012345678", bot)).toMatch(/^Nick\. He knows you/);
    expect(ownerLine("323456789012345678", bot)).toMatch(/^The account 323456789012345678\. He knows you/);
    expect(ownerLine("323456789012345678", null)).toMatch(/^The account 323456789012345678\./);
    expect(ownerLine(null, bot)).toMatch(/isn't a Discord account/);
  });
});

/** Plan 26, E1. */
describe("the row on what Ollama may hold", () => {
  const [none, theirs, his] = fixture.ollamaMemorySamples;

  it("says what it does, whom it is for and when it works, on or off", () => {
    const off = sparingRow(none);
    expect([off.title, off.can]).toEqual([SPARING, true]);
    expect(off.detail).toMatch(/for every program that uses Ollama, not only him.*quit it by its icon near the clock and start it again\.$/);
    expect(off.on).toBe(false);
    expect(sparingRow({ ...none, on: true, his: true })).toEqual({ ...off, on: true });
  });

  it("has nobody quit Ollama over a model that is half here", () => {
    const stopped: SetupModels = { ...IDLE, names: ["gpt-oss"] };
    const each: [SetupModels | null, boolean][] = [
      [{ ...stopped, running: true }, true], [stopped, true], [{ ...stopped, failed: { why: "cut_off", say: "Gone." } }, true],
      [{ ...stopped, finished: true }, false], [IDLE, false], [null, false],
    ];
    for (const [m, half] of each) expect(halfHere(m), JSON.stringify(m)).toBe(half);
    const [waits, now] = [sparingRow(none, true).detail, sparingRow(none).detail];
    expect(waits).toMatch(/once his models are all here, quit it by its icon.*half downloaded would be lost\.$/);
    expect(now).not.toContain("half downloaded");
    expect(sparingRow(theirs, true)).toEqual(sparingRow(theirs));
  });

  it("shows what somebody else set, and leaves it", () => {
    expect(sparingRow(theirs)).toEqual({
      title: "Ollama's memory use is set already", can: false, on: true,
      detail: "LLAMA_ARG_CTX_CHECKPOINTS is 8, and LLAMA_ARG_CACHE_RAM is 4096. Fritz didn't set that, so he leaves it alone.",
    });
    // One of them only: the other is still his to set, or to take away.
    for (const m of [his, { ...his, on: false, his: false }]) {
      expect([sparingRow(m).title, sparingRow(m).can]).toEqual([SPARING, true]);
      expect(sparingRow(m).detail).toContain(" LLAMA_ARG_CACHE_RAM is 2048 already, and stays so. ");
      expect(sparingRow(m).detail).not.toContain("taken away");
      expect(sparingRow(m).on).toBe(m.on);
    }
  });

  it("is on while one of his is left, so that it can be taken away", () => {
    const row = sparingRow({ ...none, his: true });
    expect([row.can, row.on]).toEqual([true, true]);
    expect(row.detail).toContain(" One of its two settings has been taken away since: turn this off and on to have both. ");
  });
});

describe("the row on what looks at his pictures", () => {
  const said = (eyes: string | null, mind: Mind, ollama: SetupOllama | null = EMPTY, running = false) =>
    sightRow({ ...FRESH, eyes }, ollama, mind, running);

  it("is what he thinks with where that sees, once it is there", () => {
    expect(said(null, "gemma")).toEqual({
      title: "He can look at pictures", detail: "Gemma 4 does that as well, with nothing more to download.", ok: false,
    });
    expect(said(null, "gemma", ready("mxbai-embed-large"))!.ok).toBe(false);
    expect(said(null, "gemma", ready("mxbai-embed-large", "gemma4-fritz"))!.ok).toBe(true);
  });

  it("is llava with the others: there, or his owner's to fetch", () => {
    for (const mind of ["large", "both", "small"] as const) for (const eyes of [null, "llava"]) {
      expect(said(eyes, mind)).toBeNull();
      expect(said(eyes, mind, ready("llava"))).toEqual({
        title: "He can look at pictures", detail: "With llava, which is here already.", ok: true,
      });
    }
  });

  it("is llava still where an older setup named it, until Gemma 4 is got ready anew", () => {
    expect(said("llava", "gemma", ready("llava"))).toEqual({
      title: "He can look at pictures",
      detail: "His settings still have llava do it. The button below has Gemma 4 do it, which reads them far better.", ok: false,
    });
    expect(said("llava", "gemma", ready("gemma4-fritz", "mxbai-embed-large"))).toEqual({
      title: "He can't look at pictures",
      detail: "His settings have llava do it, which isn't here. The button below has Gemma 4 do it, which reads them far better.", ok: false,
    });
    // The button below is Stop then.
    expect(said("llava", "gemma", ready("llava"), true)!.detail).toBe("His settings still have llava do it. Gemma 4 will, once these are ready.");
    // Not yet known whether llava is there.
    expect(said("llava", "gemma", null, true)!.title).toBe("He can look at pictures");
  });

  it("is another his settings name, whatever he thinks with", () => {
    for (const mind of MINDS) {
      expect(said("qwen3-vl", mind)).toEqual({ title: "He can look at pictures", detail: "With qwen3-vl, as his settings say.", ok: false });
      expect(said("gemma4-fritz", mind, ready("gemma4-fritz"))!.ok).toBe(true);
    }
  });
});

describe("the row his models are got by", () => {
  const row = (models: Partial<SetupModels> = {}, ollama: SetupOllama | null = EMPTY, status = FRESH, mind: Mind = "large", pictures = false) =>
    fetchRow(status, { ...IDLE, ...models }, ollama, mind, pictures);
  const names = needs("large", false);

  it("offers the download, with its size", () => {
    expect(row()).toMatchObject({ title: "Fetch them", detail: "14.5 GB to download.", act: "get", label: "Download", share: null, alert: null });
    expect(row({}, EMPTY, FRESH, "small", true).detail).toBe("7.4 GB to download.");
    // Gemma 4 sees for itself: llava isn't among what it takes.
    expect(row({}, EMPTY, FRESH, "gemma", true).detail).toBe("8.7 GB to download.");
    expect(row({}, null).detail).toBe("");
  });

  it("says that a choice takes the place of a model of the owner's own", () => {
    const own = { ...FRESH, own: "qwen3:30b" };
    const instead = "He would think with gpt-oss then, not with qwen3:30b.";
    expect(row({}, EMPTY, own).detail).toMatch(new RegExp(`GB to download\\. ${instead}$`));
    expect(row({}, null, own).detail).toBe(instead);
    expect(row({}, ready(...needs("large", false)), own).detail).toBe(`Nothing to download: he only has to be told. ${instead}`);
    expect(row({}, EMPTY).detail).toMatch(/GB to download\.$/);
  });

  it("isn't done while llava is left to look for a mind that sees", () => {
    const his = needs("gemma", false);
    const old = { ...FRESH, mind: "gemma" as const, eyes: "llava" };
    for (const models of [{}, { names: his, finished: true }]) {
      expect(row(models, ready(...his), old, "gemma")).toMatchObject({ act: "get", label: "Use these" });
      expect(row(models, ready(...his), { ...old, eyes: null }, "gemma")).toMatchObject({ act: null, label: "Ready" });
      expect(row(models, ready(...his), { ...old, eyes: "qwen3-vl" }, "gemma")).toMatchObject({ act: null, label: "Ready" });
    }
  });

  it("offers those that are here already without a download", () => {
    expect(row({}, ready(...names))).toMatchObject({ title: "They are here already", act: "get", label: "Use these" });
    // Downloaded by somebody else, and not set up for him yet.
    const there = { ...EMPTY, models: EMPTY.models.map((m) => ({ ...m, download: 0 })) };
    expect(row({}, there).label).toBe("Use these");
  });

  it("says how far a download is", () => {
    const at = { running: true, names, model: "gpt-oss", doing: "downloading", done: 6_300e6, total: 13_793e6 };
    expect(row(at)).toMatchObject({ title: "Fetching gpt-oss, 2 of 2", detail: "6.3 GB of 13.8 GB (45%).", act: "stop", label: "Stop" });
    expect(row(at).share).toBeCloseTo(0.4567, 3);
    expect(row({ ...at, done: 14_000e6 }).share).toBe(1);
    // Nothing counted yet, or nothing to count: no bar, and no 0 of 0.
    for (const odd of [{ done: null }, { total: null }, { total: 0, done: 0 }]) {
      expect(row({ ...at, ...odd })).toMatchObject({ share: null, detail: "Asking Ollama for it.", act: "stop" });
    }
    expect(row({ ...at, done: 0 }).share).toBe(0);
    expect(row({ ...at, doing: "checking" })).toMatchObject({ share: null, detail: expect.stringMatching(/^Checking/) });
    expect(row({ ...at, doing: "making" }).detail).toMatch(/^Setting it up/);
    expect(row({ running: true, names }).title).toBe("Fetching his models");
  });

  it("says why it failed, and where it was stopped", () => {
    const failed = { why: "cut_off", say: "Ollama stopped answering." };
    expect(row({ names, failed })).toMatchObject({ title: "His models didn't all come", alert: failed.say, act: "get", label: "Try again" });
    expect(row({ names })).toMatchObject({ title: "Stopped", act: "get", label: "Go on", detail: expect.stringMatching(/^14\.5 GB to download\. It goes on/) });
    expect(row({ names }, null).detail).toMatch(/^It goes on/);
    // Of another choice, neither says anything.
    expect(row({ names, failed }, EMPTY, FRESH, "small").title).toBe("Fetch them");
    expect(row({ names }, EMPTY, FRESH, "small").title).toBe("Fetch them");
  });

  it("is done once he thinks with them, and only then", () => {
    const has: SetupStatus = { ...FRESH, mind: "large" };
    const done = { title: "He has his models", act: null, label: "Ready", tone: "ok" };
    expect(row({}, ready(...names), has)).toMatchObject(done);
    // Said by the shell before Ollama was looked at again.
    expect(row({ names, finished: true }, EMPTY, has)).toMatchObject(done);
    // With pictures wanted too, there is one to get still.
    expect(row({ names, finished: true }, ready(...names), has, "large", true)).toMatchObject({ title: "Fetch them", detail: "4.7 GB to download." });
    expect(row({}, EMPTY, has).act).toBe("get");
    // Finished for other models than he thinks with now.
    expect(row({ names, finished: true }, ready(...names), { ...has, mind: "small" }).label).toBe("Use these");
  });

  it("reads the contract's own samples", () => {
    expect(fetchRow(DONE, DONE.models, OLLAMA, DONE.mind ?? "large", false).label).toBeTruthy();
  });
});

/** Plan 22, R35: "Both" read as Gemma 4 and gpt-oss, the two before it. */
describe("the choices of what he thinks with", () => {
  it("are each named for the models they are", () => {
    expect(MINDS.map((m) => MIND_LABEL[m])).toEqual(MINDS.map((m) => ({ gemma: "Gemma 4", large: "gpt-oss", both: "gpt-oss + llama3.2", small: "llama3.2" })[m]));
    for (const m of MINDS) {
      const named = needs(m, false).filter((n) => n !== "mxbai-embed-large");
      for (const model of named) expect(MIND_LABEL[m].toLowerCase().replace(/\s+/g, ""), `${m}: ${model}`).toContain(model.replace("-fritz", ""));
    }
  });
});
