import { describe, expect, it, vi } from "vitest";
import { fireEvent, render } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import { createSignal } from "solid-js";
import { VOICES, type Heard, type HearingStatus, type Microphones, type VoiceStatus } from "../api";
import type { Saying } from "../audition";
import { HEARD_LINES, readTypedLine, TRYING_SAID } from "../view";
import { Voice, type HearingProps, type SoundProps } from "./Voice";
import { waits } from "../waits";

const NONE: VoiceStatus = { installed: false, missing: ["onnxruntime.dll"], fetching: null, failed: null, size: 121_758_895 };

const THERE: VoiceStatus = { ...NONE, installed: true, missing: [] };
const AUDIO = { muted: false, inputDevice: null, ttsVoice: "bm_george", readTyped: false } as const;

/** His voice and the microphone, as the page's stores have them. */
function sounds(audio: SoundProps["audio"] = AUDIO, list: Microphones | null = fixture.microphonesSample) {
  const [now, setNow] = createSignal<Saying>(null);
  const [trying, setTrying] = createSignal(false);
  const [heard, setHeard] = createSignal<Heard | null>(null);
  const [there, setThere] = createSignal(list);
  const [kept, setKept] = createSignal(audio);
  const order: string[] = [];
  const did = (what: string) => vi.fn((...a: unknown[]) => void order.push([what, ...a].join(" ")));
  const props: SoundProps = {
    get audio() {
      return kept();
    },
    set: vi.fn(async (path: string, value: unknown) => void order.push(`set ${path} ${value ?? ""}`)),
    mute: did("mute"),
    audition: { now, why: () => null, hear: vi.fn(async (v: string) => void order.push(`hear ${v}`)), stop: did("hush"), forget: did("forget him") },
    mic: {
      list: there, unread: () => null, read: did("read"), trying, level: () => ({ level: 0.5, peak: 0.75 }), heard, why: () => null,
      start: vi.fn(async () => void order.push("try")), stop: did("stop"), forget: did("forget"), hear: async () => () => {},
    },
  };
  return { props, order, setNow, setTrying, setHeard, setThere, setKept };
}

function mount(status: VoiceStatus | null, unread: string | null = null, hearing: HearingProps | null = null, sound = sounds()) {
  const fetch = vi.fn();
  // Not spread: a spread reads a getter once.
  const view = render(() => (
    <Voice status={status} unread={unread} fetch={fetch} hearing={hearing} audio={sound.props.audio} set={sound.props.set}
      mute={sound.props.mute} mic={sound.props.mic} audition={sound.props.audition} />
  ));
  const row = (title: string) =>
    [...view.container.querySelectorAll(".row-title")].find((t) => t.textContent === title)?.closest<HTMLElement>(".row") ?? null;
  const titles = () => [...view.container.querySelectorAll(".row-title")].map((t) => t.textContent);
  const buttonOf = (title: string) => row(title)?.querySelector<HTMLButtonElement>("button:not([role=switch])") ?? null;
  return { view, fetch, row, titles, buttonOf, sound, button: () => buttonOf(hearing ? "His hearing" : "His voice") };
}

describe("Settings › Voice", () => {
  it("comes after the keys, push-to-talk's among them", () => {
    const { view } = mount(null);
    const section = view.container.querySelector("section")!;
    expect(section.id).toBe("voice");
    expect(fixture.controlSections.indexOf("voice")).toBe(fixture.controlSections.indexOf("hotkeys") + 1);
  });

  it("offers nothing until the shell has said", () => {
    const { view, button } = mount(null);
    expect(button()).toBeNull();
    expect(view.getByText("Not known yet.")).toBeInTheDocument();
  });

  it("offers the fetch while his voice isn't here, and nothing once it is", () => {
    const missing = mount(NONE);
    fireEvent.click(missing.button()!);
    expect(missing.fetch).toHaveBeenCalledTimes(1);
    expect(missing.button()).toHaveTextContent("Fetch his voice");
    missing.view.unmount();
    const there = mount({ ...NONE, installed: true, missing: [] });
    expect(there.button()).toBeNull();
    expect(there.view.getByText("Here. He speaks his answers to what you ask him aloud.")).toBeInTheDocument();
  });

  it("can't be pressed again while a fetch is under way, and shows how far", () => {
    const { view, button, fetch } = mount({ ...NONE, fetching: { file: "voices-divora.bin", got: 1_000_000, of: 3_655_785 } });
    expect(waits(button()!)).toBe(true);
    fireEvent.click(button()!);
    expect(fetch).not.toHaveBeenCalled();
    expect(view.getByText("Fetching voices-divora.bin: 1.0 MB of 3.7 MB.")).toBeInTheDocument();
    expect(view.queryByRole("alert")).toBeNull();
  });

  it("names the file and why when a fetch stopped, and offers it again", () => {
    const { view, button } = mount({ ...NONE, failed: "kokoro-config.json: its SHA-256 isn't the one pinned" });
    expect(view.getByRole("alert")).toHaveTextContent("The last fetch stopped: kokoro-config.json: its SHA-256 isn't the one pinned");
    expect(button()).toHaveTextContent("Fetch again");
    expect(waits(button()!)).toBe(false);
  });

  it("says the shell's refusal on its row, over a failure", () => {
    const { view } = mount({ ...NONE, failed: "a: b" }, "Couldn't fetch his voice: his voice is already being fetched");
    expect(view.getByRole("alert")).toHaveTextContent("Couldn't fetch his voice: his voice is already being fetched");
  });

  /** Plan 19, I7: what he hears with, for the brain Fritz runs. */
  describe("his hearing", () => {
    const DEAF: HearingStatus = { here: false, fetching: null, failed: null, size: 535_064_783 };
    const his = (status: HearingStatus | null, unread: string | null = null) => {
      const fetch = vi.fn();
      return { ...mount(THERE, null, { status, unread, fetch }), fetch };
    };

    it("has no row for a brain the owner runs", () => {
      expect(mount(THERE).view.queryByText("His hearing")).toBeNull();
    });

    it("offers it while it isn't here, and nothing once it is", () => {
      const unsaid = his(null);
      expect(unsaid.view.getByText("His hearing")).toBeInTheDocument();
      expect(unsaid.button()).toBeNull();
      unsaid.view.unmount();
      const deaf = his(DEAF);
      expect(deaf.button()).toHaveTextContent("Let him hear you");
      fireEvent.click(deaf.button()!);
      expect(deaf.fetch).toHaveBeenCalledTimes(1);
      deaf.view.unmount();
      const hears = his({ ...DEAF, here: true, size: 0 });
      expect(hears.button()).toBeNull();
      expect(hears.view.getByText(/^Here\. He hears you while you hold push-to-talk/)).toBeInTheDocument();
    });

    it("follows a fetch, and offers it again after one that failed", () => {
      const going = his({ ...DEAF, fetching: { file: "model.bin", got: 48_900_000, of: 535_064_783 } });
      expect(waits(going.button()!)).toBe(true);
      expect(going.view.getByText("Fetching model.bin: 48.9 MB of 535.1 MB.")).toBeInTheDocument();
      going.view.unmount();
      const failed = his({ ...DEAF, failed: "model.bin: the connection was dropped" });
      expect(failed.view.getByRole("alert")).toHaveTextContent("The last fetch stopped: model.bin: the connection was dropped");
      expect(failed.button()).toHaveTextContent("Fetch again");
      expect(failed.button()).toHaveAccessibleName("Let him hear you: fetch again");
      failed.view.unmount();
      expect(his(DEAF, "Couldn't fetch his hearing: no").view.getByRole("alert")).toHaveTextContent("Couldn't fetch his hearing: no");
    });
  });

  /** Plan 22, R32: how he sounds, and what he hears with. */
  describe("his voice and yours", () => {
    const pick = (m: ReturnType<typeof mount>, title: string) => m.row(title)!.querySelector("select")!;

    it("has the rows of his voice once it is here, and the microphone's whether or not", () => {
      expect(mount(NONE).titles()).toEqual(["His voice", "Your microphone", "Microphone off"]);
      expect(mount(THERE).titles()).toEqual(["His voice", "How he sounds", "Read typed answers aloud", "Your microphone", "Microphone off"]);
      const hears: HearingProps = { status: null, unread: null, fetch: vi.fn() };
      expect(mount(THERE, null, hears).titles()).toEqual(["His voice", "How he sounds", "Read typed answers aloud", "His hearing", "Your microphone", "Microphone off"]);
    });

    it("offers his seven voices, on the one he has, and sets the one chosen", () => {
      const m = mount(THERE, null, null, sounds({ ...AUDIO, ttsVoice: "bf_emma" }));
      const select = pick(m, "How he sounds");
      expect([...select.options].map((o) => [o.value, o.text])).toEqual(VOICES.map((v) => [v.id, v.name]));
      expect(select.value).toBe("bf_emma");
      fireEvent.change(select, { target: { value: "af_heart" } });
      expect(m.sound.order, "what is said in the old one stops").toEqual(["forget him", "set audio.ttsVoice af_heart"]);
      // One he hasn't: George's, as the shell speaks it.
      expect(pick(mount(THERE, null, null, sounds({ ...AUDIO, ttsVoice: "nobody" })), "How he sounds").value).toBe("bm_george");
    });

    it("has him heard in the voice chosen, and stopped", () => {
      const m = mount(THERE);
      const hear = m.buttonOf("How he sounds")!;
      expect(hear).toHaveTextContent("Hear him");
      fireEvent.click(hear);
      m.sound.setNow("making");
      expect(m.view.getByText("A moment, while he finds his voice. The first line takes him a few seconds.")).toBeInTheDocument();
      expect(m.buttonOf("How he sounds"), "the same button").toBe(hear);
      expect(hear).toHaveTextContent("Stop");
      m.sound.setNow("playing");
      fireEvent.click(hear);
      expect(m.sound.order, "the microphone doesn't hear him").toEqual(["stop", "hear bm_george", "hush"]);
    });

    it("says a brain of the owner's own has to be as new, to read typed answers aloud", () => {
      const line = (hearing: HearingProps | null) => mount(THERE, null, hearing).row("Read typed answers aloud")!.querySelector(".row-desc")!.textContent;
      expect(line({ status: null, unread: null, fetch: vi.fn() })).toBe(readTypedLine(true));
      expect(line(null)).toBe(readTypedLine(false));
      expect(readTypedLine(false)).toMatch(/as new as he is\.$/);
      expect(readTypedLine(true)).not.toContain("brain");
    });

    it("reads typed answers aloud when it is told to", () => {
      const m = mount(THERE);
      const on = m.view.getByRole("switch", { name: "Read typed answers aloud" });
      expect(on).toHaveAttribute("aria-checked", "false");
      fireEvent.click(on);
      m.sound.setKept({ ...AUDIO, readTyped: true });
      expect(on).toHaveAttribute("aria-checked", "true");
      expect(m.sound.order).toEqual(["set audio.readTyped true"]);
    });

    it("offers Windows' own choice, then each microphone, and sets the one chosen", () => {
      const m = mount(THERE);
      const select = pick(m, "Your microphone");
      expect([...select.options].map((o) => o.text)).toEqual(["Windows' own choice (Headset (HyperX Cloud))", ...fixture.microphonesSample.names]);
      expect(select.value).toBe("");
      fireEvent.change(select, { target: { value: "Microphone (USB)" } });
      fireEvent.change(select, { target: { value: "" } });
      expect(m.sound.order).toEqual(["stop", "forget", "set audio.inputDevice Microphone (USB)", "stop", "forget", "set audio.inputDevice "]);
      expect(m.sound.props.set).toHaveBeenLastCalledWith("audio.inputDevice", null);
    });

    it("keeps one that isn't connected chosen, and says so, whenever the list comes", () => {
      const m = mount(THERE, null, null, sounds({ ...AUDIO, inputDevice: "Old headset" }, null));
      const select = pick(m, "Your microphone");
      expect([select.value, select.selectedOptions[0]!.text]).toEqual(["Old headset", "Old headset"]);
      m.sound.setThere(fixture.microphonesSample);
      expect([select.value, select.selectedOptions[0]!.text]).toEqual(["Old headset", "Old headset (not connected)"]);
      expect(m.view.getByText(/^It isn't connected, so he uses Windows' own choice until it is\./)).toBeInTheDocument();
      m.sound.setThere({ default: null, names: ["Old headset"] });
      expect([select.value, select.selectedOptions[0]!.text]).toEqual(["Old headset", "Old headset"]);
      m.sound.setKept({ ...AUDIO, inputDevice: null });
      expect(select.value).toBe("");
    });

    it("goes back to what he has when what was picked isn't kept", async () => {
      const m = mount(THERE, null, null, sounds({ ...AUDIO, inputDevice: "Microphone (USB)" }));
      for (const [title, other, had] of [["How he sounds", "af_heart", "bm_george"], ["Your microphone", "", "Microphone (USB)"]] as const) {
        const select = pick(m, title);
        fireEvent.change(select, { target: { value: other } });
        expect(select.value, "until the shell has said").toBe(other);
        await Promise.resolve();
        await Promise.resolve();
        expect(select.value, title).toBe(had);
      }
    });

    it("tries it with a meter, then says how well he heard, once it is over", () => {
      const m = mount(THERE);
      const button = m.buttonOf("Your microphone")!;
      const said = m.row("Your microphone")!.querySelector("[role=status]")!;
      expect([button.textContent, said.textContent]).toEqual(["Try it", ""]);
      fireEvent.click(button);
      m.sound.setTrying(true);
      expect(m.buttonOf("Your microphone"), "the same button").toBe(button);
      expect(button).toHaveTextContent("Stop");
      // For who can't see the bar: read out, and not drawn.
      expect(said).toHaveTextContent(TRYING_SAID);
      expect(said).toHaveClass("unseen");
      expect(m.view.container.querySelector<HTMLElement>(".mic-level")!.style.clipPath).toBe("inset(0 50.0% 0 0)");
      expect(m.view.container.querySelector(".mic-meter")).toHaveAttribute("aria-hidden", "true");
      expect(m.view.container.querySelector(".mic-peak")).not.toBeNull();
      fireEvent.click(button);
      expect(m.sound.order).toEqual(["hush", "try", "stop"]);
      for (const heard of ["well", "faint", "nothing"] as const) {
        m.sound.setHeard(heard);
        expect(said.textContent, "not while it goes on").toBe(TRYING_SAID);
        m.sound.setTrying(false);
        expect(said).not.toHaveClass("unseen");
        expect(said).toHaveTextContent(HEARD_LINES[heard]);
        expect(m.view.container.querySelector(".mic-meter")).toBeNull();
        m.sound.setTrying(true);
      }
    });

    it("can't try one while there is none to hear with, or while it is off", () => {
      const waiting = (sound: ReturnType<typeof sounds>) => waits(mount(THERE, null, null, sound).buttonOf("Your microphone")!);
      expect(waiting(sounds())).toBe(false);
      expect(waiting(sounds(AUDIO, null))).toBe(true);
      expect(waiting(sounds(AUDIO, { default: null, names: [] }))).toBe(true);
      expect(waiting(sounds({ ...AUDIO, muted: true }))).toBe(true);
      expect(waiting(sounds(null))).toBe(true);
      // One muted from the tray as it is tried can still be stopped.
      const m = mount(THERE, null, null, sounds({ ...AUDIO, muted: true }));
      m.sound.setTrying(true);
      expect(waits(m.buttonOf("Your microphone")!)).toBe(false);
    });

    it("turns the microphone off, and on again, by the shell's own word", () => {
      const m = mount(NONE);
      const off = m.view.getByRole("switch", { name: "Microphone off" });
      fireEvent.click(off);
      expect(off, "until the shell says so").toHaveAttribute("aria-checked", "false");
      m.sound.setKept({ ...AUDIO, muted: true });
      expect(off).toHaveAttribute("aria-checked", "true");
      expect(m.view.getByText(/It is off now\.$/)).toBeInTheDocument();
      fireEvent.click(off);
      expect(m.sound.order).toEqual(["mute true", "mute false"]);
    });

    it("waits for the settings before anything is chosen", () => {
      const m = mount(THERE, null, null, sounds(null));
      for (const title of ["How he sounds", "Your microphone"]) expect(pick(m, title)).toBeDisabled();
      for (const s of m.view.getAllByRole("switch")) expect(s).toBeDisabled();
    });
  });
});
