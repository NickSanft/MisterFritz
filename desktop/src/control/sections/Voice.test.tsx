import { describe, expect, it, vi } from "vitest";
import { fireEvent, render } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import type { HearingStatus, VoiceStatus } from "../api";
import { Voice, type HearingProps } from "./Voice";
import { waits } from "../waits";

const NONE: VoiceStatus = { installed: false, missing: ["onnxruntime.dll"], fetching: null, failed: null, size: 121_758_895 };

function mount(status: VoiceStatus | null, unread: string | null = null, hearing: HearingProps | null = null) {
  const fetch = vi.fn();
  const view = render(() => <Voice status={status} unread={unread} fetch={fetch} hearing={hearing} />);
  return { view, fetch, button: () => view.queryByRole("button") };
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
    const THERE: VoiceStatus = { ...NONE, installed: true, missing: [] };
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
});
