/** The rows about which model he wears, in Settings and in the first run. */
import { fireEvent, render, within } from "@solidjs/testing-library";
import { createSignal } from "solid-js";
import { describe, expect, it, vi } from "vitest";
import type { ModelInfo } from "../api";
import { CHANGING, OWN_MODEL, OWN_MODEL_ON } from "../view";
import { waits } from "../waits";
import { ModelRows, type ModelRowsProps } from "./Model";

const HIS: ModelInfo = { from: "folder", path: "C:\\data\\avatar\\fritz.vrm", found: false, bytes: null, tooBig: false, wearing: "fritz", loadError: null, changed: false };
const MINE: ModelInfo = { ...HIS, from: "setting", path: "D:\\models\\mine.vrm", found: true, bytes: 12_582_912, wearing: "export" };

function mount(first: ModelInfo | null, more: Partial<ModelRowsProps> & { brief?: boolean } = {}) {
  const [model, setModel] = createSignal(first);
  const [changing, setChanging] = createSignal(false);
  const props = { choose: vi.fn(async () => {}), takeOff: vi.fn(), openFolder: vi.fn(), reload: vi.fn(), ...more };
  const view = render(() => <ModelRows model={model()} changing={changing()} {...props} />);
  const titles = () => [...view.container.querySelectorAll(".row-title")].map((t) => t.textContent);
  const button = (name: string) => view.getByRole("button", { name });
  return { view, titles, button, props, setModel, setChanging };
}

describe("the Model rows", () => {
  it("has the owner choose one, once at a time", async () => {
    let chosen!: () => void;
    const choose = vi.fn(() => new Promise<void>((r) => (chosen = r)));
    const { view, button, titles } = mount(HIS, { choose });
    expect(titles()).toEqual(["His own body", "A model of yours", "His model's folder", "Load it again"]);
    expect(view.getByText(OWN_MODEL)).toBeInTheDocument();
    expect(view.queryByRole("button", { name: "Take it off" })).toBeNull();
    fireEvent.click(button("Choose…"));
    expect(waits(button("Choose…"))).toBe(true);
    fireEvent.click(button("Choose…"));
    expect(choose).toHaveBeenCalledTimes(1);
    chosen();
    await vi.waitFor(() => expect(waits(button("Choose…"))).toBe(false));
  });

  it("can take the chosen one off, with the focus left on the way to choose", () => {
    const { view, button, props, setModel } = mount(MINE);
    expect(view.getByText(OWN_MODEL_ON)).toBeInTheDocument();
    button("Take it off").focus();
    fireEvent.click(button("Take it off"));
    expect(props.takeOff).toHaveBeenCalledTimes(1);
    setModel(HIS);
    expect(view.queryByRole("button", { name: "Take it off" })).toBeNull();
    expect(document.activeElement).toBe(button("Choose…"));
    // With the focus elsewhere, it is left there.
    setModel(MINE);
    button("Load").focus();
    setModel(HIS);
    expect(document.activeElement).toBe(button("Load"));
  });

  it("has nothing to take off while he wears the one in his folder", () => {
    const { view, button } = mount({ ...MINE, from: "folder", path: HIS.path });
    expect(view.queryByRole("button", { name: "Take it off" })).toBeNull();
    expect(button("Choose…")).toBeInTheDocument();
    expect(view.getByText(OWN_MODEL)).toBeInTheDocument();
  });

  it("has the folder in the first run too while he wears the one in it", () => {
    const { titles, setModel } = mount({ ...MINE, from: "folder" }, { brief: true });
    expect(titles()).toEqual(["Your model", "A model of yours", "His model's folder"]);
    setModel(MINE);
    expect(titles()).toEqual(["Your model", "A model of yours"]);
  });

  it("can't take one off while another is being chosen", () => {
    const { button, props } = mount(MINE, { choose: vi.fn(() => new Promise<void>(() => {})) });
    fireEvent.click(button("Choose another…"));
    expect(waits(button("Take it off"))).toBe(true);
    fireEvent.click(button("Take it off"));
    expect(props.takeOff).not.toHaveBeenCalled();
  });

  it("says he is changing until his page has said what he wears", () => {
    const { view, titles, setChanging } = mount(MINE);
    const title = view.container.querySelector(".row-title")!;
    expect(title).toHaveAttribute("aria-live", "polite");
    setChanging(true);
    expect(titles()[0]).toBe(CHANGING.title);
    expect(view.queryByText(/mine\.vrm/)).toBeNull();
    setChanging(false);
    expect(titles()[0]).toBe("Your model");
  });

  it("leaves the folder to Settings in the first run, and loading again until it would help", () => {
    const { view, titles, button, props, setModel, setChanging } = mount(HIS, { brief: true });
    expect(titles()).toEqual(["His own body", "A model of yours"]);
    for (const amiss of [{ ...MINE, changed: true }, { ...MINE, found: false }, { ...HIS, wearing: "placeholder" as const }]) {
      setModel(amiss);
      expect(titles().slice(2), JSON.stringify(amiss)).toEqual(["Load it again"]);
      setModel(HIS);
      expect(titles()).toHaveLength(2);
    }
    setModel({ ...MINE, changed: true });
    button("Load").focus();
    fireEvent.click(button("Load"));
    expect(props.reload).toHaveBeenCalledTimes(1);
    setChanging(true);
    expect(titles()).toHaveLength(2);
    expect(document.activeElement, "its button goes, and not the focus").toBe(button("Choose another…"));
    setModel(null);
    setChanging(false);
    expect(titles()).toHaveLength(2);
    expect(within(view.container).queryByRole("button", { name: "Open" })).toBeNull();
  });
});
