import { describe, expect, it, vi } from "vitest";
import { fireEvent, render } from "@solidjs/testing-library";
import type { AutostartStatus } from "../api";
import { AUTOSTART_DOES } from "../view";
import { StartWithWindows } from "./Autostart";

function mount(status: AutostartStatus | null) {
  const set = vi.fn();
  const view = render(() => <StartWithWindows status={status} set={set} />);
  return { view, set, toggle: view.getByRole("switch", { name: "Start with Windows" }) };
}

describe("Start with Windows", () => {
  it("waits for the shell's word before it can be used", () => {
    const { view, toggle } = mount(null);
    expect(toggle).toBeDisabled();
    expect(toggle).toHaveAttribute("aria-checked", "false");
    expect(view.getByText(AUTOSTART_DOES)).toBeInTheDocument();
  });

  it("asks for the other state, on or off, and shows the shell's", () => {
    const off = mount({ state: "off", target: null });
    expect(off.toggle).toHaveAttribute("aria-checked", "false");
    fireEvent.click(off.toggle);
    expect(off.set).toHaveBeenCalledWith(true);
    off.view.unmount();
    const on = mount({ state: "on", target: "C:\\Fritz\\fritz.exe" });
    expect(on.toggle).toHaveAttribute("aria-checked", "true");
    expect(on.toggle).toBeEnabled();
    expect(on.view.getByText(`${AUTOSTART_DOES} It starts C:\\Fritz\\fritz.exe.`)).toBeInTheDocument();
    fireEvent.click(on.toggle);
    expect(on.set).toHaveBeenCalledWith(false);
  });

  it("can't be used while Task Manager has him off", () => {
    const { toggle, set } = mount({ state: "offInTaskManager", target: "C:\\Fritz\\fritz.exe" });
    expect(toggle).toHaveAttribute("aria-checked", "false");
    expect(toggle).toBeDisabled();
    fireEvent.click(toggle);
    expect(set).not.toHaveBeenCalled();
  });
});
