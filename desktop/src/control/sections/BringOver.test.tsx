import { describe, expect, it } from "vitest";
import { fireEvent, render } from "@solidjs/testing-library";
import { BRING, fakeSetup } from "../setupFake";
import { BringOver } from "./BringOver";

const settle = () => new Promise((r) => setTimeout(r, 0));

function mount(first: (typeof BRING)[keyof typeof BRING] | null = BRING.none) {
  const setup = fakeSetup();
  setup.setBring(first);
  const view = render(() => <BringOver setup={setup.store} />);
  const button = (name: string) => view.queryByRole("button", { name }) as HTMLButtonElement | null;
  const alerts = () => view.queryAllByRole("alert").map((a) => [a.closest(".row")!.querySelector(".row-title")!.textContent, a.textContent]);
  return { view, ...setup, button, alerts };
}

describe("bringing over what he knows", () => {
  it("has the owner choose the folder, and says what is there before it does anything", async () => {
    const { view, store, setBring, button, alerts } = mount(null);
    expect(view.getByText("Bring over what he knows")).toBeInTheDocument();
    expect(button("Bring him over")).toBeNull();
    let chosen: (no: string | null) => void = () => {};
    store.findHim.mockReturnValueOnce(new Promise((r) => (chosen = r)));
    fireEvent.click(button("Choose the folder")!);
    expect(button("Choose the folder")).toHaveAttribute("aria-disabled", "true");
    fireEvent.click(button("Choose the folder")!);
    setBring(BRING.found);
    chosen(null);
    await settle();
    expect(store.findHim).toHaveBeenCalledTimes(1);
    expect(view.getByText(/12 conversations and 1 document, 121 MB in all/)).toBeInTheDocument();
    expect(view.getByText(/What he knows here now is set aside/)).toBeInTheDocument();
    expect(button("Another folder")).not.toHaveAttribute("aria-disabled");
    expect(store.bringHim).not.toHaveBeenCalled();
    fireEvent.click(button("Bring him over")!);
    await settle();
    expect(store.bringHim).toHaveBeenCalledTimes(1);
    expect(alerts()).toEqual([]);
  });

  it("shows how far it is, with nothing to press meanwhile", async () => {
    const { view, store, setBring, button } = mount(BRING.found);
    setBring({ ...BRING.bringing, bringing: { done: 0, total: 121_000_000 } });
    expect(view.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "0");
    setBring(BRING.bringing);
    expect(view.getByText("61 MB of 121 MB (50%).")).toBeInTheDocument();
    expect(view.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "50");
    for (const name of ["Another folder", "Bring him over"]) {
      expect(button(name)).toHaveAttribute("aria-disabled", "true");
      fireEvent.click(button(name)!);
    }
    await settle();
    expect([store.findHim.mock.calls.length, store.bringHim.mock.calls.length]).toEqual([0, 0]);
  });

  it("says it is done, and keeps the focus on the page", () => {
    const { view, setBring, button } = mount(BRING.found);
    expect(view.queryByRole("progressbar")).toBeNull();
    button("Bring him over")!.focus();
    setBring(BRING.bringing);
    expect(document.activeElement).toBe(button("Bring him over"));
    setBring(BRING.brought);
    expect(view.getByText("He is brought over")).toBeInTheDocument();
    expect(button("Bring him over")).toBeNull();
    expect(document.activeElement).toBe(button("Choose the folder"));
  });

  it("says what went wrong on the row it went wrong on", async () => {
    const { store, setBring, button, alerts } = mount(BRING.notHis);
    const [find, bring] = ["Bring over what he knows", "Bring him over"];
    expect(alerts()).toEqual([[find, "He has kept nothing in that folder."]]);
    store.findHim.mockResolvedValueOnce("The window didn't open.");
    fireEvent.click(button("Choose the folder")!);
    await settle();
    expect(alerts()).toEqual([[find, "He has kept nothing in that folder."], [find, "The window didn't open."]]);
    setBring({ ...BRING.found, failed: "It couldn't be read." });
    fireEvent.click(button("Another folder")!);
    await settle();
    expect(alerts()).toEqual([[bring, "It couldn't be read."]]);
    store.bringHim.mockResolvedValueOnce("Press Restart above first.");
    fireEvent.click(button("Bring him over")!);
    await settle();
    expect(alerts()).toEqual([[bring, "It couldn't be read."], [bring, "Press Restart above first."]]);
  });
});
