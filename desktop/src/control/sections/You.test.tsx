import { describe, expect, it, vi } from "vitest";
import { fireEvent, render } from "@solidjs/testing-library";
import type { Choices, Failed, Place } from "../setup";
import { DONE, fakeSetup, PARIS, STATUS } from "../setupFake";
import { You } from "./You";

const settle = () => new Promise((r) => setTimeout(r, 0));
const TEXAS: Place = { name: "Paris, Texas, United States", latitude: 33.66, longitude: -95.56 };
const OSLO: Place = { name: "Oslo, Norway", latitude: 59.91, longitude: 10.75 };
const later = <T,>() => {
  let answer!: (v: T) => void;
  const promise = new Promise<T>((r) => (answer = r));
  return { promise, answer };
};

function mount(more: Partial<Choices> = {}) {
  const setup = fakeSetup({ status: { ...STATUS, choices: { ...STATUS.choices, ...more } } });
  const view = render(() => <You setup={setup.store} keyGoes="The next step takes it." />);
  const row = (title: string) => view.getByText(title, { selector: ".row-title" }).closest(".row") as HTMLElement;
  const alert = (title: string) => row(title).querySelector("[role=alert]")?.textContent ?? null;
  const button = (name: string) => view.getByRole("button", { name }) as HTMLButtonElement;
  const town = () => view.getByLabelText("The town his weather is for") as HTMLInputElement;
  const zone = () => view.getByRole("combobox", { name: "Time zone" }) as HTMLSelectElement;
  const found = () => [...view.container.querySelectorAll(".towns .row-title")].map((t) => t.textContent);
  const type = (value: string) => fireEvent.input(town(), { target: { value } });
  /** What was chosen is his: read back. */
  const now = (choices: Partial<Choices>) => setup.setStatus({ ...STATUS, choices: { ...STATUS.choices, ...more, ...choices } });
  return { view, ...setup, row, alert, button, town, zone, found, type, now };
}

describe("what he knows of his owner", () => {
  it("is there once the shell has said it", () => {
    const setup = fakeSetup({ status: null });
    const view = render(() => <You setup={setup.store} keyGoes="" />);
    expect(view.getByText("Reading them…")).toBeInTheDocument();
    expect(view.queryByRole("combobox")).toBeNull();
    setup.setUnread("His settings can't be read.");
    expect(view.getByRole("alert")).toHaveTextContent("His settings can't be read.");
    setup.setStatus(STATUS);
    expect(view.getByRole("combobox", { name: "Time zone" })).toBeInTheDocument();
    expect(view.queryByRole("alert")).toBeNull();
  });

  describe("his time zone", () => {
    const HERE = Intl.DateTimeFormat().resolvedOptions().timeZone;

    it("is this PC's until another is chosen", async () => {
      const { store, zone, now } = mount();
      expect(zone().value).toBe("");
      expect(zone().selectedOptions[0].textContent).toBe(`This PC's (${HERE})`);
      expect([...zone().options].filter((o) => o.value === "")).toHaveLength(1);
      fireEvent.change(zone(), { target: { value: "Europe/Paris" } });
      expect(store.choose.mock.calls).toEqual([[{ timeZone: "Europe/Paris" }]]);
      now({ timeZone: "Europe/Paris" });
      await settle();
      expect(zone().value).toBe("Europe/Paris");
      expect(zone().selectedOptions[0].textContent).toBe("Paris");
      fireEvent.change(zone(), { target: { value: "" } });
      expect(store.choose).toHaveBeenLastCalledWith({ timeZone: null });
    });

    it("shows the one picked while it is being kept, and his own if it isn't", async () => {
      const { store, zone, alert } = mount({ timeZone: "Europe/Paris" });
      const kept = later<string | null>();
      store.choose.mockReturnValueOnce(kept.promise);
      fireEvent.change(zone(), { target: { value: "Asia/Tokyo" } });
      await settle();
      expect(zone().value).toBe("Asia/Tokyo");
      kept.answer("His settings file couldn't be changed.");
      await settle();
      expect(zone().value).toBe("Europe/Paris");
      expect(alert("Time zone")).toBe("His settings file couldn't be changed.");
      expect(alert("His weather")).toBeNull();
      // Chosen again, and kept: the refusal is of before.
      fireEvent.change(zone(), { target: { value: "Asia/Tokyo" } });
      await settle();
      expect(alert("Time zone")).toBeNull();
    });

    it("keeps one that the list hasn't got, written into his settings by hand", () => {
      const { view, zone } = mount({ timeZone: "US/Central" });
      expect(Intl.supportedValuesOf("timeZone")).not.toContain("US/Central");
      expect(zone().value).toBe("US/Central");
      expect(view.getAllByRole("option", { name: "US/Central" })).toHaveLength(1);
    });
  });

  describe("his weather", () => {
    it("is nowhere until a town is found by its name, and said to be the one", async () => {
      const { view, store, row, button, town, found, type, now } = mount();
      town().focus();
      expect(row("His weather")).toHaveTextContent(/He shows none yet\..*Open-Meteo, a free weather service, is asked/);
      expect(button("Find")).toBeDisabled();
      type(" P ");
      expect(button("Find")).toBeDisabled();
      fireEvent.keyDown(town(), { key: "Enter" });
      expect(store.findPlace).not.toHaveBeenCalled();
      type(" Paris ");
      store.findPlace.mockResolvedValueOnce({ places: [PARIS, TEXAS] });
      fireEvent.click(button("Find"));
      expect(store.findPlace.mock.calls).toEqual([["Paris"]]);
      expect(row("His weather")).toHaveTextContent("Asking Open-Meteo where that is…");
      expect(button("Find")).toHaveAttribute("aria-busy", "true");
      await settle();
      expect(found()).toEqual([PARIS.name, TEXAS.name]);
      // To the towns, and to none of their buttons: an Enter too many on
      // Find would press it.
      expect(document.activeElement).toBe(view.getByRole("group", { name: "Which town is it?" }));
      expect(row("His weather")).toHaveTextContent(/add its state or country after a comma/);
      expect(store.choose).not.toHaveBeenCalled();
      store.choose.mockImplementationOnce(async () => (now({ place: TEXAS }), null));
      fireEvent.click(button(`This one: ${TEXAS.name}`));
      await settle();
      expect(store.choose.mock.calls).toEqual([[{ place: TEXAS }]]);
      expect(row("His weather")).toHaveTextContent(`For ${TEXAS.name}.`);
      expect(found()).toEqual([]);
      expect(document.activeElement).toBe(button("Change"));
    });

    it("is asked for by Enter, and once at a time", async () => {
      const { store, town, type, button } = mount();
      type("Paris");
      const said = later<{ places: Place[] }>();
      store.findPlace.mockReturnValueOnce(said.promise);
      fireEvent.keyDown(town(), { key: "a" });
      expect(store.findPlace).not.toHaveBeenCalled();
      fireEvent.keyDown(town(), { key: "Enter" });
      fireEvent.click(button("Find"));
      expect(store.findPlace).toHaveBeenCalledTimes(1);
      said.answer({ places: [PARIS] });
      await settle();
      fireEvent.click(button("Find"));
      expect(store.findPlace).toHaveBeenCalledTimes(2);
    });

    it("takes no answer for a name typed over since", async () => {
      const { store, found, type, button, row } = mount();
      type("Paris");
      const old = later<{ places: Place[] }>();
      store.findPlace.mockReturnValueOnce(old.promise);
      fireEvent.click(button("Find"));
      type("Oslo");
      expect(row("His weather")).not.toHaveTextContent("Asking");
      store.findPlace.mockResolvedValueOnce({ places: [OSLO] });
      fireEvent.click(button("Find"));
      await settle();
      old.answer({ places: [PARIS] });
      await settle();
      expect(found()).toEqual([OSLO.name]);
      // Typed over, the towns go too: none is of the name that shows.
      type("Os");
      expect(found()).toEqual([]);
    });

    it("says when none is found, and why when it can't be asked", async () => {
      const { store, type, button, alert, found } = mount();
      type("Nowhere at all");
      store.findPlace.mockResolvedValueOnce({ places: [] });
      fireEvent.click(button("Find"));
      await settle();
      expect(alert("His weather")).toMatch(/^No town by that name was found/);
      expect(button("Find")).not.toHaveAttribute("aria-busy");
      type("Paris");
      expect(alert("His weather")).toBeNull();
      const failed: Failed = { why: "no_places", say: "Open-Meteo can't be reached." };
      store.findPlace.mockResolvedValueOnce({ failed });
      fireEvent.click(button("Find"));
      await settle();
      expect(alert("His weather")).toBe("Open-Meteo can't be reached.");
      expect(found()).toEqual([]);
    });

    it("leaves the focus where it has gone meanwhile", async () => {
      const { store, zone, town, type, button, found, now, row } = mount();
      town().focus();
      type("Paris");
      const said = later<{ places: Place[] }>();
      store.findPlace.mockReturnValueOnce(said.promise);
      fireEvent.click(button("Find"));
      zone().focus();
      said.answer({ places: [PARIS] });
      await settle();
      expect(found()).toEqual([PARIS.name]);
      expect(document.activeElement).toBe(zone());
      const kept = later<string | null>();
      store.choose.mockReturnValueOnce(kept.promise);
      button(`This one: ${PARIS.name}`).focus();
      fireEvent.click(button(`This one: ${PARIS.name}`));
      zone().focus();
      now({ place: PARIS });
      kept.answer(null);
      await settle();
      expect(row("His weather")).toHaveTextContent(`For ${PARIS.name}.`);
      expect(document.activeElement).toBe(zone());
    });

    it("can be for another town, kept as it was, or none", async () => {
      const { view, store, row, button, town, type, now } = mount({ place: PARIS });
      expect(row("His weather")).toHaveTextContent(`For ${PARIS.name}.`);
      fireEvent.click(button("Change"));
      expect(document.activeElement).toBe(town());
      expect(row("His weather")).not.toHaveTextContent(/none yet/);
      type("Oslo");
      fireEvent.click(button("Keep it"));
      expect(document.activeElement).toBe(button("Change"));
      fireEvent.click(button("Change"));
      expect(town().value).toBe("");
      fireEvent.click(button("Keep it"));
      expect(store.choose).not.toHaveBeenCalled();
      store.choose.mockImplementationOnce(async () => (now({ place: null }), null));
      fireEvent.click(button("No weather"));
      await settle();
      expect(store.choose.mock.calls).toEqual([[{ place: null }]]);
      expect(view.queryByRole("button", { name: "Keep it" })).toBeNull();
      expect(document.activeElement).toBe(town());
    });

    it("keeps the towns found when one can't be kept", async () => {
      const { store, type, button, alert, found } = mount();
      type("Paris");
      store.findPlace.mockResolvedValueOnce({ places: [PARIS, TEXAS] });
      fireEvent.click(button("Find"));
      await settle();
      store.choose.mockResolvedValueOnce("His settings file couldn't be changed.");
      fireEvent.click(button(`This one: ${TEXAS.name}`));
      await settle();
      expect(alert("His weather")).toBe("His settings file couldn't be changed.");
      expect(found()).toEqual([PARIS.name, TEXAS.name]);
    });

    it("shows where it is when it has no name", () => {
      const { row } = mount({ place: { name: "", latitude: 35.85, longitude: -86.39 } });
      expect(row("His weather")).toHaveTextContent("For 35.85, -86.39.");
    });
  });

  it("chooses his units, and shows neither for a word he wouldn't start with", async () => {
    const { view, store, alert, setStatus } = mount();
    const unit = (name: string) => view.getByRole("radio", { name });
    expect(unit("°F, mph")).toHaveAttribute("aria-checked", "true");
    store.choose.mockResolvedValueOnce("No.");
    fireEvent.click(unit("°C, km/h"));
    expect(store.choose.mock.calls).toEqual([[{ unit: "celsius" }]]);
    await settle();
    expect(alert("Units")).toBe("No.");
    expect(unit("°F, mph")).toHaveAttribute("aria-checked", "true");
    setStatus(DONE);
    expect(unit("°C, km/h")).toHaveAttribute("aria-checked", "true");
    setStatus({ ...DONE, choices: { ...DONE.choices, unit: null } });
    for (const name of ["°F, mph", "°C, km/h"]) expect(unit(name)).toHaveAttribute("aria-checked", "false");
  });

  it("is told that they play Guild Wars 2, and says where the key goes", async () => {
    const { view, store, row, alert, setStatus } = mount();
    const plays = () => view.getByRole("switch", { name: "You play Guild Wars 2" });
    expect(row("You play Guild Wars 2")).toHaveTextContent(/with a key you make\. The next step takes it\./);
    expect(plays()).toHaveAttribute("aria-checked", "false");
    fireEvent.click(plays());
    expect(store.choose.mock.calls).toEqual([[{ gw2: true }]]);
    setStatus({ ...STATUS, choices: { ...STATUS.choices, gw2: true } });
    expect(plays()).toHaveAttribute("aria-checked", "true");
    store.choose.mockResolvedValueOnce("No.");
    fireEvent.click(plays());
    expect(store.choose).toHaveBeenLastCalledWith({ gw2: false });
    await settle();
    expect(alert("You play Guild Wars 2")).toBe("No.");
  });

  it("says one refusal at a time, on the row it is of", async () => {
    const { view, store, alert, zone } = mount();
    store.choose.mockResolvedValue("No.");
    fireEvent.change(zone(), { target: { value: "Asia/Tokyo" } });
    await settle();
    fireEvent.click(view.getByRole("radio", { name: "°C, km/h" }));
    await settle();
    expect([alert("Time zone"), alert("Units")]).toEqual([null, "No."]);
    // Typing a town is no answer to it.
    fireEvent.input(view.getByLabelText("The town his weather is for"), { target: { value: "Pa" } });
    expect(alert("Units")).toBe("No.");
  });

  it("asks nobody anything by itself", async () => {
    const asked = vi.fn();
    const { store } = mount({ place: PARIS });
    for (const f of [store.choose, store.findPlace, store.read, store.look]) f.mockImplementation(asked);
    await settle();
    expect(asked).not.toHaveBeenCalled();
  });
});
