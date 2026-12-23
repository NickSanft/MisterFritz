/** A secret's field (plan 22, R35): dots, with an eye while there is
 * something to see, and dots again once it is taken or the window closed. */
import { fireEvent, render } from "@solidjs/testing-library";
import { createSignal } from "solid-js";
import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";
import { hideSecrets, Secret, SHOW_IT } from "./Secret";

function mount(first = "", more: { maxLength?: number; class?: string } = {}) {
  const [value, setValue] = createSignal(first);
  const [disabled, setDisabled] = createSignal(false);
  const enter = vi.fn();
  let given: HTMLInputElement | undefined;
  const view = render(() => (
    <Secret ref={(el) => (given = el)} label="Your key" value={value()} set={setValue} enter={enter} placeholder="Paste it" disabled={disabled()} {...more} />
  ));
  const field = () => view.getByLabelText("Your key") as HTMLInputElement;
  const eye = () => view.queryByRole("button", { name: SHOW_IT }) as HTMLButtonElement | null;
  return { view, value, setValue, setDisabled, enter, field, eye, given: () => given };
}

describe("a secret's field", () => {
  it("is dots, with no eye until there is something to see", () => {
    const { field, eye, value, given } = mount("", { maxLength: 72, class: "gw2-key" });
    expect(field().type).toBe("password");
    expect(eye()).toBeNull();
    expect([field().placeholder, field().maxLength, field().autocomplete, field().getAttribute("spellcheck")]).toEqual(["Paste it", 72, "off", "false"]);
    expect(field()).toHaveClass("field", "mono", "gw2-key");
    expect(given()).toBe(field());
    fireEvent.input(field(), { target: { value: "s3cret" } });
    expect(value()).toBe("s3cret");
    expect(field().type).toBe("password");
    expect(eye()).not.toBeNull();
  });

  it("shows what is in it, and hides it again, leaving the focus where it is", () => {
    const { field, eye } = mount("s3cret");
    const it = field();
    it.focus();
    expect(eye()).toHaveAttribute("aria-pressed", "false");
    expect(eye()).toHaveAttribute("aria-controls", it.id);
    expect(eye()!.title).toBe("Show it");
    // Not taken: the press would have moved the focus to the eye.
    expect(fireEvent.mouseDown(eye()!)).toBe(false);
    fireEvent.click(eye()!);
    expect([field().type, field().value]).toEqual(["text", "s3cret"]);
    expect(field(), "the same field, its caret where it was").toBe(it);
    expect(eye()).toHaveAttribute("aria-pressed", "true");
    expect(eye()!.title).toBe("Hide it");
    expect(eye()!.querySelectorAll("path")).toHaveLength(2);
    fireEvent.click(eye()!);
    expect(field().type).toBe("password");
    expect(eye()!.querySelectorAll("path")).toHaveLength(1);
  });

  it("is dots again for the next, once emptied, or while it can't be typed in", () => {
    const { field, eye, setValue, setDisabled } = mount("s3cret");
    fireEvent.click(eye()!);
    setValue("");
    expect([field().type, eye()]).toEqual(["password", null]);
    setValue("another");
    expect(field().type).toBe("password");
    fireEvent.click(eye()!);
    setDisabled(true);
    expect([field().type, eye()]).toEqual(["password", null]);
  });

  it("is dots again as Settings is closed, every one of them", () => {
    const [a, b] = [mount("one"), mount("two")];
    const both = [a, b].map((m) => m.view.container.querySelector("input")!);
    for (const m of [a, b]) fireEvent.click(m.view.container.querySelector("button")!);
    expect(both.map((f) => f.type)).toEqual(["text", "text"]);
    hideSecrets();
    expect(both.map((f) => f.type)).toEqual(["password", "password"]);
    expect(both.map((f) => f.value)).toEqual(["one", "two"]);
    a.view.unmount();
    expect(hideSecrets).not.toThrow();
  });

  it("Enter gives it, and no other key does", () => {
    const { field, enter } = mount("s3cret");
    fireEvent.keyDown(field(), { key: "a" });
    expect(enter).not.toHaveBeenCalled();
    expect(fireEvent.keyDown(field(), { key: "Enter" })).toBe(false);
    expect(enter).toHaveBeenCalledOnce();
  });

  /** One field would else be left without its eye, or show what it holds. */
  it("is how Settings asks for every secret", () => {
    for (const [file, label] of [
      ["Brain", "His brain's access code"],
      ["Discord", "His bot's token"],
      ["Gw2", "Your Guild Wars 2 API key"],
      ["Google", "Your Google client's secret"],
    ]) {
      const src = readFileSync(`src/control/sections/${file}.tsx`, "utf8");
      expect(src, file).not.toContain('type="password"');
      const at = src.indexOf("<Secret");
      expect(src.slice(at, src.indexOf("/>", at)), file).toContain(`label="${label}"`);
    }
  });
});
