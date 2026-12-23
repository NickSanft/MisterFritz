/**
 * What he said (R3): its list, its keys and its buttons.
 */
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render } from "@solidjs/testing-library";
import { createSignal } from "solid-js";
import fixture from "../avatar/wire.fixture.json";
import { merged, type Entry } from "./api";
import { COPIED_MS, Said } from "./Said";
import { EMPTY, TITLE, timeOf } from "./view";

const sample = fixture.saidSample as unknown as Entry;
const entry = (n: number, more: Partial<Entry> = {}): Entry => ({ ...sample, n, ...more });

function mount(first: Entry[] = [entry(1)], copyOk = true) {
  const [entries, setEntries] = createSignal<readonly Entry[]>(first);
  const close = vi.fn();
  const copy = vi.fn(async () => {
    if (!copyOk) throw new Error("no clipboard");
  });
  const open = vi.fn();
  const r = render(() => <Said entries={entries} close={close} copy={copy} open={open} />);
  return { ...r, entries, setEntries, close, copy, open };
}

describe("What he said", () => {
  it("is a log of what he said, oldest first, read as it comes", () => {
    const s = mount([entry(1, { reply: "First, sir." }), entry(2, { asked: null, reply: "Second, sir." })]);
    expect(s.getByRole("heading", { level: 1 })).toHaveTextContent(TITLE);
    const log = s.getByRole("log", { name: TITLE });
    expect(log).toHaveAttribute("aria-live", "polite");
    const items = s.getAllByRole("listitem");
    expect(items.map((i) => i.querySelector(".said-reply")?.textContent)).toEqual(["First, sir.", "Second, sir."]);
    expect(items[0]!.querySelector(".said-asked")).toHaveTextContent(sample.asked!);
    expect(items[1]!.querySelector(".said-asked")).toBeNull();
    expect(items[0]!.querySelector("time")).toHaveTextContent(timeOf(sample.at));
    s.setEntries([...s.entries(), entry(3, { reply: "Third, sir." })]);
    expect(s.getAllByRole("listitem")).toHaveLength(3);
  });

  it("says so when there is nothing yet, its live list there for the first to come to", () => {
    const s = mount([]);
    const log = s.getByRole("log");
    expect(log).toBeEmptyDOMElement();
    expect(s.getByText(EMPTY)).toBeInTheDocument();
    s.setEntries([entry(1)]);
    expect(s.getByRole("log")).toBe(log);
    expect(s.getAllByRole("listitem")).toHaveLength(1);
    expect(s.queryByText(EMPTY)).toBeNull();
  });

  it("marks one cut off, names a reminder, and shows an apology and what his tools did", () => {
    const s = mount([
      entry(1, { cut: true, apology: "Forgive me, sir: I lost my connection." }),
      entry(2, { kind: "reminder", asked: null, reply: "Stretch, sir.", notices: [] }),
    ]);
    const [cut, reminder] = s.getAllByRole("listitem");
    expect(cut).toHaveClass("is-cut");
    expect(cut!.querySelector(".said-cut")).toHaveTextContent("Cut off");
    expect(cut!.querySelector(".said-apology")).toHaveTextContent("Forgive me, sir: I lost my connection.");
    expect(cut!.querySelector(".said-aside")).toHaveTextContent("Looking at your calendar");
    expect(reminder!.querySelector(".said-kind")).toHaveTextContent("Reminder");
    expect(reminder!.querySelector(".said-cut")).toBeNull();
    expect(reminder!.querySelector(".said-aside")).toBeNull();
  });

  it("closes with Close or Esc, once a press", () => {
    const s = mount();
    fireEvent.click(s.getByRole("button", { name: "Close" }));
    expect(s.close).toHaveBeenCalledTimes(1);
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(s.close).toHaveBeenCalledTimes(2);
    fireEvent.keyDown(document.body, { key: "Escape", repeat: true });
    fireEvent.keyDown(document.body, { key: "Enter" });
    expect(s.close).toHaveBeenCalledTimes(2);
    s.unmount();
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(s.close).toHaveBeenCalledTimes(2);
  });

  it("copies one entry as text, and says so for a moment", async () => {
    vi.useFakeTimers();
    try {
      const s = mount([entry(1), entry(2, { reply: "Other", at: sample.at + 3_600_000 })]);
      const button = s.getByRole("button", { name: `Copy, ${timeOf(sample.at)}` }) as HTMLButtonElement;
      expect(s.getAllByRole("button", { name: /^Copy, / })).toHaveLength(2);
      fireEvent.click(button);
      expect(s.copy).toHaveBeenCalledWith("You: What's on today?\nFritz: Two things, sir: the dentist at 3, and the forecast (https://example.com/rain) says rain.");
      await vi.waitFor(() => expect(button).toHaveTextContent("Copied"));
      expect(s.getAllByRole("listitem")[1]!.querySelector(".said-copy")).toHaveTextContent("Copy");
      vi.advanceTimersByTime(COPIED_MS);
      expect(button).toHaveTextContent("Copy");
    } finally {
      vi.useRealTimers();
    }
  });

  it("says nothing was copied when the clipboard refuses", async () => {
    const s = mount([entry(1)], false);
    const button = s.getAllByRole("button", { name: /^Copy/ })[0]!;
    fireEvent.click(button);
    await Promise.resolve();
    await Promise.resolve();
    expect(button).toHaveTextContent("Copy");
  });

  it("draws no row again for an entry it holds", () => {
    const s = mount([entry(1), entry(2)]);
    const first = s.getAllByRole("listitem")[0];
    // Asked again on focus: the same entries come back as new objects.
    s.setEntries(merged(s.entries(), [entry(1), entry(2), entry(3)]));
    const rows = s.getAllByRole("listitem");
    expect(rows).toHaveLength(3);
    expect(rows[0]).toBe(first);
  });

  it("follows what comes while at the end, stays put while reading back, and opens again at the end", () => {
    const s = mount([entry(1), entry(2)]);
    const log = s.getByRole("log");
    let height = 500;
    Object.defineProperty(log, "scrollHeight", { get: () => height, configurable: true });
    Object.defineProperty(log, "clientHeight", { value: 100, configurable: true });
    s.setEntries([...s.entries(), entry(3)]);
    expect(log.scrollTop).toBe(500);
    // Read back up: what comes doesn't move it.
    log.scrollTop = 0;
    fireEvent.scroll(log);
    height = 600;
    s.setEntries([...s.entries(), entry(4)]);
    expect(log.scrollTop).toBe(0);
    // Closed (Esc or Close) and opened again: at the end, following.
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(log.scrollTop).toBe(600);
    log.scrollTop = 0;
    height = 700;
    s.setEntries([...s.entries(), entry(5)]);
    expect(log.scrollTop).toBe(700);
    expect(s.close).toHaveBeenCalledTimes(1);
  });

  it("shows each web link as its address, and a click asks the shell to open it", () => {
    const s = mount([entry(1, { asked: "is https://asked.example up?", apology: "See https://sorry.example.", notices: ["Reading https://notice.example/n"] })]);
    const links = s.getAllByRole("link");
    expect(links.map((a) => a.textContent)).toEqual(["https://asked.example", "https://example.com/rain", "https://sorry.example", "https://notice.example/n"]);
    expect(links[1]).toHaveAttribute("href", "https://example.com/rain");
    expect(s.getAllByRole("listitem")[0]!.querySelector(".said-reply")).toHaveTextContent(`${"Two things, sir: the dentist at 3, and the forecast (https://example.com/rain) says rain."}`);
    const click = new MouseEvent("click", { bubbles: true, cancelable: true });
    links[1]!.dispatchEvent(click);
    expect(click.defaultPrevented).toBe(true);
    expect(s.open).toHaveBeenCalledExactlyOnceWith("https://example.com/rain");
    // Enter on a link is its click.
    fireEvent.click(links[0]!);
    expect(s.open).toHaveBeenLastCalledWith("https://asked.example");
  });

  it("is dragged by its header", () => {
    const s = mount();
    expect(s.container.querySelector("header")).toHaveAttribute("data-tauri-drag-region");
    expect(s.getByRole("heading", { level: 1 })).toHaveAttribute("data-tauri-drag-region");
  });
});
