/** The page's shape: a section's Advanced, closed until it is opened and
 * then left as it was (plan 22, R21); a row that says its own failures, and
 * its buttons, which say what they wait for (R23); and a question, which a
 * double-click on what asked it doesn't answer. */
import { fireEvent, render, waitFor } from "@solidjs/testing-library";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SECTIONS, type SectionId } from "./api";
import { GROUPS } from "./places";
import { createSignal } from "solid-js";
import { createFailures } from "./failures";
import { Act, Advanced, ADVANCED_KEY, Confirm, createRefusals, Failing, Goes, Row, Section } from "./layout";
import { NOW, press } from "./press";
import { waits } from "./waits";

const kept = (): unknown => JSON.parse(localStorage.getItem(ADVANCED_KEY) ?? "null");

function fold(id: SectionId = "brain") {
  const view = render(() => (
    <Advanced id={id}>
      <Row title="Who he is to it" />
    </Advanced>
  ));
  const details = view.container.querySelector("details")!;
  return { view, details, summary: details.querySelector("summary")! };
}

beforeEach(() => localStorage.clear());
afterEach(() => vi.restoreAllMocks());

describe("a section's Advanced", () => {
  it("is closed at first, named for its section, with its rows in it", () => {
    const { details, summary, view } = fold();
    expect(details.open).toBe(false);
    expect(summary).toHaveTextContent(/^Advanced$/);
    expect(summary).toHaveAccessibleName("Advanced, Brain");
    expect(view.getByText("Who he is to it").closest("details")).toBe(details);
  });

  it("is left as it was: open the next time, and closed again once closed", async () => {
    const first = fold();
    fireEvent.click(first.summary);
    await waitFor(() => expect(kept()).toEqual(["brain"]));
    first.view.unmount();
    const other = fold("model");
    expect(other.details.open, "each section's is its own").toBe(false);
    fireEvent.click(other.summary);
    await waitFor(() => expect(kept()).toEqual(["brain", "model"]));
    other.view.unmount();
    const again = fold();
    expect(again.details.open).toBe(true);
    // It says it opened as it is drawn, too: kept once all the same.
    await new Promise((r) => setTimeout(r, 0));
    expect((kept() as string[]).sort()).toEqual(["brain", "model"]);
    fireEvent.click(again.summary);
    await waitFor(() => expect(kept()).toEqual(["model"]));
    again.view.unmount();
    expect(fold().details.open).toBe(false);
  });

  it("opens all the same where nothing can be kept, or what was kept isn't a list", async () => {
    for (const not of ["{", "7", "null", '"brain"', '{"brain":true}']) {
      localStorage.setItem(ADVANCED_KEY, not);
      const { view, details } = fold();
      expect(details.open, not).toBe(false);
      view.unmount();
    }
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("no storage");
    });
    const set = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("no storage");
    });
    const { details, summary } = fold();
    expect(details.open).toBe(false);
    fireEvent.click(summary);
    await waitFor(() => expect(set).toHaveBeenCalled());
    expect(details.open).toBe(true);
  });
});

describe("a row's button", () => {
  function row(more: { label?: string; desc?: string; alert?: string } = {}) {
    const [can, setCan] = createSignal<boolean | undefined>(undefined);
    const press = vi.fn();
    const view = render(() => (
      <Row title="His panel" desc={more.desc ?? "Once he's running."} alert={more.alert}>
        <Act class="btn" can={can()} aria-label={more.label} onClick={press}>
          Open
        </Act>
      </Row>
    ));
    return { view, press, setCan, button: view.getByRole("button") };
  }

  it("is read out with its row's title, and with what it waits for while it does", () => {
    const { button, press, setCan } = row();
    expect(button).toHaveAccessibleName("Open");
    expect(button).toHaveAccessibleDescription("His panel");
    expect(waits(button)).toBe(false);
    fireEvent.click(button);
    expect(press).toHaveBeenCalledTimes(1);
    setCan(false);
    expect(waits(button)).toBe(true);
    expect(button).toHaveAccessibleDescription("His panel Once he's running.");
    // Still there for the focus, and a press does nothing.
    button.focus();
    expect(document.activeElement).toBe(button);
    fireEvent.click(button);
    expect(press).toHaveBeenCalledTimes(1);
    setCan(true);
    expect(waits(button)).toBe(false);
    fireEvent.click(button);
    expect(press).toHaveBeenCalledTimes(2);
  });

  it("with words of its own for it all, is described only by what it waits for", () => {
    const { button, setCan } = row({ label: "Open his panel", alert: "He isn't running." });
    expect(button).not.toHaveAttribute("aria-describedby");
    setCan(false);
    expect(button).toHaveAccessibleDescription("He isn't running.");
  });

  it("is described by its own title, where that says what it waits for", () => {
    const view = render(() => (
      <Row title="Ask Fritz" desc="Opens the prompt.">
        <Act can={false} aria-label="Default" title="It has its default already" onClick={() => {}}>
          Default
        </Act>
      </Row>
    ));
    expect(view.getByRole("button")).toHaveAccessibleDescription("It has its default already");
  });

  it("points at no line where its row has none", () => {
    const view = render(() => (
      <Row title="His brain is stopping…">
        <Act can={false} onClick={() => {}}>Restart</Act>
      </Row>
    ));
    const ids = view.getByRole("button").getAttribute("aria-describedby")!.split(" ");
    expect(ids.map((id) => document.getElementById(id)?.textContent)).toEqual(["His brain is stopping…"]);
  });

  it("off any row, is described by nothing", () => {
    const view = render(() => <Act can={false} onClick={() => {}}>Closer</Act>);
    expect(view.getByRole("button")).not.toHaveAttribute("aria-describedby");
    expect(view.getByRole("button")).toHaveAttribute("type", "button");
  });
});

describe("a question", () => {
  function asked() {
    vi.spyOn(performance, "now").mockReturnValue(NOW);
    const did = { keep: vi.fn(), act: vi.fn(), also: vi.fn() };
    const view = render(() => (
      <Confirm title="Forget it?" desc="It is gone." keep="Keep it" act="Forget" also="Forget all" danger onKeep={did.keep} onAct={did.act} onAlso={did.also} />
    ));
    const button = (name: string) => view.getByRole("button", { name });
    return { did, button };
  }

  it("isn't answered by the double-click that asked it, however slow or unsteady", () => {
    const { did, button } = asked();
    for (const act of ["Forget", "Forget all"]) {
      press(button(act), 2, 40);
      press(button(act), 3, 300);
      press(button(act), 2, 800);
      // The hand moved between the two: the browser counts one click, and one.
      press(button(act), 1, 40);
      // Pressed before the question was drawn, on a busy PC.
      press(button(act), 1, -20);
    }
    expect(did.act).not.toHaveBeenCalled();
    expect(did.also).not.toHaveBeenCalled();
    expect(did.keep).not.toHaveBeenCalled();
  });

  it("is answered by a click of its own, and by a key at any time", () => {
    const { did, button } = asked();
    press(button("Forget"), 1, 500);
    expect(did.act).toHaveBeenCalledTimes(1);
    press(button("Forget"), 0, 10);
    expect(did.act).toHaveBeenCalledTimes(2);
    press(button("Forget all"), 1, 500);
    press(button("Forget all"), 0, 10);
    expect(did.also).toHaveBeenCalledTimes(2);
    press(button("Keep it"), 2, 40);
    expect(did.keep, "the way back loses nothing").toHaveBeenCalledTimes(1);
  });
});

describe("a row's failure", () => {
  it("is said under its line, and as an alert, until it is tried again", () => {
    const failures = createFailures();
    const [there, setThere] = createSignal(true);
    const view = render(() => (
      <Failing.Provider value={failures}>
        {there() ? <Row title="Fritz's logs" desc="What he noted." act="logs" /> : null}
        <Row title="Another" desc="Of its own." act="other" />
      </Failing.Provider>
    ));
    expect(view.queryByRole("alert")).toBeNull();
    failures.fail("logs", "Couldn't open the logs: no.");
    expect(view.getByRole("alert").closest(".row")).toHaveTextContent(/^Fritz's logsWhat he noted\.Couldn't open the logs: no\.$/);
    expect(failures.elsewhere()).toBeNull();
    failures.clear("logs");
    expect(view.queryByRole("alert")).toBeNull();
    // Off the page, its failures are the window's to say.
    setThere(false);
    failures.fail("logs", "Couldn't open the logs: no.");
    expect(failures.elsewhere()?.act).toBe("logs");
    setThere(true);
    expect(failures.elsewhere()).toBeNull();
    expect(view.getByRole("alert").closest(".row")).toHaveTextContent(/^Fritz's logs/);
  });

  it("kept by its section, is said under its line, each on its own, until the window is closed", () => {
    const failures = createFailures();
    let refused!: ReturnType<typeof createRefusals<"file" | "panel">>;
    const Section = () => {
      refused = createRefusals<"file" | "panel">();
      return (
        <>
          <Row title="His file" desc="His .env." failed={refused.said("file")} />
          <Row title="His panel" desc="Once he's running." failed={refused.said("panel")}>
            <Act can={false} onClick={() => {}}>Open</Act>
          </Row>
        </>
      );
    };
    const view = render(() => (
      <Failing.Provider value={failures}>
        <Section />
      </Failing.Provider>
    ));
    const said = () => view.queryAllByRole("alert").map((a) => a.closest(".row")!.textContent);
    refused.say("file", "No.");
    refused.say("panel", "Not now.");
    expect(said()).toEqual(["His fileHis .env.No.", "His panelOnce he's running.Not now.Open"]);
    // What its button waits for is still what is read out with it.
    expect(view.getByRole("button")).toHaveAccessibleDescription("His panel Once he's running.");
    refused.say("file", null);
    expect(said()).toHaveLength(1);
    failures.clearAll();
    expect(said()).toEqual([]);
    refused.say("file", "No.");
    failures.clearAll();
    expect(said(), "each time it is closed").toEqual([]);
  });

  it("is a note of his: the plain sentence first, then why, and its ways to go (plan 28, F21)", () => {
    const go = vi.fn();
    const view = render(() => (
      <Goes.Provider value={go}>
        <Row title="Clicks on him" alert="This stopped working. Settings › Diagnostics has more." />
      </Goes.Provider>
    ));
    const note = view.getByRole("alert");
    expect(note).toHaveClass("note");
    expect(note.textContent, "every word of it, in its order").toBe("This stopped working. Settings › Diagnostics has more.");
    expect(note.querySelector("b")!.textContent).toBe("This stopped working.");
    expect(note.querySelector(".note-why")!.textContent).toBe("Settings › Diagnostics has more.");
    fireEvent.click(view.getByRole("button", { name: "Settings › Diagnostics" }));
    expect(go).toHaveBeenCalledWith("diagnostics");
    // In the plain sentence too.
    const other = render(() => (
      <Goes.Provider value={go}>
        <Row title="Clicks on him" alert="Settings › Voice can't be reached. Try again." />
      </Goes.Provider>
    ));
    fireEvent.click(other.getByRole("button", { name: "Settings › Voice" }));
    expect(go).toHaveBeenLastCalledWith("voice");
  });

  it("stands beside what is wrong with the row itself", () => {
    const failures = createFailures();
    const view = render(() => (
      <Failing.Provider value={failures}>
        <Row title="Clicks on him" desc="Yes." alert="This stopped working." act="clicks" />
      </Failing.Provider>
    ));
    failures.fail("clicks", "Couldn't change it.");
    expect(view.getAllByRole("alert").map((a) => a.textContent)).toEqual(["This stopped working.", "Couldn't change it."]);
  });
});

/** Plan 28, F21. */
describe("a group of the sections", () => {
  it("begins with a hairline and its sigil, for the eye alone", () => {
    const sigils = SECTIONS.map((id) => {
      const view = render(() => <Section id={id} line="" desc="">{null}</Section>);
      const rule = view.container.querySelector<HTMLElement>("section > .group-rule");
      const drawn = rule?.innerHTML ?? null;
      expect(rule === null || rule.getAttribute("aria-hidden") === "true").toBe(true);
      expect(rule === null || view.container.querySelector("section")!.firstElementChild === rule).toBe(true);
      expect(view.container.querySelector("h2")).not.toBeNull();
      view.unmount();
      return drawn;
    });
    expect(SECTIONS.filter((_, i) => sigils[i] !== null)).toEqual(GROUPS.map((g) => g.sections[0]));
    const each = sigils.filter((s) => s !== null);
    expect(each.every((s) => s.includes("<svg")), "Him with his own mark").toBe(true);
    expect(new Set(each.map((s) => s.replace(/(id|url)[^ >]*/g, ""))).size).toBe(GROUPS.length);
  });
});
