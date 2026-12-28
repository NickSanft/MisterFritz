/** The list of Settings' sections, going to them, and the links among their
 * rows (plan 22, R10). jsdom has no layout, so where things are is told. */
import { cleanup, fireEvent, render, within } from "@solidjs/testing-library";
import { createSignal } from "solid-js";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SECTIONS, type SectionId } from "./api";
import { Goes, Linked, Row, Section } from "./layout";
import { GROUPS, NAMED, ONLY_HIS } from "./places";
import { createGoing, Rail, Sections, type Going } from "./Rail";

let came: string[];
const before = Element.prototype.scrollIntoView;
beforeEach(() => {
  came = [];
  Element.prototype.scrollIntoView = function (this: Element, how?: unknown) {
    came.push(this.id);
    expect(how).toEqual({ block: "start" });
  };
});
afterEach(() => {
  cleanup();
  Element.prototype.scrollIntoView = before;
});

/** As far as the page scrolls: About, the last and shorter, stops 300 px
 * down, and has been read since it was at 450. */
const END = 400 * (SECTIONS.length - 1) - 300;

/** Every section, 400 px each, in a view of 600; `without` some places. */
function page(without: string[] = []) {
  let going!: Going;
  const view = render(() => {
    going = createGoing();
    return (
      <Sections going={going} sections={SECTIONS.filter((s) => !without.includes(s))}>
        {SECTIONS.filter((s) => !without.includes(s)).map((s) => (
          <Section id={s} line={`${s}'s line`} desc="More.">
            {s === "about" && !without.includes("about-updates") ? <Row id="about-updates" title="Newer versions" /> : null}
          </Section>
        ))}
      </Sections>
    );
  });
  const main = view.container.querySelector("main")!;
  Object.defineProperty(main, "clientHeight", { value: 600, configurable: true });
  Object.defineProperty(main, "scrollHeight", { value: END + 600 });
  main.getBoundingClientRect = () => ({ top: 44 }) as DOMRect;
  SECTIONS.forEach((s, i) => {
    const section = view.container.querySelector(`section#${s}`);
    if (section) section.getBoundingClientRect = () => ({ top: 44 + i * 400 - main.scrollTop }) as DOMRect;
  });
  const scrollTo = (top: number) => {
    main.scrollTop = top;
    fireEvent.scroll(main);
  };
  const marked = () => [...view.container.querySelectorAll("nav [aria-current]")].map((b) => b.textContent);
  return { view, main, going, scrollTo, marked };
}

describe("Settings' list of sections", () => {
  it("lists each by its plain name in its group, and goes to the one pressed", () => {
    const go = vi.fn();
    const [at, setAt] = createSignal<SectionId>("fritz");
    const [sections, setSections] = createSignal<readonly SectionId[]>(SECTIONS);
    const view = render(() => <Rail sections={sections()} at={at()} go={go} />);
    const nav = view.getByRole("navigation", { name: "Settings' sections" });
    for (const g of GROUPS) {
      const list = within(nav).getByRole("list", { name: g.name });
      expect(within(list).getAllByRole("button").map((b) => b.textContent)).toEqual(g.sections.map((s) => NAMED[s].name));
    }
    // A narrow window shows the sigil alone: its name is the tooltip.
    for (const b of within(nav).getAllByRole("button")) expect(b).toHaveAttribute("title", b.textContent!);
    fireEvent.click(within(nav).getByRole("button", { name: "Documents & data" }));
    expect(go.mock.calls).toEqual([["data"]]);
    expect(within(nav).getByRole("button", { name: "Fritz" })).toHaveAttribute("aria-current", "true");
    setAt("voice");
    expect(within(nav).getAllByRole("button").filter((b) => b.hasAttribute("aria-current")).map((b) => b.textContent)).toEqual(["Voice"]);
    // Only the ones on the page: a brain of the owner's own has one fewer.
    const voice = within(nav).getByRole("button", { name: "Voice" });
    setSections(SECTIONS.filter((s) => !ONLY_HIS.includes(s)));
    expect(within(nav).getAllByRole("button").map((b) => b.textContent)).toEqual(
      ["Fritz", "Hotkeys", "Voice", "Model", "Brain", "About you", "Appearance", "Layout", "Discord", "Google", "Plex", "Diagnostics", "About"]);
    expect(within(nav).getByRole("button", { name: "Voice" }), "the rest are left as they were").toBe(voice);
  });

  it("heads each section with the name the list gives it, his line under it", () => {
    const { view } = page();
    expect(view.getAllByRole("heading", { level: 2 }).map((h) => h.textContent)).toEqual(SECTIONS.map((s) => NAMED[s].name));
    const brain = view.container.querySelector("section#brain")!;
    expect(brain.querySelector("h2 + .section-line")).toHaveTextContent("brain's line");
    expect(brain.querySelector("svg.section-sigil")).not.toBeNull();
  });

  it("goes to a section, its heading taking the focus", () => {
    const { view, marked } = page();
    expect(marked()).toEqual(["Fritz"]);
    const focus = vi.spyOn(HTMLElement.prototype, "focus");
    fireEvent.click(view.getByRole("button", { name: "Layout" }));
    expect(came).toEqual(["layout"]);
    // The focus scrolls nothing itself: the jump has said where.
    expect(focus.mock.calls).toEqual([[{ preventScroll: true }]]);
    focus.mockRestore();
    expect(document.activeElement).toBe(view.getByRole("heading", { name: "Layout" }));
    expect(marked()).toEqual(["Layout"]);
  });

  it("goes to a place in one, by its row's title, or to the section without it, or to Brain without that", () => {
    const here = page();
    here.going.go("about-updates");
    expect(document.activeElement).toBe(here.view.getByText("Newer versions"));
    expect(here.marked()).toEqual(["About"]);
    expect(came).toEqual(["about-updates"]);
    here.view.unmount();
    came = [];
    const elsewhere = page(["about-updates", ...ONLY_HIS]);
    elsewhere.going.go("about-updates");
    expect(came).toEqual(["about"]);
    expect(document.activeElement).toBe(elsewhere.view.getByRole("heading", { name: "About" }));
    // What only the brain Fritz runs has: where that is chosen.
    for (const s of ONLY_HIS) {
      came = [];
      elsewhere.going.go("fritz");
      elsewhere.going.go(s);
      expect(came).toEqual(["fritz", "brain"]);
      expect(document.activeElement).toBe(elsewhere.view.getByRole("heading", { name: "Brain" }));
      expect(elsewhere.marked()).toEqual(["Brain"]);
    }
  });

  it("marks the one being read as the page scrolls", () => {
    const { view, main, scrollTo, marked } = page();
    scrollTo(199);
    expect(marked(), "Hotkeys is at 201 of 600").toEqual(["Fritz"]);
    scrollTo(200);
    expect(marked()).toEqual(["Hotkeys"]);
    scrollTo(1650);
    expect(marked()).toEqual(["Brain"]);
    scrollTo(END - 151);
    expect(marked(), "About is at 451, and the line at 449").toEqual(["Diagnostics"]);
    scrollTo(END - 150);
    expect(marked()).toEqual(["About"]);
    scrollTo(END);
    expect(marked(), "at the end").toEqual(["About"]);
    scrollTo(0);
    expect(marked()).toEqual(["Fritz"]);
    // A taller window has the next one in its upper third.
    Object.defineProperty(main, "clientHeight", { value: 1300, configurable: true });
    fireEvent(window, new Event("resize"));
    expect(marked()).toEqual(["Hotkeys"]);
    view.unmount();
    // One that isn't there is never the one read.
    const less = page(["google"]);
    less.scrollTo(1);
    expect(less.marked()).toEqual(["Fritz"]);
  });

  it("keeps the one gone to marked until the owner scrolls", () => {
    const { view, main, scrollTo, marked } = page();
    // Near the end, it can't come to the top: the page stops short.
    Element.prototype.scrollIntoView = () => {
      main.scrollTop = END;
    };
    fireEvent.click(view.getByRole("button", { name: "Diagnostics" }));
    fireEvent.scroll(main);
    expect(marked()).toEqual(["Diagnostics"]);
    scrollTo(END - 500);
    expect(marked()).toEqual(["Plex"]);
    scrollTo(END);
    expect(marked(), "theirs now, wherever it was left").toEqual(["About"]);
  });
});

describe("the links among his words", () => {
  const LINE = "He has no voice: fetch it in Settings › Voice, then try.";

  it("goes where a line says, and says every word of it", () => {
    const go = vi.fn();
    const view = render(() => (
      <Goes.Provider value={go}>
        <Row title="His voice" desc={LINE} />
        <Row title="It failed" desc="No." alert="Turn it on in Settings › Appearance." />
      </Goes.Provider>
    ));
    expect(view.container.querySelector(".row-desc")).toHaveTextContent(LINE);
    fireEvent.click(view.getByRole("button", { name: "Settings › Voice" }));
    fireEvent.click(within(view.getByRole("alert")).getByRole("button", { name: "Settings › Appearance" }));
    expect(go.mock.calls).toEqual([["voice"], ["appearance"]]);
  });

  it("is only words where there is no way to go, as in the first run", () => {
    const view = render(() => <Row title="His voice" desc={LINE} />);
    expect(view.getByText(LINE)).toBeInTheDocument();
    expect(view.queryByRole("button")).toBeNull();
  });

  it("keeps the focus on a link while the same words are said again, and follows new ones", () => {
    const [said, setSaid] = createSignal({ text: LINE });
    const view = render(() => (
      <Goes.Provider value={() => {}}>
        <Linked text={said().text} />
      </Goes.Provider>
    ));
    const link = view.getByRole("button");
    link.focus();
    setSaid({ text: LINE });
    expect(document.activeElement).toBe(link);
    setSaid({ text: "Settings › Google." });
    expect(view.getByRole("button")).toHaveTextContent("Settings › Google");
    expect(view.container).toHaveTextContent(/^Settings › Google\.$/);
  });
});
