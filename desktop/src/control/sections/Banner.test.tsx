/** His banner on Discord, from Settings: seen before it goes up, and up only once that is said. */
import { describe, expect, it, vi } from "vitest";
import { createSignal } from "solid-js";
import { fireEvent, render } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import type { LinkStatus } from "../../shared/companion";
import type { BannerAction } from "../../shared/protocol";
import type { BannerAnswer } from "../api";
import { createFailures } from "../failures";
import { Failing } from "../layout";
import { Banner } from "./Banner";

const settle = () => new Promise((r) => setTimeout(r, 0));
const link = (name: "online" | "offline") => fixture.companionStatusSamples[name] as LinkStatus;
const PNG = "iVBORw0KGgo=";
const DOWN: BannerAnswer = { text: "Tonight it would show the full moon.", up: false, picture: PNG };
const UP: BannerAnswer = { text: "It is up, with the full moon.", up: true, picture: PNG };

function mount(answers: Partial<Record<BannerAction, BannerAnswer | string>> = {}, at: "online" | "offline" = "online") {
  const [now, setLink] = createSignal<LinkStatus | null>(link(at));
  const failures = createFailures();
  const ask = vi.fn(async (action: BannerAction) => {
    const a = answers[action] ?? (action === "put_up" ? UP : DOWN);
    if (typeof a === "string") throw a;
    return a;
  });
  const view = render(() => (
    <Failing.Provider value={failures}>
      <Banner link={now()} ask={ask} />
    </Failing.Provider>
  ));
  const press = async (name: string) => {
    fireEvent.click(view.getByRole("button", { name }));
    await settle();
  };
  const picture = () => view.container.querySelector("img");
  return { view, ask, answers, setLink, failures, press, picture };
}

describe("his banner", () => {
  it("is asked about once the owner wants to see it, and shown", async () => {
    const { view, ask, press, picture } = mount();
    await settle();
    expect(ask).not.toHaveBeenCalled();
    expect(picture()).toBeNull();
    await press("See it");
    expect(ask.mock.calls).toEqual([["status"]]);
    expect(view.getByText(DOWN.text)).toBeInTheDocument();
    expect(picture()).toHaveAttribute("src", `data:image/png;base64,${PNG}`);
    expect(picture()).toHaveAccessibleName(/moon/);
  });

  it("goes up only once that is said, and comes down again", async () => {
    const { view, ask, press, picture } = mount();
    await press("See it");
    await press("Put it up");
    expect(ask, "it is asked about first").toHaveBeenCalledTimes(1);
    expect(view.getByRole("group", { name: "Put it up on Discord?" })).toHaveAccessibleDescription(/Whoever opens his profile there sees it\..*keeps a copy and puts it back/);
    expect(picture(), "he is still shown").not.toBeNull();
    expect(view.getByRole("button", { name: "Not now" })).toHaveFocus();
    await press("Not now");
    expect(view.getByRole("button", { name: "Put it up" })).toHaveFocus();
    await press("Put it up");
    fireEvent.keyDown(view.getByRole("group"), { key: "Escape" });
    expect(ask).toHaveBeenCalledTimes(1);
    await press("Put it up");
    await press("Put it up");
    expect(ask.mock.calls).toEqual([["status"], ["put_up"]]);
    expect(view.getByText(UP.text)).toBeInTheDocument();
    expect(view.getByRole("button", { name: "Take it down" })).toHaveFocus();
    await press("Take it down");
    expect(ask).toHaveBeenLastCalledWith("take_down");
    expect(view.getByRole("button", { name: "Put it up" })).toBeInTheDocument();
  });

  it("does one thing at a time, and says which", async () => {
    let done = (_: BannerAnswer) => {};
    const { view, ask } = mount();
    ask.mockImplementationOnce(() => new Promise((r) => (done = r)));
    const see = view.getByRole("button", { name: "See it" });
    fireEvent.click(see);
    expect(view.getByText("He is fetching it…")).toBeInTheDocument();
    expect(see).toHaveAttribute("aria-disabled", "true");
    fireEvent.click(see);
    expect(ask).toHaveBeenCalledTimes(1);
    done(DOWN);
    await settle();
    expect(view.getByRole("button", { name: "Put it up" })).not.toHaveAttribute("aria-disabled");
  });

  it("offers neither where nothing can be done from here", async () => {
    const { view, press, picture } = mount({ status: { text: "I am not on Discord just now.", up: null, picture: "" } });
    await press("See it");
    expect(view.getByText("I am not on Discord just now.")).toBeInTheDocument();
    expect(picture()).toBeNull();
    expect(view.getAllByRole("button").map((b) => b.textContent)).toEqual(["Ask again"]);
  });

  it("says why nothing came of it, and what was shown stays", async () => {
    const { view, answers, press, picture } = mount({ put_up: "His brain is from before this: update it." });
    await press("See it");
    await press("Put it up");
    await press("Put it up");
    expect(view.getByRole("alert")).toHaveTextContent("His brain is from before this: update it.");
    expect(picture()).not.toBeNull();
    delete answers.put_up;
    await press("Put it up");
    await press("Put it up");
    expect(view.queryByRole("alert")).toBeNull();
    expect(view.getByText(UP.text)).toBeInTheDocument();
  });

  it("waits for his brain", async () => {
    const { view, ask, press, setLink } = mount({}, "offline");
    expect(view.getByText(/Once he's connected, he can see to it\./)).toBeInTheDocument();
    await press("See it");
    expect(ask).not.toHaveBeenCalled();
    setLink(link("online"));
    await press("See it");
    await press("Put it up");
    // Gone as he was asked: nothing is sent into the dark.
    setLink(link("offline"));
    await press("Put it up");
    expect(ask.mock.calls).toEqual([["status"]]);
  });

  it("is let go of as Settings is closed", async () => {
    const { view, failures, press, picture } = mount();
    await press("See it");
    await press("Put it up");
    failures.clearAll();
    expect(picture()).toBeNull();
    expect(view.queryByRole("group")).toBeNull();
    expect(view.getByRole("button", { name: "See it" })).toBeInTheDocument();
  });

  it("nor is an answer kept that comes once it is closed", async () => {
    const { view, ask, failures, picture } = mount();
    for (const late of ["answer", "failure"]) {
      let answered = () => {};
      ask.mockImplementationOnce(() => new Promise((r, no) => (answered = () => (late === "answer" ? r(DOWN) : no("I couldn't.")))));
      fireEvent.click(view.getByRole("button", { name: "See it" }));
      failures.clearAll();
      answered();
      await settle();
      expect(picture()).toBeNull();
      expect(view.queryByRole("alert")).toBeNull();
      expect(view.getByRole("button", { name: "See it" })).not.toHaveAttribute("aria-disabled");
    }
  });
});
