/** A new conversation from Settings › About you: asked for twice, begun once, and what he said of it. */
import { describe, expect, it, vi } from "vitest";
import { createSignal } from "solid-js";
import { fireEvent, render } from "@solidjs/testing-library";
import fixture from "../../avatar/wire.fixture.json";
import type { LinkStatus } from "../../shared/companion";
import { Afresh } from "./Afresh";

const settle = () => new Promise((r) => setTimeout(r, 0));
const link = (name: "online" | "offline") => fixture.companionStatusSamples[name] as LinkStatus;

function mount(begin: () => Promise<string>, at: "online" | "offline" = "online") {
  const [now, setLink] = createSignal<LinkStatus | null>(link(at));
  const asked = vi.fn(begin);
  const view = render(() => <Afresh link={now()} begin={asked} />);
  const start = () => view.getByRole("button", { name: /^Start$/ });
  return { view, asked, setLink, start };
}

describe("a new conversation", () => {
  it("is begun once it is said again, and says so", async () => {
    const { view, asked, start } = mount(async () => "A new conversation, then.");
    fireEvent.click(start());
    expect(asked, "it is asked about first").not.toHaveBeenCalled();
    expect(view.getByRole("group", { name: "Start a new conversation?" })).toHaveAccessibleDescription(/deleted for good.*What he remembers of you, your reminders and his documents stay\./);
    expect(view.getByRole("button", { name: "Keep this one" })).toHaveFocus();
    fireEvent.click(view.getByRole("button", { name: "Start anew" }));
    expect(asked).toHaveBeenCalledTimes(1);
    expect(start(), "no second while he is at it").toHaveAttribute("aria-disabled", "true");
    fireEvent.click(start());
    expect(view.queryByRole("group")).toBeNull();
    await settle();
    expect(view.getByText("A new conversation, then.")).toBeInTheDocument();
    expect(start()).not.toHaveAttribute("aria-disabled", "true");
    expect(start()).toHaveFocus();
    expect(asked).toHaveBeenCalledTimes(1);
  });

  it("is kept as it is by the way back, and by Esc", () => {
    const { view, asked, start } = mount(async () => "");
    fireEvent.click(start());
    fireEvent.click(view.getByRole("button", { name: "Keep this one" }));
    expect(start()).toHaveFocus();
    fireEvent.click(start());
    fireEvent.keyDown(view.getByRole("group"), { key: "Escape" });
    expect(start()).toHaveFocus();
    expect(asked).not.toHaveBeenCalled();
  });

  it("says why it wasn't, and never that it was", async () => {
    let fails = true;
    const { view, start } = mount(async () => {
      if (fails) throw "It is all still here.";
      return "A new conversation, then.";
    });
    const press = async () => {
      fireEvent.click(start());
      fireEvent.click(view.getByRole("button", { name: "Start anew" }));
      await settle();
    };
    await press();
    expect(view.getByText(/It is all still here\./)).toBeInTheDocument();
    expect(view.queryByText("A new conversation, then.")).toBeNull();
    fails = false;
    await press();
    expect(view.queryByText(/It is all still here\./)).toBeNull();
    expect(view.getByText("A new conversation, then.")).toBeInTheDocument();
  });

  it("waits for his brain", () => {
    const { view, asked, start, setLink } = mount(async () => "", "offline");
    expect(view.getByText("Once he's connected, he can.")).toBeInTheDocument();
    fireEvent.click(start());
    expect(view.queryByRole("group")).toBeNull();
    setLink(link("online"));
    fireEvent.click(start());
    // Gone as he was asked: nothing is sent into the dark.
    setLink(link("offline"));
    fireEvent.click(view.getByRole("button", { name: "Start anew" }));
    expect(asked).not.toHaveBeenCalled();
  });
});
