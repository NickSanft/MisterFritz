import { describe, expect, it } from "vitest";
import { mountWidgets } from "./mount";

const CLOCK = { now: "2026-11-29T21:41:07-06:00", zone: "America/Chicago" };

describe("the widgets' state on the page", () => {
  it("keeps the newer word of each, so a late answer never undoes an event", () => {
    const el = document.createElement("div");
    const w = mountWidgets(el);
    expect(w.clockAt()).toBeNull();
    w.hear("clock", CLOCK, 5_000);
    expect(w.clockAt()).toBe(5_000);
    // widgets_now answers late with what the shell kept a while ago.
    w.hear("clock", { ...CLOCK, now: "2026-11-29T21:40:07-06:00" }, 4_000);
    expect(w.clockAt()).toBe(5_000);
    expect(w.clockPayload()).toEqual(CLOCK);
    w.hear("clock", { ...CLOCK, now: "2026-11-29T21:42:07-06:00" }, 6_000);
    expect(w.clockAt()).toBe(6_000);
  });

  it("draws the cards it is told of, on the primary monitor", () => {
    const el = document.createElement("div");
    const w = mountWidgets(el);
    w.hear("clock", CLOCK, 0);
    w.setLit({ clock: true });
    expect(el.querySelectorAll(".widget")).toHaveLength(0);
    w.setScreen({ primary: true, work: { x: 0, y: 0, width: 1920, height: 1080 } });
    w.setView(1, 1080);
    expect(el.querySelectorAll(".widget")).toHaveLength(1);
    w.setFormat({ locale: "en-US", hour12: false });
    expect(el.querySelector(".clock-time")!.textContent).toBe("21:41");
    w.setSaved({ clock: { x: 50, y: 50, scale: 1 } });
    expect(el.querySelector<HTMLElement>(".widget")!.style.left).toBe("960px");
    w.setScreen({ primary: false, work: { x: 0, y: 0, width: 1920, height: 1080 } });
    expect(el.querySelectorAll(".widget")).toHaveLength(0);
  });
});
