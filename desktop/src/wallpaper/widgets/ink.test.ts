import { describe, expect, it } from "vitest";
import type { AgendaEvent, AgendaPayload, DeskPayload, InboxPayload, WeatherPayload } from "../../shared/protocol";
import { EXCHANGE, NOTE, WEATHER, eventKey, mailKey, newsIn } from "./ink";
import { WIDGETS } from "./layout";

const event = (title: string, start: string, end = "2026-12-07T23:00:00-06:00"): AgendaEvent => ({ title, start: `2026-12-07T${start}:00-06:00`, end, all_day: false });
const TEA = event("Tea", "16:00");
const CALL = event("Call", "17:00");
const RAID = event("Raid", "20:00");
const agenda = (events: AgendaEvent[], more = false, day = "2026-12-07"): AgendaPayload => ({ day, events, more });
const inbox = (unread: number, subjects: string[], more = false): InboxPayload => ({ unread, more, subjects });
const last = { asked: "Tea?", answered: "At four.", mood: "pleased" as const, at: "2026-12-07T15:00:00-06:00" };
const note = { text: "The parcel.", at: "2026-12-07T15:00:00-06:00" };
const desk = (more: Partial<DeskPayload> = {}): DeskPayload => ({ last, note, ...more });
const weather = (code: number, temperature = 38): WeatherPayload => ({
  temperature, feels_like: 33, high: 47, low: 31, unit: "F", code, summary: "Overcast", wind: 6, wind_unit: "mph", is_day: true, observed_at: "2026-12-07T15:00-06:00", place: "Paris",
});

describe("what is new on a card (plan 28, F13)", () => {
  it("is an event that wasn't there, or is at another time or by another name", () => {
    const news = (was: AgendaPayload, is: AgendaPayload) => newsIn("agenda", was, is);
    expect(news(agenda([TEA]), agenda([TEA, RAID]))).toEqual([eventKey(RAID)]);
    expect(news(agenda([]), agenda([TEA, RAID]))).toEqual([eventKey(TEA), eventKey(RAID)]);
    const later = { ...TEA, end: "2026-12-07T23:30:00-06:00" };
    for (const e of [later, { ...TEA, title: "High tea" }, event("Tea", "16:30")]) expect(news(agenda([TEA]), agenda([e]))).toEqual([eventKey(e)]);
    // One over or taken off, or the same again.
    expect(news(agenda([TEA, RAID]), agenda([RAID]))).toEqual([]);
    expect(news(agenda([TEA, RAID]), agenda([TEA, RAID]))).toEqual([]);
    // A new day's are all new, which says nothing.
    expect(news(agenda([TEA]), agenda([RAID], false, "2026-12-08"))).toEqual([]);
  });

  it("is no event that the brain may have left out before", () => {
    // Five of them told, more to come: one over, the next moves up.
    expect(newsIn("agenda", agenda([TEA, CALL], true), agenda([CALL, RAID]))).toEqual([]);
    // Among those told of, it is new.
    expect(newsIn("agenda", agenda([TEA, RAID], true), agenda([TEA, CALL], true))).toEqual([eventKey(CALL)]);
  });

  it("is a mail on top of those there were, as many as there are more unread", () => {
    const news = (was: InboxPayload, is: InboxPayload) => newsIn("inbox", was, is);
    expect(news(inbox(2, ["b", "a"]), inbox(3, ["c", "b", "a"]))).toEqual([mailKey("c")]);
    expect(news(inbox(0, []), inbox(2, ["b", "a"]))).toEqual([mailKey("b"), mailKey("a")]);
    expect(news(inbox(4, ["d", "c", "b"]), inbox(6, ["f", "e", "d"]))).toEqual([mailKey("f"), mailKey("e")]);
    // One read, the one under it comes into view: nothing new.
    expect(news(inbox(4, ["d", "c", "b"]), inbox(3, ["c", "b", "a"]))).toEqual([]);
    expect(news(inbox(4, ["d", "c", "b"]), inbox(1, ["a"]))).toEqual([]);
    expect(news(inbox(4, ["d", "c", "b"]), inbox(4, ["d", "c", "b"]))).toEqual([]);
    // Past the brain's count, which stands still.
    expect(news(inbox(25, ["c", "b", "a"], true), inbox(25, ["d", "c", "b"], true))).toEqual([mailKey("d")]);
  });

  it("is his note once written or written over, and each new exchange", () => {
    const news = (was: DeskPayload, is: DeskPayload) => newsIn("desk", was, is);
    const later = { at: "2026-12-07T16:00:00-06:00" };
    expect(news(desk({ note: null }), desk())).toEqual([NOTE]);
    expect(news(desk(), desk({ note: { ...note, text: "The post." } }))).toEqual([NOTE]);
    expect(news(desk(), desk({ note: { ...note, ...later } }))).toEqual([NOTE]);
    expect(news(desk({ last: null }), desk())).toEqual([EXCHANGE]);
    expect(news(desk(), desk({ last: { ...last, ...later } }))).toEqual([EXCHANGE]);
    expect(news(desk(), desk({ last: { ...last, ...later }, note: { ...note, ...later } }))).toEqual([NOTE, EXCHANGE]);
    // Taken off, forgotten, or the same.
    expect(news(desk(), desk({ note: null, last: null }))).toEqual([]);
    expect(news(desk(), desk())).toEqual([]);
  });

  it("is the weather when it is another, not a degree of it", () => {
    expect(newsIn("weather", weather(3), weather(61))).toEqual([WEATHER]);
    expect(newsIn("weather", weather(3), weather(3, 52))).toEqual([]);
  });

  it("is nothing by a first word, one that can't be read, or the clock", () => {
    const words = { clock: { now: "2026-12-07T15:00:00-06:00", zone: "America/Chicago" }, weather: weather(3), desk: desk(), agenda: agenda([TEA]), inbox: inbox(1, ["a"]) };
    for (const name of WIDGETS) for (const other of [undefined, null, "soon", {}]) {
      expect(newsIn(name, other, words[name]), name).toEqual([]);
      expect(newsIn(name, words[name], other), name).toEqual([]);
    }
    expect(newsIn("clock", words.clock, { ...words.clock, now: "2026-12-07T15:01:00-06:00" })).toEqual([]);
  });
});
