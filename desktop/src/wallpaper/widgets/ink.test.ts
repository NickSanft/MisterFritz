import { describe, expect, it } from "vitest";
import type { AgendaEvent, AgendaPayload, DeskPayload, InboxPayload, WeatherPayload } from "../../shared/protocol";
import { EXCHANGE, NOTE, RANG, WEATHER, eventKey, mailKeys, newsIn } from "./ink";
import { WIDGETS } from "./layout";

const event = (title: string, start: string, end = "2026-12-07T23:00:00-06:00"): AgendaEvent => ({ title, start: `2026-12-07T${start}:00-06:00`, end, all_day: false });
const TEA = event("Tea", "16:00");
const CALL = event("Call", "17:00");
const RAID = event("Raid", "20:00");
const agenda = (events: AgendaEvent[], more = false, day = "2026-12-07"): AgendaPayload => ({ day, events, more });
const inbox = (unread: number, subjects: string[], more = false): InboxPayload => ({ unread, more, subjects });
const last = { asked: "Tea?", answered: "At four.", mood: "pleased" as const, at: "2026-12-07T15:00:00-06:00" };
const bell = { at: "2026-12-07T21:00:00Z", words: "The kettle", again: false };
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
    // Nor one that begins with the last told of.
    const also = event("Also at eight", "20:00");
    expect(newsIn("agenda", agenda([TEA, RAID], true), agenda([RAID, also], true))).toEqual([]);
    // Among those told of, it is new.
    expect(newsIn("agenda", agenda([TEA, RAID], true), agenda([TEA, CALL], true))).toEqual([eventKey(CALL)]);
  });

  /** Which lines of `is`, from the top, are marked as new. */
  const mails = (was: InboxPayload, is: InboxPayload): number => {
    const news = newsIn("inbox", was, is);
    expect(news, "the newest, in order").toEqual(mailKeys(is.subjects).slice(0, news.length));
    return news.length;
  };

  it("is a mail that came on top of those there were", () => {
    expect(mails(inbox(2, ["b", "a"]), inbox(3, ["c", "b", "a"]))).toBe(1);
    expect(mails(inbox(0, []), inbox(2, ["b", "a"]))).toBe(2);
    expect(mails(inbox(4, ["d", "c", "b"]), inbox(6, ["f", "e", "d"]))).toBe(2);
    expect(mails(inbox(4, ["d", "c", "b"]), inbox(4, ["d", "c", "b"]))).toBe(0);
    expect(mails(inbox(4, ["d", "c", "b"]), inbox(9, ["i", "h", "g"]))).toBe(3);
    // One read as another came: as many unread as before.
    expect(mails(inbox(5, ["c", "b", "a"]), inbox(5, ["d", "b", "a"]))).toBe(1);
    expect(mails(inbox(3, ["c", "b", "a"]), inbox(3, ["f", "e", "d"]))).toBe(3);
  });

  it("is no mail that only comes into view as one over it is read", () => {
    expect(mails(inbox(4, ["d", "c", "b"]), inbox(3, ["c", "b", "a"]))).toBe(0);
    expect(mails(inbox(4, ["d", "c", "b"]), inbox(3, ["d", "b", "a"]))).toBe(0);
    expect(mails(inbox(4, ["d", "c", "b"]), inbox(1, ["a"]))).toBe(0);
    expect(mails(inbox(3, ["c", "b", "a"]), inbox(0, []))).toBe(0);
  });

  it("is told by its place, where another has the same subject", () => {
    expect(mails(inbox(3, ["Re: Lunch", "b", "a"]), inbox(4, ["Re: Lunch", "Re: Lunch", "b"]))).toBe(1);
    expect(mailKeys(["Re: Lunch", "Re: Lunch", "b"])).toEqual(["mail 1 Re: Lunch", "mail 0 Re: Lunch", "mail 0 b"]);
    expect(mails(inbox(4, ["Re: Lunch", "Re: Lunch", "b"]), inbox(3, ["Re: Lunch", "b", "a"]))).toBe(0);
  });

  it("is none of those there were, with an old one unread again among them", () => {
    expect(mails(inbox(4, ["c", "b", "a"]), inbox(5, ["c", "b", "a"]))).toBe(0);
    expect(mails(inbox(2, ["c", "b"]), inbox(3, ["c", "b", "x"]))).toBe(0);
    expect(mails(inbox(1, ["b"]), inbox(2, ["b", "x"]))).toBe(0);
    expect(mails(inbox(3, ["c", "b", "a"]), inbox(4, ["c", "x", "b"]))).toBe(0);
    expect(mails(inbox(25, ["c", "b", "a"], true), inbox(25, ["c", "x", "b"], true))).toBe(0);
    // But one on top of them all the same.
    expect(newsIn("inbox", inbox(4, ["c", "b", "a"]), inbox(6, ["d", "c", "b"]))).toEqual(["mail 0 d"]);
  });

  it("is, past the brain's count, only one over those there were", () => {
    expect(mails(inbox(25, ["c", "b", "a"], true), inbox(25, ["d", "c", "b"], true))).toBe(1);
    // Three put away at once: those under them, or three that came. Nobody
    // knows, so none.
    expect(mails(inbox(25, ["c", "b", "a"], true), inbox(25, ["z", "y", "x"], true))).toBe(0);
    expect(mails(inbox(25, ["c", "b", "a"], true), inbox(23, ["b", "a", "z"]))).toBe(0);
    expect(mails(inbox(24, ["c", "b", "a"]), inbox(25, ["d", "c", "b"], true))).toBe(1);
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

  it("is a reminder that has come, not one set or taken off", () => {
    const next = { ...bell, at: "2026-12-07T22:00:00Z" };
    const news = (was: unknown, is: unknown) => newsIn("bells", was, is);
    expect(news({ next, last: null }, { next: null, last: bell })).toEqual([RANG]);
    expect(news({ next: null, last: bell }, { next: null, last: { ...bell, at: next.at } })).toEqual([RANG]);
    expect(news({ next: null, last: bell }, { next, last: bell })).toEqual([]);
    expect(news({ next, last: bell }, { next: null, last: null })).toEqual([]);
  });

  it("is the weather when it is another, not a degree of it", () => {
    expect(newsIn("weather", weather(3), weather(61))).toEqual([WEATHER]);
    expect(newsIn("weather", weather(3), weather(3, 52))).toEqual([]);
  });

  it("is nothing by a first word, one that can't be read, or the clock", () => {
    const words = { clock: { now: "2026-12-07T15:00:00-06:00", zone: "America/Chicago" }, weather: weather(3), desk: desk(), agenda: agenda([TEA]), inbox: inbox(1, ["a"]),
      bells: { next: null, last: bell }, omen: { day: "2026-12-07", number: "XVII", name: "The Star", reversed: false, says: "Hope.", picture: "UklG" },
      tyria: { done: 1, of: 4, claimed: false, why: null, resets_at: "2026-12-08T00:00:00Z", read_at: "2026-12-07T21:00:00Z" },
    };
    for (const name of WIDGETS) for (const other of [undefined, null, "soon", {}]) {
      expect(newsIn(name, other, words[name]), name).toEqual([]);
      expect(newsIn(name, words[name], other), name).toEqual([]);
    }
    expect(newsIn("clock", words.clock, { ...words.clock, now: "2026-12-07T15:01:00-06:00" })).toEqual([]);
  });
});
