/** The key pressed in Settings' key field, by the shell's name for it. */
import { describe, expect, it } from "vitest";
import fixture from "../avatar/wire.fixture.json";
import { MARKS, elsewhere, keyName } from "./pressed";

/** A key as Chromium tells of it: what it types, and Windows' code. */
const key = (types: string, keyCode: number, altGr = false): KeyboardEvent =>
  ({ key: types, keyCode, getModifierState: (held: string) => altGr && held === "AltGraph" }) as KeyboardEvent;

describe("the key pressed, by the name it is bound under", () => {
  it("gives only names the shell knows, each for its own key", () => {
    const named = Array.from({ length: 256 }, (_, vk) => keyName(key("?", vk))).filter((n) => n !== null);
    expect([...named].sort()).toEqual([...fixture.hotkeyNames].sort());
    expect(Object.fromEntries(Object.entries(MARKS).map(([vk, mark]) => [mark, Number(vk)]))).toEqual(fixture.hotkeyMarks);
  });

  it("tells the number pad's keys from the top row's", () => {
    expect([key("5", 0x35), key("5", 0x65), key("0", 0x60), key("9", 0x69)].map(keyName)).toEqual(["5", "Num5", "Num0", "Num9"]);
    expect([key("*", 0x6a), key("+", 0x6b), key("-", 0x6d), key(".", 0x6e), key(",", 0x6e), key("/", 0x6f)].map(keyName))
      .toEqual(["NumMultiply", "NumAdd", "NumSubtract", "NumDecimal", "NumDecimal", "NumDivide"]);
    // The top row's - is that key; the pad's Enter is Enter; and the pad's =
    // (0x92) is none, as the shell would bind E for it.
    expect([key("-", 0xbd), key("Enter", 13), key("=", 0x92)].map(keyName)).toEqual([null, null, null]);
    expect(elsewhere(key("=", 0x92))).toBe("=");
    // Without Num Lock the pad's 8 is the arrow, to Windows too.
    expect(keyName(key("ArrowUp", 0x26))).toBeNull();
  });

  it("goes by the key and not what it types, on any keyboard", () => {
    // Shift held, a Russian A, a French 1, and Z where a US one has Y.
    expect([key("!", 0x31), key("ф", 0x41), key("&", 0x31), key("z", 0x5a)].map(keyName)).toEqual(["1", "A", "1", "Z"]);
    for (const e of [key("!", 0x31), key("ф", 0x41)]) expect(elsewhere(e)).toBeNull();
  });

  it("leaves to the field what types nothing, and to the shell what AltGr types", () => {
    for (const e of [key("F9", 0x78), key("Home", 0x24), key(" ", 0x20), key("Dead", 0xdd), key("ą", 0x41, true), key("AltGraph", 0x12, true), key("k", 0)]) {
      expect([keyName(e), elsewhere(e)], e.key).toEqual([null, null]);
    }
  });

  it("finds a mark that is on another key than the shell means by it", () => {
    for (const e of [key(";", 0xba), key("=", 0xbb), key("`", 0xc0), key("'", 0xde), key("\\", 0xdc)]) expect(elsewhere(e), e.key).toBeNull();
    // A UK keyboard's ' and #, a Swedish +, and one with Shift held.
    expect([key("'", 0xc0), key("#", 0xde), key("+", 0xbb), key(":", 0xba)].map(elsewhere)).toEqual(["'", "#", "+", ":"]);
  });
});
