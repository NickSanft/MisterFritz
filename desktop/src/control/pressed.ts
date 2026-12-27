/**
 * The key pressed in Settings' key field, by the name the shell binds it
 * under (global-hotkey's parser). Windows binds a key, not what it types, and
 * the two part ways: the number pad's 5 types what the top row's does, a
 * Russian keyboard's A types Ф, a French one's 1 types &. So a key goes by
 * the code Windows has for it (`keyCode`, the very one it is bound by), and
 * by what it types only where Windows gave none.
 */

/** The number pad's marks, as the wire fixture's `hotkeyNames` has them. Its
 * = isn't one: the parser binds E for it. Its Enter is the other Enter to
 * Windows. */
const PAD: Readonly<Record<number, string>> = {
  0x6a: "NumMultiply",
  0x6b: "NumAdd",
  0x6d: "NumSubtract",
  0x6e: "NumDecimal",
  0x6f: "NumDivide",
};

/** What the parser calls the keys that hold marks: as a US keyboard has
 * them (`altgr.rs`'s `vk_of`; the fixture's `hotkeyMarks`). */
export const MARKS: Readonly<Record<number, string>> = {
  0xba: ";", 0xbb: "=", 0xbc: ",", 0xbd: "-", 0xbe: ".", 0xbf: "/", 0xc0: "`", 0xdb: "[", 0xdc: "\\", 0xdd: "]", 0xde: "'",
};

/** The parser's name for `e`'s key, or null for the field to name it by what
 * it types: a key that types nothing (F9, Home), one Windows gave no code,
 * and what AltGr's keys type, which the shell refuses by that character. */
export function keyName(e: KeyboardEvent): string | null {
  const vk = e.keyCode;
  if (e.getModifierState("AltGraph")) return null;
  if ((vk >= 0x30 && vk <= 0x39) || (vk >= 0x41 && vk <= 0x5a)) return String.fromCharCode(vk);
  if (vk >= 0x60 && vk <= 0x69) return `Num${vk - 0x60}`;
  return PAD[vk] ?? null;
}

/** The mark `e` typed, if its key isn't the one the parser means by it: on a
 * UK keyboard ' is where a US one has `, and binding ' would take the key
 * that holds #. Null for a key that is what it says. */
export function elsewhere(e: KeyboardEvent): string | null {
  const vk = e.keyCode;
  if (vk === 0 || keyName(e) !== null || e.getModifierState("AltGraph")) return null;
  const mark = [...e.key].length === 1 && e.key !== " ";
  return mark && MARKS[vk] !== e.key ? e.key : null;
}

/** The refusal of one, as the shell words it for a character it doesn't
 * know (hotkeys.rs, `unreadable`). */
export const notHere = (mark: string): string =>
  `Fritz can't use “${mark}” in a key on this keyboard: he knows A to Z, 0 to 9, F1 to F24 and a few more.`;
