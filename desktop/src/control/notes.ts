/**
 * What went wrong, in two (plan 28, F21): the plain sentence, which a note
 * of his says first and in bold, and after it why, or what to do. The words
 * themselves are never changed, so what is read out or copied is whole.
 */
const ENDS = /[.!?:]["”)]?\s+/g;
/** "…: " ends what went wrong only where that is told before it, as in
 * "Couldn't open his log: …": never in "He asks for these: …". */
const WENT_WRONG = /n[’']t\b|\b(?:not?|nothing|never|refused|failed)\b/i;

export function plainly(text: string): { plain: string; why: string } {
  for (const end of text.matchAll(ENDS)) {
    const at = end.index + end[0].length;
    const [plain, why] = [text.slice(0, end.index + end[0].trimEnd().length), text.slice(at)];
    // A small letter goes on with the sentence ("e.g. this one"), but for
    // after a colon.
    if (end[0].startsWith(":") ? WENT_WRONG.test(plain) : !/^[a-z]/.test(why)) return { plain, why };
  }
  return { plain: text, why: "" };
}
