/** Whether a button waits (layout.tsx's Act), for the tests: unavailable,
 * and never disabled, which the focus and its reason couldn't reach. */
export function waits(button: Element): boolean {
  if (button.hasAttribute("disabled")) throw new Error("disabled: nothing can say what it waits for");
  return button.getAttribute("aria-disabled") === "true";
}
