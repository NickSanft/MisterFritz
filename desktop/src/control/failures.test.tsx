/** Where what went wrong is said: on its row, or at the window's foot (plan
 * 22, R23). */
import { createRoot } from "solid-js";
import { describe, expect, it } from "vitest";
import { createFailures, type Failures } from "./failures";

const held = (test: (f: Failures) => void): void =>
  createRoot((done) => {
    test(createFailures());
    done();
  });

describe("what went wrong", () => {
  it("is its row's to say, while the row is on the page", () =>
    held((f) => {
      const gone = f.shows("logs");
      f.fail("logs", "Couldn't open the logs.");
      expect(f.said("logs")).toBe("Couldn't open the logs.");
      expect(f.said("tour")).toBeNull();
      expect(f.said(undefined)).toBeNull();
      expect(f.elsewhere()).toBeNull();
      // The row's from then on: gone from the page, it isn't the window's.
      gone();
      expect(f.elsewhere()).toBeNull();
      expect(f.said("logs")).toBe("Couldn't open the logs.");
      // But the next one, with no row there, is.
      f.fail("logs", "Again.");
      expect(f.elsewhere()?.say).toBe("Again.");
    }));

  it("is the window's with no row for it, until one comes", () =>
    held((f) => {
      f.fail("tour", "Couldn't give a tour.");
      expect(f.elsewhere()).toMatchObject({ act: "tour", say: "Couldn't give a tour.", info: false });
      f.shows("logs");
      expect(f.elsewhere()?.act).toBe("tour");
      f.shows("tour");
      expect(f.elsewhere()).toBeNull();
      expect(f.said("tour")).toBe("Couldn't give a tour.");
    }));

  it("is the row's while any row that does it is left", () =>
    held((f) => {
      const [one, other] = [f.shows("show"), f.shows("show")];
      one();
      f.fail("show", "No.");
      expect(f.elsewhere()).toBeNull();
      other();
      f.fail("show", "No.");
      expect(f.elsewhere()?.say).toBe("No.");
    }));

  it("has the window say its newest first, and the one before once that is cleared", () =>
    held((f) => {
      f.fail("a", "First.");
      f.fail("b", "Second.", true);
      expect(f.elsewhere()).toMatchObject({ say: "Second.", info: true });
      // Said again, it is the newest, and no longer worth only knowing.
      f.fail("a", "Third.");
      expect(f.elsewhere()).toMatchObject({ say: "Third.", info: false });
      expect(f.said("a")).toBe("Third.");
      f.clear("a");
      expect(f.elsewhere()?.say).toBe("Second.");
      f.clear("a");
      expect(f.elsewhere()?.say).toBe("Second.");
      f.clearAll();
      expect([f.elsewhere(), f.said("b")]).toEqual([null, null]);
    }));
});
