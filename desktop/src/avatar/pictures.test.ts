/**
 * His pictures, kept (pictures.ts; plan 22, R33): handed to the shell with
 * the time they were heard, how many it kept read strictly, and his page
 * handing over every turn's.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));
import { invoke } from "@tauri-apps/api/core";
import { MOST_KEPT, PICTURES_CMD, PICTURES_PLACE, keepPictures, parseKept, stampOf } from "./pictures";
import fixture from "./wire.fixture.json";

const main = readFileSync(fileURLToPath(new URL("./main.ts", import.meta.url)), "utf8").replace(/\r\n/g, "\n");

describe("his pictures, kept", () => {
  it("uses the command the shell has", () => {
    expect(PICTURES_CMD).toBe(fixture.commands.avatarPictures.name);
    expect(fixture.commands.avatarPictures.args).toEqual(["stamp", "images"]);
    expect(PICTURES_PLACE).toBe("Pictures › Mister Fritz");
  });

  it("names them by the local time, in the form the shell takes", () => {
    expect(stampOf(new Date(2026, 11, 2, 9, 4, 5))).toBe("2026-12-02 09.04.05");
    expect(stampOf(new Date(2027, 0, 31, 23, 59, 59))).toBe("2027-01-31 23.59.59");
    expect(stampOf(new Date())).toMatch(/^\d{4}-\d\d-\d\d \d\d\.\d\d\.\d\d$/);
  });

  it("reads how many were kept strictly", () => {
    expect(parseKept({ kept: 2, failed: 0 })).toBe(2);
    expect(parseKept({ kept: 0, failed: 1 })).toBe(0);
    for (const junk of [null, undefined, 3, "2", {}, { kept: "2" }, { kept: -1 }, { kept: 1.5 }, { kept: Infinity }]) {
      expect(parseKept(junk), JSON.stringify(junk)).toBe(0);
    }
  });

  it("hands a turn's pictures to the shell, and counts none if it can't keep them", async () => {
    const ask = vi.mocked(invoke);
    ask.mockClear();
    expect(await keepPictures([])).toBe(0);
    expect(ask, "none to keep: not asked").not.toHaveBeenCalled();
    const at = new Date(2026, 11, 22, 15, 4, 5);
    ask.mockResolvedValueOnce({ kept: 2, failed: 0 });
    expect(await keepPictures(["data:image/png;base64,AA==", "data:image/png;base64,AQ=="], at)).toBe(2);
    expect(ask).toHaveBeenLastCalledWith(PICTURES_CMD, { stamp: "2026-12-22 15.04.05", images: ["data:image/png;base64,AA==", "data:image/png;base64,AQ=="] });
    // No more are sent than the shell keeps.
    const many = Array.from({ length: MOST_KEPT + 3 }, (_, i) => `data:image/png;base64,A${i}==`);
    ask.mockResolvedValueOnce({ kept: MOST_KEPT, failed: 0 });
    expect(await keepPictures(many, at)).toBe(MOST_KEPT);
    expect(ask).toHaveBeenLastCalledWith(PICTURES_CMD, { stamp: "2026-12-22 15.04.05", images: many.slice(0, MOST_KEPT) });
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    ask.mockRejectedValueOnce("Pictures not found");
    expect(await keepPictures(["x"], at)).toBe(0);
    expect(warn).toHaveBeenCalled();
    warn.mockRestore();
  });

  it("is given every turn's pictures but a hushed one's, and the note told for that turn", () => {
    expect(main).toContain(
      'companion.on("done", (frame) => {\n  if (ofHushed(frame) || frame.images.length === 0) return;\n' +
        '  void keepPictures(frame.images).then((kept) => apply({ kind: "kept", turnId: frame.turn_id, kept }));\n});',
    );
  });
});
