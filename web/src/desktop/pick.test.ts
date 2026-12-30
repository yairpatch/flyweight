import { describe, expect, it } from "vitest";
import type { CatalogEntry, LocalModel, Snapshot } from "./api";
import { dial, feel, jobFor, READING_DIAL, stopsFor, why, words } from "./pick";

const GB = 2 ** 30;
const entry = (id: string, rank: number, memory: number, tokens: number, extra: Partial<CatalogEntry> = {}): CatalogEntry => ({
  id, name: id, repo: `org/${id}`, rank, available: true, size: memory * GB,
  estimate: { tokens, gpu: Math.min(memory, 11) * GB, ram: Math.max(0, memory - 11) * GB }, ...extra,
});
const local = (path: string, id: string, extra: Partial<LocalModel> = {}): LocalModel => ({
  path, id, name: path, file: path, folder: "", quant: "", size: 20 * GB, modified: 1,
  estimate: { tokens: 70, gpu: 11 * GB, ram: 9 * GB }, ...extra,
});
const snap = (catalog: CatalogEntry[], files: LocalModel[] = [], chosen = "", disk = 500): Pick<Snapshot, "settings" | "model" | "models"> => ({
  settings: {} as Snapshot["settings"],
  model: { ok: Boolean(chosen), path: chosen } as Snapshot["model"],
  models: { machine: { ram: 62 * GB, vram: 12 * GB, gpu: "RTX", disk_free: disk * GB }, catalog, local: files } as unknown as Snapshot["models"],
});
const CATALOG = [
  entry("tiny", 1, 3, 150), entry("tiny-too", 1, 4, 118), entry("mid", 3, 7, 56),
  entry("slow", 6, 22, 3.4), entry("big", 6, 27, 71), entry("cpu", 4, 20, 10.7), entry("huge", 9, 200, 40),
];

describe("the dial", () => {
  it("goes from lightest to smartest, each step worth its memory", () => {
    const { stops, best } = stopsFor(snap(CATALOG));
    expect(stops.map((s) => s.key)).toEqual(["tiny", "mid", "cpu", "big"]);
    expect(best).toBe("big");
  });

  it("does not suggest a download there is no room for, but still shows it", () => {
    const { stops, best } = stopsFor(snap(CATALOG, [], "", 25));
    expect(best).toBe("cpu");
    expect(stops.at(-1)).toMatchObject({ key: "big", needsSpace: true });
  });

  it("uses the file already here, and the speed it really ran at", () => {
    const files = [local("old.gguf", "big", { modified: 1 }), local("new.gguf", "big", { modified: 2, measured: 97 })];
    const big = stopsFor(snap(CATALOG, files, "", 25)).stops.at(-1)!;
    expect(big).toMatchObject({ path: "new.gguf", tokens: 97, measured: true, needsSpace: false });
    expect(stopsFor(snap(CATALOG, files, "old.gguf")).stops.at(-1)!.path).toBe("old.gguf");
    expect(stopsFor(snap(CATALOG, files), "old.gguf").stops.at(-1)!.path).toBe("old.gguf");
  });

  it("always has the model someone chose", () => {
    const { stops, best } = stopsFor(snap(CATALOG, [local("mine.gguf", "")], "mine.gguf"));
    expect(stops.map((s) => s.key)).toEqual(["tiny", "mid", "cpu", "mine.gguf", "big"]);
    expect(best).toBe("big");
    expect(why(stops[3], best, false, 12 * GB)).toBe("Your own model");
  });

  it("offers something even where everything is slow", () => {
    const { stops } = stopsFor(snap([entry("a", 2, 5, 3), entry("b", 1, 3, 5)]));
    expect(stops.map((s) => s.key)).toEqual(["b"]);
  });

  it("is only what is on disk when Hugging Face cannot be reached", () => {
    const offline = CATALOG.map((e) => ({ ...e, available: false, estimate: undefined, size: undefined }));
    expect(stopsFor(snap(offline)).stops).toEqual([]);
    expect(stopsFor(snap(offline, [local("x.gguf", "big")])).stops.map((s) => s.key)).toEqual(["big"]);
  });
});

describe("speeds in words", () => {
  it("compares with reading", () => {
    expect(words(125)).toBe(94);
    expect(words(3.4)).toBe(2.6);
    expect(feel(2)).toBe("Slower than you read");
    expect(feel(6)).toBe("About as fast as you read");
    expect(feel(125)).toBe("About 23 times faster than you read");
  });
  it("keeps the needle on the dial", () => {
    expect(dial(0.1)).toBe(0);
    expect(dial(5000)).toBe(1);
    expect(READING_DIAL).toBeGreaterThan(0.1);
    expect(READING_DIAL).toBeLessThan(0.25);
  });
});

it("finds the download of the model shown", () => {
  const stop = stopsFor(snap([entry("mid", 3, 7, 56, { files: [{ path: "m.gguf", size: 1, sha256: "" }] })])).stops[0];
  const job = { id: "1", repo: "org/mid", state: "paused", files: [{ path: "m.gguf", size: 1, sha256: "" }] } as never;
  expect(jobFor(stop, [job])).toBe(job);
  expect(jobFor(stop, [{ ...(job as object), state: "done" } as never])).toBeNull();
});
