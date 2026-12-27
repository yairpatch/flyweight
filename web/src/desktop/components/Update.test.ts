import { describe, expect, it } from "vitest";
import { interrupted, updateLabel } from "./Update";
import type { Snapshot, Update } from "../api";

const update = (changes: Partial<Update>): Update => ({
  version: "9.0.0", url: "", kind: "installer", state: "available", fraction: 0, error: "", command: "", ...changes,
});
const snapshot = (changes: object): Snapshot =>
  ({ status: "idle", jobs: [], models: { downloads: [] }, ...changes }) as unknown as Snapshot;

describe("update button", () => {
  it("names the next step", () => {
    expect(updateLabel(update({}))).toBe("Update to 9.0.0");
    expect(updateLabel(update({ state: "downloading", fraction: 0.424 }))).toBe("Downloading 42%");
    expect(updateLabel(update({ state: "ready" }))).toBe("Restart to update");
  });

  it("asks before a restart that would interrupt something", () => {
    expect(interrupted(snapshot({}))).toBe("");
    expect(interrupted(snapshot({ status: "failed" }))).toBe("");
    expect(interrupted(snapshot({ status: "running" }))).toContain("model");
    expect(interrupted(snapshot({ jobs: [{ state: "running" }] }))).toContain("tool");
    expect(interrupted(snapshot({ models: { downloads: [{ state: "queued" }] } }))).toContain("download");
  });
});
