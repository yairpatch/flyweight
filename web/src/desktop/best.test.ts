import { describe, expect, it } from "vitest";
import { changesOf, chosen, flip, gainOf, headline, minutesLeft, readSearch, startOn, totals, type Lever } from "./best";

const lever = (over: Partial<Lever>): Lever => ({ id: "x", group: "", free: false, on: false, name: "", line: "", cost: "", changes: {}, restore: {}, reply: 1, read: 1, ...over });
const event = (e: object) => `[tune] ${JSON.stringify(e)}`;
const guess = lever({ id: "guess", free: true, on: true, changes: { mtp_drafts: 7, mtp_model: null }, restore: { mtp_drafts: null }, reply: 1.25 });
const half = lever({ id: "half", group: "pack", changes: { kv_dtype: "q8_0" }, restore: { kv_dtype: "turbo4" }, reply: 1.1 });
const quarter = lever({ id: "quarter", group: "pack", on: true, changes: { kv_dtype: "turbo4" }, restore: { kv_dtype: null }, reply: 1.2 });
const think = lever({ id: "think", changes: { thinking_budget: 1024 }, limit: 1024 });
const log = [
  "loading weights", event({ event: "step", name: "Your settings now", text: "The speed to beat", left: 0 }),
  event({ event: "result", text: "75 words a second", good: "no" }),
  event({ event: "baseline", reply: 100, read: 1000, prompt_tokens: 12000 }),
  event({ event: "thinking", thinking: 3000, answer: 1000, cut: false }),
  ...[guess, half, quarter, think].map((l) => event({ event: "lever", ...l })), "[tune] {\"event\": \"st",
];

describe("the settings search", () => {
  const search = readSearch(log);
  it("reads its events and skips the rest", () => {
    expect(search.steps).toEqual([{ name: "Your settings now", text: "The speed to beat", result: "75 words a second", good: "no" }]);
    expect(search.levers.map((l) => l.id)).toEqual(["guess", "half", "quarter", "think"]);
  });
  it("starts with the free gains and what was on", () => {
    const on = startOn(search.levers);
    expect(on).toEqual({ guess: true, half: false, quarter: true, think: false });
    expect(totals(search, on).reply).toBeCloseTo(75 * 1.25);
  });
  it("keeps one of a group on, and saves the right value", () => {
    const on = flip(search.levers, startOn(search.levers), "half");
    expect(on).toMatchObject({ half: true, quarter: false });
    expect(chosen({ kv_dtype: "turbo4", ctx: 1 }, search.levers, on)).toEqual({ kv_dtype: "q8_0", ctx: 1, mtp_drafts: 7 });
    expect(totals(search, on).reply).toBeCloseTo(75 * 1.25 * 1.1 / 1.2);
  });
  it("changes nothing when nothing is switched", () => {
    expect(changesOf(search.levers, { quarter: true })).toEqual({});
    expect(changesOf(search.levers, {})).toEqual({ kv_dtype: undefined });
  });
  it("counts a thinking limit in the time of a hard question only", () => {
    const now = totals(search, { quarter: true, think: true });
    expect(now.reply).toBeCloseTo(75);
    expect(now.hard).toBeCloseTo(20.24);
    expect(gainOf(think, search)).toBe("hard questions 49% sooner");
    expect(headline(totals(search, { quarter: true }), now, true)).toBe("Hard answers come sooner");
  });
  it("says it plainly", () => {
    expect(gainOf(guess, search)).toBe("+25% replies");
    expect(headline(totals(search, { quarter: true }), totals(search, { quarter: true, guess: true }), true)).toBe("25% faster replies");
    expect([minutesLeft(30), minutesLeft(60), minutesLeft(200)]).toEqual(["Less than a minute left", "About 1 minute left", "About 4 minutes left"]);
  });
});
