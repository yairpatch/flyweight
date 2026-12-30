import { describe, expect, it } from "vitest";
import type { ModelInfo, OptionSpec, Values } from "./api";
import { DEFAULT_SETTINGS } from "../lib/settings";
import { adjust, apply, chatChanges, fitted, questions, roomyCache, waiting } from "./answers";
import {
  choiceOf, commandFor, controlOf, CONTROLS, GOALS, idle, isChanged, isDefault, matches, nameOf, plain, put, say, unknown,
} from "./options";

const VRAM = 12227 * 2 ** 20;
const facts = { limit: 262144, experts: true, vram: VRAM };
const ask = (values: Values, id: string, f = facts) => questions(values, f).find((q) => q.id === id);
const picked = (values: Values, id: string) => ask(values, id)?.choices.find((c) => c.on)?.label;
const answer = (values: Values, id: string, label: string) => apply(values, ask(values, id)!.choices.find((c) => c.label === label)!.change);

describe("the simple questions", () => {
  it("start at what the engine does when nothing is set", () => {
    expect(["memory", "think", "style", "room"].map((id) => picked({}, id))).toEqual(["Normal", "A lot", "Balanced", "Full speed"]);
  });

  it("show every answer as picked once it is given, and go back to no options at all", () => {
    for (const q of questions({}, facts)) {
      for (const c of q.choices) expect(picked(apply({}, c.change), q.id)).toBe(c.label);
      const first = q.choices.find((c) => c.on)!;
      const other = q.choices.find((c) => !c.on)!;
      expect(answer(apply({}, other.change), q.id, first.label)).toEqual({});
    }
  });

  it("say so when Advanced holds another value, saved as text or as a number", () => {
    expect(picked({ context_window: "131072" }, "memory")).toBe("Long");
    expect(picked({ context_window: 65536 }, "memory")).toBeUndefined();
    expect(ask({ context_window: 65536 }, "memory")!.text).toBe("Set to 65,536 tokens in Advanced.");
    expect(ask({ temperature: 0.6 }, "style")!.text).toBe("Set to 0.6 in Advanced.");
    expect(ask({ gpu_cache_mib: 9200 }, "room")!.text).toBe("Set to 9200 MiB in Advanced.");
  });

  it("never offer more memory than the model was made for", () => {
    const sizes = (limit: number) => ask({}, "memory", { ...facts, limit })?.choices.map((c) => c.change.context_window);
    expect(sizes(40960)).toEqual([undefined, 40960]);
    expect(sizes(131072)).toEqual([undefined, 131072]);
    expect(sizes(8192)).toBeUndefined();
  });

  it("keep room for other apps when the memory grows, and only ask where it can", () => {
    expect(roomyCache(VRAM, 32768)).toBe(7500);
    const long = answer(answer({}, "room", "Leave room"), "memory", "Long");
    expect(long).toEqual({ context_window: 131072, gpu_cache_mib: roomyCache(VRAM, 131072) });
    expect(picked(long, "room")).toBe("Leave room");
    expect(long.gpu_cache_mib).toBeLessThan(7500);
    expect(ask({}, "room", { ...facts, experts: false })).toBeUndefined();
  });
});

describe("the chat", () => {
  const props = { context_window: 32768, max_output_tokens: 2048, generation_defaults: { max_new_tokens: 4096, temperature: 0.7, top_k: 20 } };
  it("follows the options, and the model where nothing is set", () => {
    expect(chatChanges({}, props, DEFAULT_SETTINGS)).toEqual({ maxTokens: 2048, temperature: 0.7, topK: 20 });
    const now = { ...DEFAULT_SETTINGS, ...chatChanges({}, props, DEFAULT_SETTINGS) };
    expect(chatChanges({}, props, now)).toEqual({});
    expect(chatChanges({ temperature: "0.3", reasoning_effort: "none" }, props, now)).toEqual({ temperature: 0.3, thinking: false });
    expect(chatChanges({ reasoning_effort: "low", thinking_budget: 1024 }, props, now)).toEqual({ reasoningEffort: "low", reasoningBudget: 1024 });
    expect(chatChanges({ temperature: 0.3 }, null, now)).toEqual({});
  });

  it("only waits for a restart when it has to", () => {
    expect(waiting(["context_window", "temperature"], { temperature: 0.3 })).toEqual(["context_window"]);
    // Taken away again: the running engine still has it as its own default.
    expect(waiting(["temperature"], {})).toEqual(["temperature"]);
  });
});

describe("the engine's options", () => {
  const spec = (over: Partial<OptionSpec>): OptionSpec => ({
    dest: "context_window", flags: ["--context"], flag: "--context", positional: false, required: false, kind: "int",
    choices: null, default: 32768, store: "true", metavar: "", help: "", ...over });
  const other = spec({ dest: "brand_new", flags: ["--brand-new"], flag: "--brand-new", kind: "bool", default: false, help: "Something new" });

  it("have plain names, and still show when they are new", () => {
    const specs = new Map([spec({}), other].map((o) => [o.dest, o]));
    expect([nameOf(spec({})), nameOf(other)]).toEqual([controlOf("ctx").name, "Brand new"]);
    expect(unknown(other)).toMatchObject({ name: "Brand new", line: "Something new", flip: "brand_new" });
    expect(["--CONTEXT", controlOf("ctx").name.slice(0, 8), "zebra"].map((q) => matches(controlOf("ctx"), specs, q))).toEqual([true, true, false]);
  });

  it("each have one place, and explain themselves", () => {
    const halves = ["kvk", "kvv"];
    const dests = CONTROLS.filter((c) => !halves.includes(c.id)).flatMap((c) => c.dests);
    expect(new Set(dests).size).toBe(dests.length);
    expect(new Set(CONTROLS.map((c) => c.id)).size).toBe(CONTROLS.length);
    for (const c of CONTROLS) {
      expect([c.id, Boolean(c.line && c.normal && c.when), Boolean(c.choices || c.own || c.flip)]).toEqual([c.id, true, true]);
    }
    for (const id of GOALS.flatMap((g) => g.controls)) expect(controlOf(id)?.id).toBe(id);
  });

  it("show each choice as picked once it is made, and undo to nothing", () => {
    for (const c of CONTROLS) {
      c.choices?.forEach(([label, change], i) => {
        const values = put(c, {}, change);
        const set = plain(values, new Map());
        expect([c.id, label, choiceOf(c, set)]).toEqual([c.id, label, i]);
        expect(isChanged(c, set)).toBe(Object.values(change).some((v) => v !== undefined));
        expect(put(c, values, {})).toEqual({});
      });
    }
  });

  it("treat the two halves of the conversation cache as one while they agree", () => {
    const kv = controlOf("kv");
    const both = { cache_type_k: "turbo4", cache_type_v: "turbo4" };
    expect([both, { ...both, kv_dtype: "turbo4" }].map((v) => say(kv, plain(v, new Map())))).toEqual(["Quarter", "Quarter"]);
    expect(put(kv, { ...both, kv_dtype: "turbo4" }, { kv_dtype: "q8_0" })).toEqual({ kv_dtype: "q8_0" });
    const apart = plain({ cache_type_k: "q8_0", cache_type_v: "turbo4" }, new Map());
    expect([isChanged(kv, apart), choiceOf(kv, apart), idle(controlOf("kvk"), apart, {})]).toEqual([false, -1, ""]);
    expect(idle(controlOf("kvk"), {}, {})).not.toBe("");
  });

  it("hide what does nothing here, but never what is unknown or changed", () => {
    const info = { architecture: "qwen4exp", format: "gguf", quant_mix: [{ type: "Q4_K", bytes: 1, share: 1 }], config: {} } as unknown as ModelInfo;
    const hidden = (values: Values, about: Parameters<typeof idle>[2]) => CONTROLS.filter((c) => idle(c, values, about)).map((c) => c.needs);
    expect(hidden({}, {})).not.toContain("experts");
    expect(hidden({}, {})).not.toContain("bf16");
    const here = hidden({}, { info, experts: true, guesser: true, cards: 1 });
    for (const need of ["cards", "bf16", "folder", "loops", "window", "guessing"]) expect(here).toContain(need);
    for (const need of ["experts", "qwen4"]) expect(here).not.toContain(need);
    const cards = CONTROLS.find((c) => c.needs === "cards")!;
    expect(idle(cards, { [cards.dests[0]]: "1" }, { cards: 1 })).toBe("");
  });

  it("offer lengths the model has, and move the room for other apps along", () => {
    const labels = (limit: number) => fitted(controlOf("ctx"), {}, { ...facts, limit }).choices!.map(([label]) => label);
    expect([labels(262144), labels(131072), labels(8192)]).toEqual([["32K", "128K", "256K"], ["32K", "128K"], ["32K"]]);
    const room = fitted(controlOf("room"), {}, facts);
    const leave = put(room, {}, room.choices!.find(([, change]) => change.gpu_cache_mib)![1]);
    expect(leave).toEqual({ gpu_cache_mib: roomyCache(VRAM, 32768) });
    expect(picked(leave, "room")).toBe("Leave room"); // the same setting as the simple question
    expect(adjust(controlOf("ctx"), leave, { context_window: 131072 }, facts)).toEqual({ context_window: 131072, gpu_cache_mib: roomyCache(VRAM, 131072) });
    expect(adjust(controlOf("ctx"), { gpu_cache_mib: 9200 }, { context_window: 131072 }, facts).gpu_cache_mib).toBe(9200);
  });

  it("become the command, without defaults and without the key", () => {
    const key = spec({ dest: "api_key", flags: ["--api-key"], flag: "--api-key", kind: "text", default: null });
    const all = [spec({}), other, key];
    expect(commandFor(all, { context_window: 32768 }, "m.gguf")).toBe("flyweight serve m.gguf");
    expect(commandFor(all, { context_window: 65536, brand_new: true, api_key: "secret", _extra: "--x 1" }, "C:\\my models\\m.gguf"))
      .toBe('flyweight serve "C:\\my models\\m.gguf" --context 65536 --brand-new --api-key YOUR_KEY --x 1');
    expect(isDefault(spec({}), "32768")).toBe(true);
  });
});
