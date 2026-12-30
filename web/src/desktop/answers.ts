// The simple questions in Options, and the engine options behind them. Each
// answer is only a set of option values, so the simple side and the advanced
// side are two views of the same settings.
import type { GenerationSettings, PropsPayload, ReasoningEffort } from "../types";
import type { Values } from "./api";
import { put, type Change, type Control } from "./options";

export interface Choice { label: string; about: string; on: boolean; change: Change }
export interface Question { id: string; title: string; text: string; choices: Choice[] }

const NORMAL_CONTEXT = 32768;
export const TOKENS_PER_PAGE = 670;
/** What "A little" thinks at most: a real limit, as many models ignore the effort level. */
const LITTLE_THINKING = 1024;

const set = (value: unknown): boolean => value !== undefined && value !== null && value !== "";
const same = (values: Values, change: Change): boolean =>
  Object.entries(change).every(([dest, value]) => (set(value) ? String(values[dest]) === String(value) : !set(values[dest])));

/** Graphics memory for the busiest experts that leaves about 3 GB of the card
 *  to other apps, after the model's fixed parts and its conversation memory. */
export function roomyCache(vram: number, context: number): number {
  const free = vram / 2 ** 20 - 4700 - Math.max(0, context / NORMAL_CONTEXT - 1) * 512;
  return Math.max(1024, Math.round(free / 100) * 100);
}

export interface Facts {
  /** The longest conversation the model was made for; 0 while unknown. */
  limit: number;
  /** Its experts share the graphics card, which is what can be made smaller. */
  experts: boolean;
  vram: number;
}

export function questions(values: Values, facts: Facts): Question[] {
  const context = Number(set(values.context_window) ? values.context_window : NORMAL_CONTEXT);
  const roomy = (tokens: number): Change => ({ gpu_cache_mib: roomyCache(facts.vram, tokens) });
  const leaving = facts.experts && same(values, roomy(context));
  const out: Question[] = [];
  const add = (id: string, title: string, texts: string[], custom: string, options: Array<[string, Change]>) => {
    const choices = options.map(([label, change], i) => ({ label, change, about: texts[i], on: same(values, change) }));
    const at = choices.findIndex((c) => c.on);
    out.push({ id, title, choices, text: at < 0 ? custom : texts[at] });
  };

  const sizes = [...new Set([NORMAL_CONTEXT, 131072, 262144].map((n) => (facts.limit ? Math.min(n, facts.limit) : n)))];
  if (sizes.length > 1) {
    const pages = (n: number) => `About ${Math.round(n / TOKENS_PER_PAGE / 10) * 10} pages.`;
    const extra = [" Leaves the most room for speed.", " For long documents and coding tools.", " Needs the most memory."];
    add("memory", "How much should it remember?", sizes.map((n, i) => pages(n) + extra[i]),
      `Set to ${context.toLocaleString("en-US")} tokens in Advanced.`,
      sizes.map((n, i) => [["Normal", "Long", "Longest"][i], {
        context_window: n === NORMAL_CONTEXT ? undefined : n, ...(leaving ? roomy(n) : {}),
      }]));
    // The room answer moves along with this one, so only the memory itself says which is on.
    const memory = out[out.length - 1];
    sizes.forEach((n, i) => { memory.choices[i].on = n === context; });
    const at = sizes.indexOf(context);
    if (at >= 0) memory.text = pages(context) + extra[at];
  }
  add("think", "Think before answering?",
    ["Answers at once. For quick questions.", "Thinks for a moment first.", "Thinks for as long as it needs. Best for math and code."],
    "Set in Advanced.",
    [["No", { reasoning_effort: "none", thinking_budget: undefined }],
      ["A little", { reasoning_effort: "low", thinking_budget: LITTLE_THINKING }],
      ["A lot", { reasoning_effort: undefined, thinking_budget: undefined }]]);
  add("style", "How should answers sound?",
    ["Steady wording. For facts and code.", "The way the model was made to sound.", "More varied, with more mistakes. For stories and ideas."],
    `Set to ${String(values.temperature)} in Advanced.`,
    [["Precise", { temperature: 0.3 }], ["Balanced", { temperature: undefined }], ["Creative", { temperature: 1.1 }]]);
  if (facts.experts) {
    add("room", "Using other apps at the same time?",
      ["Keeps about 3 GB of the graphics card free. Replies are slower.", "The model uses the whole graphics card."],
      `Set to ${String(values.gpu_cache_mib)} MiB in Advanced.`,
      [["Leave room", roomy(context)], ["Full speed", { gpu_cache_mib: undefined }]]);
  }
  return out;
}

export function apply(values: Values, change: Change): Values {
  const next = { ...values };
  for (const [dest, value] of Object.entries(change)) {
    if (value === undefined) delete next[dest];
    else next[dest] = value;
  }
  return next;
}

/** A control with the choices that fit this model and card. */
export function fitted(control: Control, values: Values, facts: Facts): Control {
  if (control.id === "ctx" && facts.limit) {
    return { ...control, choices: control.choices?.filter(([, change]) => Number(change.context_window ?? NORMAL_CONTEXT) <= Math.max(facts.limit, NORMAL_CONTEXT)) };
  }
  if (control.id === "room") {
    const room = roomyCache(facts.vram, Number(values.context_window) || NORMAL_CONTEXT);
    return { ...control, choices: control.choices?.flatMap(([label, change]): Array<[string, Change]> =>
      (!change.gpu_cache_mib ? [[label, change]] : facts.experts && facts.vram ? [[label, { gpu_cache_mib: room }]] : [])) };
  }
  return control;
}

/** put(), and the room left for other apps moves along with a new conversation length. */
export function adjust(control: Control, values: Values, change: Change, facts: Facts): Values {
  const next = put(control, values, change);
  if (control.id !== "ctx" || !facts.experts) return next;
  const room = (from: Values) => roomyCache(facts.vram, Number(from.context_window) || NORMAL_CONTEXT);
  return same(values, { gpu_cache_mib: room(values) }) ? { ...next, gpu_cache_mib: room(next) } : next;
}

/** Options that this app's chat follows without a restart. */
export const atOnce = (control: Control): boolean => control.dests.every((dest) => dest in SENT || THINKING.includes(dest));

// ---- The chat ---------------------------------------------------------------

/** Options the chat sends with every message, so they work without a restart. */
const SENT: Record<string, keyof GenerationSettings> = {
  max_new_tokens: "maxTokens", temperature: "temperature", top_k: "topK", top_p: "topP", min_p: "minP",
  repetition_penalty: "repetitionPenalty", presence_penalty: "presencePenalty",
  frequency_penalty: "frequencyPenalty", penalty_window: "penaltyWindow",
};
const THINKING = ["reasoning_effort", "thinking_budget"];

/** The chat's settings as the options say; only what differs from `now`. */
export function chatChanges(values: Values, props: PropsPayload | null, now: GenerationSettings): Partial<GenerationSettings> {
  if (!props) return {};
  const want: Partial<Record<keyof GenerationSettings, unknown>> = {};
  for (const [dest, key] of Object.entries(SENT)) {
    const value = Number(set(values[dest]) ? values[dest] : props.generation_defaults?.[dest] ?? NaN);
    if (Number.isFinite(value)) want[key] = value;
  }
  const cap = Math.min(props.context_window ?? Infinity, props.max_output_tokens ?? Infinity);
  if (typeof want.maxTokens === "number") want.maxTokens = Math.min(want.maxTokens, cap);
  const effort = set(values.reasoning_effort) ? String(values.reasoning_effort) : "auto";
  want.thinking = effort !== "none";
  want.reasoningEffort = (effort === "none" ? "auto" : effort) as ReasoningEffort;
  want.reasoningBudget = Number(values.thinking_budget) || null;
  return Object.fromEntries(Object.entries(want).filter(([key, value]) => now[key as keyof GenerationSettings] !== value));
}

/** Of the options changed since the model started, those that wait for a restart. */
export function waiting(pending: string[], values: Values): string[] {
  return pending.filter((dest) => !((dest in SENT || THINKING.includes(dest)) && set(values[dest])));
}
