// "Get the most out of it": what the settings search (`flyweight tune
// --advise`) reports while it runs, and what the choices made from it add up
// to. The search measures every setting on its own; the totals here are the
// product of the ones switched on, until the choice is measured as a whole.
import { create } from "zustand";
import type { Scalar, Values } from "./api";
import { apply, TOKENS_PER_PAGE } from "./answers";
import type { Change } from "./options";

export const WORDS = 0.75;
const NOISE = 0.04;
const PAGES = 50;

export interface Lever {
  id: string;
  /** Only one lever of a group can be on. */
  group: string;
  free: boolean;
  /** Free: adopted by the search. Others: already on in the settings it started from. */
  on: boolean;
  name: string;
  line: string;
  cost: string;
  changes: Record<string, Scalar | null>;
  restore: Record<string, Scalar | null>;
  /** How much faster with it: 1.25 is a quarter more. */
  reply: number;
  read: number;
  /** Tokens of thinking it allows. */
  limit?: number;
}

export interface Row { flags: string; ok: boolean; prompt: number; decode: number; error: string }
export interface Step { name: string; text: string; result?: string; good?: "yes" | "no" | "maybe" }

export interface Search {
  steps: Step[];
  /** Seconds, as of the last step; 0 while it is not known. */
  left: number;
  base: { reply: number; read: number; promptTokens: number } | null;
  levers: Lever[];
  useless: Array<{ name: string; why: string }>;
  rows: Row[];
  thinking: { thinking: number; answer: number; cut: boolean } | null;
  /** Why the model did not start. */
  failed: string;
  /** What got in the way: "Blender started using the graphics card". */
  disturbed: string;
  slowed: boolean;
  stopped: string;
  checked: { ok: boolean; reply: number; read: number; error: string; busy?: boolean } | null;
}

/** The events in a job's log. */
export function readSearch(log: string[]): Search {
  const s: Search = { steps: [], left: 0, base: null, levers: [], useless: [], rows: [], thinking: null, failed: "", disturbed: "", slowed: false, stopped: "", checked: null };
  for (const line of log) {
    if (!line.startsWith("[tune] {")) continue;
    let e;
    try {
      e = JSON.parse(line.slice(7));
    } catch {
      continue; // cut off when the search was stopped
    }
    const last = s.steps[s.steps.length - 1];
    if (e.event === "step") { s.steps.push({ name: e.name, text: e.text }); s.left = e.left; }
    else if (e.event === "result" && last) { last.result = e.text; last.good = e.good; }
    else if (e.event === "baseline") s.base = { reply: e.reply, read: e.read, promptTokens: e.prompt_tokens };
    else if (e.event === "lever") s.levers.push(e);
    else if (e.event === "useless") s.useless.push({ name: e.name, why: e.why });
    else if (e.event === "row") s.rows.push(e);
    else if (e.event === "thinking") s.thinking = e;
    else if (e.event === "failed") s.failed = e.error;
    else if (e.event === "disturbed") s.disturbed = e.why;
    else if (e.event === "slowed") s.slowed = true;
    else if (e.event === "end") s.stopped = e.stopped;
    else if (e.event === "checked") s.checked = e;
  }
  return s;
}

export type On = Record<string, boolean>;

export const startOn = (levers: Lever[]): On => Object.fromEntries(levers.map((l) => [l.id, l.on]));

/** Flip one, and switch off what cannot be on beside it. */
export function flip(levers: Lever[], on: On, id: string): On {
  const lever = levers.find((l) => l.id === id);
  const next = { ...on, [id]: !on[id] };
  if (next[id] && lever?.group) {
    for (const other of levers) if (other.id !== id && other.group === lever.group) next[other.id] = false;
  }
  return next;
}

/** What the switches change in the settings the search started from. */
export function changesOf(levers: Lever[], on: On): Change {
  const plain = (c: Lever["changes"]) => Object.fromEntries(Object.entries(c).map(([k, v]) => [k, v ?? undefined])) as Change;
  let out: Change = {};
  // What is switched off goes first: another of its group may set the same option.
  for (const l of levers) if (!l.free && l.on && !on[l.id]) out = { ...out, ...plain(l.restore) };
  for (const l of levers) if (on[l.id] && (l.free || !l.on)) out = { ...out, ...plain(l.changes) };
  return out;
}

export const chosen = (values: Values, levers: Lever[], on: On): Values => apply(values, changesOf(levers, on));

export const same = (a: Values, b: Values): boolean =>
  [...new Set([...Object.keys(a), ...Object.keys(b)])].every((k) => JSON.stringify(a[k] ?? null) === JSON.stringify(b[k] ?? null));

const solid = (gain: number) => (Math.abs(gain - 1) < NOISE ? 1 : gain);

export interface Totals {
  /** Words a second. */
  reply: number;
  /** Seconds for a hard question, when the model thinks. */
  hard: number | null;
  /** Seconds to read 50 pages, or a short question when only those were timed. */
  read: number;
}

/** What to expect with these switches; `measured` replaces the arithmetic. */
export function totals(s: Search, on: On, measured?: { reply: number; read: number } | null): Totals {
  const base = s.base!;
  let { reply, read } = base;
  let limit = Infinity;
  for (const l of s.levers) {
    // The settings the search started from already include the costly ones that were on.
    const power = l.free || !l.on ? Number(Boolean(on[l.id])) : on[l.id] ? 0 : -1;
    reply *= solid(l.reply) ** power;
    read *= solid(l.read) ** power;
    if (l.limit && on[l.id]) limit = l.limit;
  }
  if (measured) ({ reply, read } = measured);
  const t = s.thinking;
  return {
    reply: reply * WORDS,
    hard: t && (Math.min(t.thinking, limit) + t.answer) / reply,
    read: (long(s) ? PAGES * TOKENS_PER_PAGE : base.promptTokens) / read,
  };
}

/** Whether a long text was timed; short ones say nothing about reading 50 pages. */
export const long = (s: Search): boolean => (s.base?.promptTokens ?? 0) >= 4000;

export function gainOf(l: Lever, s: Search): string {
  const parts = [];
  const percent = (g: number) => Math.round(Math.abs(g - 1) * 100);
  if (solid(l.reply) !== 1) parts.push(`${l.reply > 1 ? "+" : "−"}${percent(l.reply)}% replies`);
  if (Math.abs(l.read - 1) >= 2 * NOISE) parts.push(`reads ${percent(l.read)}% ${l.read > 1 ? "faster" : "slower"}`);
  if (l.limit && s.thinking) {
    const share = (l.limit + s.thinking.answer) / (s.thinking.thinking + s.thinking.answer);
    parts.push(`hard questions ${s.thinking.cut ? "at least " : ""}${Math.round((1 - share) * 100)}% sooner`);
  }
  return parts.join(", ") || "No gain here";
}

export function headline(was: Totals, now: Totals, changed: boolean): string {
  const reply = Math.round((now.reply / was.reply - 1) * 100);
  if (reply >= 3) return `${reply}% faster replies`;
  if (reply <= -3) return `${-reply}% slower replies`;
  if (was.read / now.read >= 1.08) return `Reads ${Math.round((was.read / now.read - 1) * 100)}% faster`;
  if (was.hard && now.hard && now.hard < was.hard * 0.92) return "Hard answers come sooner";
  return changed ? "About the same speed" : "The speed you have now";
}

/** A number people can read at a glance. */
export const round = (n: number): string => (n < 10 ? n.toFixed(1).replace(/\.0$/, "") : Math.round(n).toLocaleString());

export function minutesLeft(seconds: number): string {
  if (seconds < 50) return "Less than a minute left";
  const minutes = Math.ceil(seconds / 60);
  return `About ${minutes} minute${minutes === 1 ? "" : "s"} left`;
}

/** Kept outside the page, so that leaving it loses nothing. */
interface BestState {
  use: "chat" | "code" | "documents";
  minutes: 5 | 20;
  /** The search, and the check of what was chosen from it. */
  job: string;
  check: string;
  model: string;
  /** The model's settings when the search started. */
  values: Values;
  /** Null until a switch was touched. */
  on: On | null;
  /** The model was running, so it is started again afterwards. */
  resume: boolean;
  phase: "ask" | "search" | "check" | "used";
  error: string;
}

export const useBest = create<BestState>()(() => ({
  use: "chat", minutes: 5, job: "", check: "", model: "", values: {}, on: null, resume: false, phase: "ask", error: "",
}));
