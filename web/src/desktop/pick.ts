// What the first page offers: a short row of models from lightest to
// smartest, each one worth its extra memory, chosen for this computer.
import type { CatalogEntry, DownloadJob, Estimate, LocalModel, Machine, Snapshot } from "./api";

/** People read about 4 words a second, and a word is about 1.33 tokens. */
const READING_WORDS = 4;
export const WORDS_PER_TOKEN = 0.75;
/** Slower than this is no fun to wait for, so it is not suggested. */
const USABLE_TOKENS = 6.5;

export interface Stop {
  key: string;
  name: string;
  description: string;
  path: string; // "" until it is downloaded
  entry: CatalogEntry | null;
  size: number;
  quant: string;
  estimate: Estimate | null;
  tokens: number | null; // measured here if it ran before, else the estimate
  measured: boolean;
  rank: number;
  /** Free disk space it still needs, when there is too little of it. */
  needsSpace: boolean;
}

export const words = (tokens: number): number => {
  const value = tokens * WORDS_PER_TOKEN;
  return value < 10 ? Math.round(value * 10) / 10 : Math.round(value);
};

/** Under this many times reading speed, you sit and wait for the words. */
const SLOW = 0.8;

function memoryOf(stop: Stop): number {
  return stop.estimate ? stop.estimate.gpu + stop.estimate.ram : stop.size;
}

function toStop(entry: CatalogEntry | null, local: LocalModel | null, diskFree: number): Stop {
  const estimate = local?.estimate ?? entry?.estimate ?? null;
  const size = local?.size ?? entry?.size ?? 0;
  return {
    key: entry?.id ?? local!.path,
    name: entry?.name ?? local!.name,
    description: entry?.description ?? "A model file you opened on this computer.",
    path: local?.path ?? "",
    entry,
    size,
    quant: local?.quant ?? "",
    estimate,
    tokens: local?.measured ?? estimate?.tokens ?? null,
    measured: local?.measured !== undefined,
    rank: entry?.rank ?? 0,
    needsSpace: !local && diskFree > 0 && size > diskFree - 2 * 2 ** 30,
  };
}

/** The models on the dial, and which one is the best this computer runs well. */
export function stopsFor(snapshot: Pick<Snapshot, "settings" | "model" | "models">, picked = ""): { stops: Stop[]; best: string } {
  const { machine, catalog, local } = snapshot.models;
  const wanted = picked || (snapshot.model.ok ? snapshot.model.path : "");
  const room = machine ? machine.vram + machine.ram * 0.75 : Infinity;
  const all: Stop[] = [];
  for (const entry of catalog) {
    const files = local.filter((m) => m.id === entry.id);
    const file = files.find((m) => m.path === wanted)
      ?? [...files].sort((a, b) => b.modified - a.modified)[0] ?? null;
    if (file || entry.available) all.push(toStop(entry, file, machine?.disk_free ?? 0));
  }
  const fits = all.filter((s) => memoryOf(s) <= room);
  let good = fits.filter((s) => (s.tokens ?? 0) >= USABLE_TOKENS);
  if (!good.length) good = [...fits].sort((a, b) => memoryOf(a) - memoryOf(b)).slice(0, 1);

  // Going right must always buy a smarter model.
  const byMemory = [...good].sort((a, b) => memoryOf(a) - memoryOf(b) || b.rank - a.rank);
  const stops: Stop[] = [];
  for (const stop of byMemory) {
    if (!stops.length || stop.rank > stops[stops.length - 1].rank) stops.push(stop);
  }
  const ready = stops.filter((s) => !s.needsSpace);
  const best = (ready.length ? ready : stops).at(-1)?.key ?? "";

  // The model someone chose is always there, whatever we think of it.
  if (wanted && !stops.some((s) => s.path === wanted)) {
    const mine = local.find((m) => m.path === wanted);
    if (mine) {
      const stop = all.find((s) => s.path === wanted) ?? toStop(null, mine, 0);
      const at = stops.findIndex((s) => memoryOf(s) > memoryOf(stop));
      stops.splice(at < 0 ? stops.length : at, 0, stop);
    }
  }
  return { stops, best };
}

/** The one line over a model's name. */
export function why(stop: Stop, best: string, first: boolean, vram: number): string {
  if (stop.key === best) return "Best for this computer";
  if (!stop.entry) return "Your own model";
  if ((stop.tokens ?? USABLE_TOKENS) < USABLE_TOKENS) return "Slow on this computer";
  if (first) return "The lightest choice";
  if (vram && stop.estimate) {
    if (stop.estimate.gpu / vram > 0.8) return stop.estimate.ram > 2 ** 30 ? "Uses your graphics card and memory" : "Fills your graphics card";
    if (stop.estimate.gpu / vram < 0.5) return "Leaves room for other apps";
  }
  return "A balanced choice";
}

/** How long something takes, the way people say it. */
export function took(seconds: number, rough = false): string {
  if (seconds < 1) return "Under a second";
  if (seconds < 55) {
    const n = Math.round(seconds);
    return `${rough ? "About " : ""}${n} second${n === 1 ? "" : "s"}`;
  }
  const hours = seconds >= 5400;
  const n = Math.round(seconds / (hours ? 3600 : 60));
  return `About ${n} ${hours ? "hour" : "minute"}${n === 1 ? "" : "s"}`;
}

// What everyday things come to, in tokens. How much a model thinks varies a
// lot, so the times that include thinking are only a guide.
const SHORT_ANSWER = 130;
const LONG_ANSWER = 600;
const PAGE = 670;
const QUICK_THINKING = 400;
const HARD_THINKING = 1400;

export interface Row { label: string; value: string; note?: string }
export interface Expectations { slow: boolean; verdict: string; rows: Row[] }

/** What using a model will be like on this computer, in plain words. */
export function expectations(stop: Stop, machine: Machine | null): Expectations {
  const rows: Row[] = [];
  const thinks = stop.entry?.tags?.includes("Thinking") ?? false;
  let verdict = "Run it once to see its speed.";
  let slow = false;
  if (stop.tokens) {
    const rate = stop.tokens;
    const times = (rate * WORDS_PER_TOKEN) / READING_WORDS;
    slow = times < SLOW;
    verdict = `${stop.measured ? "" : "About "}${words(rate)} words a second${stop.measured ? ", measured here" : ""}. ${
      slow ? "You will wait for it: that is slower than you read."
        : times < 1.5 ? "That is about as fast as you read."
        : times < 2.5 ? "That is about twice as fast as you read."
        : `That is ${Math.round(times)} times faster than you read.`}`;
    const quick = took(SHORT_ANSWER / rate).toLowerCase();
    rows.push(
      { label: "A quick question", value: took((SHORT_ANSWER + (thinks ? QUICK_THINKING : 0)) / rate, thinks),
        note: thinks ? `It thinks first. Without thinking: ${quick}.` : undefined },
      { label: "A hard question", value: took((LONG_ANSWER + (thinks ? HARD_THINKING : 0)) / rate, true),
        note: thinks ? "It thinks for longer, then answers." : stop.entry ? "It answers without thinking first, so check the result." : undefined },
      { label: "A page of text", value: `${took(PAGE / rate)} to write` },
    );
  }
  if (stop.entry?.good) rows.push({ label: "Good at", value: stop.entry.good });
  if (stop.entry?.weak) rows.push({ label: "Weak at", value: stop.entry.weak });
  if (stop.estimate && machine) {
    const { gpu, ram } = stop.estimate;
    const size = (bytes: number) => (bytes / 2 ** 30).toFixed(0);
    const uses = [
      machine.vram > 0 && gpu > 2 ** 28 ? `${size(gpu)} of ${size(machine.vram)} GB on the graphics card` : "",
      ram > 2 ** 28 ? `${size(ram)} of ${size(machine.ram)} GB of memory` : "",
    ].filter(Boolean);
    rows.push({
      label: "While it runs",
      value: machine.vram > 0 && gpu / machine.vram > 0.8 ? "Close your games first" : ram / machine.ram > 0.4 ? "Close big programs first" : "Room for other apps",
      note: uses.length ? `Uses ${uses.join(" and ")}.${gpu > 2 ** 28 ? "" : " The processor does all the work, so the fan may get loud."}` : undefined,
    });
  }
  return { slow, verdict, rows };
}

/** How long a download takes on a common home connection. */
export const downloadTime = (bytes: number): string => `${took((bytes * 8) / 100e6)} to download at 100 Mbit/s`;

/** The download that will bring this model, if one is under way. */
export function jobFor(stop: Stop, downloads: DownloadJob[]): DownloadJob | null {
  if (!stop.entry || stop.path) return null;
  const file = stop.entry.files?.[0]?.path;
  return downloads.find((j) => j.repo === stop.entry!.repo && j.state !== "done" && (!file || j.files[0]?.path === file)) ?? null;
}

export function timeLeft(job: DownloadJob): string {
  if (!job.speed) return "";
  const s = (job.total - job.done) / job.speed;
  return s < 60 ? "under a minute left" : s < 3600 ? `${Math.round(s / 60)} min left` : `${(s / 3600).toFixed(1)} h left`;
}
