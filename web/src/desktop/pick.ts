// What the first page offers: a short row of models from lightest to
// smartest, each one worth its extra memory, chosen for this computer.
import type { CatalogEntry, DownloadJob, Estimate, LocalModel, Snapshot } from "./api";

/** People read about 4 words a second, and a word is about 1.33 tokens. */
const READING_WORDS = 4;
const WORDS_PER_TOKEN = 0.75;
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

export function feel(tokens: number): string {
  const times = (tokens * WORDS_PER_TOKEN) / READING_WORDS;
  if (times < 0.8) return "Slower than you read";
  if (times < 1.5) return "About as fast as you read";
  if (times < 2.5) return "About twice as fast as you read";
  return `About ${Math.round(times)} times faster than you read`;
}

/** Where a speed sits on the dial, 0 to 1, on a scale where doubling is a step. */
export function dial(tokens: number): number {
  const value = Math.log(Math.max(tokens, 2) / 2) / Math.log(200);
  return Math.min(1, value);
}
export const READING_DIAL = dial(READING_WORDS / WORDS_PER_TOKEN);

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
