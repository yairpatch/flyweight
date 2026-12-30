// Desktop app state: the backend snapshot (polled), the engine option
// schemas (fetched once), the options being edited, what is on screen, and a toast. The chat keeps using the
// chat UI's own store (../store), pointed at the running engine.
import { create } from "zustand";
import { desk, type LogLine, type Schemas, type Snapshot, type Values } from "./api";
import { invalid } from "./options";

/** What fills the window. The chat is home; the rest lead back to it. */
export type Page = "chat" | "models" | "connect" | "system" | "advanced" | "best";
/** What slides over the chat. */
export type Sheet = "" | "model" | "options" | "chats";
export type Tab = "options" | "live" | "tools" | "log";

export interface DeskToast {
  id: number;
  text: string;
  kind: "info" | "error" | "ok";
}

interface DeskState {
  snapshot: Snapshot | null;
  logs: LogLine[];
  schemas: Schemas | null;
  page: Page;
  sheet: Sheet;
  tab: Tab;
  /** The tool open in Advanced, "" for the list of them. */
  tool: string;
  /** The message in the box goes out as soon as the model is ready. */
  queued: boolean;
  /** Options changed here and not saved yet, and the model they are for. */
  draft: Values | null;
  draftModel: string;
  connected: boolean;
  toasts: DeskToast[];
  /** The local model file the model choice shows, when one was picked elsewhere. */
  picked: string;
  setPage: (page: Page) => void;
  setSheet: (sheet: Sheet) => void;
  openAdvanced: (tab: Tab, tool?: string) => void;
  /** Change the options of the selected model; they are saved after a moment. */
  edit: (values: Values) => void;
  save: () => Promise<void>;
  restart: () => Promise<void>;
  showModel: (path: string) => void;
  poll: () => Promise<void>;
  loadSchemas: () => Promise<void>;
  call: <T = Record<string, unknown>>(path: string, body?: unknown) => Promise<T | null>;
  toast: (text: string, kind?: DeskToast["kind"]) => void;
  clearLogs: () => void;
}

let lastSeq = 0;
let saveTimer = 0;
let toastId = 0;

export const useDesk = create<DeskState>()((set, get) => ({
  snapshot: null,
  logs: [],
  schemas: null,
  page: "chat",
  sheet: "",
  tab: "options",
  tool: "",
  queued: false,
  draft: null,
  draftModel: "",
  connected: true,
  toasts: [],
  picked: "",

  setPage: (page) => set({ page, sheet: "" }),
  setSheet: (sheet) => set({ sheet }),
  openAdvanced: (tab, tool = "") => set({ page: "advanced", sheet: "", tab, tool }),
  showModel: (path) => set({ picked: path, page: "chat", sheet: "model" }),

  edit: (values) => {
    set({ draft: values, draftModel: get().snapshot?.settings.model ?? "" });
    window.clearTimeout(saveTimer);
    saveTimer = window.setTimeout(() => void get().save(), 400);
  },
  save: async () => {
    window.clearTimeout(saveTimer);
    const { draft, draftModel, schemas, call, poll } = get();
    if (!draft) return;
    const options = schemas?.serve.groups.flatMap((g) => g.options) ?? [];
    if (options.some((o) => invalid(o, draft[o.dest] ?? undefined))) return; // the field says why
    if (!(await call("/api/profile", { model: draftModel, values: draft }))) return;
    await poll();
    if (get().draft === draft) set({ draft: null });
  },
  restart: async () => {
    await get().save();
    await get().call("/api/restart");
  },

  poll: async () => {
    try {
      const fresh = await desk<Snapshot>(`/api/state?since=${lastSeq}`);
      lastSeq = fresh.lastSeq;
      const logs = fresh.logs.length ? [...get().logs, ...fresh.logs].slice(-4000) : get().logs;
      if (!get().connected) get().toast("Reconnected", "ok");
      set({ snapshot: fresh, logs, connected: true });
      if (fresh.notice) get().toast(fresh.notice, "ok");
    } catch {
      if (get().connected) get().toast("Lost contact with Flyweight. Is it still running?", "error");
      set({ connected: false });
    }
  },

  loadSchemas: async () => {
    try {
      set({ schemas: await desk<Schemas>("/api/schema") });
    } catch {
      /* retried on the next visit to a page that needs it */
    }
  },

  call: async <T,>(path: string, body: unknown = {}) => {
    try {
      const result = await desk<T & { ok?: boolean; error?: string }>(path, body);
      if (result && result.ok === false && result.error) get().toast(result.error, "error");
      void get().poll();
      return result as T;
    } catch (error) {
      get().toast(error instanceof Error ? error.message : String(error), "error");
      return null;
    }
  },

  toast: (text, kind = "info") => {
    const id = ++toastId;
    set({ toasts: [...get().toasts, { id, text, kind }].slice(-4) });
    window.setTimeout(() => set({ toasts: get().toasts.filter((t) => t.id !== id) }), kind === "error" ? 7000 : 3200);
  },

  clearLogs: () => set({ logs: [] }),
}));

// ---- Formatting -----------------------------------------------------------

export function gb(bytes: number | null | undefined, digits = 1): string {
  if (bytes == null || !Number.isFinite(bytes)) return "—";
  if (bytes >= 2 ** 30) return `${(bytes / 2 ** 30).toFixed(digits)} GB`;
  if (bytes >= 2 ** 20) return `${Math.round(bytes / 2 ** 20)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

export function clock(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  return s >= 3600
    ? `${Math.floor(s / 3600)}:${String(Math.floor((s % 3600) / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`
    : `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

const NONE: Values = {};
/** The selected model's options, with the changes made here a moment ago. */
export function useOptions(): Values {
  return useDesk((s) => (s.draft && s.draftModel === s.snapshot?.settings.model ? s.draft : s.snapshot?.profile ?? NONE));
}

/** The model people see named: the running one, else the selected one. */
export function useModel(): { name: string; path: string; tokens: number | null; measured: boolean; experts: boolean } | null {
  const snapshot = useDesk((s) => s.snapshot);
  const path = snapshot?.nextModel || snapshot?.runningModel || (snapshot?.model.ok ? snapshot.model.path : "");
  if (!snapshot || !path) return null;
  const local = snapshot.models.local.find((m) => m.path === path);
  return {
    path, name: local?.name ?? (snapshot.model.path === path ? snapshot.model.name : path.split(/[\\/]/).pop()!),
    tokens: local?.measured ?? local?.estimate?.tokens ?? null, measured: local?.measured !== undefined,
    experts: Boolean(local?.experts),
  };
}

export function copy(text: string, what = "Copied"): void {
  navigator.clipboard.writeText(text).then(
    () => useDesk.getState().toast(what, "ok"),
    () => useDesk.getState().toast("Could not copy. Select the text and copy it by hand.", "error"));
}
