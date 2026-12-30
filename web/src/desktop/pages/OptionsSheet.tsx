import { useEffect, useRef, useState } from "react";
import { ChevronRight } from "lucide-react";
import { useDesk, useModel, useOptions } from "../state";
import { useStore, type ThemePreference } from "../../store";
import { apply, questions, waiting } from "../answers";
import { setChat } from "../chat";
import { Sheet } from "../components/Sheet";
import { Segments, Switch } from "../components/Segments";

const THEMES: Array<{ id: ThemePreference; label: string }> = [
  { id: "light", label: "Light" }, { id: "dark", label: "Dark" }, { id: "system", label: "Auto" },
];

/** The model's own facts, read from its file once. */
export function useModelInfo() {
  const info = useDesk((s) => s.snapshot?.modelInfo ?? null);
  const path = useDesk((s) => (s.snapshot?.model.ok ? s.snapshot.model.path : ""));
  const call = useDesk((s) => s.call);
  const asked = useRef("");
  useEffect(() => {
    if (path && !info && asked.current !== path) {
      asked.current = path;
      void call("/api/inspect", { path });
    }
  }, [path, info, call]);
  return info;
}

export function OptionsSheet() {
  const snapshot = useDesk((s) => s.snapshot);
  const edit = useDesk((s) => s.edit);
  const call = useDesk((s) => s.call);
  const restart = useDesk((s) => s.restart);
  const setPage = useDesk((s) => s.setPage);
  const openAdvanced = useDesk((s) => s.openAdvanced);
  const values = useOptions();
  const model = useModel();
  const info = useModelInfo();
  const [compared, setCompared] = useState("");
  const about = useStore((s) => s.settings.systemPrompt);
  const theme = useStore((s) => s.theme);
  const setTheme = useStore((s) => s.setTheme);
  if (!snapshot) return null;
  const power = snapshot.settings.power_user;
  const rows = snapshot.model.ok ? questions(values, {
    limit: Number(info?.config.context_length) || 0, experts: Boolean(model?.experts), vram: snapshot.models.machine?.vram ?? 0,
  }) : [];
  const restarting = Boolean(snapshot.nextModel) || snapshot.status === "stopping" || snapshot.status === "loading";
  const wait = snapshot.runningModel !== "" && waiting(snapshot.pending, values).length > 0;
  const failures = snapshot.doctor.lines.filter((l) => l.status === "fail").length;
  return (
    <Sheet side="right" label="Options">
      <div className="w-rows">
        {rows.length > 0 && <h4>For {model?.name}</h4>}
        {rows.map((q) => (
          <section key={q.id} className="w-row">
            <div><h3>{q.title}</h3><p>{q.text}</p></div>
            <Segments label={q.title} items={q.choices.map((c) => ({ label: c.label, on: c.on, pick: () => { if (!c.on) edit(apply(values, c.change)); } }))} />
            <button className="w-text" aria-expanded={compared === q.id} onClick={() => setCompared(compared === q.id ? "" : q.id)}>{compared === q.id ? "Hide" : "Compare the choices"}</button>
            {compared === q.id && <dl className="w-compare">{q.choices.map((c) => <div key={c.label}><dt>{c.label}</dt><dd>{c.about}</dd></div>)}</dl>}
          </section>
        ))}
        {rows.length > 0 && (
          <button className="w-link w-link--best" onClick={() => setPage("best")}>
            <span><b>Make it faster</b><small>{snapshot.jobs.some((j) => j.command === "tune" && j.state === "running") ? "Testing now" : "Finds the best settings for this computer, and what each one costs you"}</small></span><ChevronRight size={20} />
          </button>
        )}
        <section className="w-row">
          <label htmlFor="about"><h3>Anything it should always know?</h3></label>
          <textarea id="about" rows={2} value={about} placeholder="For example: answer in Hebrew, keep it short" onChange={(e) => setChat({ systemPrompt: e.target.value })} />
        </section>
        <h4 className="w-rule">For the app</h4>
        <section className="w-row">
          <h3>Look</h3>
          <Segments label="Look" items={THEMES.map((t) => ({ label: t.label, on: theme === t.id, pick: () => setTheme(t.id) }))} />
        </section>
        <div>
          <button className="w-link" onClick={() => setPage("connect")}>
            <span><b>Use it in another app</b><small>The address for opencode and other tools</small></span><ChevronRight size={20} />
          </button>
          <button className="w-link" onClick={() => setPage("system")}>
            <span><b>Check my computer</b>{failures > 0 ? <small className="w-bad">{failures} problem{failures > 1 ? "s" : ""} found</small> : <small>Finds what is missing</small>}</span><ChevronRight size={20} />
          </button>
        </div>
        <section className="w-power">
          <div className="w-power__top">
            <div><h3>Power user mode</h3><p>Every option and what it does, live numbers, tools and the log.</p></div>
            <Switch label="Power user mode" on={power} set={(on) => void call("/api/settings", { power_user: on })} />
          </div>
          {power && <button className="h-go" onClick={() => openAdvanced("options")}>Open Advanced</button>}
        </section>
      </div>
      {(wait || restarting) && (
        <div className="w-apply" role="status">
          <span>{restarting ? "Restarting the model" : "The model has to restart for this. Your chat stays."}</span>
          <button className="button button--primary" disabled={restarting} onClick={() => void restart()}>{restarting ? "One moment" : "Restart now"}</button>
        </div>
      )}
    </Sheet>
  );
}
