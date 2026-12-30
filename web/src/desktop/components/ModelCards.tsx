import { Fragment, useEffect, useState } from "react";
import { Cpu, Layers, Play } from "lucide-react";
import { useDesk, gb } from "../state";
import type { Values } from "../api";
import { useModelInfo } from "../pages/OptionsSheet";
import { useJob, latestJob } from "./useJob";

export function PlanCard({ values }: { values: Values }) {
  const call = useDesk((s) => s.call);
  const model = useDesk((s) => s.snapshot?.model);
  const running = useDesk((s) => s.snapshot?.status === "running");
  const [jobId, setJobId] = useState<string | null>(null);
  const job = useJob(jobId);
  useEffect(() => {
    void latestJob("plan").then((j) => j && setJobId(j.id));
  }, []);
  const run = async () => {
    const r = await call<{ ok: boolean; job?: string }>("/api/jobs/run", { command: "plan", values });
    if (r?.ok && r.job) setJobId(r.job);
  };
  const notes = job?.log.filter((l) => l.startsWith("[flyweight]")).map((l) => l.replace("[flyweight] ", "")) ?? [];
  return (
    <section className="d-card">
      <div className="d-card__head">
        <Layers size={16} /><h3>Memory plan</h3>
        <span className="d-spacer" />
        {job?.state === "running" ? (
          <button className="button button--small" onClick={() => void call("/api/jobs/cancel", { id: job.id })}>Cancel</button>
        ) : (
          <button className="button button--small" disabled={!model?.ok} onClick={() => void run()}>
            <Play size={13} />{job ? "Run again" : "Preview"}
          </button>
        )}
      </div>
      <p className="d-muted d-small">
        Loads the model with these settings and shows what lands on the GPU and in RAM, without serving.
        {running && " The running model holds memory, so the plan sees less free."}
      </p>
      {job?.state === "running" && <div className="d-bar"><i /></div>}
      {job?.state === "done" && <pre className="d-pre">{job.stdout.trim()}</pre>}
      {job?.state === "failed" && <div className="d-alert d-alert--error">{job.error}</div>}
      {notes.length > 0 && job?.state !== "running" && (
        <details className="d-details"><summary>Placement notes ({notes.length})</summary>
          <ul className="d-notes">{notes.map((n, i) => <li key={i}>{n}</li>)}</ul>
        </details>
      )}
    </section>
  );
}

export function ModelCard() {
  const snapshot = useDesk((s) => s.snapshot);
  const info = useModelInfo();
  if (!snapshot?.model.ok) return null;
  const params = info?.parameters ?? 0;
  return (
    <section className="d-card">
      <div className="d-card__head"><Cpu size={16} /><h3>Model</h3></div>
      {!info ? (
        <p className="d-muted d-small">Reading the model's metadata…</p>
      ) : (
        <>
          <div className="d-kv">
            <span>Architecture</span><b>{info.architecture || "—"}</b>
            <span>Parameters</span><b>{params >= 1e9 ? `${(params / 1e9).toFixed(1)} B` : `${(params / 1e6).toFixed(0)} M`}</b>
            <span>File</span><b>{gb(info.file_size)}</b>
            {Object.entries(info.config).filter(([k]) => k !== "architecture").map(([k, v]) => (
              <Fragment key={k}><span>{k.replace(/_/g, " ")}</span><b>{String(v)}</b></Fragment>
            ))}
          </div>
          {info.quant_mix.length > 0 && (
            <div className="d-mix" title="Share of the file by tensor type">
              {info.quant_mix.map((q) => (
                <span key={q.type} style={{ flexGrow: Math.max(q.share, 0.02) }} className="d-mix__part">
                  {q.share > 0.08 ? `${q.type} ${Math.round(q.share * 100)}%` : ""}
                </span>
              ))}
            </div>
          )}
        </>
      )}
    </section>
  );
}
