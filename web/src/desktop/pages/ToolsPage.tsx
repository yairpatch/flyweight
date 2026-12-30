import { useEffect, useMemo, useState } from "react";
import { ChevronLeft, Copy, FlaskConical, Play, Square } from "lucide-react";
import { copy, useDesk, useOptions } from "../state";
import type { JobDetail, Scalar, Values } from "../api";
import { invalid, isDefault, nameOf } from "../options";
import { OptionField } from "../components/OptionField";
import { useJob, latestJob } from "../components/useJob";
import { ModelCard, PlanCard } from "../components/ModelCards";
import { Markdown } from "../../components/Markdown";
import { StatTile, KeyValueTable } from "../../components/charts";
import { SettingsPanel } from "../../components/panels/SettingsPanel";
import { ToolsPanel } from "../../components/panels/ToolsPanel";
import { InspectorPanel } from "../../components/panels/InspectorPanel";
import { TokenizerPanel } from "../../components/panels/TokenizerPanel";

type Tool = "benchmark" | "generate" | "imatrix" | "transcript-audit";

const USES_MODEL: Record<Tool, boolean> = { benchmark: true, generate: true, imatrix: true, "transcript-audit": false };

function seconds(value: unknown): string {
  return typeof value === "number" ? `${value.toFixed(2)} s` : "—";
}

function BenchmarkResult({ result }: { result: Record<string, unknown> }) {
  const rate = result.decode_tokens_per_second as number | undefined;
  const prompt = result.prompt_tokens as number | undefined;
  const first = result.prompt_and_first_token_seconds as number | undefined;
  return (
    <>
      <div className="stat-grid d-stats">
        <StatTile label="Decode" value={rate ? `${rate.toFixed(1)} tok/s` : "—"} />
        <StatTile label="Prompt + first token" value={seconds(first)} hint={`${prompt ?? "?"} prompt tokens`} />
        <StatTile label="Prompt speed" value={first && prompt ? `${Math.round(prompt / first)} tok/s` : "—"} hint="Approximate: includes the first decode step" />
        <StatTile label="Load" value={seconds(result.prepare_seconds)} />
      </div>
      <KeyValueTable rows={[
        ["Execution", String(result.execution ?? "—")],
        ["Generated", `${(result.generated_tokens as unknown[] | undefined)?.length ?? 0} tokens`],
        ["First window", typeof result.decode_first_window_tokens_per_second === "number" ? `${(result.decode_first_window_tokens_per_second as number).toFixed(1)} tok/s` : "—"],
        ["Last window", typeof result.decode_last_window_tokens_per_second === "number" ? `${(result.decode_last_window_tokens_per_second as number).toFixed(1)} tok/s` : "—"],
        ["Median step", typeof result.decode_median_seconds === "number" ? `${((result.decode_median_seconds as number) * 1000).toFixed(1)} ms` : "—"],
        ["Request", seconds(result.request_seconds)],
      ]} />
      {typeof result.generated_text === "string" && result.generated_text && (
        <details className="d-details"><summary>Generated text</summary><pre className="d-pre d-pre--wrap">{result.generated_text}</pre></details>
      )}
    </>
  );
}

function JobView({ job, title }: { job: JobDetail; title: string }) {
  const call = useDesk((s) => s.call);
  const command = `flyweight ${job.argv.join(" ")}`;
  const elapsed = (job.ended || Date.now() / 1000) - job.started;
  return (
    <section className="d-card">
      <div className="d-card__head">
        <FlaskConical size={16} /><h3>{title}</h3>
        <span className={`d-state d-state--${job.state}`}>{job.state} · {elapsed.toFixed(0)} s</span>
        <span className="d-spacer" />
        <button className="d-iconbtn" title="Copy the command" aria-label="Copy the command" onClick={() => copy(command)}><Copy size={14} /></button>
        {job.state === "running" && <button className="button button--small" onClick={() => void call("/api/jobs/cancel", { id: job.id })}><Square size={12} />Stop</button>}
      </div>
      {job.state === "running" && <div className="d-bar"><i /></div>}
      {job.state === "failed" && <div className="d-alert d-alert--error">{job.error}</div>}
      {job.state === "done" && job.command === "benchmark" && typeof job.result === "object" && job.result && (
        <BenchmarkResult result={job.result as Record<string, unknown>} />
      )}
      {job.state === "done" && job.command === "generate" && (
        <div className="d-answer"><Markdown text={job.stdout} /></div>
      )}
      {job.state === "done" && (job.command === "transcript-audit" || job.command === "imatrix") && job.stdout.trim() && (
        <pre className="d-pre d-pre--wrap">{job.stdout}</pre>
      )}
      <details className="d-details" open={job.state === "running"}>
        <summary>Engine output ({job.log.length} lines)</summary>
        <pre className="d-pre d-pre--log">{job.log.slice(-200).join("\n")}</pre>
      </details>
    </section>
  );
}

/** One of the engine's other commands: its options, a button, and what came of it. */
function CommandTool({ tool, title }: { tool: Tool; title: string }) {
  const snapshot = useDesk((s) => s.snapshot);
  const schemas = useDesk((s) => s.schemas);
  const call = useDesk((s) => s.call);
  const [useServer, setUseServer] = useState(true);
  const [mine, setMine] = useState<Values>({});
  const [jobId, setJobId] = useState<string | null>(null);
  const job = useJob(jobId);

  useEffect(() => {
    void latestJob(tool).then((j) => j && setJobId((id) => id ?? j.id));
  }, [tool]);

  const spec = schemas?.[tool];
  const serveDests = useMemo(() => new Set(schemas?.serve.groups.flatMap((g) => g.options.map((o) => o.dest)) ?? []), [schemas]);
  if (!snapshot || !spec) return <div className="d-loading">Loading tools…</div>;
  const usesModel = USES_MODEL[tool];
  const profile = snapshot.profile;
  const effective: Values = { ...(useServer && usesModel ? profile : {}), ...mine };
  const set = (dest: string, value: Scalar | undefined) => {
    const next = { ...mine };
    if (value === undefined) delete next[dest];
    else next[dest] = value;
    setMine(next);
  };
  const options = spec.groups.flatMap((g) => g.options);
  const missing = options.filter((o) => o.positional || (o.required && !o.flag)).filter((o) => o.dest !== "model" || !usesModel)
    .filter((o) => isDefault(o, effective[o.dest] ?? undefined));
  const requiredFlags = options.filter((o) => o.required && o.flag && isDefault(o, effective[o.dest] ?? undefined));
  const bad = options.some((o) => invalid(o, effective[o.dest] ?? undefined));
  const engineRunning = snapshot.status === "running" || snapshot.status === "loading";
  const canRun = (!usesModel || snapshot.model.ok) && !missing.length && !requiredFlags.length && !bad && job?.state !== "running";

  const run = async () => {
    const positional: Record<string, string> = {};
    for (const o of options.filter((x) => x.positional)) {
      const v = effective[o.dest];
      if (v != null && v !== "") positional[o.dest] = String(v);
    }
    const r = await call<{ ok: boolean; job?: string }>("/api/jobs/run", { command: tool, values: effective, positional });
    if (r?.ok && r.job) setJobId(r.job);
  };

  return (
    <>
        {usesModel && (
          <div className="d-toolmodel">
            <label className="d-check"><input type="checkbox" checked={useServer} onChange={(e) => setUseServer(e.target.checked)} />
              Start from the options of this model</label>
            {engineRunning && <span className="d-warn">The model is running and holds memory. Stop it for clean numbers.</span>}
          </div>
        )}
        <div className="d-grid2 d-grid2--tool">
          <div>
            {spec.groups.map((g) => {
              const opts = g.options.filter((o) => !(o.dest === "model" && usesModel));
              // Options shared with serve are already in the server settings;
              // show the command's own ones first and fold the shared ones.
              const own = opts.filter((o) => !serveDests.has(o.dest) || !usesModel || o.positional);
              const shared = opts.filter((o) => !own.includes(o));
              if (!own.length && !shared.length) return null;
              return (
                <section key={g.title} className="d-group">
                  <h3>{g.title.charAt(0).toUpperCase() + g.title.slice(1)}</h3>
                  {own.map((o) => <OptionField key={o.dest} spec={o} value={effective[o.dest] ?? undefined} onChange={(v) => set(o.dest, v)} />)}
                  {shared.length > 0 && (
                    <details className="d-details">
                      <summary>{shared.length} option{shared.length > 1 ? "s" : ""} shared with the model</summary>
                      {shared.map((o) => <OptionField key={o.dest} spec={o} value={effective[o.dest] ?? undefined} onChange={(v) => set(o.dest, v)} />)}
                    </details>
                  )}
                </section>
              );
            })}
          </div>
          <div className="d-toolside">
            <button className="button button--primary d-runwide" disabled={!canRun} onClick={() => void run()}>
              <Play size={17} />Run
            </button>
            {(missing.length > 0 || requiredFlags.length > 0) && (
              <p className="d-small d-warn">Needs {[...missing, ...requiredFlags].map(nameOf).join(", ")}.</p>
            )}
            {job ? <JobView job={job} title={title} /> : <p className="d-muted d-small">Results appear here.</p>}
          </div>
        </div>
    </>
  );
}

const TOOLS: Array<{ id: string; title: string; flag?: string; text: string; group: "model" | "chat"; command?: Tool }> = [
  { id: "tune", group: "model", title: "Get the most out of this model", flag: "flyweight tune", text: "Tries different settings on this computer, and shows what each gain costs you. Takes 5 to 20 minutes." },
  { id: "benchmark", group: "model", title: "Speed test", flag: "flyweight benchmark", text: "Measures how fast this model reads and writes with your settings.", command: "benchmark" },
  { id: "plan", group: "model", title: "See where it fits", flag: "flyweight plan", text: "Loads the model and shows what lands on the graphics card and in memory." },
  { id: "about", group: "model", title: "About this model", flag: "flyweight inspect", text: "Its architecture, size and the formats inside its file." },
  { id: "generate", group: "model", title: "Run one prompt", flag: "flyweight generate", text: "Sends a single prompt without opening a chat.", command: "generate" },
  { id: "imatrix", group: "model", title: "Make an importance matrix", flag: "flyweight imatrix", text: "Reads sample text so that small quantizations lose less quality.", command: "imatrix" },
  { id: "transcript-audit", group: "model", title: "Check a transcript", flag: "flyweight transcript-audit", text: "Explains a coding tool's bad edits from a folder of saved requests.", command: "transcript-audit" },
  { id: "replies", group: "chat", title: "Reply settings", text: "Seed, stop words, JSON replies, the API it uses, and presets." },
  { id: "functions", group: "chat", title: "Functions the model can call", text: "Describe a function, and the model asks for it when it needs it." },
  { id: "inspector", group: "chat", title: "Requests", text: "What the chat sent and what came back, word for word." },
  { id: "tokenizer", group: "chat", title: "Tokenizer", text: "See how a text is split into tokens." },
];

function List() {
  const setTool = (tool: string) => useDesk.setState({ tool });
  const setPage = useDesk((s) => s.setPage);
  const ok = useDesk((s) => s.snapshot?.model.ok ?? false);
  const jobs = useDesk((s) => s.snapshot?.jobs);
  const running = (jobs ?? []).filter((j) => j.state === "running").map((j) => j.command);
  return (
    <>
      {(["model", "chat"] as const).map((group) => (
        <section key={group} className="w-tools">
          <h2>{group === "model" ? "The model" : "The chat"}</h2>
          {TOOLS.filter((t) => t.group === group).map((t) => (
            <div key={t.id} className="w-tool">
              <div><h3>{t.title}{t.flag && <code>{t.flag}</code>}</h3><p>{t.text}</p></div>
              <button className="button" aria-label={`Open ${t.title}`} disabled={t.id === "tune" && !ok} onClick={() => (t.id === "tune" ? setPage("best") : setTool(t.id))}>{running.includes(t.id) ? "Running" : "Open"}</button>
            </div>
          ))}
        </section>
      ))}
    </>
  );
}

export function ToolsTab() {
  const tool = useDesk((s) => s.tool);
  const values = useOptions();
  const open = TOOLS.find((t) => t.id === tool);
  if (!open) return <main className="d-scroll"><div className="w-narrow"><List /></div></main>;
  return (
    <main className="d-scroll">
      <div className={open.command ? "d-pagewrap" : "w-narrow"} key={open.id}>
        <button className="w-quiet w-back" onClick={() => useDesk.setState({ tool: "" })}><ChevronLeft size={18} />All tools</button>
        <h2 className="w-title">{open.title}</h2>
        <p className="d-muted">{open.text}</p>
        {open.command && <CommandTool tool={open.command} title={open.title} />}
        {open.id === "plan" && <PlanCard values={values} />}
        {open.id === "about" && <ModelCard />}
        {open.group === "chat" && (
          <div className="panel__body w-panel">
            {open.id === "replies" && <SettingsPanel hosted />}
            {open.id === "functions" && <ToolsPanel />}
            {open.id === "inspector" && <InspectorPanel />}
            {open.id === "tokenizer" && <TokenizerPanel />}
          </div>
        )}
      </div>
    </main>
  );
}
