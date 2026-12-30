import type { ReactNode } from "react";
import { KeyValueTable, Sparkline } from "../../components/charts";
import { Bar } from "../components/Bar";
import { useMonitor } from "../components/useMonitor";
import { gb, useDesk } from "../state";

const num = (value: unknown): number => (typeof value === "number" && Number.isFinite(value) ? value : 0);
const pct = (a: number, b: number) => (b > 0 ? `${Math.round((100 * a) / b)}%` : "none yet");

function Big({ value, children }: { value: string; children: ReactNode }) {
  return <div className="w-big"><b>{value}</b><span>{children}</span></div>;
}

export function LiveTab() {
  const running = useDesk((s) => s.snapshot?.status === "running");
  const { data, history, requests } = useMonitor();
  if (!data) return <div className="d-loading">Reading this computer…</div>;
  const sys = data.system;
  const health = running ? data.health : null;
  const exec = (health?.execution ?? {}) as Record<string, unknown>;
  const prefix = (health?.prefix_cache ?? {}) as Record<string, unknown>;
  const done = requests.filter((r) => r.rate);
  const last = done[done.length - 1];
  const first = [...requests].reverse().find((r) => r.ttft != null);
  const total = sys.memory.total ?? 0;
  const used = total - (sys.memory.available ?? total);
  const reading = num(exec.prefill_nanoseconds) ? num(exec.prefill_tokens) / (num(exec.prefill_nanoseconds) / 1e9) : 0;
  const hits = num(exec.expert_cache_hits), misses = num(exec.expert_cache_misses);
  const drafts = num(exec.mtp_draft_tokens);
  const context = num(health?.context_window);
  const tokens = last ? num(last.prompt) + num(last.out) : 0;
  const slots = data.slots?.slots ?? [];
  const gpu = sys.gpus[0];
  return (
    <main className="d-scroll">
      <div className="w-live-page">
        {running ? (
          <div className="w-bigs">
            <Big value={last ? num(last.rate).toFixed(0) : "–"}>tokens a second</Big>
            <Big value={first ? `${num(first.ttft).toFixed(1)} s` : "–"}>to the first word</Big>
            <Big value={reading ? Math.round(reading).toLocaleString("en-US") : "–"}>prompt tokens a second</Big>
            <Big value={data.readyAt ? `${Math.round(data.readyAt - data.startedAt)} s` : "–"}>to load the model</Big>
          </div>
        ) : <p className="d-muted">No model is running. This is what your computer is doing now.</p>}
        <div className="w-bars">
          {sys.gpus.map((g, i) => g.total ? <Bar key={i} label={sys.gpus.length > 1 ? g.name : "Graphics card"} text={`${gb(g.used)} of ${gb(g.total, 0)}`} share={num(g.used) / g.total} /> : null)}
          {total > 0 && <Bar label="Memory" text={`${gb(used)} of ${gb(total, 0)}`} share={used / total} tone="ram" />}
          {context > 0 && <Bar label="Last conversation" text={`${tokens.toLocaleString("en-US")} of ${context.toLocaleString("en-US")} tokens`} share={tokens / context} />}
          {hits + misses > 0 && <Bar label="Experts found on the card" text={pct(hits, hits + misses)} share={hits / (hits + misses)} tone="ram" />}
        </div>
        <section>
          <h2>Recent replies</h2>
          {!requests.length ? <p className="d-muted">Replies to this chat and to other apps appear here as they finish.</p> : (
            <div className="d-tablewrap">
              <table className="d-table">
                <thead><tr><th scope="col">Time</th><th scope="col">From</th><th scope="col">Prompt tokens</th><th scope="col">Reused</th><th scope="col">Reply tokens</th><th scope="col">Tokens a second</th><th scope="col">First word</th><th scope="col">Ended</th></tr></thead>
                <tbody>
                  {requests.slice(-40).reverse().map((r, i) => (
                    <tr key={`${r.at}-${i}`} className={r.error || /^\d{3}$/.test(r.finish) ? "d-table__bad" : undefined} title={r.error || undefined}>
                      <th scope="row">{r.time}</th><td>{r.endpoint}</td><td>{r.prompt?.toLocaleString("en-US") ?? "–"}</td>
                      <td>{r.cached != null ? `${r.cached}%` : "–"}</td><td>{r.out?.toLocaleString("en-US") ?? "–"}</td><td>{r.rate ?? "–"}</td>
                      <td>{r.ttft != null ? `${r.ttft} s` : "–"}</td><td>{r.finish}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
        {done.length > 1 && (
          <section>
            <h2>Speed of each reply</h2>
            <Sparkline values={done.slice(-60).map((r) => r.rate ?? 0)} labels={done.slice(-60).map((r) => `${r.time}, ${r.endpoint}, ${r.out ?? 0} tokens`)}
                       height={140} format={(v) => `${v.toFixed(1)} tokens a second`} ariaLabel="Speed of each reply" />
          </section>
        )}
        <details className="w-more">
          <summary>All the details</summary>
          <div className="w-details">
            <section>
              <h3>This computer</h3>
              <KeyValueTable rows={[
                ["Processor", sys.cpu != null ? `${Math.round(sys.cpu)}% busy` : "unknown"],
                ...(gpu ? [[gpu.name, [gpu.util != null ? `${Math.round(gpu.util)}% busy` : "", gpu.temp != null ? `${gpu.temp}°C` : "", gpu.power != null ? `${Math.round(gpu.power)} W` : ""].filter(Boolean).join(" · ") || "unknown"] as [string, string]] : []),
                ["Memory of the engine", sys.engine_rss ? gb(sys.engine_rss) : "not running"],
              ]} />
              <small>Processor</small><Sparkline values={history.map((h) => h.cpu ?? 0)} height={40} compact />
              {gpu && <><small>Graphics card</small><Sparkline values={history.map((h) => h.util ?? 0)} height={40} compact /></>}
            </section>
            {health && (
              <section>
                <h3>The engine</h3>
                <KeyValueTable rows={[
                  ["Runs on", `${String(exec.backend ?? "unknown")}, experts ${String(exec.expert_mode ?? exec.moe_device ?? "none")}`],
                  ["Conversations at once", `${slots.length}, ${slots.filter((s) => s.is_processing).length} busy`],
                  ["Conversation cache", `${typeof exec.cache_type_k === "string" ? `${exec.cache_type_k}/${String(exec.cache_type_v)}, ` : ""}${gb(num(exec.kv_reserved_bytes) || num(prefix.kv_reserved_bytes))}`],
                  ["Weights on the card", gb(num(exec.static_tensor_bytes))],
                  ["All it uses on the card", gb(num(exec.gpu_allocated_bytes))],
                  ["Layers", `${num(exec.layers)}${num(exec.expert_count) ? `, ${num(exec.expert_count)} experts, ${num(exec.expert_used_count)} per token` : ""}`],
                  ["Chat template", String(data.props?.chat_template ?? "unknown")],
                  ["Prompt reuse", `${num(prefix.hits)} hits, ${num(prefix.misses)} misses, ${num(prefix.reused_tokens).toLocaleString("en-US")} tokens`],
                  ["Saved conversations", `${num(prefix.ram_entries)}, ${gb(num(prefix.ram_bytes))}`],
                  ...(hits + misses > 0 ? [["Expert cache", `${gb(num(exec.expert_cache_bytes))}, ${num(exec.expert_cache_slots)} slots`] as [string, string]] : []),
                  ...(drafts ? [["Guessed words that were right", `${pct(num(exec.mtp_accepted_tokens), drafts)} of ${drafts.toLocaleString("en-US")}`] as [string, string]] : []),
                ]} />
              </section>
            )}
          </div>
        </details>
      </div>
    </main>
  );
}
