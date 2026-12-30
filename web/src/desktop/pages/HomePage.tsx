import { useEffect, useState } from "react";
import { Check, FolderOpen, LayoutGrid, Pause, Play, RefreshCw, X } from "lucide-react";
import { useDesk, clock, gb } from "../state";
import { jobFor, stopsFor, timeLeft, why, words, type Stop } from "../pick";
import { Gauge, useCount } from "../components/Gauge";
import { GpuNotice } from "../components/GpuNotice";
import { Sheet } from "../components/Sheet";
import type { Snapshot } from "../api";

function Memory({ label, used, total, tone }: { label: string; used: number; total: number; tone: "gpu" | "ram" }) {
  return (
    <div className="h-mem">
      <span>{label}</span>
      <div className="h-mem__track"><i className={`h-mem__fill h-mem__fill--${tone}`} style={{ width: `${Math.min(100, (100 * used) / total)}%` }} /></div>
      <span className="h-mem__text">{used < 2 ** 28 ? "Not used" : `${gb(used, used < 10 * 2 ** 30 ? 1 : 0)} of ${gb(total, 0)}`}</span>
    </div>
  );
}

/** The one button, which turns into the progress of what it started. */
function Action({ stop, snapshot }: { stop: Stop; snapshot: Snapshot }) {
  const call = useDesk((s) => s.call);
  const setSheet = useDesk((s) => s.setSheet);
  const openAdvanced = useDesk((s) => s.openAdvanced);
  const [asked, setAsked] = useState(false);
  const { status, runningModel, nextModel } = snapshot;
  const mine = stop.path !== "" && runningModel === stop.path;
  const job = jobFor(stop, snapshot.models.downloads);
  useEffect(() => setAsked(false), [stop.key, stop.path, job?.state, status]);

  if (job && job.state !== "failed") {
    const pct = job.total ? Math.min(100, Math.floor((100 * job.done) / job.total)) : 0;
    const paused = job.state === "paused";
    const text = paused ? "Paused" : job.state === "verifying" ? "Checking the file" : job.state === "queued" ? "Waiting to download" : "Downloading";
    return (
      <div className="h-action">
        <div className={`h-progress${paused ? " h-progress--paused" : ""}`} role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100} aria-label={text}>
          <i style={{ width: `${pct}%` }} /><span>{text}</span><span>{pct}%</span>
        </div>
        <div className="h-action__side">
          <button className="h-round" title={paused ? "Resume" : "Pause"} aria-label={paused ? "Resume" : "Pause"}
                  onClick={() => void call(paused ? "/api/models/resume" : "/api/models/pause", { job: job.id })}>{paused ? <Play size={17} /> : <Pause size={17} />}</button>
          <button className="h-round" title="Cancel the download" aria-label="Cancel the download"
                  onClick={() => { if (confirm(`Cancel the download of ${stop.name}? What has arrived is deleted.`)) void call("/api/models/cancel", { job: job.id }); }}><X size={17} /></button>
        </div>
        <p className="h-action__note">{gb(job.done)} of {gb(job.total)}{timeLeft(job) && ` · ${timeLeft(job)}`}</p>
      </div>
    );
  }
  if (nextModel && nextModel === stop.path) {
    return <div className="h-action"><div className="h-progress h-progress--busy" role="status"><span>Switching models</span></div></div>;
  }
  if (mine && status === "loading") {
    return (
      <div className="h-action">
        <div className="h-progress h-progress--busy" role="status"><span>Starting</span><span>{clock(snapshot.elapsed)}</span></div>
        <div className="h-action__side"><button className="h-round" title="Stop" aria-label="Stop" onClick={() => void call("/api/stop")}><X size={17} /></button></div>
      </div>
    );
  }
  if (mine && status === "running") {
    return (
      <div className="h-action">
        <button className="h-go" onClick={() => setSheet("")}>Keep using this model</button>
        <button className="h-quiet" onClick={() => void call("/api/stop")}>Stop the model</button>
      </div>
    );
  }

  const failed = !job && status === "failed" && snapshot.settings.model === stop.path && stop.path !== "";
  const busy = asked || status === "stopping" || Boolean(nextModel);
  const go = () => {
    setAsked(true);
    useDesk.setState({ picked: stop.path }); // coming back shows what was started
    const done = job ? call("/api/models/resume", { job: job.id })
      : stop.path ? call("/api/models/run", { path: stop.path })
      : call("/api/models/download", { id: stop.entry!.id, start: true });
    void done.then((r) => { if (!r || (r as { ok?: boolean }).ok === false) setAsked(false); });
  };
  const other = runningModel && !mine ? snapshot.models.local.find((m) => m.path === runningModel) : undefined;
  const note = failed ? snapshot.hint : job ? job.error
    : stop.needsSpace ? `Needs ${gb(stop.size, 0)} of free disk space. You have ${gb(snapshot.models.machine?.disk_free, 0)}.`
    : other && stop.path ? `This stops ${other.name}${other.name === stop.name ? ` (${other.quant})` : ""}${stop.quant && other.name === stop.name ? ` and starts ${stop.quant}` : ""}.`
    : stop.path ? `Already on this computer${stop.quant ? ` · ${stop.quant}` : ""}` : "Free to download, and it stays on this computer";
  return (
    <div className="h-action">
      <button className="h-go" disabled={busy || stop.needsSpace} onClick={go}>
        {failed || job ? "Try again" : stop.path ? "Start chatting" : <>Download and chat <span>· {gb(stop.size, stop.size < 10 * 2 ** 30 ? 1 : 0)}</span></>}
      </button>
      {failed && <button className="h-quiet" onClick={() => openAdvanced("log")}>See details</button>}
      <p className={`h-action__note${failed || job ? " h-action__note--bad" : ""}`} role={failed || job ? "alert" : undefined}>
        {stop.path && !failed && !other && <Check size={15} />}{note}
      </p>
    </div>
  );
}

/** Pick a model file with the system's dialog, then show it. */
async function openFile() {
  const { call, poll, showModel, toast } = useDesk.getState();
  const r = await call<{ ok: boolean; path?: string }>("/api/browse", { kind: "file" });
  if (!r?.ok || !r.path) return;
  await poll();
  const check = useDesk.getState().snapshot?.model;
  if (check?.ok) showModel(check.path);
  else toast(check?.message || "That file could not be opened.", "error");
}

function Nothing({ snapshot }: { snapshot: Snapshot }) {
  const call = useDesk((s) => s.call);
  const measuring = snapshot.models.loading || !snapshot.models.machine;
  return (
    <main className="h-page h-page--empty">
      <h1>{measuring ? "Checking your computer" : "Could not load the models"}</h1>
      <p>{measuring ? "Finding the best model for your graphics card and memory." : "Flyweight needs the internet to find models. You can also open one you already have."}</p>
      {measuring ? <div className="h-progress h-progress--busy" role="status"><span>One moment</span></div> : (
        <div className="d-row">
          <button className="h-go" onClick={() => void call("/api/models/refresh")}><RefreshCw size={17} />Try again</button>
          <button className="h-quiet" onClick={() => void openFile()}>Open a file</button>
        </div>
      )}
    </main>
  );
}

interface Choice { snapshot: Snapshot; stops: Stop[]; best: string; at: number; choose: (key: string) => void }

/** The models to choose from and the one in view; null when there are none. */
function useChoice(): Choice | null {
  const snapshot = useDesk((s) => s.snapshot);
  const picked = useDesk((s) => s.picked);
  const [chosen, setChosen] = useState("");
  // Another page, or the file dialog, named a model: show that one.
  useEffect(() => setChosen(""), [picked, snapshot?.settings.model]);
  if (!snapshot) return null;
  const { stops, best } = stopsFor(snapshot, picked);
  if (!stops.length) return null;
  const wanted = picked || snapshot.runningModel || snapshot.model.path;
  const job = snapshot.models.downloads.find((j) => j.state !== "done");
  const at = [
    stops.findIndex((s) => s.key === chosen),
    stops.findIndex((s) => s.path !== "" && s.path === wanted),
    stops.findIndex((s) => job && jobFor(s, [job])),
    stops.findIndex((s) => s.key === best),
    0,
  ].find((i) => i >= 0)!;
  return { snapshot, stops, best, at, choose: setChosen };
}

function Dial({ stops, at, choose, snapshot, names }: Choice & { names: boolean }) {
  if (stops.length < 2) return null;
  const inset = names ? 100 / stops.length : 0;
  return (
    <>
      <div className="h-dial__ends"><span>Lighter</span><span>Smarter</span></div>
      <input type="range" min={0} max={stops.length - 1} step={1} value={at} aria-label="Lighter or smarter model" aria-valuetext={stops[at].name}
             style={{ width: `calc(${100 - inset}% + ${names ? 28 : 0}px)`, ["--at" as string]: `${(100 * at) / (stops.length - 1)}%` }}
             onChange={(e) => choose(stops[Number(e.target.value)].key)} />
      {names && (
        <div className="h-dial__stops" style={{ gridTemplateColumns: `repeat(${stops.length}, minmax(0, 1fr))` }}>
          {stops.map((s, i) => {
            const j = jobFor(s, snapshot.models.downloads);
            return (
              <button key={s.key} className={i === at ? "on" : undefined} aria-pressed={i === at} onClick={() => choose(s.key)}>
                <span>{s.name}</span>
                <small>{j ? `${j.total ? Math.floor((100 * j.done) / j.total) : 0}%` : s.path ? "On this computer" : gb(s.size, s.size < 10 * 2 ** 30 ? 1 : 0)}</small>
              </button>
            );
          })}
        </div>
      )}
    </>
  );
}

function More() {
  const setPage = useDesk((s) => s.setPage);
  return (
    <div className="h-dial__more">
      <button className="h-quiet" onClick={() => setPage("models")}><LayoutGrid size={16} />All models</button>
      <button className="h-quiet" onClick={() => void openFile()}><FolderOpen size={16} />Open a file</button>
    </div>
  );
}

/** Before there is a model: the first thing anyone sees. */
export function HomePage() {
  const snapshot = useDesk((s) => s.snapshot);
  const choice = useChoice();
  if (!snapshot) return <main className="h-page" />;
  if (!choice) return <Nothing snapshot={snapshot} />;
  const { stops, best, at } = choice;
  const stop = stops[at];
  const machine = snapshot.models.machine;
  return (
    <main className="h-page">
      <GpuNotice />
      <div className="h-hero">
        <section className="h-model" aria-live="polite">
          <div className="h-model__text" key={stop.key}>
            <p className="h-why">{why(stop, best, at === 0, machine?.vram ?? 0)}</p>
            <h1>{stop.name}</h1>
            <p className="h-desc">{stop.description}</p>
          </div>
          {stop.estimate && machine && (
            <div className="h-mems">
              {machine.vram > 0 && <Memory label="Graphics card" used={stop.estimate.gpu} total={machine.vram} tone="gpu" />}
              <Memory label="Memory" used={stop.estimate.ram} total={machine.ram} tone="ram" />
            </div>
          )}
          <Action stop={stop} snapshot={snapshot} />
        </section>
        <Gauge tokens={stop.tokens} measured={stop.measured} />
      </div>
      <section className="h-dial" aria-label="Choose a model"><Dial {...choice} names /><More /></section>
    </main>
  );
}

/** The same choice, over the chat. */
export function ModelSheet() {
  const choice = useChoice();
  const stop = choice?.stops[choice.at];
  const speed = stop?.tokens ? words(stop.tokens) : 0;
  const count = useCount(speed, 500);
  if (!choice || !stop) return <Sheet side="top" label="Choose a model"><More /></Sheet>;
  const { snapshot, best, at } = choice;
  const machine = snapshot.models.machine;
  const { gpu = 0, ram = 0 } = stop.estimate ?? {};
  const uses = [
    machine && machine.vram > 0 && gpu > 2 ** 28 ? `${gb(gpu, 0)} of ${gb(machine.vram, 0)} on your graphics card` : "",
    machine && ram > 2 ** 28 ? `${gb(ram, 0)} of ${gb(machine.ram, 0)} of memory` : "",
  ].filter(Boolean);
  return (
    <Sheet side="top" label="Choose a model" head={false}>
      <GpuNotice />
      <div className="w-pick">
        <div className="w-pick__text" key={stop.key}>
          <p className="h-why">{why(stop, best, at === 0, machine?.vram ?? 0)}</p>
          <h2>{stop.name}</h2>
          <p>{stop.description}</p>
        </div>
        <div className="w-pick__speed">
          <b>{stop.tokens === null ? "?" : speed < 10 && speed % 1 ? count.toFixed(1) : Math.round(count)}</b>
          <span>{stop.tokens === null ? "speed unknown" : "words a second"}</span>
          <small>{stop.tokens === null ? "Run it once to see" : stop.measured ? "Measured here" : "Estimated"}</small>
        </div>
      </div>
      <div className="h-dial w-pick__dial"><Dial {...choice} names={false} />{uses.length > 0 && <p>Uses {uses.join(" and ")}</p>}</div>
      <Action stop={stop} snapshot={snapshot} />
      <More />
    </Sheet>
  );
}
