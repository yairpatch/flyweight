import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { AlertTriangle, Check, ChevronLeft } from "lucide-react";
import { desk } from "../api";
import { chosen, flip, gainOf, headline, long, minutesLeft, readSearch, round, same, startOn, totals, useBest, WORDS, type Lever, type Search } from "../best";
import { Switch } from "../components/Segments";
import { latestJob, useJob } from "../components/useJob";
import { useDesk, useModel, useOptions } from "../state";

const USES = [
  { id: "chat", label: "Chat", text: "Questions and writing. Fast replies matter most." },
  { id: "code", label: "Code", text: "An agent like opencode. Long sessions with a lot of thinking." },
  { id: "documents", label: "Long documents", text: "Reads a lot, then answers. Reading speed matters most." },
] as const;
const TIMES = [
  { id: 5, label: "Quick", text: "About 5 minutes. The settings that usually matter." },
  { id: 20, label: "Thorough", text: "About 20 minutes. Tries more settings, with longer replies." },
] as const;

interface Ready { programs: string[]; used: number | null; plugged: boolean | null; guesser: "" | "found" | "used" | "inside"; file: string }

function Cards<T extends string | number>({ label, items, at, pick }: { label: string; items: ReadonlyArray<{ id: T; label: string; text: string }>; at: T; pick: (id: T) => void }) {
  return (
    <div className="b-cards" role="group" aria-label={label}>
      {items.map((c) => <button key={c.id} aria-pressed={at === c.id} onClick={() => pick(c.id)}><b>{c.label}</b><span>{c.text}</span></button>)}
    </div>
  );
}

function Point({ ok, title, children, end }: { ok: boolean; title: string; children?: ReactNode; end?: ReactNode }) {
  return (
    <div className={`b-point${ok ? "" : " b-point--warn"}`}>
      {ok ? <Check size={20} /> : <AlertTriangle size={20} />}
      <div><b>{title}</b>{children && <small>{children}</small>}</div>{end}
    </div>
  );
}

function Ask({ name }: { name: string }) {
  const { use, minutes, error } = useBest();
  const call = useDesk((s) => s.call);
  const save = useDesk((s) => s.save);
  const status = useDesk((s) => s.snapshot?.status);
  const values = useOptions();
  const [ready, setReady] = useState<Ready | null>(null);
  const [busy, setBusy] = useState(false);
  const look = useCallback(async () => {
    try {
      setReady(await desk<Ready>("/api/tune/ready", {}));
    } catch { /* the list stays short; the search can still start */ }
  }, []);
  useEffect(() => { void look(); }, [look]);

  const start = async () => {
    setBusy(true);
    await save();
    const snapshot = useDesk.getState().snapshot!;
    const r = await call<{ ok: boolean; job?: string }>("/api/jobs/run", { command: "tune", values: { ...values, advise: use, time_limit: minutes } });
    setBusy(false);
    if (r?.ok && r.job) {
      useBest.setState({ job: r.job, check: "", model: snapshot.settings.model, values, on: null, error: "", phase: "search",
        resume: status === "running" || status === "loading" });
    }
  };
  const others = ready?.programs ?? [];
  return (
    <div className="b-body">
      <h1>Get the most out of {name}</h1>
      <p className="b-lead">Flyweight tries different settings on this computer and times real replies with each one. Then it shows what every gain costs you, and you choose what to keep.</p>
      {error && <p className="b-note" role="alert"><AlertTriangle size={20} /><span>{error}</span></p>}
      <h2>What do you use it for most?</h2>
      <Cards label="What you use it for" items={USES} at={use} pick={(id) => useBest.setState({ use: id })} />
      <h2>How long can it take?</h2>
      <Cards label="How long it can take" items={TIMES} at={minutes} pick={(id) => useBest.setState({ minutes: id })} />
      {ready && (
        <>
          <h2>Before it starts</h2>
          {others.length > 0
            ? <Point ok={false} title={`${others.join(" and ")} ${others.length > 1 ? "are" : "is"} using the graphics card`} end={<button className="button" onClick={() => void look()}>Check again</button>}>
                {ready.used !== null && ready.used > 2 ** 30 ? `${Math.round(ready.used / 2 ** 30)} GB of it is taken. ` : ""}Close {others.length > 1 ? "them" : "it"} first, or every result comes out too low.</Point>
            : <Point ok title="No other program is working on the graphics card" />}
          {ready.guesser === "found" && <Point ok title="Found a guessing file (MTP) for this model">{ready.file} is in the model's folder and not in use yet. It will be tried.</Point>}
          {(ready.guesser === "used" || ready.guesser === "inside") && <Point ok title={ready.guesser === "used" ? "This model has a guessing file (MTP)" : "This model can guess ahead (MTP)"}>Different numbers of guesses will be tried.</Point>}
          {ready.plugged !== null && <Point ok={ready.plugged} title={ready.plugged ? "The computer is plugged in" : "The computer runs on its battery"}>{ready.plugged ? null : "Plug it in first. It is slower on battery."}</Point>}
        </>
      )}
      <div className="b-start">
        <button className="h-go" disabled={busy} onClick={() => void start()}>{busy ? "Stopping the model" : others.length || ready?.plugged === false ? "Start anyway" : "Start"}</button>
        <p>The chat is paused while this runs. Your settings do not change until you say so.</p>
      </div>
    </div>
  );
}

function Running({ search, started, stop }: { search: Search; started: number; stop: () => void }) {
  const minutes = useBest((s) => s.minutes);
  const [now, setNow] = useState(Date.now() / 1000);
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => window.clearInterval(timer);
  }, []);
  // The estimate is made at the start of each step; count down from there.
  const step = useRef({ n: -1, at: 0 });
  if (step.current.n !== search.steps.length) step.current = { n: search.steps.length, at: now };
  const spent = Math.max(0, now - started);
  const left = search.left ? Math.max(5, search.left - (now - step.current.at)) : Math.max(60, minutes * 60 - spent);
  const most = useRef(0);
  most.current = Math.max(most.current, spent / (spent + left));
  const best = search.base && totals(search, startOn(search.levers.filter((l) => l.free))).reply;
  const first = search.base ? search.base.reply * WORDS : 0;
  return (
    <div className="b-body">
      <h1>{best ? `${round(best)} words a second` : "Loading the model"}</h1>
      <p className="b-lead">{best ? `Best so far without giving anything up. It started at ${round(first)}.` : "The first load takes the longest."}</p>
      <div className="b-bar" role="progressbar" aria-label="Progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(most.current * 100)}><i style={{ width: `${most.current * 100}%` }} /></div>
      <div className="b-under"><span>{minutesLeft(left)}</span>
        {search.base && <button className="w-text" onClick={stop}>Stop and see the results</button>}</div>
      <div role="status">
        {search.steps.map((t, i) => (
          <div key={i} className="b-test"><div><b>{t.name}</b><small>{t.text}</small></div>
            <span className={t.result ? `is-${t.good}` : "is-now"}>{t.result ?? "Testing"}</span></div>
        )).reverse()}
      </div>
    </div>
  );
}

function LeverRow({ lever, search, on, set }: { lever: Lever; search: Search; on: boolean; set?: () => void }) {
  return (
    <div className="b-lever">
      <div>
        <p><b>{lever.name}</b><span className="b-gain">{gainOf(lever, search)}</span></p>
        <small>{lever.line}</small>
        {lever.cost !== "Nothing." && <p className="b-cost"><b className={lever.free ? undefined : "is-paid"}>{lever.free ? "Costs" : "You give up"}</b><span>{lever.cost}</span></p>}
      </div>
      <Switch label={lever.name} on={on} set={() => set?.()} />
    </div>
  );
}

function Stat({ label, now, was, unit }: { label: string; now: number; was: number; unit: string }) {
  const changed = round(now) !== round(was);
  return <div><small>{label}</small><p><b>{round(now)}</b> {unit}</p><small>{changed ? `was ${round(was)}` : "as before"}</small></div>;
}

function Results({ search, measured }: { search: Search; measured: { reply: number; read: number } | null }) {
  const { on: touched, phase } = useBest();
  const on = touched ?? startOn(search.levers);
  const [no, setNo] = useState(false);
  const [all, setAll] = useState(false);
  const free = search.levers.filter((l) => l.free);
  const paid = search.levers.filter((l) => !l.free);
  const was = totals(search, startOn(paid));
  const now = totals(search, on, measured);
  const asTested = !touched || same({ ...touched }, { ...startOn(search.levers) });
  const change = (id: string) => phase === "search" ? () => useBest.setState({ on: flip(search.levers, on, id), error: "" }) : undefined;
  const untried = search.useless.some((u) => u.why.startsWith("Not tried"));
  return (
    <div className="b-body">
      <h1>{headline(was, now, !asTested || free.length > 0)}</h1>
      <div className="b-stats" aria-live="polite">
        <Stat label="Replies" now={now.reply} was={was.reply} unit="words a second" />
        {now.hard !== null && was.hard !== null && <Stat label="A hard question" now={now.hard} was={was.hard} unit="seconds" />}
        <Stat label={long(search) ? "Reading 50 pages" : "Before the first word"} now={now.read} was={was.read} unit="seconds" />
      </div>
      <p className="b-basis">{measured || asTested ? "Measured on this computer." : phase === "used" ? "Worked out from the separate tests. Something else was slowing the computer down when these were timed together." : "Worked out from the separate tests. It is measured when you choose Use these settings."}</p>
      {search.disturbed && <p className="b-note"><AlertTriangle size={20} /><span>{search.disturbed}, so the rest was not tested. The numbers could no longer be compared.</span></p>}
      {search.slowed && <p className="b-note"><AlertTriangle size={20} /><span>The computer got slower during the test, often because it is hot. The numbers are less certain, so test again when it has cooled down.</span></p>}
      <h2>Nothing to give up</h2>
      <p className="b-basis">{free.length ? "Answers stay as exact as they were, so these are on." : search.stopped === "done" ? "Your settings are already the best of these." : "None found before it stopped."}</p>
      {free.map((l) => <LeverRow key={l.id} lever={l} search={search} on={on[l.id]} set={change(l.id)} />)}
      {paid.length > 0 && (
        <>
          <h2>Faster, but it costs you something</h2>
          <p className="b-basis">{paid.some((l) => l.on) ? "You already use the ones that were on. The others stay off until you decide the gain is worth it." : "These stay off until you decide the gain is worth it."}</p>
          {paid.map((l) => <LeverRow key={l.id} lever={l} search={search} on={on[l.id]} set={change(l.id)} />)}
        </>
      )}
      <div className="b-more">
        {search.useless.length > 0 && <button className="w-text" aria-expanded={no} onClick={() => setNo(!no)}>{no ? "Hide" : "See"} what did not help{untried ? " or was not tried" : ""} ({search.useless.length})</button>}
        {no && search.useless.map((u) => <div key={u.name} className="b-test"><div><b>{u.name}</b><small>{u.why}</small></div></div>)}
        <button className="w-text" aria-expanded={all} onClick={() => setAll(!all)}>{all ? "Hide the test numbers" : "All test numbers"}</button>
        {all && (
          <div className="d-tablewrap"><table className="d-table">
            <thead><tr><th>Added to the best so far</th><th>Prompt tokens/s</th><th>Reply tokens/s</th></tr></thead>
            <tbody>{search.rows.map((r, i) => <tr key={i}><td className="mono">{r.flags}</td>{r.ok ? <><td>{Math.round(r.prompt).toLocaleString()}</td><td>{r.decode.toFixed(1)}</td></> : <td colSpan={2} title={r.error}>did not run</td>}</tr>)}</tbody>
          </table></div>
        )}
      </div>
    </div>
  );
}

export function BestPage() {
  const best = useBest();
  const model = useModel();
  const snapshot = useDesk((s) => s.snapshot);
  const { call, setPage, edit, save, toast } = useDesk.getState();
  const job = useJob(best.job || null);
  const check = useJob(best.check || null);
  const scroll = useRef<HTMLDivElement>(null);
  const search = readSearch(job?.log ?? []);
  const checked = check ? readSearch(check.log).checked : null;
  const running = best.phase === "search" && job?.state === "running";
  const view = best.phase === "ask" ? "ask" : !job || running ? "run" : "done";
  const selected = snapshot?.settings.model ?? "";

  useEffect(() => { scroll.current?.scrollTo(0, 0); }, [view]);
  // The window was closed and opened again during a search.
  useEffect(() => {
    if (useBest.getState().job) return;
    void latestJob("tune").then((j) => {
      const at = j?.argv.indexOf("--advise") ?? -1;
      const { settings, profile } = useDesk.getState().snapshot ?? {};
      if (j?.state === "running" && at > 0 && settings && profile) {
        useBest.setState({ job: j.id, model: settings.model, values: profile, phase: "search", use: j.argv[at + 1] as "chat", resume: true });
      }
    });
  }, []);
  const again = useCallback((error = "") => useBest.setState({ phase: "ask", job: "", check: "", on: null, error }), []);
  // The start of the model failed, or it was stopped before anything was measured.
  useEffect(() => {
    if (best.phase !== "search" || !job || job.state === "running" || search.base) return;
    again(job.state === "cancelled" ? "" : search.disturbed ? `${search.disturbed}, so the test was stopped.`
      : `The model did not start. ${search.failed || job.error}`);
  });
  useEffect(() => {
    if (best.phase === "search" && best.model && selected && best.model !== selected && job && job.state !== "running") again();
  }, [best.phase, best.model, selected, job, again]);

  const on = best.on ?? startOn(search.levers);
  const next = chosen(best.values, search.levers, on);
  const start = async () => { if (!["running", "loading"].includes(useDesk.getState().snapshot?.status ?? "")) await call("/api/start"); };
  // The check of the choice has ended: save it and start the model, or say why not.
  const settled = useRef("");
  useEffect(() => {
    if (best.phase !== "check" || !check || check.state === "running" || settled.current === check.id) return;
    settled.current = check.id;
    if (check.state === "done" && checked?.ok) {
      edit(next);
      void save().then(start);
      useBest.setState({ phase: "used", error: "" });
    } else {
      useBest.setState({ phase: "search", check: "", error: check.state === "cancelled" ? "" : `These did not work together, so nothing was changed. ${checked?.error || check.error}` });
    }
  });

  if (!snapshot?.model.ok && best.phase === "ask") return null;
  const cancel = async () => { if (job) await call("/api/jobs/cancel", { id: job.id }); };
  const back = async () => {
    if (view === "ask") setPage("chat");
    else if (running) { await cancel(); again(); if (best.resume) await start(); }
    else if (best.phase === "check") { if (check) await call("/api/jobs/cancel", { id: check.id }); }
    else again();
  };
  const use = async () => {
    const r = await call<{ ok: boolean; job?: string }>("/api/jobs/run", { command: "tune", values: { ...next, check: true } });
    if (r?.ok && r.job) useBest.setState({ check: r.job, phase: "check", error: "" });
  };
  const keep = async () => { again(); setPage("chat"); if (best.resume) await start(); };
  const undo = async () => {
    edit(best.values);
    await save();
    await call("/api/restart");
    useBest.setState({ phase: "search", check: "" });
    toast("Your earlier settings are back", "ok");
  };
  const costs = search.levers.filter((l) => !l.free && on[l.id]).length;
  const nothing = same(next, best.values);
  const measured = best.phase === "used" && checked?.ok && !checked.busy ? checked : null;
  const name = model?.path === selected || !snapshot ? model?.name ?? "" : snapshot.model.name;
  return (
    <div className="w-view">
      <header className="w-view__head"><button className="w-quiet" onClick={() => void back()}><ChevronLeft size={20} />{view === "ask" ? "Chat" : running || best.phase === "check" ? "Cancel" : "Start over"}</button></header>
      <div className="b-scroll" ref={scroll}>
        {view === "ask" && <Ask name={name} />}
        {view === "run" && <Running search={search} started={job?.started ?? Date.now() / 1000} stop={() => void cancel()} />}
        {view === "done" && search.base && <Results search={search} measured={measured} />}
      </div>
      {view === "done" && search.base && (
        <footer className="b-foot"><div>
          <span role="status" className={best.error ? "is-bad" : undefined}>{best.error || (best.phase === "check" ? "Timing these together and trying a long text. About a minute."
            : best.phase === "used" ? `In use${measured ? `: ${round(measured.reply * WORDS)} words a second` : ""}. You can change each one in Options.`
            : nothing ? "Nothing to change" : costs ? `${costs} setting${costs > 1 ? "s" : ""} with a drawback switched on` : "No drawbacks switched on")}</span>
          {best.phase === "used" ? <><button className="w-quiet" onClick={() => void undo()}>Undo</button><button className="h-go" onClick={() => { again(); setPage("chat"); }}>Back to the chat</button></>
            : nothing ? <button className="h-go" onClick={() => void keep()}>Back to the chat</button>
            : <><button className="w-quiet" disabled={best.phase === "check"} onClick={() => void keep()}>Keep what I had</button><button className="h-go" disabled={best.phase === "check"} onClick={() => void use()}>{best.phase === "check" ? "Checking" : "Use these settings"}</button></>}
        </div></footer>
      )}
    </div>
  );
}
