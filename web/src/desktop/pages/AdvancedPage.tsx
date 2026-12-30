import { useEffect, useRef, useState, type ReactNode } from "react";
import { ChevronLeft, ChevronRight, Search, X } from "lucide-react";
import type { OptionSpec, Values } from "../api";
import { adjust, fitted, type Facts } from "../answers";
import {
  commandFor, controlOf, CONTROLS, GOALS, GROUPS, idle, isChanged, matches, OTHER, plain, put, say, unknown,
  type About, type Control, type Goal, type Group, type Part,
} from "../options";
import { Bar } from "../components/Bar";
import { OptionRow } from "../components/OptionRow";
import { useMonitor } from "../components/useMonitor";
import { View } from "../components/View";
import { copy, gb, useDesk, useModel, useOptions, type Tab } from "../state";
import { LiveTab } from "./LiveTab";
import { useModelInfo } from "./OptionsSheet";
import { ToolsTab } from "./ToolsPage";

const TABS: Array<{ id: Tab; label: string }> = [
  { id: "options", label: "Options" }, { id: "live", label: "Live" }, { id: "tools", label: "Tools" }, { id: "log", label: "Log" },
];

/** What the options page needs to know about the model and this computer. */
function useAbout(): { about: About; facts: Facts } {
  const model = useModel();
  const info = useModelInfo();
  const machine = useDesk((s) => s.snapshot?.models.machine);
  const chosen = useDesk((s) => s.snapshot?.models.local.find((m) => m.path === s.snapshot?.model.path));
  const known = chosen ? Boolean(chosen.experts) : undefined;
  return {
    about: { info, experts: known, guesser: info ? Boolean(info.guesser) : undefined, cards: machine?.cards },
    facts: { limit: Number(info?.config.context_length) || 0, experts: known ?? Boolean(model?.experts), vram: machine?.vram ?? 0 },
  };
}

function Side({ options, values, set, show, undo }: {
  options: OptionSpec[]; values: Values; set: Values; show: (control: Control) => void; undo: (control: Control) => void;
}) {
  const snapshot = useDesk((s) => s.snapshot)!;
  const call = useDesk((s) => s.call);
  const edit = useDesk((s) => s.edit);
  const toast = useDesk((s) => s.toast);
  const model = useModel();
  const running = snapshot.status === "running";
  const { data } = useMonitor(running);
  const [open, setOpen] = useState(false);
  const [pasting, setPasting] = useState(false);
  const [text, setText] = useState("");
  const machine = snapshot.models.machine;
  const estimate = snapshot.models.local.find((m) => m.path === model?.path)?.estimate;
  const card = running ? data?.system.gpus[0] : undefined;
  const ram = running ? data?.system.memory : undefined;
  const gpuUsed = card?.used ?? estimate?.gpu, gpuTotal = card?.total ?? machine?.vram;
  const ramUsed = ram?.total && ram.available != null ? ram.total - ram.available : estimate?.ram, ramTotal = ram?.total ?? machine?.ram;
  const command = commandFor(options, { ...(snapshot.model.ple ? { ple: snapshot.model.ple } : {}), ...set }, snapshot.model.ok ? snapshot.model.path : "");
  const known = new Set(CONTROLS.flatMap((c) => c.dests));
  const changes = [...CONTROLS, ...options.filter((o) => !o.positional && !known.has(o.dest)).map(unknown)].filter((c) => isChanged(c, set));
  const extra = String(values._extra ?? "").trim();

  const paste = async () => {
    const r = await call<{ ok: boolean; values?: Values; model?: string | null }>("/api/import", { text });
    if (!r?.ok || !r.values) return;
    edit({ ...r.values, ...(values._extra ? { _extra: values._extra } : {}) });
    setPasting(false);
    setText("");
    toast(r.model && r.model !== snapshot.settings.model ? "Options taken over. The model stays the one you chose." : "Options taken over", "ok");
  };
  return (
    <aside className="w-side" aria-label="Your changes">
      <div>
        <h3>Your changes</h3>
        {!changes.length && !extra && <p className="w-dim">None. The model runs the way it was made to.</p>}
        {changes.map((c) => (
          <div key={c.id} className="w-change">
            <button onClick={() => show(c)}><b>{c.name}</b><span>{say(c, set)}</span></button>
            <button className="w-icon" aria-label={`Undo ${c.name}`} title="Undo" onClick={() => undo(c)}><X size={16} /></button>
          </div>
        ))}
        {extra && (
          <div className="w-change">
            <button onClick={() => show(controlOf("next"))}><b>Extra flags</b><span>{extra}</span></button>
            <button className="w-icon" aria-label="Undo Extra flags" title="Undo" onClick={() => { const next = { ...values }; delete next._extra; edit(next); }}><X size={16} /></button>
          </div>
        )}
        {changes.length + Number(extra !== "") > 1 && <button className="w-text" onClick={() => { if (confirm("Set every option of this model back to normal?")) edit({}); }}>Undo all</button>}
      </div>
      {gpuUsed != null && gpuTotal ? <Bar label="Graphics card" text={`${gb(gpuUsed)} of ${gb(gpuTotal, 0)}`} share={gpuUsed / gpuTotal} /> : null}
      {ramUsed != null && ramTotal ? <Bar label="Memory" text={`${gb(ramUsed)} of ${gb(ramTotal, 0)}`} share={ramUsed / ramTotal} tone="ram" /> : null}
      <div>
        <button className="w-text" aria-expanded={open} onClick={() => { setOpen(!open); setPasting(false); }}>{open ? "Hide the command" : "Show the command"}</button>
        {open && <pre>{command}</pre>}
        {open && (pasting ? (
          <div className="w-paste">
            <label htmlFor="paste">Paste a <code>flyweight serve</code> command. Its options replace the ones here.</label>
            <textarea id="paste" rows={4} value={text} autoFocus spellCheck={false} onChange={(e) => setText(e.target.value)} placeholder="flyweight serve model.gguf --context 65536" />
            <button className="button button--primary" disabled={!text.trim()} onClick={() => void paste()}>Use these</button>
            <button className="button" onClick={() => setPasting(false)}>Cancel</button>
          </div>
        ) : (
          <div className="d-row">
            <button className="button" onClick={() => copy(command)}>Copy</button>
            <button className="button" onClick={() => setPasting(true)}>Paste a command</button>
          </div>
        ))}
        <button className="w-text" title="For every model that has no options of its own"
                onClick={async () => { const r = await call<{ ok: boolean }>("/api/profile", { model: "", values }); if (r?.ok) toast("New models start with these options", "ok"); }}>Use these for new models</button>
      </div>
    </aside>
  );
}

const START = "Start here";
/** Where the reader is: a group, or one of the goals on the first page. */
interface Place { group: string; goal: Goal | null; rare: boolean; idle: boolean; open: string }
const FIRST: Place = { group: START, goal: null, rare: false, idle: false, open: "" };

function OptionsTab() {
  const schemas = useDesk((s) => s.schemas);
  const loadSchemas = useDesk((s) => s.loadSchemas);
  const snapshot = useDesk((s) => s.snapshot)!;
  const edit = useDesk((s) => s.edit);
  const setPage = useDesk((s) => s.setPage);
  const values = useOptions();
  const { about, facts } = useAbout();
  const [at, setAt] = useState<Place>(FIRST);
  const [query, setQuery] = useState("");
  const body = useRef<HTMLDivElement>(null);
  const target = useRef("");
  useEffect(() => { if (!schemas) void loadSchemas(); }, [schemas, loadSchemas]);
  useEffect(() => {
    const row = target.current ? document.getElementById(`row-${target.current}`) : null;
    if (row) row.scrollIntoView({ block: "center" });
    else body.current?.scrollTo(0, 0);
    target.current = "";
  }, [at.group, at.goal]);
  if (!schemas) return <div className="d-loading">Loading the options…</div>;

  const options = schemas.serve.groups.flatMap((g) => g.options);
  const specs = new Map(options.filter((o) => !o.positional).map((o) => [o.dest, o]));
  const set = plain(values, specs);
  const known = new Set(CONTROLS.flatMap((c) => c.dests));
  const others = [...specs.values()].filter((o) => !known.has(o.dest)).map(unknown);
  const groups: Group[] = others.length ? [...GROUPS, { title: OTHER, intro: "New in the engine, in its own words.", parts: [{ title: "", controls: others }] }] : GROUPS;
  const all = groups.map((g) => ({ ...g, controls: g.parts.flatMap((p) => p.controls) }));
  const looking = query.trim() !== "";
  const group = looking || at.goal ? undefined : all.find((g) => g.title === at.group);
  const shown = (c: Control) => c.dests.some((dest) => specs.has(dest)) && !idle(c, set, about);
  const go = (title: string) => { setAt({ ...FIRST, group: title }); setQuery(""); };
  const show = (c: Control) => {
    target.current = c.id;
    setQuery("");
    const home = all.find((g) => g.controls.some((x) => x.id === c.id));
    if (at.group === home?.title && !at.goal) document.getElementById(`row-${c.id}`)?.scrollIntoView({ block: "center" });
    setAt({ ...FIRST, group: home?.title ?? START, rare: Boolean(c.rare), open: c.id });
  };
  const row = (c: Control) => (
    <OptionRow key={c.id} control={fitted(c, values, facts)} set={set} specs={specs} open={at.open === c.id}
               toggle={() => setAt((now) => ({ ...now, open: now.open === c.id ? "" : c.id }))}
               change={(change) => edit(adjust(c, values, change, facts))} />
  );
  const parts = (list: Part[], pick: (c: Control) => boolean): ReactNode => list.map((p) => {
    const rows = p.controls.filter(pick);
    return rows.length > 0 && (
      <section key={p.title}>{p.title && <h3>{p.title}</h3>}{p.warn && <p className="w-warn">{p.warn}</p>}{rows.map(row)}</section>
    );
  });
  const found = all.map((g) => ({ title: g.title, controls: g.controls.filter((c) => shown(c) && matches(c, specs, query)) })).filter((g) => g.controls.length);
  // A rare option that was changed is no longer out of the way.
  const rare = group?.controls.filter((c) => shown(c) && c.rare && !isChanged(c, set)) ?? [];
  const away = group?.controls.filter((c) => c.dests.some((dest) => specs.has(dest)) && idle(c, set, about)) ?? [];
  const last = group?.title === "Experiments";
  const tune = !looking && (at.goal?.tune || group?.title === "Speed");
  const extra = String(values._extra ?? "");

  return (
    <div className="w-adv">
      <nav className="w-groups" aria-label="Option groups">
        {[START, ...all.map((g) => g.title)].map((title) => {
          const on = !looking && at.group === title;
          const n = all.find((g) => g.title === title)?.controls.filter((c) => isChanged(c, set)).length ?? 0;
          return <button key={title} className={on ? "on" : undefined} aria-current={on ? "true" : undefined} onClick={() => go(title)}><span>{title}</span>{n > 0 && <b aria-label={`${n} changed`}>{n}</b>}</button>;
        })}
      </nav>
      <div className="w-adv__body" ref={body}>
        <div className="w-adv__list">
          <label className="w-search"><Search size={18} /><input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search by name, flag or what it does" aria-label="Search options" /></label>
          <select className="w-groupselect" aria-label="Option group" value={at.group} onChange={(e) => go(e.target.value)}>{[START, ...all.map((g) => g.title)].map((t) => <option key={t}>{t}</option>)}</select>
          {at.goal && !looking && <button className="w-quiet w-back" onClick={() => go(START)}><ChevronLeft size={20} />{START}</button>}
          <h2>{looking ? "Results" : at.goal?.title ?? group?.title ?? "What do you want to do?"}</h2>
          <p className="w-intro">{looking ? "From every group." : at.goal?.intro ?? group?.intro ?? "Pick one and see only the options that help. The groups have everything."}</p>
          {!snapshot.model.ok && <p className="w-dim">These apply to every new model. Choose a model to give it options of its own.</p>}
          {looking && found.map((g) => <section key={g.title}><h3>{g.title}</h3>{g.controls.map(row)}</section>)}
          {looking && !found.length && <p className="w-dim">No option matches.</p>}
          {!looking && at.goal?.controls.map(controlOf).filter(shown).map(row)}
          {!looking && !at.goal && !group && (
            <div className="w-goals">
              {GOALS.map((g) => (
                <button key={g.title} className="w-link" onClick={() => setAt({ ...FIRST, goal: g })}>
                  <span><b>{g.title}</b><small>{g.controls.map(controlOf).filter(shown).map((c) => c.name).join(", ")}</small></span><ChevronRight size={20} />
                </button>
              ))}
            </div>
          )}
          {group && parts(group.parts, (c) => shown(c) && (!c.rare || isChanged(c, set)))}
          {tune && (
            <div className="w-tip"><span><b>Get the most out of this model.</b> Tries these on this computer, and shows what each gain costs you.</span>
              <button className="button button--primary" disabled={!snapshot.model.ok} onClick={() => setPage("best")}>Open</button></div>
          )}
          {(rare.length > 0 || last) && (
            <button className="w-text" aria-expanded={at.rare} onClick={() => setAt((now) => ({ ...now, rare: !now.rare }))}>{at.rare ? "Show fewer" : `Show ${rare.length + Number(last)} more, rarely needed`}</button>
          )}
          {group && at.rare && parts(group.parts.map((p) => ({ ...p, warn: undefined })), (c) => rare.includes(c))}
          {last && at.rare && (
            <div className="w-extra">
              <label htmlFor="extra">Extra flags</label>
              <p>Added to the command as you type them. For flags this app does not show yet.</p>
              <textarea id="extra" rows={3} value={extra} spellCheck={false} placeholder="--some-new-flag 1" onChange={(e) => { const next = { ...values }; if (e.target.value) next._extra = e.target.value; else delete next._extra; edit(next); }} />
            </div>
          )}
          {away.length > 0 && (
            <div className="w-away">
              <p>{away.length === 1 ? "1 option does nothing here." : `${away.length} options do nothing here.`} <button className="w-text" aria-expanded={at.idle} onClick={() => setAt((now) => ({ ...now, idle: !now.idle }))}>{at.idle ? "Hide" : "Why?"}</button></p>
              {at.idle && <ul>{away.map((c) => <li key={c.id}><b>{c.name}</b><span>{c.line}</span><span>{idle(c, set, about)}</span></li>)}</ul>}
            </div>
          )}
        </div>
        <Side options={options} values={values} set={set} show={show} undo={(c) => edit(put(c, values, {}))} />
      </div>
    </div>
  );
}

function LogTab() {
  const logs = useDesk((s) => s.logs);
  const clear = useDesk((s) => s.clearLogs);
  const [filter, setFilter] = useState("");
  const [errors, setErrors] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  const needle = filter.trim().toLowerCase();
  const shown = logs.filter((l) => (!needle || l.text.toLowerCase().includes(needle)) && (!errors || l.kind === "error"));
  useEffect(() => {
    if (stick.current && box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [shown.length]);
  return (
    <main className="w-log">
      <div className="w-find">
        <label className="w-search"><Search size={18} /><input value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="Search the log" /></label>
        <button className={errors ? "on" : undefined} aria-pressed={errors} onClick={() => setErrors(!errors)}>Errors only</button>
        <button onClick={() => copy(shown.map((l) => l.text).join("\n"))}>Copy</button>
        <button onClick={clear}>Clear</button>
      </div>
      <div className="d-log" ref={box} tabIndex={0} aria-label="Log" onScroll={(e) => { const el = e.currentTarget; stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40; }}>
        {shown.length === 0 && <div className="d-muted">{logs.length ? "Nothing matches." : "Nothing yet. Start a model and what it says appears here."}</div>}
        {shown.map((l) => <div key={l.seq} className={l.kind ? `d-log--${l.kind}` : undefined}>{l.text || " "}</div>)}
      </div>
    </main>
  );
}

export function AdvancedPage() {
  const snapshot = useDesk((s) => s.snapshot);
  const tab = useDesk((s) => s.tab);
  const openAdvanced = useDesk((s) => s.openAdvanced);
  const restart = useDesk((s) => s.restart);
  const model = useModel();
  if (!snapshot) return null;
  // Without power user mode, only the page something led to: the log of a failed start.
  const tabs = snapshot.settings.power_user ? TABS : TABS.filter((t) => t.id === tab);
  const restarting = Boolean(snapshot.nextModel) || snapshot.status === "loading" || snapshot.status === "stopping";
  return (
    <View middle={<nav className="w-tabs" aria-label="Advanced">{tabs.map((t) => <button key={t.id} className={tab === t.id ? "on" : undefined} aria-current={tab === t.id ? "page" : undefined} onClick={() => openAdvanced(t.id)}>{t.label}</button>)}</nav>}
          end={<>{model && <span className="w-dim w-wide">{model.name}</span>}{(restarting || snapshot.pending.length > 0) && <button className="button button--primary" disabled={restarting} onClick={() => void restart()}>{restarting ? "Restarting" : "Restart to apply"}</button>}</>}>
      <div className="w-tab" key={tab}>
        {tab === "options" && <OptionsTab />}
        {tab === "live" && <LiveTab />}
        {tab === "tools" && <ToolsTab />}
        {tab === "log" && <LogTab />}
      </div>
    </View>
  );
}
