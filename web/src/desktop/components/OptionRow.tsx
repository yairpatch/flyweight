import { useState } from "react";
import { ChevronDown, FolderOpen } from "lucide-react";
import type { OptionSpec, Values } from "../api";
import { useDesk } from "../state";
import { atOnce } from "../answers";
import { choiceOf, invalid, isChanged, say, type Change, type Control } from "../options";
import { Segments, Switch } from "./Segments";

/** One option: what it is, its choices, and on a click everything about it. */
export function OptionRow({ control, set, specs, open, toggle, change }: {
  control: Control;
  /** The options that are set, as plain() gives them. */
  set: Values;
  specs: Map<string, OptionSpec>;
  open: boolean;
  toggle: () => void;
  change: (change: Change) => void;
}) {
  const call = useDesk((s) => s.call);
  const [typing, setTyping] = useState(false);
  const { id, name, own, choices, flip } = control;
  const at = choiceOf(control, set);
  const changed = isChanged(control, set);
  const spec = own && specs.get(own.dest);
  const picks = spec?.kind === "path" || spec?.kind === "dir";
  const value = own ? set[own.dest] : undefined;
  const mine = typing || (choices !== undefined && at < 0 && value !== undefined);
  const problem = spec ? invalid(spec, value) : "";
  const browse = async () => {
    const r = await call<{ ok: boolean; path: string | null }>("/api/pick", { kind: spec?.kind === "dir" ? "folder" : "file" });
    if (r?.ok && r.path) change({ [own!.dest]: r.path });
  };
  const items = (choices ?? []).map(([label, to], i) => ({ label, on: !mine && i === at, pick: () => { setTyping(false); change(to); } }));
  if (choices && own) items.push({ label: picks ? "Choose" : "Other", on: mine, pick: () => setTyping(true) });
  // A value that only a command can set, such as an older spelling.
  else if (choices && at < 0) items.push({ label: say(control, set), on: true, pick: () => undefined });
  const facts = [["Gives you", control.gives], ["Costs", control.costs], ["Change it", control.when]].filter(([, text]) => text);
  return (
    <div className={`w-opt${changed ? " w-opt--changed" : ""}`} id={`row-${id}`}>
      <div className="w-opt__top">
        <button className="w-opt__name" aria-expanded={open} aria-controls={`about-${id}`} onClick={toggle}>
          <b>{name}<ChevronDown size={16} aria-hidden /></b>
          <span>{control.line}</span>
        </button>
        <div className="w-opt__set" onBlur={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) setTyping(false); }}>
          {choices && <Segments label={name} items={items} />}
          {flip && <Switch label={name} on={Boolean(set[flip] ?? specs.get(flip)?.default)} set={(on) => change({ [flip]: on === Boolean(specs.get(flip)?.default) ? undefined : on })} />}
          {own && (!choices || mine) && (
            <div className="d-inputrow">
              <input className="d-input" aria-label={choices ? `${name}, your own value` : name} value={value == null ? "" : String(value)} placeholder={own.hint}
                     type={own.dest === "api_key" ? "password" : "text"} autoComplete="off" spellCheck={false} autoFocus={typing && value === undefined}
                     inputMode={spec?.kind === "int" || spec?.kind === "float" ? "decimal" : undefined} aria-invalid={problem !== ""}
                     onChange={(e) => { if (choices) setTyping(true); change({ [own.dest]: e.target.value || undefined }); }} />
              {picks && <button className="d-iconbtn" title="Browse" aria-label={`Browse for ${name}`} onClick={() => void browse()}><FolderOpen size={18} /></button>}
            </div>
          )}
          {problem && <p className="w-bad">Needs {problem}.</p>}
        </div>
      </div>
      {open && (
        <div className="w-opt__about" id={`about-${id}`}>
          {facts.length > 0 && <dl>{facts.map(([label, text]) => <div key={label}><dt>{label}</dt><dd>{text}</dd></div>)}</dl>}
          <p><span>Normally: {control.normal}</span><span>{atOnce(control) ? "Works right away in this chat" : "Needs a restart"}</span>
            <code>{control.dests.map((dest) => specs.get(dest)?.flag).filter(Boolean).join(" ")}</code></p>
        </div>
      )}
    </div>
  );
}
