/** A row of choices with one picked. */
export function Segments({ label, items }: { label: string; items: Array<{ label: string; on: boolean; pick: () => void }> }) {
  return (
    <div className="w-seg" role="group" aria-label={label}>
      {items.map((c) => <button key={c.label} className={c.on ? "on" : undefined} aria-pressed={c.on} onClick={c.pick}>{c.label}</button>)}
    </div>
  );
}

export function Switch({ label, on, set }: { label: string; on: boolean; set: (on: boolean) => void }) {
  return <button className="w-switch" role="switch" aria-checked={on} aria-label={label} onClick={() => set(!on)}><i /></button>;
}
