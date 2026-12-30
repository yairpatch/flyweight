import { useEffect, useRef, type ReactNode } from "react";
import { X } from "lucide-react";
import { useDesk } from "../state";

/** A panel over the chat. The page behind it is inert while it is open. */
export function Sheet({ side, label, children, head = true }: { side: "left" | "right" | "top"; label: string; children: ReactNode; head?: boolean }) {
  const setSheet = useDesk((s) => s.setSheet);
  const panel = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const before = document.activeElement as HTMLElement | null;
    panel.current?.focus();
    const onKey = (event: KeyboardEvent) => { if (event.key === "Escape") setSheet(""); };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.setTimeout(() => { if (before?.isConnected) before.focus(); });
    };
  }, [setSheet]);
  return (
    <div className="w-over" onMouseDown={(e) => { if (e.target === e.currentTarget) setSheet(""); }}>
      <div className={`w-sheet w-sheet--${side}`} role="dialog" aria-modal="true" aria-label={label} tabIndex={-1} ref={panel}>
        {head && (
          <div className="w-sheet__head">
            <h2>{label}</h2>
            <button className="w-icon" onClick={() => setSheet("")} aria-label="Close"><X size={20} /></button>
          </div>
        )}
        {children}
      </div>
    </div>
  );
}
