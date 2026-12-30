import type { ReactNode } from "react";
import { ChevronLeft } from "lucide-react";
import { useDesk } from "../state";

/** A page that fills the window, with the way back to the chat. */
export function View({ title, children, middle, end }: { title?: string; children: ReactNode; middle?: ReactNode; end?: ReactNode }) {
  const setPage = useDesk((s) => s.setPage);
  return (
    <div className="w-view">
      <header className="w-view__head">
        <button className="w-quiet" onClick={() => setPage("chat")}><ChevronLeft size={20} />Chat</button>
        {title && <h1>{title}</h1>}
        {middle}
        {end && <div className="w-view__end">{end}</div>}
      </header>
      {children}
    </div>
  );
}
