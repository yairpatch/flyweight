import { Copy, Download, ExternalLink, RefreshCw } from "lucide-react";
import { useDesk } from "../state";
import type { Snapshot, Update } from "../api";

/** What a restart would interrupt, or "" when nothing is going on. */
export function interrupted(snapshot: Snapshot): string {
  if (snapshot.status !== "idle" && snapshot.status !== "failed") return "This stops the running model.";
  if (snapshot.jobs.some((j) => j.state === "running")) return "This stops the tool that is running.";
  if (snapshot.models.downloads.some((d) => d.state === "downloading" || d.state === "queued" || d.state === "verifying"))
    return "This pauses the model download.";
  return "";
}

export function updateLabel(update: Update): string {
  if (update.state === "downloading") return `Downloading ${Math.round(update.fraction * 100)}%`;
  if (update.state === "ready") return "Restart to update";
  if (update.state === "restarting") return "Restarting…";
  return `Update to ${update.version}`;
}

/** The next step of the update, whatever it is for this kind of install. */
async function advance(update: Update) {
  const { call, setPage, snapshot } = useDesk.getState();
  if (update.kind === "pip") { setPage("system"); return; }
  if (update.kind === "page") { await call("/api/open", { url: update.url }); return; }
  if (update.state === "available") { await call("/api/update/download"); return; }
  if (update.state !== "ready") return;
  const cost = snapshot ? interrupted(snapshot) : "";
  if (cost && !confirm(`${cost} Restart Flyweight to update now?`)) return;
  const result = await call<{ ok: boolean }>("/api/update/install");
  // Closing the window lets the old version quit; the new one opens its own.
  if (result?.ok) window.setTimeout(() => window.close(), 300);
}

function UpdateButton({ update, className }: { update: Update; className: string }) {
  const busy = update.state === "downloading" || update.state === "restarting";
  const Icon = update.state === "ready" || busy ? RefreshCw : update.kind === "page" ? ExternalLink : Download;
  return (
    <button className={className} disabled={busy} title={update.error || undefined} onClick={() => void advance(update)}>
      <Icon size={14} />{updateLabel(update)}
    </button>
  );
}

export function UpdateNavButton() {
  const update = useDesk((s) => s.snapshot?.update);
  return update ? <UpdateButton update={update} className="d-update" /> : null;
}

export function UpdateCard() {
  const update = useDesk((s) => s.snapshot?.update);
  const call = useDesk((s) => s.call);
  const toast = useDesk((s) => s.toast);
  if (!update) return null;
  const detail = update.kind === "pip" ? "Close Flyweight, then run this command:"
    : update.kind === "page" ? "Download it from the release page."
    : update.state === "ready" ? "Downloaded. Flyweight closes, updates and opens again. Your chats, settings and models stay."
    : update.state === "restarting" ? "Flyweight is closing to update."
    : update.state === "downloading" ? "You can keep working while it downloads."
    : "Downloads in the background. You choose when to restart.";
  return (
    <>
      <h3 className="d-section">Update</h3>
      <div className={`d-card d-gpu d-gpu--${update.error ? "error" : "ok"}`}>
        <div className="d-gpu__icon"><Download size={18} /></div>
        <div className="d-gpu__text">
          <b>Flyweight {update.version} is available</b>
          <p className="d-muted d-small">{update.error || detail}</p>
          {update.state === "downloading" && <div className="d-meter"><i style={{ width: `${Math.round(update.fraction * 100)}%` }} /></div>}
          {update.command && (
            <div className="d-fix"><span>{update.command}</span>
              <button className="d-iconbtn" title="Copy" onClick={() => { void navigator.clipboard.writeText(update.command); toast("Copied", "ok"); }}><Copy size={13} /></button>
            </div>
          )}
        </div>
        <div className="d-row">
          {update.kind !== "pip" && <UpdateButton update={update} className="button button--primary button--small" />}
          {(update.kind !== "page") && (
            <button className="button button--ghost button--small" onClick={() => void call("/api/open", { url: update.url })}><ExternalLink size={13} />What's new</button>
          )}
        </div>
      </div>
    </>
  );
}
