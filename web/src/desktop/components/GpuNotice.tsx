import { Cpu, Download, ExternalLink } from "lucide-react";
import { useDesk } from "../state";

/** Shown on the first page only while the graphics card cannot be used yet. */
export function GpuNotice() {
  const snapshot = useDesk((s) => s.snapshot);
  const call = useDesk((s) => s.call);
  const gpu = snapshot?.gpu;
  if (!snapshot || !gpu || gpu.state === "ready" || gpu.state === "none") return null;
  const job = snapshot.gpuSetup;
  return (
    <div className="h-notice" role="status">
      <Cpu size={18} />
      <div className="h-notice__text">
        <b>{job.running ? "Setting up your graphics card…" : job.error ? "Graphics card setup did not finish" : "Your graphics card is not ready yet"}</b>
        <span>{job.running ? job.message : job.error || (gpu.state === "needs-setup"
          ? `The speeds below need it. One download of about ${gpu.download_mb} MB.`
          : "The speeds below need a newer NVIDIA driver.")}</span>
      </div>
      {job.running ? <span className="h-notice__pct">{Math.round(job.fraction * 100)}%</span>
        : gpu.state === "needs-setup"
          ? <button className="button button--primary" onClick={() => void call("/api/gpu/setup")}><Download size={15} />Set up</button>
          : <button className="button button--primary" onClick={() => void call("/api/open", { url: snapshot.driverUrl })}><ExternalLink size={15} />Get the driver</button>}
    </div>
  );
}
