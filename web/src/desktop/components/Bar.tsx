/** How much of something is used. */
export function Bar({ label, text, share, tone = "gpu" }: { label: string; text: string; share: number; tone?: "gpu" | "ram" }) {
  return (
    <div className="w-bar">
      <div><span>{label}</span><span>{text}</span></div>
      <div className="h-mem__track"><i className={`h-mem__fill h-mem__fill--${tone}`} style={{ width: `${Math.min(100, Math.max(0, share * 100))}%` }} /></div>
    </div>
  );
}
