import { Copy } from "lucide-react";
import { useStore } from "../../store";
import { apply, questions } from "../answers";
import { View } from "../components/View";
import { copy, useDesk, useModel, useOptions } from "../state";
import { useModelInfo } from "./OptionsSheet";

function Line({ label, value, shown = value }: { label: string; value: string; shown?: string }) {
  return (
    <div className="w-copy">
      <span>{label}</span><code>{shown}</code>
      <button className="button" onClick={() => copy(value, `${label} copied`)}><Copy size={15} />Copy</button>
    </div>
  );
}

/** What another program needs to use the model that runs here. */
export function ConnectPage() {
  const snapshot = useDesk((s) => s.snapshot);
  const call = useDesk((s) => s.call);
  const edit = useDesk((s) => s.edit);
  const restart = useDesk((s) => s.restart);
  const setSheet = useDesk((s) => s.setSheet);
  const setPage = useDesk((s) => s.setPage);
  const id = useStore((s) => s.models[0]?.id ?? s.health?.model ?? "");
  const window = useStore((s) => s.props?.context_window ?? 0);
  const output = useStore((s) => s.props?.max_output_tokens ?? 0);
  const values = useOptions();
  const model = useModel();
  const info = useModelInfo();
  if (!snapshot) return null;
  const { status, port, engineKey } = snapshot;
  if (!model || status !== "running" || snapshot.nextModel) {
    const busy = status === "loading" || status === "stopping" || Boolean(snapshot.nextModel);
    return (
      <View>
        <main className="w-page">
          <h1>{model ? `${busy ? "Starting" : "Start"} ${model.name}` : "Choose a model first"}</h1>
          <p>{status === "failed" ? snapshot.hint : "The address for your other apps shows here once the model is running."}</p>
          <div>{!model ? <button className="h-go" onClick={() => { setPage("chat"); setSheet("model"); }}>Choose a model</button>
            : <button className="h-go" disabled={busy} onClick={() => void call("/api/start")}>{busy ? "One moment" : "Start"}</button>}</div>
        </main>
      </View>
    );
  }
  const address = `http://127.0.0.1:${port}/v1`;
  const config = JSON.stringify({
    $schema: "https://opencode.ai/config.json",
    provider: { flyweight: {
      npm: "@ai-sdk/openai-compatible", name: "Flyweight",
      options: { baseURL: address, ...(engineKey ? { apiKey: engineKey } : {}) },
      models: { [id]: { name: model.name, ...(window ? { limit: { context: window, output: Math.min(output || 32768, 32768, window) } } : {}) } },
    } },
  }, null, 2);
  const memory = questions(values, {
    limit: Number(info?.config.context_length) || 0, experts: model.experts, vram: snapshot.models.machine?.vram ?? 0,
  }).find((q) => q.id === "memory");
  const more = window > 0 && window < 100000 ? memory?.choices[1] : undefined;
  return (
    <View>
      <main className="w-page">
        <h1>{model.name} is ready for your editor</h1>
        <p>In your coding tool, add an OpenAI-compatible provider and paste this address.</p>
        <div className="w-copies">
          <Line label="Address" value={address} />
          <Line label="Model" value={id} />
          {engineKey && <Line label="Key" value={engineKey} shown="••••••••" />}
        </div>
        {more && !more.on && (
          <div className="w-tip">
            <span><b>Coding tools read many files.</b> Let the model remember more so that it can keep up.</span>
            <button className="button button--primary" onClick={() => { edit(apply(values, more.change)); void restart(); }}>Remember more and restart</button>
          </div>
        )}
        <details className="w-more">
          <summary>Set up opencode</summary>
          <p>Put this in <code>opencode.json</code> in your project. If you have that file already, add only the <code>flyweight</code> part.</p>
          <pre>{engineKey ? config.replace(engineKey, "••••••••") : config}</pre>
          <button className="button" onClick={() => copy(config, "Setup copied")}><Copy size={15} />Copy</button>
        </details>
        <p className="w-dim">Keep Flyweight open while you work. The address changes only when another program has taken its port.</p>
      </main>
    </View>
  );
}
