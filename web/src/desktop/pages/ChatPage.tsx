import { useEffect, useMemo, useState } from "react";
import { ChevronDown, Code2, Image as ImageIcon, Menu, Pin, Plus, Search, SlidersHorizontal, SquarePen, Trash2 } from "lucide-react";
import { useStore, useActiveConversation } from "../../store";
import { Transcript } from "../../components/Transcript";
import { Composer } from "../../components/Composer";
import { Studio } from "../../components/Studio";
import { PreviewOverlay } from "../../components/PreviewOverlay";
import { Toasts as ChatToasts } from "../../components/Toasts";
import { relativeDay } from "../../lib/format";
import { waiting } from "../answers";
import { newChat, openChat, send } from "../chat";
import { Sheet } from "../components/Sheet";
import { UpdateNavButton } from "../components/Update";
import { useMonitor } from "../components/useMonitor";
import { words } from "../pick";
import { clock, gb, useDesk, useModel, useOptions } from "../state";
import { HomePage } from "./HomePage";

const IDEAS = ["Why is the sky blue?", "Plan three easy dinners", "Write a polite refund email"];

function Header({ first }: { first: boolean }) {
  const setSheet = useDesk((s) => s.setSheet);
  const sheet = useDesk((s) => s.sheet);
  const openAdvanced = useDesk((s) => s.openAdvanced);
  const power = useDesk((s) => s.snapshot?.settings.power_user ?? false);
  const failures = useDesk((s) => s.snapshot?.doctor.lines.filter((l) => l.status === "fail").length ?? 0);
  const downloading = useDesk((s) => s.snapshot?.models.downloads.find((d) => d.state === "downloading"));
  const model = useModel();
  // An empty chat is a new chat already.
  const started = useStore((s) => s.mode === "images" || Boolean(s.conversations.find((c) => c.id === s.activeId)?.messages.length));
  return (
    <header className="w-head">
      <div className="w-head__start">
        <button className="w-quiet" aria-label="Chats" onClick={() => setSheet("chats")}><Menu size={20} /><span className="w-wide">Chats</span></button>
        {started && <button className="w-quiet w-start" aria-label="New chat" title="New chat (Ctrl+N)" onClick={newChat}><SquarePen size={19} /><span className="w-wide">New chat</span></button>}
      </div>
      {first ? <p className="w-head__about w-wide">AI that runs on this computer. Nothing you write leaves it.</p> : <button className="w-model" aria-haspopup="dialog" aria-expanded={sheet === "model"} onClick={() => { useDesk.setState({ picked: "" }); setSheet("model"); }}>
        <b>{model?.name ?? "Choose a model"}</b>
        {downloading ? <span>Downloading {downloading.total ? Math.floor((100 * downloading.done) / downloading.total) : 0}%</span>
          : model?.tokens && <span className="w-wide">{words(model.tokens)} words a second</span>}
        <ChevronDown size={17} />
      </button>}
      <div className="w-head__end">
        <UpdateNavButton />
        {power && <button className="w-quiet" aria-label="Advanced" onClick={() => openAdvanced("options")}><Code2 size={20} /><span className="w-wide">Advanced</span></button>}
        <button className="w-quiet" aria-label="Options" onClick={() => setSheet("options")}>
          <SlidersHorizontal size={20} /><span className="w-wide">Options</span>{failures > 0 && <i className="w-dot" title="Something on this computer needs a look" />}
        </button>
      </div>
    </header>
  );
}

export function ChatsSheet() {
  const conversations = useStore((s) => s.conversations);
  const activeId = useStore((s) => s.activeId);
  const remove = useStore((s) => s.deleteConversation);
  const togglePin = useStore((s) => s.togglePin);
  const mode = useStore((s) => s.mode);
  const setMode = useStore((s) => s.setMode);
  const imagesEnabled = useStore((s) => Boolean(s.health?.execution?.images));
  const setSheet = useDesk((s) => s.setSheet);
  const [query, setQuery] = useState("");
  const written = conversations.filter((c) => c.messages.length > 0);

  const groups = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const list = conversations
      .filter((c) => c.messages.length > 0 && (!needle || c.title.toLowerCase().includes(needle)
        || c.messages.some((m) => m.content.toLowerCase().includes(needle))))
      .sort((a, b) => Number(Boolean(b.pinned)) - Number(Boolean(a.pinned)) || b.updatedAt - a.updatedAt);
    const out: Array<[string, typeof list]> = [];
    for (const c of list) {
      const group = c.pinned ? "Pinned" : relativeDay(c.updatedAt);
      const last = out[out.length - 1];
      if (last && last[0] === group) last[1].push(c);
      else out.push([group, [c]]);
    }
    return out;
  }, [conversations, query]);

  return (
    <Sheet side="left" label="Chats">
      <button className="h-go w-new" title="Ctrl+N" onClick={newChat}><Plus size={19} />New chat</button>
      {(imagesEnabled || mode === "images") && (
        <button className="w-link w-link--plain" onClick={() => { setMode("images"); setSheet(""); }}><span><b>Make pictures</b></span><ImageIcon size={20} /></button>
      )}
      {written.length > 6 && (
        <label className="w-search"><Search size={17} /><input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search chats" /></label>
      )}
      <div className="w-chats">
        {written.length === 0 && <p>Your chats appear here. They stay on this computer.</p>}
        {written.length > 0 && groups.length === 0 && <p>No chat matches.</p>}
        {groups.map(([title, items]) => (
          <section key={title}>
            <h3>{title}</h3>
            {items.map((c) => (
              <div key={c.id} className={`w-chatrow${c.id === activeId && mode === "chat" ? " on" : ""}`}>
                <button className="w-chatrow__open" onClick={() => openChat(c.id)}>{c.title || "New chat"}</button>
                <button className="w-icon" aria-label={`${c.pinned ? "Unpin" : "Pin"} ${c.title}`} title={c.pinned ? "Unpin" : "Pin"} onClick={() => togglePin(c.id)}><Pin size={16} fill={c.pinned ? "currentColor" : "none"} /></button>
                <button className="w-icon" aria-label={`Delete ${c.title}`} title="Delete" onClick={() => { if (confirm(`Delete "${c.title || "this chat"}"?`)) void remove(c.id); }}><Trash2 size={16} /></button>
              </div>
            ))}
          </section>
        ))}
      </div>
    </Sheet>
  );
}

/** What the model is doing, when that is anything but waiting for a message. */
function RunState() {
  const snapshot = useDesk((s) => s.snapshot);
  const queued = useDesk((s) => s.queued);
  const call = useDesk((s) => s.call);
  const restart = useDesk((s) => s.restart);
  const setSheet = useDesk((s) => s.setSheet);
  const openAdvanced = useDesk((s) => s.openAdvanced);
  const values = useOptions();
  const model = useModel();
  const stop = useStore((s) => s.stopGeneration);
  const busy = useStore((s) => (s.generating && s.generating.conversationId !== s.activeId
    ? s.conversations.find((c) => c.id === s.generating?.conversationId) : undefined));
  if (!snapshot || !model) return null;
  const { status } = snapshot;
  if (snapshot.nextModel || status === "loading" || status === "stopping") {
    const stopping = status === "stopping" && !snapshot.nextModel;
    return (
      <div className="w-state w-state--busy" role="status">
        <span><b>{stopping ? "Stopping" : "Starting"} {model.name}</b>{status === "loading" && <> {clock(snapshot.elapsed)}</>}{queued && !stopping && <small>Your message goes out as soon as it is ready.</small>}</span>
        {status === "loading" && <button className="w-quiet" onClick={() => { useDesk.setState({ queued: false }); void call("/api/stop"); }}>Cancel</button>}
      </div>
    );
  }
  if (status === "failed") {
    return (
      <div className="w-state w-state--bad" role="alert">
        <span><b>{model.name} did not start</b><small>{snapshot.hint}</small></span>
        <button className="w-quiet" onClick={() => openAdvanced("log")}>See the log</button>
        <button className="w-quiet" onClick={() => setSheet("model")}>Other models</button>
        <button className="button button--primary" onClick={() => void call("/api/start")}>Try again</button>
      </div>
    );
  }
  if (status === "idle") {
    return (
      <div className="w-state">
        <span>{model.name} starts with your first message.</span>
        <button className="w-quiet" onClick={() => void call("/api/start")}>Start now</button>
      </div>
    );
  }
  if (busy) {
    return (
      <div className="w-state w-state--busy" role="status">
        <span>Still answering in <b>{busy.title}</b><small>{queued ? "Your message goes out when that answer is done." : "You can write your next message now."}</small></span>
        <button className="w-quiet" onClick={() => openChat(busy.id)}>Show it</button>
        <button className="w-quiet" onClick={stop}>Stop it</button>
      </div>
    );
  }
  if (waiting(snapshot.pending, values).length) {
    return (
      <div className="w-state" role="status">
        <span>Your new options need a restart of the model.</span>
        <button className="w-quiet" onClick={() => void restart()}>Restart now</button>
      </div>
    );
  }
  return null;
}

/** For power users: the numbers of this chat, under the message box. */
function LiveLine() {
  const openAdvanced = useDesk((s) => s.openAdvanced);
  const conversation = useActiveConversation();
  const window = useStore((s) => s.props?.context_window ?? s.health?.context_window ?? 0);
  const { data } = useMonitor();
  const last = [...(conversation?.messages ?? [])].reverse().find((m) => m.metrics);
  const metrics = last?.metrics;
  const gpu = data?.system.gpus[0];
  const parts = [
    metrics && metrics.tokens > 1 && metrics.decodeSeconds > 0 ? `${((metrics.tokens - 1) / metrics.decodeSeconds).toFixed(0)} tokens a second` : "",
    metrics?.ttftSeconds !== undefined ? `first word in ${metrics.ttftSeconds.toFixed(1)} s` : "",
    window ? `${(last?.usage?.total_tokens ?? 0).toLocaleString("en-US")} of ${window.toLocaleString("en-US")} tokens used` : "",
    gpu?.total ? `${gb(gpu.used)} of ${gb(gpu.total, 0)} on the card` : "",
  ].filter(Boolean);
  if (!parts.length) return null;
  return <button className="w-live" onClick={() => openAdvanced("live")} title="Open the live numbers">{parts.map((p) => <span key={p}>{p}</span>)}</button>;
}

export function ChatPage() {
  const status = useDesk((s) => s.snapshot?.status);
  const known = useDesk((s) => s.snapshot !== null);
  const power = useDesk((s) => s.snapshot?.settings.power_user ?? false);
  const openAdvanced = useDesk((s) => s.openAdvanced);
  const model = useModel();
  const mode = useStore((s) => s.mode);
  const setMode = useStore((s) => s.setMode);
  const panel = useStore((s) => s.panel);
  const setPanel = useStore((s) => s.setPanel);
  const conversation = useActiveConversation();
  // The message box's own buttons ask for a panel by name; here it is a tool.
  useEffect(() => {
    if (!panel) return;
    setPanel(null);
    openAdvanced("tools", panel === "tools" ? "functions" : panel === "settings" ? "replies" : panel);
  }, [panel, setPanel, openAdvanced]);

  const blank = !conversation?.messages.length;
  const images = mode === "images" && status === "running";
  return (
    <div className="w-chat">
      <Header first={known && !model && blank} />
      {!known ? <div className="w-blank" /> : !model && blank ? <HomePage /> : images ? (
        <main className="main w-body"><div className="w-imagebar"><button className="w-quiet" onClick={() => setMode("chat")}>Back to the chat</button></div><Studio /></main>
      ) : (
        <main className="main w-body">
          {blank ? (
            <div className="w-blank">
              <h1>What can I help with?</h1>
              <div>{IDEAS.map((text) => <button key={text} onClick={() => void send(text)}>{text}</button>)}</div>
            </div>
          ) : <Transcript />}
          <div className="w-foot">
            <RunState />
            <Composer host={{
              placeholder: "Ask anything", onSend: (text, files) => void send(text, files), showTools: power,
              noFiles: status === "running" ? "" : "Start the model to add files, so it is clear which kinds it can read.",
            }} />
            {power && status === "running" && <LiveLine />}
          </div>
        </main>
      )}
      <PreviewOverlay />
      <ChatToasts />
    </div>
  );
}
