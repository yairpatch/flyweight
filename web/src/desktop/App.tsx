import { useEffect, useRef } from "react";
import { useDesk } from "./state";
import { useStore } from "../store";
import { setApiBase, setApiKey } from "../lib/api";
import { useChatFollowsOptions, useNewChatKeys, useQueuedMessage } from "./chat";
import { AdvancedPage } from "./pages/AdvancedPage";
import { BestPage } from "./pages/BestPage";
import { ChatPage, ChatsSheet } from "./pages/ChatPage";
import { ConnectPage } from "./pages/ConnectPage";
import { ModelSheet } from "./pages/HomePage";
import { ModelsPage } from "./pages/ModelsPage";
import { OptionsSheet } from "./pages/OptionsSheet";
import { SystemPage } from "./pages/SystemPage";

/** Point the chat store at the engine while it runs; keep its view fresh. */
function useEngineBridge() {
  const status = useDesk((s) => s.snapshot?.status);
  const port = useDesk((s) => s.snapshot?.port);
  const key = useDesk((s) => s.snapshot?.engineKey ?? "");
  const inited = useRef(false);

  useEffect(() => {
    if (!inited.current) {
      inited.current = true;
      setApiBase(""); // this app's own origin answers 404 until an engine runs
      // Open on an empty chat; the earlier ones are one click away.
      void useStore.getState().init().then(() => useStore.setState({ activeId: null }));
    }
  }, []);

  useEffect(() => {
    if (status === "running" && port) {
      setApiBase(`http://127.0.0.1:${port}`);
      setApiKey(key);
      void useStore.getState().pollRuntime();
      const timer = window.setInterval(() => void useStore.getState().pollRuntime(), 4000);
      return () => {
        window.clearInterval(timer);
        // The next engine may be another model with other limits and defaults.
        useStore.setState({ props: null, models: [], slots: [], health: null });
      };
    }
    setApiBase("");
    return undefined;
  }, [status, port, key]);
}

function Toasts() {
  const toasts = useDesk((s) => s.toasts);
  return (
    <div className="d-toasts" role="status">
      {toasts.map((t) => <div key={t.id} className={`d-toast d-toast--${t.kind}`}>{t.text}</div>)}
    </div>
  );
}

export function App() {
  const status = useDesk((s) => s.snapshot?.status);
  const page = useDesk((s) => s.page);
  const sheet = useDesk((s) => s.sheet);
  const poll = useDesk((s) => s.poll);
  const loadSchemas = useDesk((s) => s.loadSchemas);
  useEngineBridge();
  useChatFollowsOptions();
  useQueuedMessage();
  useNewChatKeys();

  useEffect(() => {
    void loadSchemas();
    let stop = false;
    const loop = async () => {
      if (stop) return;
      await poll();
      const now = useDesk.getState().snapshot?.status;
      window.setTimeout(loop, now === "loading" || now === "stopping" ? 600 : 1200);
    };
    void loop();
    return () => { stop = true; };
  }, [poll, loadSchemas]);

  // A model chosen in the sheet is ready: back to the chat.
  const last = useRef<string | undefined>(undefined);
  useEffect(() => {
    const { sheet: open, setSheet } = useDesk.getState();
    if (last.current && last.current !== status && status === "running" && open === "model") setSheet("");
    last.current = status;
  }, [status]);

  const over = page === "chat" ? sheet : "";
  return (
    <div className="h-app">
      <div className="w-area" key={page} inert={over !== ""}>
        {page === "chat" && <ChatPage />}
        {page === "models" && <ModelsPage />}
        {page === "connect" && <ConnectPage />}
        {page === "system" && <SystemPage />}
        {page === "advanced" && <AdvancedPage />}
        {page === "best" && <BestPage />}
      </div>
      {over === "model" && <ModelSheet />}
      {over === "options" && <OptionsSheet />}
      {over === "chats" && <ChatsSheet />}
      <Toasts />
    </div>
  );
}
