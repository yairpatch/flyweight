// The link between the options and the chat, which keeps settings of its own.
import { useEffect } from "react";
import { useStore } from "../store";
import { saveSettings } from "../lib/settings";
import type { Attachment, GenerationSettings } from "../types";
import { chatChanges } from "./answers";
import { useDesk, useOptions } from "./state";

/** Change the chat's settings without marking them as set by hand, which
 *  would stop them from following the model's own defaults. */
export function setChat(patch: Partial<GenerationSettings>): void {
  const settings = { ...useStore.getState().settings, ...patch };
  saveSettings(settings);
  useStore.setState({ settings });
}

/** Keep what the chat sends the same as what the options say. */
export function useChatFollowsOptions(): void {
  const values = useOptions();
  const props = useStore((s) => s.props);
  const settings = useStore((s) => s.settings);
  useEffect(() => {
    const changes = chatChanges(values, props, settings);
    if (Object.keys(changes).length) setChat(changes);
  }, [values, props, settings]);
}

/** An empty chat with the message box ready, from anywhere in the app. The
 *  text in the box stays; a reply that is being written goes on in its chat. */
export function newChat(): void {
  openChat(null);
  window.setTimeout(() => document.querySelector<HTMLTextAreaElement>(".composer__input")?.focus(), 60);
}

export function openChat(id: string | null): void {
  const { activeId, setMode, selectConversation } = useStore.getState();
  setMode("chat");
  if (id !== activeId) {
    useDesk.setState({ queued: false }); // a waiting message belongs to the chat it was written in
    selectConversation(id);
  }
  useDesk.setState({ page: "chat", sheet: "" });
}

/** Ctrl+N, and the chat page's own Ctrl+Shift+O. */
export function useNewChatKeys(): void {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const key = event.key.toLowerCase();
      if (!(event.ctrlKey || event.metaKey) || event.altKey || key !== (event.shiftKey ? "o" : "n")) return;
      event.preventDefault();
      if (!event.repeat) newChat();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
}

/** Send a message; without a running model, start it and send when it is ready. */
export async function send(text: string, attachments: Attachment[] = []): Promise<void> {
  const { snapshot, call, poll } = useDesk.getState();
  const { generating, props } = useStore.getState();
  if (snapshot?.status === "running" && !snapshot.nextModel && props && !generating) {
    await useStore.getState().sendMessage(text, attachments);
    return;
  }
  useStore.setState({ draft: text, pendingAttachments: attachments });
  if (snapshot?.status === "idle" || snapshot?.status === "failed") {
    const started = await call<{ ok: boolean }>("/api/start");
    if (!started?.ok) return;
    await poll(); // so that an earlier failure is not taken for this start's
  }
  useDesk.setState({ queued: true });
}

/** The other half of `send`: the message that waited for the model. */
export function useQueuedMessage(): void {
  const queued = useDesk((s) => s.queued);
  const status = useDesk((s) => s.snapshot?.status);
  const ready = useStore((s) => s.props !== null && !s.generating); // one answer at a time
  useEffect(() => {
    if (!queued) return;
    if (status === "running" && ready) {
      useDesk.setState({ queued: false });
      const { draft, pendingAttachments, sendMessage } = useStore.getState();
      void sendMessage(draft, pendingAttachments);
    } else if (status === "failed") useDesk.setState({ queued: false });
  }, [queued, status, ready]);
}
