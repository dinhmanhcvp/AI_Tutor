import { useCallback, useEffect, useRef, useState } from "react";
import { parseMessage } from "../../lib/protocol.ts";
import { connect } from "../../lib/socket.ts";
import type { Connection } from "../../lib/socket.ts";
import { applyStudio, initialStudio, pressed } from "../../lib/studio.ts";
import type { Command, StudioState } from "../../lib/studio.ts";

const TOKEN = "studio-token";
const REFUSED = 1008;

export type Link = "signed-out" | "connecting" | "online" | "offline";
export interface Extra {
  target?: string;
  text?: string;
  enabled?: boolean;
  problemIds?: string[];
  streamMode?: string;
}
export type Send = (command: Command, control: string, extra?: Extra) => void;

export function useStudio() {
  const [token, setToken] = useState<string | null>(null);
  const [link, setLink] = useState<Link>("signed-out");
  const [wrongCode, setWrongCode] = useState(false);
  const [state, setState] = useState<StudioState>(initialStudio);
  const line = useRef<Connection | null>(null);
  const sent = useRef(0);

  useEffect(() => setToken(sessionStorage.getItem(TOKEN)), []);

  useEffect(() => {
    if (!token) return;
    setLink("connecting");
    const connection = connect("/ws/studio", {
      onOpen: (send) => send(JSON.stringify({ event: "AUTH", payload: { token } })),
      onMessage: (raw) => {
        const m = parseMessage(raw);
        if (!m) return;
        setLink("online"); // the server only talks after accepting the code
        setState((s) => applyStudio(s, m, Date.now()));
      },
      onClose: (code) => {
        if (code !== REFUSED) return void setLink("offline");
        sessionStorage.removeItem(TOKEN);
        setToken(null);
        setWrongCode(true);
        setLink("signed-out");
        return false;
      },
    });
    line.current = connection;
    return () => connection.close();
  }, [token]);

  const signIn = (code: string) => {
    sessionStorage.setItem(TOKEN, code);
    setWrongCode(false);
    setToken(code);
  };

  const send: Send = useCallback((command, control, { target, text, enabled, problemIds, streamMode } = {}) => {
    const requestId = `${Date.now().toString(36)}-${(sent.current += 1)}`;
    const payload = {
      command, request_id: requestId, target_id: target ?? null, text: text ?? null, enabled: enabled ?? null,
      problem_ids: problemIds ?? null, stream_mode: streamMode ?? null,
    };
    if (!line.current?.send(JSON.stringify({ event: "OPERATOR_COMMAND", payload }))) return setLink("offline");
    setState((s) => pressed(s, command, control, requestId, target, enabled));
  }, []);

  const hideMentor = (id: string) => setState((s) => ({ ...s, hidden: [...s.hidden, id], mentor: s.mentor.filter((m) => m.id !== id) }));
  const dismissNotice = () => setState(({ errors: { "": _gone, ...errors }, ...s }) => ({ ...s, errors }));

  return { link, wrongCode, token, state, signIn, send, hideMentor, dismissNotice };
}
