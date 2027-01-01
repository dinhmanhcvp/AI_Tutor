/** WebSocket that reconnects by itself. */
export const WS_URL = (process.env.NEXT_PUBLIC_WS_URL ?? "ws://127.0.0.1:8000").replace(/\/+$/, "");

/** 0.5 s, 1 s, 2 s ... at most 10 s, spread out so many pages do not return at once. */
export function backoffMs(attempt: number, random = Math.random()): number {
  return Math.round(Math.min(10_000, 500 * 2 ** Math.min(attempt, 10)) * (0.75 + random * 0.5));
}

export interface Connection {
  send(message: string): boolean;
  close(): void;
}

export interface Handlers {
  onOpen?(send: (message: string) => void): void;
  onMessage(raw: unknown): void;
  /** Return false to stop trying. */
  onClose?(code: number): boolean | void;
}

export function connect(path: string, handlers: Handlers): Connection {
  let socket: WebSocket | null = null;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let attempt = 0;
  let closed = false;

  const open = () => {
    const ws = new WebSocket(WS_URL + path);
    socket = ws;
    ws.onopen = () => handlers.onOpen?.((message) => ws.send(message));
    ws.onmessage = (e: MessageEvent<unknown>) => {
      attempt = 0; // only a server that talks counts as recovered
      handlers.onMessage(e.data);
    };
    ws.onclose = (e) => {
      if (closed) return;
      if (handlers.onClose?.(e.code) === false) return;
      timer = setTimeout(open, backoffMs(attempt++));
    };
  };
  open();

  return {
    send(message) {
      if (socket?.readyState !== WebSocket.OPEN) return false;
      socket.send(message);
      return true;
    },
    close() {
      closed = true;
      clearTimeout(timer);
      socket?.close();
    },
  };
}
