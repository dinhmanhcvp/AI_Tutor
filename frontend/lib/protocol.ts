/** Messages from backend/app/schemas/{ws_events,timeline}.py, checked before they reach the screen. */

export const OPTION_KEYS = ["A", "B", "C", "D"] as const;
export type OptionKey = (typeof OPTION_KEYS)[number];

export const MOODS = ["idle", "explaining", "thinking", "surprised", "celebrating"] as const;
export type Mood = (typeof MOODS)[number];

export type Json = Record<string, unknown>;

export interface WsMessage {
  event: string;
  timestampMs: number;
  sessionId: string;
  payload: Json;
}

export interface BoardAction {
  offsetMs: number;
  tool: string;
  args: Json;
}

export interface Block {
  blockId: string;
  state: string;
  displayText: string;
  audioUrl: string;
  durationMs: number;
  mood: Mood;
  actions: BoardAction[];
  elapsedMs: number;
}

export const isObject = (v: unknown): v is Json => typeof v === "object" && v !== null && !Array.isArray(v);
export const str = (v: unknown, fallback = ""): string => (typeof v === "string" ? v : fallback);
export const num = (v: unknown, fallback = 0): number => (typeof v === "number" && Number.isFinite(v) ? v : fallback);
export const objects = (v: unknown): Json[] => (Array.isArray(v) ? v.filter(isObject) : []);

export const asOption = (v: unknown): OptionKey | null => OPTION_KEYS.find((k) => k === v) ?? null;
export const asMood = (v: unknown, fallback: Mood = "explaining"): Mood => MOODS.find((m) => m === v) ?? fallback;

export function optionMap<T>(source: unknown, read: (v: unknown) => T): Record<OptionKey, T> {
  const o = isObject(source) ? source : {};
  return { A: read(o.A), B: read(o.B), C: read(o.C), D: read(o.D) };
}

/** Null for anything that is not a usable message: a bad frame must never break the broadcast. */
export function parseMessage(raw: unknown): WsMessage | null {
  let data: unknown;
  try {
    data = typeof raw === "string" ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
  if (!isObject(data) || typeof data.event !== "string") return null;
  return {
    event: data.event,
    timestampMs: num(data.timestamp_ms),
    sessionId: str(data.session_id, "none"),
    payload: isObject(data.payload) ? data.payload : {},
  };
}

export function parseBlock(p: Json): Block | null {
  const blockId = str(p.block_id);
  const durationMs = num(p.duration_ms);
  if (!blockId || durationMs <= 0) return null;
  return {
    blockId,
    state: str(p.state),
    displayText: str(p.display_text),
    audioUrl: str(p.audio_url),
    durationMs,
    mood: asMood(p.avatar_mood),
    actions: objects(p.board_actions)
      .map((a) => ({ offsetMs: Math.max(0, num(a.offset_ms)), tool: str(a.tool), args: isObject(a.args) ? a.args : {} }))
      .sort((a, b) => a.offsetMs - b.offsetMs),
    elapsedMs: Math.max(0, num(p.elapsed_ms)),
  };
}
