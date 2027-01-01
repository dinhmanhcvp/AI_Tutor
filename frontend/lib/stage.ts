/** What is on air, as a pure function of the messages received. */
import { asMood, asOption, isObject, num, objects, optionMap, str } from "./protocol.ts";
import type { BoardAction, Json, Mood, OptionKey, WsMessage } from "./protocol.ts";

export const DEFAULT_FALLBACK = "Đang cập nhật dữ liệu đề bài, các bạn chờ 10 giây nhé!";

export interface Step {
  id: string;
  latex: string;
  note: string;
}

export interface Poll {
  counts: Record<OptionKey, number>;
  total: number;
  remainingSec: number;
}

export interface StageState {
  sessionId: string;
  /** FSM state, or "ENDED". */
  phase: string;
  problem: { id: string; statement: string; options: Record<OptionKey, string>; subject: string } | null;
  steps: Step[];
  highlight: { target: string; style: string; label: string } | null;
  poll: Poll | null;
  reveal: { correct: OptionKey | null; trap: OptionKey | null } | null;
  pin: { question: string; count: number; names: string[] } | null;
  cta: { problemId: string; headline: string; shortUrl: string } | null;
  fallback: string | null;
  mood: Mood;
}

export const initialStage: StageState = {
  sessionId: "none",
  phase: "IDLE",
  problem: null,
  steps: [],
  highlight: null,
  poll: null,
  reveal: null,
  pin: null,
  cta: null,
  fallback: null,
  mood: "idle",
};

function readPoll(p: Json): Poll {
  const counts = optionMap(p.counts, (v) => Math.max(0, num(v)));
  return {
    counts,
    total: Math.max(num(p.total_votes), counts.A + counts.B + counts.C + counts.D),
    remainingSec: Math.max(0, num(p.remaining_sec)),
  };
}

export function applyAction(s: StageState, { tool, args }: BoardAction): StageState {
  switch (tool) {
    case "board_set_problem":
      return {
        ...initialStage,
        sessionId: s.sessionId,
        phase: s.phase,
        mood: s.mood,
        problem: {
          id: str(args.problem_id),
          statement: str(args.statement_latex),
          options: optionMap(args.options, (v) => str(v)),
          subject: str(args.subject),
        },
      };
    case "board_render_step": {
      const step: Step = { id: str(args.step_id), latex: str(args.latex), note: str(args.annotation) };
      if (!step.latex) return s;
      const known = s.steps.some((x) => x.id === step.id); // replayed after a fallback
      return { ...s, highlight: null, steps: known ? s.steps.map((x) => (x.id === step.id ? step : x)) : [...s.steps, step] };
    }
    case "board_highlight_region": {
      const label = str(args.label);
      // The backend cuts a step's note at 48 characters for the label: the note itself is already on the board.
      const repeated = s.steps.some((x) => x.note.startsWith(label.replace(/…$/, "")));
      return { ...s, highlight: { target: str(args.target_id), style: str(args.style), label: repeated ? "" : label } };
    }
    case "board_update_poll": {
      const correct = asOption(args.reveal_correct);
      const trap = asOption(args.trap_option);
      return { ...s, poll: readPoll(args), reveal: correct || trap ? { correct, trap } : s.reveal };
    }
    case "board_pin_comment_cluster": {
      const question = str(args.sanitized_question);
      if (!question) return s;
      const names = Array.isArray(args.safe_usernames) ? args.safe_usernames.filter((n): n is string => typeof n === "string" && n !== "") : [];
      return { ...s, pin: { question, count: Math.max(1, num(args.ask_count, 1)), names } };
    }
    case "board_clear_pin":
      return { ...s, pin: null };
    case "board_show_conversion_cta":
      return { ...s, cta: { problemId: str(args.problem_id), headline: str(args.headline), shortUrl: str(args.short_url) } };
    case "board_show_fallback":
      return { ...s, fallback: str(args.message) || DEFAULT_FALLBACK };
    case "avatar_set_state":
      return { ...s, mood: asMood(args.mood, s.mood) };
    default:
      return s;
  }
}

/** Everything except TIMELINE_BLOCK, which the player runs against the audio clock. */
export function applyEvent(s: StageState, m: WsMessage): StageState {
  switch (m.event) {
    case "FSM_STATE_CHANGED": {
      const phase = str(m.payload.to_state);
      if (!phase) return s;
      // The server forgets the session once it ends; keep the goodbye screen until a new one starts.
      if (s.phase === "ENDED" && phase === "IDLE") return s;
      const next = { ...s, phase, fallback: phase === "SAFE_FALLBACK" ? (s.fallback ?? DEFAULT_FALLBACK) : null };
      if (phase === "OUTRO_SUMMARY") return { ...next, problem: null, steps: [], highlight: null, poll: null, reveal: null, pin: null, cta: null };
      if (phase !== "CONVERSION_CTA" && phase !== "SAFE_FALLBACK") next.cta = null;
      return next;
    }
    case "POLL_UPDATED":
      return { ...s, poll: readPoll(m.payload) };
    case "EMERGENCY_FALLBACK":
      return { ...s, fallback: s.fallback ?? DEFAULT_FALLBACK };
    case "STAGE_SNAPSHOT": {
      // Joined late: write what is already on the board. It arrives before the poll and the block on air.
      const next = objects(m.payload.actions).reduce(
        (acc, a) => applyAction(acc, { offsetMs: 0, tool: str(a.tool), args: isObject(a.args) ? a.args : {} }),
        s,
      );
      const same = s.problem !== null && s.problem.id === next.problem?.id; // a reconnect keeps what is pinned
      return { ...next, fallback: s.fallback, ...(same ? { pin: s.pin, cta: s.cta, highlight: s.highlight } : {}) };
    }
    case "SESSION_ENDED":
      return { ...initialStage, sessionId: s.sessionId, phase: "ENDED", mood: "celebrating" };
    default:
      return s;
  }
}

export type StepMode = "full" | "compact" | "hidden";

/** Level 0 shows all steps in full; each level folds, then drops, one more old step. The newest stays full. */
export function stepModes(count: number, level: number): StepMode[] {
  const old = Math.max(0, count - 1);
  const hidden = Math.min(old, Math.max(0, level - old));
  const folded = Math.min(old, level);
  return Array.from({ length: count }, (_, i) => (i < hidden ? "hidden" : i < folded ? "compact" : "full"));
}
