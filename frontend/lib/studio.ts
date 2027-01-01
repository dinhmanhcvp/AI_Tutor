/** What the operator sees, as a pure function of the messages received and the buttons pressed. */
import { isObject, num, objects, str } from "./protocol.ts";
import type { Json, WsMessage } from "./protocol.ts";

export type Command =
  | "START" | "PAUSE" | "RESUME" | "SKIP_STEP" | "EMERGENCY_MUTE_FALLBACK" | "RECOVER_FROM_FALLBACK" | "APPROVE_CLUSTER"
  | "SKIP_CLUSTER" | "PRIORITIZE_CLUSTER" | "INJECT_ANNOUNCEMENT" | "SET_MENTOR_APPROVAL" | "END_SESSION";

export interface Question {
  id: string;
  text: string;
  count: number;
  status: string;
}
export interface MentorItem {
  id: string;
  text: string;
  author: string;
  reason: string;
  urgent: boolean;
}
export interface BlockedItem {
  id: string;
  text: string;
  author: string;
  reason: string;
}

export interface StudioState {
  sessionId: string;
  phase: string;
  problemNumber: number | null;
  /** Server clock; null when this page joined after the start. */
  startedAtMs: number | null;
  clockOffsetMs: number;
  speech: string;
  questions: Question[];
  /** What the operator decided; the server only resends the list when a new question arrives. */
  decisions: Record<string, string>;
  mentor: MentorItem[];
  blocked: BlockedItem[];
  blockedTotal: number;
  telemetry: Json | null;
  ended: { status: string; report: string; problem: string } | null;
  /** The voice is reading its lines ahead; the show starts by itself after that. */
  preparing: { done: number; total: number } | null;
  approval: boolean | null;
  paused: boolean;
  /** Refusals, keyed by the control that caused them; "" when it is not known. */
  errors: Record<string, string>;
  /** Commands waiting for their COMMAND_RESULT, with what to put back if refused. */
  pending: Record<string, Pending>;
  /** Mentor rows put away on this page. */
  hidden: string[];
}

interface Pending {
  control: string;
  command: Command;
  target: string;
  paused: boolean;
  approval: boolean | null;
  decision: string | undefined;
}

export const initialStudio: StudioState = {
  sessionId: "none", phase: "IDLE", problemNumber: null, startedAtMs: null, clockOffsetMs: 0, speech: "",
  questions: [], decisions: {}, mentor: [], blocked: [], blockedTotal: 0, telemetry: null, ended: null, preparing: null,
  approval: null, paused: false, errors: {}, pending: {}, hidden: [],
};

export const STEPS: { phases: string[]; label: string }[] = [
  { phases: ["INTRO_HOOK"], label: "Mở đầu" },
  { phases: ["PRESENT_PROBLEM"], label: "Đọc đề" },
  { phases: ["COUNTDOWN_POLL"], label: "Bình chọn" },
  { phases: ["REVEAL_TRAP_AND_STATS"], label: "Chỉ ra bẫy" },
  { phases: ["STEP_BY_STEP_SOLUTION"], label: "Giải từng bước" },
  { phases: ["COMMENT_QA_WINDOW"], label: "Trả lời câu hỏi" },
  { phases: ["CONVERSION_CTA"], label: "Mời làm bài thử" },
  { phases: ["TRANSITION_OR_OUTRO", "OUTRO_SUMMARY"], label: "Chuyển câu, chào" },
];

export function phaseLabel(phase: string): string {
  if (phase === "IDLE") return "Chưa bắt đầu";
  if (phase === "SAFE_FALLBACK") return "Đang tắt tiếng, hiện màn hình chờ";
  return STEPS.find((s) => s.phases.includes(phase))?.label ?? "Đang phát";
}

const RULES: Record<string, string> = {
  empty_text: "Không có nội dung",
  max_length_exceeded: "Quá dài",
  char_flood: "Gõ lặp ký tự",
  url_link: "Có đường dẫn",
  rate_limit_flood: "Gửi quá nhiều",
  duplicate_text_spam: "Gửi lặp lại",
};

export function blockedReason(rule: string): string {
  if (RULES[rule]) return RULES[rule];
  return rule.includes("profanity") ? "Lời lẽ thô tục" : "Cố phá hoặc điều khiển AI";
}

export function mentorReason(reason: string): string {
  if (reason.startsWith("urgent_wellbeing")) return "Cần quan tâm ngay";
  if (reason.startsWith("llm_unavailable")) return "AI đang bận nên chưa đọc được câu này";
  if (reason.includes("off_topic")) return "Câu hỏi ngoài đề đang chữa";
  return "AI chưa chắc đáp án nên không tự trả lời";
}

const VIETNAMESE = /[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]/i;

/** The state machine refuses in English; say what it means instead. */
export function refusal(reason: string): string {
  if (/RESUME without PAUSE/.test(reason)) return "Buổi phát đang chạy, không cần bấm nói tiếp.";
  if (/already paused/.test(reason)) return "Đang tạm dừng rồi.";
  if (/PAUSE not allowed/.test(reason)) return "Đoạn này không tạm dừng được.";
  if (/SKIP not allowed/.test(reason)) return "Đoạn này không bỏ qua được.";
  if (/EMERGENCY_FALLBACK not allowed/.test(reason)) return "Không tắt tiếng được ở đoạn này, hoặc đã tắt rồi.";
  if (/recover\(\)/.test(reason)) return "Không ở màn hình chờ nên không có gì để phát lại.";
  if (/announcement is empty|text is empty/.test(reason)) return "Chưa có nội dung thông báo.";
  if (/announcement exceeds/.test(reason)) return "Thông báo dài quá 300 ký tự.";
  if (/already finished/.test(reason)) return "Buổi phát đã kết thúc.";
  return VIETNAMESE.test(reason) ? reason : "Máy chủ chưa nhận lệnh này. Đợi vài giây rồi bấm lại.";
}

const ENDED: Record<string, string> = { completed: "Đã dạy hết các câu.", stopped: "Buổi phát được dừng giữa chừng.", error: "Buổi phát dừng vì máy chủ gặp lỗi." };

export function pressed(s: StudioState, command: Command, control: string, requestId: string, target = "", enabled?: boolean): StudioState {
  // A new press makes old refusals stale; a notice from the server itself stays until dismissed.
  const errors: Record<string, string> = s.errors[""] ? { "": s.errors[""] } : {};
  const before: Pending = { control, command, target, paused: s.paused, approval: s.approval, decision: s.decisions[target] };
  const next: StudioState = { ...s, errors, pending: { ...s.pending, [requestId]: before } };
  if (command === "PAUSE") next.paused = true;
  if (command === "RESUME" || command === "RECOVER_FROM_FALLBACK") next.paused = false;
  if (command === "APPROVE_CLUSTER") next.decisions = { ...s.decisions, [target]: "APPROVED" };
  if (command === "PRIORITIZE_CLUSTER") next.decisions = { ...s.decisions, [target]: "FIRST" };
  if (command === "SKIP_CLUSTER") next.decisions = { ...s.decisions, [target]: "SKIPPED" };
  if (command === "SET_MENTOR_APPROVAL") next.approval = enabled ?? null;
  return next;
}

function answered(s: StudioState, p: Json): StudioState {
  const id = str(p.request_id);
  const sent = s.pending[id];
  if (!sent) return s;
  const { [id]: _done, ...pending } = s.pending;
  if (p.ok === true) return { ...s, pending };
  const reason = str(p.reason);
  const next: StudioState = { ...s, pending, errors: { ...s.errors, [sent.control]: refusal(reason) } };
  // Take back what the button had optimistically shown.
  if (sent.command === "PAUSE") next.paused = sent.paused || /already paused/.test(reason);
  if (sent.command === "RESUME" || sent.command === "RECOVER_FROM_FALLBACK") next.paused = sent.paused;
  if (sent.command === "SET_MENTOR_APPROVAL") next.approval = sent.approval;
  if (sent.target) {
    const { [sent.target]: _old, ...decisions } = s.decisions;
    next.decisions = sent.decision === undefined ? decisions : { ...decisions, [sent.target]: sent.decision };
  }
  return next;
}

const MAX_ROWS = 200;

const readQuestions = (v: unknown): Question[] =>
  objects(v)
    .map((c) => ({ id: str(c.cluster_id), text: str(c.canonical_question), count: num(c.ask_count, 1), status: str(c.status, "PENDING") }))
    .filter((q) => q.id && q.text);

function readMentor(p: Json): MentorItem {
  const reason = str(p.reason);
  return { id: str(p.queue_id), text: str(p.raw_question), author: str(p.author_ref), reason, urgent: reason.startsWith("urgent_wellbeing") };
}

const readBlocked = (p: Json): BlockedItem => ({ id: str(p.log_id), text: str(p.raw_text), author: str(p.raw_author_name), reason: blockedReason(str(p.matched_rule)) });

const readPreparing = (p: Json): StudioState["preparing"] => ({ done: num(p.done), total: num(p.total) });

const readEnded = (p: Json): NonNullable<StudioState["ended"]> => ({
  status: ENDED[str(p.status)] ?? "Buổi phát đã kết thúc.",
  report: str(p.report),
  problem: str(p.report_error) ? "Máy chủ không ghi được báo cáo." : "",
});

export function applyStudio(s: StudioState, m: WsMessage, now: number): StudioState {
  let base = { ...s, clockOffsetMs: now - m.timestampMs };
  if (m.sessionId !== "none" && m.sessionId !== s.sessionId) {
    // `approval` is a choice made for the previous session's harness, so it is forgotten too.
    // The START that opened this session is still waiting for its result.
    base = { ...initialStudio, sessionId: m.sessionId, clockOffsetMs: base.clockOffsetMs, pending: s.pending };
  }
  const p = m.payload;
  switch (m.event) {
    case "FSM_STATE_CHANGED": {
      const phase = str(p.to_state, base.phase);
      if (base.ended && phase === "IDLE") return base;
      const first = str(p.from_state) === "IDLE";
      return {
        ...base,
        phase,
        problemNumber: typeof p.problem_index === "number" && !["IDLE", "INTRO_HOOK", "OUTRO_SUMMARY"].includes(phase) ? p.problem_index + 1 : null,
        startedAtMs: first ? m.timestampMs : base.startedAtMs,
        questions: phase === "PRESENT_PROBLEM" ? [] : base.questions,
        speech: phase === "COUNTDOWN_POLL" ? "" : base.speech, // the only silent part
      };
    }
    case "TIMELINE_BLOCK": {
      const answering = objects(p.board_actions).find((a) => a.tool === "board_pin_comment_cluster");
      const question = answering && typeof answering.args === "object" ? str((answering.args as Json | null)?.sanitized_question) : "";
      return {
        ...base,
        speech: str(p.display_text),
        questions: question ? base.questions.map((q) => (q.text === question ? { ...q, status: "ANSWERED" } : q)) : base.questions,
      };
    }
    case "STUDIO_SNAPSHOT":
      // The server's truth: it replaces whatever this page guessed or missed.
      return {
        ...base,
        paused: p.paused === true,
        approval: typeof p.approval === "boolean" ? p.approval : null,
        startedAtMs: typeof p.started_at_ms === "number" ? p.started_at_ms : null,
        questions: readQuestions(p.questions),
        decisions: {},
        pending: {},
        mentor: objects(p.mentor).map(readMentor).filter((x) => x.id && !base.hidden.includes(x.id)),
        blocked: objects(p.blocked).map(readBlocked).reverse(), // newest first on screen
        blockedTotal: num(p.blocked_total),
        ended: isObject(p.ended) ? readEnded(p.ended) : null,
        preparing: isObject(p.preparing) ? readPreparing(p.preparing) : null,
      };
    case "VOICE_PREPARING": {
      const reason = str(p.reason);
      return {
        ...base,
        preparing: p.active === true ? readPreparing(p) : null,
        errors: reason ? { ...base.errors, start: refusal(reason) } : base.errors,
      };
    }
    case "TRIAGE_QUEUE_UPDATED":
      return { ...base, questions: readQuestions(p.clusters) };
    case "MENTOR_QUEUE_UPDATED": {
      const item = readMentor(p);
      if (!item.id || base.hidden.includes(item.id)) return base;
      // Urgent ones are never pushed out by the size limit.
      const rest = base.mentor.filter((x) => x.id !== item.id);
      return { ...base, mentor: [item, ...rest.filter((x, i) => x.urgent || i < MAX_ROWS)] };
    }
    case "MODERATION_LOG_ADDED": {
      const item = readBlocked(p);
      if (item.id && base.blocked.some((x) => x.id === item.id)) return base; // already in the snapshot
      return { ...base, blocked: [item, ...base.blocked].slice(0, MAX_ROWS), blockedTotal: base.blockedTotal + 1 };
    }
    case "TELEMETRY_UPDATED":
      return { ...base, telemetry: p };
    case "COMMAND_RESULT":
      return answered(base, p);
    case "ERROR":
      return { ...base, errors: { ...base.errors, "": refusal(str(p.reason)) } };
    case "SESSION_ENDED":
      return {
        ...base,
        phase: "IDLE", problemNumber: null, startedAtMs: null, speech: "", questions: [], decisions: {}, paused: false,
        ended: readEnded(p),
      };
    default:
      return base;
  }
}

/** Which problems START airs, and in what order. */
export interface Choice {
  id: string;
  on: boolean;
}

export function move<T>(list: T[], from: number, by: number): T[] {
  const to = from + by;
  if (to < 0 || to >= list.length) return list;
  const next = [...list];
  [next[from], next[to]] = [next[to]!, next[from]!];
  return next;
}

export const chosenIds = (list: Choice[]): string[] => list.filter((c) => c.on).map((c) => c.id);

export const running = (s: StudioState): boolean => s.phase !== "IDLE" && !s.ended;

export const questionStatus = (s: StudioState, q: Question): string => (q.status === "ANSWERED" ? q.status : (s.decisions[q.id] ?? q.status));

/** Questions still on the list, as opposed to answered or dropped. */
export const openQuestions = (s: StudioState): Question[] => s.questions.filter((q) => !["SKIPPED", "ANSWERED"].includes(questionStatus(s, q)));

export function formatElapsed(ms: number): string {
  const sec = Math.max(0, Math.floor(ms / 1000));
  const two = (n: number) => String(n).padStart(2, "0");
  return `${sec >= 3600 ? `${Math.floor(sec / 3600)}:` : ""}${two(Math.floor(sec / 60) % 60)}:${two(sec % 60)}`;
}
