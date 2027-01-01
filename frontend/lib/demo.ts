/** A short rehearsal for /stage?demo=1. It speaks the server's protocol, so the real player runs it. */
import type { Connection } from "./socket.ts";
import { parseMessage } from "./protocol.ts";
import type { Json } from "./protocol.ts";

type Item = { event: string; payload: Json; waitMs?: number };

const PROBLEM_ID = "math9_sqrt_01";
const action = (tool: string, args: Json, offset_ms = 0): Json => ({ offset_ms, tool, args });
const state = (from_state: string, to_state: string): Item => ({
  event: "FSM_STATE_CHANGED",
  payload: { from_state, to_state, trigger: "advance", problem_index: 0 },
});
const block = (id: string, fsm: string, mood: string, duration_ms: number, display_text: string, board_actions: Json[] = []): Item => ({
  event: "TIMELINE_BLOCK",
  payload: {
    block_id: `blk_demo_${id}`, state: fsm, problem_id: PROBLEM_ID, display_text, tts_text: "demo", audio_url: `mock://${id}`,
    duration_ms, avatar_mood: mood, board_actions, elapsed_ms: 0,
  },
});
const pollArgs = (A: number, B: number, C: number, D: number, remaining_sec: number): Json => ({
  counts: { A, B, C, D }, total_votes: A + B + C + D, remaining_sec,
});
const step = (id: string, latex: string, note: string, target = id): Item =>
  block(id, "STEP_BY_STEP_SOLUTION", "explaining", 7000, `Bước: $${latex}$`, [
    action("board_render_step", { step_id: id, latex, annotation: note, color: "blue" }),
    action("board_highlight_region", { target_id: target, style: "pulse_orange", label: note.slice(0, 48) }, 1500),
  ]);

export const demoScript: Item[] = [
  state("IDLE", "INTRO_HOOK"),
  block("intro", "INTRO_HOOK", "celebrating", 6000, "Chào các em! Hôm nay mình cùng săn bẫy trong đề thi vào 10. Câu đầu tiên có rất nhiều bạn mất điểm."),
  state("INTRO_HOOK", "PRESENT_PROBLEM"),
  block("present", "PRESENT_PROBLEM", "explaining", 7000, "Câu 1", [
    action("board_set_problem", {
      problem_id: PROBLEM_ID,
      statement_latex: "\\text{Tìm số nghiệm của phương trình } \\sqrt{2x - 1} = x - 2",
      options: { A: "2 nghiệm (x = 5, x = 1)", B: "1 nghiệm (x = 5)", C: "1 nghiệm (x = 1)", D: "Vô nghiệm" },
      subject: "Toán 9 - Ôn thi vào 10",
    }),
    action("board_highlight_region", { target_id: "problem_rhs", style: "glow_blue", label: "Đọc kỹ điều kiện đề bài!" }, 1200),
  ]),
  state("PRESENT_PROBLEM", "COUNTDOWN_POLL"),
  ...Array.from({ length: 12 }, (_, i): Item => ({
    event: "POLL_UPDATED",
    payload: pollArgs(2 + i * 5, 1 + i * 3, i, Math.floor(i / 2), 20 - i),
    waitMs: 1000,
  })),
  block("nudge", "COUNTDOWN_POLL", "thinking", 5000, "Các em đọc thật kỹ, coi chừng sập bẫy nhé! Bình luận ngay A, B, C hoặc D.", [
    action("board_update_poll", pollArgs(57, 34, 11, 5, 8)),
  ]),
  state("COUNTDOWN_POLL", "REVEAL_TRAP_AND_STATS"),
  block("reveal", "REVEAL_TRAP_AND_STATS", "surprised", 9000,
    "Hết giờ! Hơn một nửa lớp chọn A, và A chính là cái bẫy. Các bạn bình phương hai vế ngay mà quên điều kiện vế phải x - 2 >= 0, nên nhận nhầm nghiệm ngoại lai x = 1.",
    [action("board_update_poll", { ...pollArgs(61, 37, 12, 6, 0), reveal_correct: "B", trap_option: "A" })]),
  state("REVEAL_TRAP_AND_STATS", "STEP_BY_STEP_SOLUTION"),
  step("s1", "\\text{ĐKXĐ (điều kiện có nghiệm): } x - 2 \\ge 0 \\Leftrightarrow x \\ge 2", "Bắt buộc đặt điều kiện không âm cho vế phải trước khi bình phương hai vế.", "problem_rhs"),
  step("s2", "2x - 1 = (x - 2)^2 \\Leftrightarrow x^2 - 6x + 5 = 0", "Bình phương hai vế, khai triển hằng đẳng thức và thu gọn về phương trình bậc hai."),
  step("s3", "x = 5 \\text{ (thỏa mãn } x \\ge 2\\text{) hoặc } x = 1 \\text{ (loại)}", "Đối chiếu lại điều kiện x >= 2 để loại nghiệm ngoại lai x = 1. Vậy chỉ có 1 nghiệm x = 5."),
  state("STEP_BY_STEP_SOLUTION", "COMMENT_QA_WINDOW"),
  block("qa", "COMMENT_QA_WINDOW", "explaining", 9000,
    "Câu hỏi rất hay! Khi bình phương, vế phải là một bình phương nên luôn không âm. Vì vậy 2x - 1 tự động lớn hơn hoặc bằng 0 rồi, chỉ cần đặt điều kiện cho x - 2 là đủ.",
    [action("board_pin_comment_cluster", { sanitized_question: "Tại sao không cần đặt điều kiện 2x - 1 >= 0 ạ?", ask_count: 7, safe_usernames: ["Minh Anh", "Tuấn"] })]),
  state("COMMENT_QA_WINDOW", "CONVERSION_CTA"),
  block("cta", "CONVERSION_CTA", "celebrating", 8000, "Mời các em quét mã để làm thử.", [
    action("board_clear_pin", {}),
    action("board_show_conversion_cta", { problem_id: PROBLEM_ID, check_url: `/check?problem_id=${PROBLEM_ID}`, headline: "Quét để làm 3 câu vá lỗi này", countdown_sec: 20 }),
  ]),
  state("CONVERSION_CTA", "TRANSITION_OR_OUTRO"),
  state("TRANSITION_OR_OUTRO", "OUTRO_SUMMARY"),
  block("outro", "OUTRO_SUMMARY", "celebrating", 5000, "Hôm nay mình đã gỡ xong một cái bẫy rất hay gặp. Chúc các em ôn thi thật tốt!"),
  { event: "SESSION_ENDED", payload: { status: "completed" } },
];

/** Stands in for the server: sends the next item once the page reports the current block is over. */
export function connectDemo(onMessage: (raw: string) => void): Connection {
  let index = 0;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let waitingFor: unknown = null;
  const next = () => {
    const item = demoScript[index++];
    if (!item) return;
    waitingFor = item.event === "TIMELINE_BLOCK" ? item.payload.block_id : null;
    if (!waitingFor) timer = setTimeout(next, item.waitMs ?? 0);
    onMessage(JSON.stringify({ event: item.event, timestamp_ms: 0, session_id: "demo", payload: item.payload }));
  };
  timer = setTimeout(next, 0);
  return {
    send(raw) {
      if (waitingFor && parseMessage(raw)?.payload.block_id === waitingFor) {
        waitingFor = null;
        timer = setTimeout(next, 0);
      }
      return true;
    },
    close: () => clearTimeout(timer),
  };
}
