import assert from "node:assert/strict";
import { test } from "node:test";
import { applyStudio, chosenIds, move, formatElapsed, initialStudio, openQuestions, pressed, questionStatus, refusal, running } from "./studio.ts";
import type { StudioState } from "./studio.ts";

const msg = (event: string, payload: Record<string, unknown>, sessionId = "s1") => ({ event, payload, sessionId, timestampMs: 1000 });
const feed = (s: StudioState, event: string, payload: Record<string, unknown>, now = 0) => applyStudio(s, msg(event, payload), now);
const live = feed(initialStudio, "FSM_STATE_CHANGED", { from_state: "IDLE", to_state: "INTRO_HOOK", problem_index: 0 });
const cluster = (cluster_id: string) => ({ cluster_id, canonical_question: `Câu ${cluster_id}`, ask_count: 2, status: "PENDING" });

test("a refusal lands next to the button pressed and undoes what it showed", () => {
  let s = feed(live, "TRIAGE_QUEUE_UPDATED", { clusters: [cluster("c1")] });
  s = pressed(s, "SKIP_CLUSTER", "skip-c1", "r1", "c1");
  assert.equal(openQuestions(s).length, 0);
  s = feed(s, "COMMAND_RESULT", { request_id: "r1", ok: false, reason: "Thiếu target_id." }, 200);
  assert.equal(openQuestions(s).length, 1);
  assert.equal(s.errors["skip-c1"], "Thiếu target_id.");
  s = pressed(s, "SKIP_CLUSTER", "skip-c1", "r2", "c1");
  assert.deepEqual(s.errors, {});
});

test("an error nobody caused is shown on its own", () => {
  const s = feed(pressed(live, "PAUSE", "pause", "r1"), "ERROR", { reason: "Vòng đọc bình luận đã dừng." }, 60_000);
  assert.equal(s.errors[""], "Vòng đọc bình luận đã dừng.");
  assert.equal(s.paused, true);
});

test("internal English never reaches the operator", () => {
  for (const r of ["RESUME without PAUSE", "PAUSE not allowed in IDLE", "SKIP not allowed in SAFE_FALLBACK", "recover() requires SAFE_FALLBACK with a saved resume point", "something new", "announcement exceeds 300 characters"]) {
    assert.doesNotMatch(refusal(r), /not allowed|without|requires|something|exceeds|FALLBACK/);
  }
});

test("urgent wellbeing items survive a flood and duplicates", () => {
  let s = feed(live, "MENTOR_QUEUE_UPDATED", { queue_id: "u", reason: "urgent_wellbeing", raw_question: "..." });
  for (let i = 0; i < 500; i++) s = feed(s, "MENTOR_QUEUE_UPDATED", { queue_id: `m${i % 300}`, reason: "unverified_or_off_topic_question", raw_question: "?" });
  assert.equal(s.mentor.filter((m) => m.urgent).length, 1);
  assert.ok(s.mentor.length <= 202);
});

test("decisions outlive a refreshed list; answered questions leave it", () => {
  let s = pressed(feed(live, "TRIAGE_QUEUE_UPDATED", { clusters: [cluster("c1")] }), "APPROVE_CLUSTER", "a", "r1", "c1");
  s = feed(s, "TRIAGE_QUEUE_UPDATED", { clusters: [cluster("c1"), cluster("c2")] });
  assert.equal(questionStatus(s, s.questions[0]!), "APPROVED");
  s = feed(s, "TIMELINE_BLOCK", { display_text: "x", board_actions: [{ tool: "board_pin_comment_cluster", args: { sanitized_question: "Câu c1" } }] });
  assert.deepEqual(openQuestions(s).map((q) => q.id), ["c2"]);
});

test("session end keeps the report and items for people, and a new session starts clean", () => {
  let s = feed(live, "MENTOR_QUEUE_UPDATED", { queue_id: "m", reason: "x", raw_question: "?" });
  s = feed(s, "SESSION_ENDED", { status: "completed", report: "session_s1" });
  s = applyStudio(s, msg("FSM_STATE_CHANGED", { to_state: "IDLE" }, "none"), 0);
  assert.equal(s.ended?.report, "session_s1");
  assert.equal(s.mentor.length, 1);
  assert.equal(running(s), false);
  s = applyStudio(s, msg("FSM_STATE_CHANGED", { from_state: "IDLE", to_state: "INTRO_HOOK" }, "s2"), 0);
  assert.equal(s.ended, null);
  assert.equal(s.mentor.length, 0);
});

test("elapsed time", () => {
  assert.equal(formatElapsed(65_000), "01:05");
  assert.equal(formatElapsed(3_661_000), "1:01:01");
});

test("a result answers only its own command, however late", () => {
  let s = pressed(pressed(live, "PAUSE", "pause", "a"), "SET_MENTOR_APPROVAL", "approval", "b", "", true);
  s = feed(s, "COMMAND_RESULT", { request_id: "b", ok: true }, 60_000);
  s = feed(s, "COMMAND_RESULT", { request_id: "a", ok: false, reason: "PAUSE not allowed in IDLE" }, 90_000);
  assert.equal(s.approval, true);
  assert.equal(s.paused, false);
  assert.deepEqual(Object.keys(s.errors), ["pause"]);
  assert.deepEqual(s.pending, {});
});

test("a late studio gets the whole picture from the snapshot, once", () => {
  const blocked = { log_id: "l1", raw_text: "x", raw_author_name: "n", matched_rule: "url_link" };
  let s = feed(live, "STUDIO_SNAPSHOT", {
    paused: true, approval: false, started_at_ms: 500, questions: [cluster("c1")], blocked_total: 70,
    blocked: [{ ...blocked, log_id: "l0" }, blocked],
    mentor: [{ queue_id: "u", reason: "urgent_wellbeing", raw_question: "..." }],
    ended: null,
  });
  s = feed(s, "MODERATION_LOG_ADDED", blocked);
  assert.deepEqual([s.paused, s.approval, s.startedAtMs, s.blockedTotal], [true, false, 500, 70]);
  assert.deepEqual(s.blocked.map((b) => b.id), ["l1", "l0"]);
  assert.equal(s.mentor[0]!.urgent, true);
  assert.equal(openQuestions(s).length, 1);
  const after = applyStudio(initialStudio, { ...msg("STUDIO_SNAPSHOT", { ended: { status: "completed", report: "r" } }), sessionId: "none" }, 0);
  assert.equal(after.ended?.report, "r");
});

test("choosing and reordering problems", () => {
  const list = [{ id: "a", on: true }, { id: "b", on: false }, { id: "c", on: true }];
  assert.deepEqual(chosenIds(move(list, 2, -1)), ["a", "c"]);
  assert.deepEqual(move(list, 2, -2 + 1).map((c) => c.id), ["a", "c", "b"]);
  assert.equal(move(list, 0, -1), list);
});

test("reading ahead shows progress, then the show or the reason", () => {
  let s = feed(initialStudio, "VOICE_PREPARING", { active: true, done: 12, total: 40 });
  assert.deepEqual(s.preparing, { done: 12, total: 40 });
  assert.equal(running(s), false);
  s = feed(s, "STUDIO_SNAPSHOT", { preparing: { done: 13, total: 40 } });
  assert.deepEqual(s.preparing, { done: 13, total: 40 });
  const refused = feed(s, "VOICE_PREPARING", { active: false, reason: "Chưa dùng được giọng VieNeu-TTS." });
  assert.equal(refused.preparing, null);
  assert.equal(refused.errors.start, "Chưa dùng được giọng VieNeu-TTS.");
  assert.equal(feed(s, "VOICE_PREPARING", { active: false, reason: "" }).errors.start, undefined);
});
