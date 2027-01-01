import assert from "node:assert/strict";
import { test } from "node:test";
import { applyStudio, formatElapsed, initialStudio, openQuestions, pressed, questionStatus, refusal, running } from "./studio.ts";
import type { StudioState } from "./studio.ts";

const msg = (event: string, payload: Record<string, unknown>, sessionId = "s1") => ({ event, payload, sessionId, timestampMs: 1000 });
const feed = (s: StudioState, event: string, payload: Record<string, unknown>, now = 0) => applyStudio(s, msg(event, payload), now);
const live = feed(initialStudio, "FSM_STATE_CHANGED", { from_state: "IDLE", to_state: "INTRO_HOOK", problem_index: 0 });
const cluster = (cluster_id: string) => ({ cluster_id, canonical_question: `Câu ${cluster_id}`, ask_count: 2, status: "PENDING" });

test("a refusal lands next to the button pressed and undoes what it showed", () => {
  let s = feed(live, "TRIAGE_QUEUE_UPDATED", { clusters: [cluster("c1")] });
  s = pressed(s, "SKIP_CLUSTER", "skip-c1", 100, "c1");
  assert.equal(openQuestions(s).length, 0);
  s = feed(s, "ERROR", { reason: "Thiếu target_id." }, 200);
  assert.equal(openQuestions(s).length, 1);
  assert.equal(s.errors["skip-c1"], "Thiếu target_id.");
  s = pressed(s, "SKIP_CLUSTER", "skip-c1", 300, "c1");
  assert.deepEqual(s.errors, {});
});

test("an error nobody caused is shown on its own", () => {
  const s = feed(pressed(live, "PAUSE", "pause", 0), "ERROR", { reason: "Vòng đọc bình luận đã dừng." }, 60_000);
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
  let s = pressed(feed(live, "TRIAGE_QUEUE_UPDATED", { clusters: [cluster("c1")] }), "APPROVE_CLUSTER", "a", 0, "c1");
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
