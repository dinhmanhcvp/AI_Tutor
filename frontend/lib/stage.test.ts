import assert from "node:assert/strict";
import { test } from "node:test";
import { demoScript } from "./demo.ts";
import { StagePlayer, STALL_MS } from "./player.ts";
import type { AudioPort } from "./player.ts";
import { backoffMs } from "./socket.ts";
import { stepModes } from "./stage.ts";

function rig() {
  const audio = {
    url: "", from: 0, state: "loading" as ReturnType<AudioPort["status"]>, pos: 0, stops: 0,
    play(url: string, from: number) { this.url = url; this.from = from; this.pos = from; this.state = "loading"; },
    stop() { this.stops++; this.url = ""; },
    status() { return this.state; },
    positionMs() { return this.pos; },
  };
  const acks: string[] = [];
  const player = new StagePlayer(audio, (m) => acks.push((JSON.parse(m) as { payload: { block_id: string } }).payload.block_id), () => {});
  const say = (event: string, payload: object, now: number, session = "s1") =>
    player.receive(JSON.stringify({ event, timestamp_ms: 0, session_id: session, payload }), now);
  return { audio, acks, player, say };
}

const block = (id: string, extra: object = {}) => ({
  block_id: id, state: "STEP_BY_STEP_SOLUTION", display_text: "Xin chào", audio_url: `/media/tts/${id}.mp3`, duration_ms: 4000, avatar_mood: "explaining", elapsed_ms: 0,
  board_actions: [
    { offset_ms: 2000, tool: "board_render_step", args: { step_id: "late", latex: "b" } },
    { offset_ms: 0, tool: "board_render_step", args: { step_id: "first", latex: "a" } },
  ],
  ...extra,
});
const ids = (p: StagePlayer) => p.view.steps.map((s) => s.id);

test("steps follow the audio clock, not wall time", () => {
  const { audio, acks, player, say } = rig();
  say("TIMELINE_BLOCK", block("b1"), 0);
  assert.deepEqual(ids(player), ["first"]);
  audio.state = "playing";
  audio.pos = 1900;
  player.tick(2500); // 600 ms of loading: wall time is ahead of the voice
  assert.deepEqual(ids(player), ["first"]);
  audio.pos = 2000;
  player.tick(2600);
  assert.deepEqual(ids(player), ["first", "late"]);
  audio.pos = 4300; // longer than announced: wait for the sound itself
  player.tick(4900);
  assert.deepEqual(acks, []);
  audio.state = "ended";
  player.tick(4950);
  player.tick(5000);
  assert.deepEqual(acks, ["b1"]);
});

test("missing, blocked or stuck sound falls back to real time and still reports once", () => {
  for (const kind of ["failed", "stuck", "mock"]) {
    const { audio, acks, player, say } = rig();
    say("TIMELINE_BLOCK", block("b", kind === "mock" ? { audio_url: "mock://b" } : {}), 100);
    if (kind === "mock") assert.equal(audio.url, "");
    if (kind === "failed") audio.state = "failed";
    player.tick(100 + STALL_MS + 1);
    player.tick(2100);
    assert.deepEqual(ids(player), ["first", "late"], kind);
    player.tick(4099);
    assert.deepEqual(acks, [], kind);
    player.tick(4100);
    player.tick(9000);
    assert.deepEqual(acks, ["b"], kind);
  }
});

test("joining late seeks the sound and catches the board up", () => {
  const { audio, player, acks, say } = rig();
  say("TIMELINE_BLOCK", block("b", { elapsed_ms: 2500 }), 0);
  assert.equal(audio.from, 2500);
  assert.deepEqual(ids(player), ["first", "late"]);
  say("TIMELINE_BLOCK", block("old", { elapsed_ms: 60_000 }), 10);
  assert.deepEqual(acks, ["old"]);
});

test("reconnecting neither restarts the block nor loses its report", () => {
  const { audio, acks, player, say } = rig();
  say("TIMELINE_BLOCK", block("b"), 0);
  audio.state = "playing";
  audio.pos = 1500;
  player.tick(1500);
  say("TIMELINE_BLOCK", block("b", { elapsed_ms: 1500 }), 1500);
  assert.equal(audio.pos, 1500);
  audio.state = "ended";
  player.tick(4000);
  say("TIMELINE_BLOCK", block("b", { elapsed_ms: 4100 }), 4100);
  assert.deepEqual(acks, ["b", "b"]);
  say("TIMELINE_BLOCK", block("b"), 5000); // replayed on purpose after a fallback
  assert.equal(player.speaking, true);
});

test("kill switch cuts sound at once, keeps the board, and recovery removes the card", () => {
  const { audio, acks, player, say } = rig();
  say("TIMELINE_BLOCK", block("b"), 0);
  const before = audio.stops;
  say("EMERGENCY_FALLBACK", { mute: true }, 500);
  assert.ok(audio.stops > before);
  assert.equal(player.speaking, false);
  assert.ok(player.view.fallback);
  say("FSM_STATE_CHANGED", { from_state: "STEP_BY_STEP_SOLUTION", to_state: "SAFE_FALLBACK" }, 510);
  say("EMERGENCY_FALLBACK", { reason: "x", block_id: "f" }, 520);
  say("FSM_STATE_CHANGED", { from_state: "SAFE_FALLBACK", to_state: "STEP_BY_STEP_SOLUTION" }, 900);
  assert.equal(player.view.fallback, null);
  assert.deepEqual(ids(player), ["first"]);
  player.tick(99_000);
  assert.deepEqual(acks, []);
});

test("skipping to a silent state stops the sentence on air", () => {
  const { player, say } = rig();
  say("TIMELINE_BLOCK", block("b", { state: "PRESENT_PROBLEM" }), 0);
  say("FSM_STATE_CHANGED", { from_state: "INTRO_HOOK", to_state: "PRESENT_PROBLEM" }, 10);
  assert.equal(player.speaking, true);
  say("FSM_STATE_CHANGED", { from_state: "PRESENT_PROBLEM", to_state: "COUNTDOWN_POLL" }, 20);
  assert.equal(player.speaking, false);
});

test("a later poll tick does not hide the revealed answer, a new problem does", () => {
  const { player, say } = rig();
  const poll = { counts: { A: 1, B: 2, C: 0, D: 0 }, total_votes: 3, remaining_sec: 0 };
  const act = (tool: string, args: object) => ({ board_actions: [{ offset_ms: 0, tool, args }], audio_url: "mock://x" });
  say("TIMELINE_BLOCK", block("r", act("board_update_poll", { ...poll, reveal_correct: "B", trap_option: "A" })), 0);
  say("POLL_UPDATED", poll, 10);
  assert.deepEqual(player.view.reveal, { correct: "B", trap: "A" });
  say("TIMELINE_BLOCK", block("p", act("board_set_problem", { problem_id: "q2", statement_latex: "x", options: {} })), 20);
  assert.equal(player.view.reveal, null);
  assert.equal(player.view.poll, null);
});

test("countdown keeps running while a reminder is spoken", () => {
  const { player, say } = rig();
  say("POLL_UPDATED", { counts: {}, total_votes: 0, remaining_sec: 25 }, 0);
  say("TIMELINE_BLOCK", block("n", { state: "COUNTDOWN_POLL", audio_url: "mock://n", board_actions: [] }), 0);
  player.tick(3200);
  assert.equal(player.view.remainingSec, 22);
});

test("goodbye screen survives the server forgetting the session; a new session starts clean", () => {
  const { player, say } = rig();
  say("TIMELINE_BLOCK", block("b"), 0);
  say("SESSION_ENDED", { status: "error" }, 10);
  say("FSM_STATE_CHANGED", { to_state: "IDLE" }, 20, "none");
  assert.equal(player.view.phase, "ENDED");
  assert.equal(player.speaking, false);
  say("FSM_STATE_CHANGED", { from_state: "IDLE", to_state: "INTRO_HOOK" }, 30, "s2");
  assert.equal(player.view.phase, "INTRO_HOOK");
});

test("a page that joins late writes the board from the server, and a reconnect keeps the pin", () => {
  const { player, say } = rig();
  const actions = [
    { tool: "board_set_problem", args: { problem_id: "q", statement_latex: "x", options: {} } },
    { tool: "board_render_step", args: { step_id: "first", latex: "a" } },
    { tool: "board_update_poll", args: { counts: { B: 2 }, reveal_correct: "B", trap_option: "A" } },
  ];
  say("FSM_STATE_CHANGED", { to_state: "STEP_BY_STEP_SOLUTION" }, 0);
  say("STAGE_SNAPSHOT", { actions }, 0);
  assert.deepEqual(ids(player), ["first"]);
  assert.equal(player.view.problem?.id, "q");
  assert.equal(player.view.reveal?.correct, "B");
  assert.equal(player.view.phase, "STEP_BY_STEP_SOLUTION");
  say("TIMELINE_BLOCK", block("p", { audio_url: "mock://p", board_actions: [{ tool: "board_pin_comment_cluster", args: { sanitized_question: "?" } }] }), 10);
  say("STAGE_SNAPSHOT", { actions }, 20);
  assert.equal(player.view.pin?.question, "?");
});

test("a skip silences the named block at once, without reporting it", () => {
  const { audio, acks, player, say } = rig();
  say("TIMELINE_BLOCK", block("b"), 0);
  say("PLAYBACK_STOPPED", { block_id: "other" }, 10);
  assert.equal(player.speaking, true);
  say("PLAYBACK_STOPPED", { block_id: "b" }, 20);
  assert.equal(player.speaking, false);
  assert.equal(audio.url, "");
  player.tick(99_000);
  assert.deepEqual(acks, []);
});

test("broken frames are ignored", () => {
  const { player, say } = rig();
  for (const raw of ["{", "null", "[]", '{"event":5}', '{"event":"TIMELINE_BLOCK","payload":{"block_id":"x"}}', undefined]) player.receive(raw, 0);
  say("TIMELINE_BLOCK", block("b", { board_actions: [null, { tool: "nope" }, { tool: "board_update_poll" }, { tool: "board_pin_comment_cluster", args: [] }] }), 0);
  assert.equal(player.speaking, true);
});

test("the demo runs to the end through the player", () => {
  const { player, acks, say } = rig();
  let now = 0;
  for (const item of demoScript) {
    say(item.event, item.payload, now, "demo");
    while (player.speaking) player.tick((now += 500));
  }
  assert.equal(acks.length, demoScript.filter((i) => i.event === "TIMELINE_BLOCK").length);
  assert.equal(player.view.phase, "ENDED");
});

test("old steps fold first, then leave; the newest never does", () => {
  assert.deepEqual(stepModes(3, 0), ["full", "full", "full"]);
  assert.deepEqual(stepModes(3, 1), ["compact", "full", "full"]);
  assert.deepEqual(stepModes(3, 3), ["hidden", "compact", "full"]);
  assert.deepEqual(stepModes(3, 99), ["hidden", "hidden", "full"]);
  assert.deepEqual(stepModes(1, 5), ["full"]);
});

test("reconnect delay grows and stays bounded", () => {
  assert.equal(backoffMs(0, 0.5), 500);
  assert.equal(backoffMs(3, 0.5), 4000);
  assert.ok(backoffMs(1000, 1) <= 12_500);
});
