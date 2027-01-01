import assert from "node:assert/strict";
import { test } from "node:test";
import { firstUnanswered, keepCorrect, parseQuestions, parseResult, restoreAnswers } from "./check.ts";

const raw = { questions: ["q1", "q2"].map((diag_id) => ({ diag_id, statement_latex: "x", options: { A: "1", B: "2", C: "3", D: "4" } })) };
const questions = parseQuestions(raw)!;

test("bad replies are refused instead of half shown", () => {
  for (const bad of [null, "x", {}, { questions: [] }, { questions: [{ diag_id: "q" }] }]) assert.equal(parseQuestions(bad), null);
  assert.equal(parseResult({ score: 1, results: [{ diag_id: "q1", correct: true }] }, questions), null);
});

test("stored answers are only reused when they fit the questions", () => {
  assert.deepEqual(restoreAnswers('{"q1":"B","q2":"Z","old":"A"}', questions), { q1: "B" });
  assert.deepEqual(restoreAnswers("{broken", questions), {});
  assert.deepEqual(restoreAnswers(null, questions), {});
  assert.equal(firstUnanswered(questions, { q1: "B" }), 1);
  assert.equal(firstUnanswered(questions, { q1: "B", q2: "A" }), -1);
});

test("trying again keeps the right answers", () => {
  const result = parseResult({ score: 1, results: [{ diag_id: "q1", correct: true }, { diag_id: "q2", correct: false, misconception_note: "n" }] }, questions)!;
  assert.deepEqual(keepCorrect({ q1: "A", q2: "B" }, result), { q1: "A" });
  assert.equal(result.byId.q2?.note, "n");
});
