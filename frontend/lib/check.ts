/** The /check quiz: server answers are checked here, and progress survives a reload. */
import { asOption, isObject, num, objects, optionMap, str } from "./protocol.ts";
import type { OptionKey } from "./protocol.ts";

export interface Question {
  id: string;
  statement: string;
  options: Record<OptionKey, string>;
}
export type Answers = Record<string, OptionKey>;
export interface Result {
  score: number;
  total: number;
  byId: Record<string, { correct: boolean; note: string }>;
}

export function parseQuestions(data: unknown): Question[] | null {
  if (!isObject(data)) return null;
  const list = objects(data.questions)
    .map((q) => ({ id: str(q.diag_id), statement: str(q.statement_latex), options: optionMap(q.options, (v) => str(v)) }))
    .filter((q) => q.id && q.statement);
  return list.length ? list : null;
}

export function parseResult(data: unknown, questions: Question[]): Result | null {
  if (!isObject(data)) return null;
  const byId: Result["byId"] = {};
  for (const r of objects(data.results)) byId[str(r.diag_id)] = { correct: r.correct === true, note: str(r.misconception_note) };
  if (questions.some((q) => !byId[q.id])) return null;
  return { score: num(data.score), total: questions.length, byId };
}

/** Only answers to the questions being asked count, whatever was stored before. */
export function restoreAnswers(raw: string | null, questions: Question[]): Answers {
  let data: unknown;
  try {
    data = JSON.parse(raw ?? "null");
  } catch {
    return {};
  }
  const out: Answers = {};
  if (isObject(data)) {
    for (const q of questions) {
      const key = asOption(data[q.id]);
      if (key) out[q.id] = key;
    }
  }
  return out;
}

export const firstUnanswered = (questions: Question[], answers: Answers): number => questions.findIndex((q) => !answers[q.id]);

export const keepCorrect = (answers: Answers, result: Result): Answers =>
  Object.fromEntries(Object.entries(answers).filter(([id]) => result.byId[id]?.correct));

export function verdict(score: number, total: number): string {
  if (score === total) return "Đúng cả. Em nắm chắc dạng này rồi.";
  if (score === 0) return "Dạng này dễ nhầm thật. Xem chỗ vướng ở dưới rồi thử lại nhé.";
  return `Đúng ${score} trên ${total} câu. Còn ${total - score} chỗ cần gỡ thôi.`;
}
