"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { Latex, OptionText } from "../../components/MathText.tsx";
import { firstUnanswered, keepCorrect, parseQuestions, parseResult, restoreAnswers, verdict } from "../../lib/check.ts";
import type { Answers, Question, Result } from "../../lib/check.ts";
import { OPTION_KEYS } from "../../lib/protocol.ts";
import { prettyPlain } from "../../lib/text.ts";

const primary = "min-h-12 rounded border-2 border-ink bg-ink px-5 py-2.5 font-semibold text-white disabled:border-[#a3a9b8] disabled:bg-[#e9e8e1] disabled:text-[#5f667a]";
const plain = "min-h-12 rounded border-2 border-ink bg-white px-5 py-2.5 font-semibold";

type Load = "loading" | "ready" | "missing" | "offline";

/** The server's JSON, null when there is no such quiz; throws when it could not be reached. */
async function call(problemId: string, answers?: Answers): Promise<unknown> {
  const response = await fetch(`/api/check/${encodeURIComponent(problemId)}`, {
    signal: AbortSignal.timeout(15_000),
    ...(answers && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ answers }) }),
  });
  if (response.status === 404) return null;
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

const Page = ({ children }: { children: ReactNode }) => <main className="grid-paper mx-auto min-h-screen max-w-xl px-4 pt-6 pb-10 sm:px-8">{children}</main>;

function Note({ title, children }: { title: string; children: ReactNode }) {
  return (
    <Page>
      <h1 className="mt-10 text-2xl leading-snug font-bold">{title}</h1>
      <div className="mt-3 space-y-4">{children}</div>
    </Page>
  );
}

export function Check({ problemId }: { problemId: string }) {
  const [load, setLoad] = useState<Load>(problemId ? "loading" : "missing");
  const [questions, setQuestions] = useState<Question[]>([]);
  const [answers, setAnswers] = useState<Answers>({});
  const [at, setAt] = useState(0);
  const [sending, setSending] = useState(false);
  const [failed, setFailed] = useState(false);
  const [result, setResult] = useState<Result | null>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const saved = `check-${problemId}`;

  const fetchQuiz = useCallback(async () => {
    setLoad("loading");
    try {
      const list = parseQuestions(await call(problemId));
      if (!list) return setLoad("missing");
      const kept = restoreAnswers(sessionStorage.getItem(saved), list);
      setQuestions(list);
      setAnswers(kept);
      setAt(Math.max(0, firstUnanswered(list, kept)));
      setLoad("ready");
    } catch {
      setLoad("offline");
    }
  }, [problemId, saved]);

  useEffect(() => {
    if (problemId) void fetchQuiz();
  }, [problemId, fetchQuiz]);

  // A new question or the result replaces the screen: move the reader there too.
  const moved = useRef(false);
  useEffect(() => {
    if (moved.current) {
      heading.current?.focus();
      scrollTo(0, 0);
    }
    moved.current = load === "ready";
  }, [at, result, load]);

  const keep = (next: Answers) => {
    setAnswers(next);
    sessionStorage.setItem(saved, JSON.stringify(next));
  };

  const submit = async () => {
    setSending(true);
    setFailed(false);
    try {
      const graded = parseResult(await call(problemId, answers), questions);
      if (graded) setResult(graded);
      else setFailed(true);
    } catch {
      setFailed(true);
    } finally {
      setSending(false);
    }
  };

  if (load === "loading") {
    return (
      <Page>
        <p role="status" className="mt-10 text-lg">
          Đang mở 3 câu kiểm tra
        </p>
      </Page>
    );
  }
  if (load === "offline") {
    return (
      <Note title="Chưa tải được câu hỏi">
        <p>Mạng có thể đang yếu. Em kiểm tra kết nối rồi thử lại nhé.</p>
        <button type="button" className={primary} onClick={() => void fetchQuiz()}>
          Thử lại
        </button>
      </Note>
    );
  }
  if (load === "missing") {
    return (
      <Note title="Chưa có 3 câu luyện cho đường dẫn này">
        <p>Có thể đường dẫn bị thiếu chữ. Em quét lại mã QR đang hiện trong buổi học, trang sẽ mở đúng bài vừa chữa.</p>
      </Note>
    );
  }

  if (result) {
    const again = () => {
      const kept = keepCorrect(answers, result);
      keep(kept);
      setResult(null);
      setAt(Math.max(0, firstUnanswered(questions, kept)));
    };
    return (
      <Page>
        <h1 ref={heading} tabIndex={-1} className="text-2xl leading-snug font-bold outline-none">
          {verdict(result.score, result.total)}
        </h1>
        <ol className="mt-5 space-y-6">
          {questions.map((q, i) => {
            const r = result.byId[q.id];
            const chosen = answers[q.id];
            return (
              <li key={q.id} className={`border-l-4 pl-4 ${r?.correct ? "border-ok" : "border-pen"}`}>
                <p className={`font-bold ${r?.correct ? "text-ok" : "text-pen"}`}>
                  Câu {i + 1}: {r?.correct ? "đúng rồi" : "chưa đúng"}
                </p>
                <div className="mt-1 overflow-x-auto overflow-y-hidden py-1">
                  <Latex tex={q.statement} />
                </div>
                {chosen && (
                  <p className="mt-1">
                    Em chọn {chosen}: <OptionText text={q.options[chosen]} />
                  </p>
                )}
                {!r?.correct && r?.note && (
                  <p className="mt-2">
                    <strong>Chỗ dễ nhầm:</strong> {prettyPlain(r.note)}
                  </p>
                )}
              </li>
            );
          })}
        </ol>
        {result.score < result.total && (
          <button type="button" className={`${primary} mt-8 w-full`} onClick={again}>
            Làm lại câu chưa đúng
          </button>
        )}
      </Page>
    );
  }

  const q = questions[at];
  if (!q) return null;
  const last = at === questions.length - 1;
  const gap = firstUnanswered(questions, answers);
  return (
    <Page>
      <nav aria-label="Các câu" className="flex gap-2">
        {questions.map((x, i) => (
          <button
            key={x.id}
            type="button"
            aria-current={i === at ? "step" : undefined}
            aria-label={`Câu ${i + 1}${answers[x.id] ? `, đã chọn ${answers[x.id]}` : ", chưa chọn"}`}
            onClick={() => setAt(i)}
            className={`min-h-11 flex-1 border-b-4 font-semibold ${i === at ? "border-ink" : "border-[#b9c2d6] text-soft"}`}
          >
            {i + 1}
            {answers[x.id] && <span className="font-normal">: {answers[x.id]}</span>}
          </button>
        ))}
      </nav>
      <h1 ref={heading} tabIndex={-1} className="mt-6 font-bold text-soft outline-none">
        Câu {at + 1} trên {questions.length}
      </h1>
      <div id="statement" className="mt-1 overflow-x-auto overflow-y-hidden py-1 text-xl leading-relaxed font-semibold">
        <Latex tex={q.statement} />
      </div>
      <div role="radiogroup" aria-labelledby="statement" className="mt-5 space-y-3">
        {OPTION_KEYS.map((k) => (
          <label
            key={k}
            className="flex min-h-14 items-center gap-3 rounded border-2 border-[#8d97b0] bg-white px-3 py-2 text-lg has-checked:border-ink has-checked:bg-marker has-focus-visible:outline-3 has-focus-visible:outline-offset-2 has-focus-visible:outline-[#1d4ed8]"
          >
            <input type="radio" name={q.id} className="sr-only" checked={answers[q.id] === k} disabled={sending} onChange={() => keep({ ...answers, [q.id]: k })} />
            <b className="w-6 shrink-0 text-center">{k}</b>
            <span className="min-w-0 flex-1 overflow-x-auto overflow-y-hidden py-1 break-words">
              <OptionText text={q.options[k]} />
            </span>
          </label>
        ))}
      </div>
      <div className="mt-7 flex gap-3">
        {at > 0 && (
          <button type="button" className={plain} disabled={sending} onClick={() => setAt(at - 1)}>
            Quay lại
          </button>
        )}
        {last ? (
          <button type="button" className={`${primary} flex-1`} disabled={sending || gap >= 0} onClick={() => void submit()}>
            {sending ? "Đang chấm" : failed ? "Gửi lại" : "Xem kết quả"}
          </button>
        ) : (
          <button type="button" className={`${primary} flex-1`} disabled={!answers[q.id]} onClick={() => setAt(at + 1)}>
            Câu tiếp theo
          </button>
        )}
      </div>
      {last && gap >= 0 && gap !== at && <p className="mt-3">Em còn câu {gap + 1} chưa chọn.</p>}
      {failed && !sending && (
        <p role="alert" className="mt-3 font-semibold text-pen">
          Chưa gửi được. Các câu em chọn vẫn còn nguyên, bấm Gửi lại khi có mạng nhé.
        </p>
      )}
    </Page>
  );
}
