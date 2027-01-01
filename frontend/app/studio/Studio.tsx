"use client";

import { useEffect, useId, useRef, useState } from "react";
import type { FormEvent, ReactNode } from "react";
import { Latex, Prose } from "../../components/MathText.tsx";
import { num, objects, str } from "../../lib/protocol.ts";
import type { Json } from "../../lib/protocol.ts";
import { chosenIds, formatElapsed, mentorReason, move, openQuestions, phaseLabel, questionStatus, running, STEPS } from "../../lib/studio.ts";
import type { Choice, StudioState } from "../../lib/studio.ts";
import { useStudio } from "./useStudio.ts";
import type { Send } from "./useStudio.ts";

const plain = "min-h-11 rounded border-2 border-ink bg-white px-4 py-2 font-semibold hover:bg-[#eef2fa] disabled:border-[#a3a9b8] disabled:bg-[#f1f1ee] disabled:text-[#626a7e]";
const primary = "min-h-11 rounded border-2 border-ink bg-ink px-4 py-2 font-semibold text-white hover:bg-[#2b3f78] disabled:border-[#a3a9b8] disabled:bg-[#f1f1ee] disabled:text-[#626a7e]";

function Refusal({ text }: { text?: string }) {
  return text ? (
    <p role="alert" className="mt-1 text-sm font-semibold text-pen">
      {text}
    </p>
  ) : null;
}

/** For what cannot be undone: the first press asks, the second one (within 4 s) does it. */
function ConfirmButton({ children, ask, onConfirm, disabled, className = plain }: { children: ReactNode; ask: string; onConfirm: () => void; disabled?: boolean; className?: string }) {
  const [armed, setArmed] = useState(false);
  useEffect(() => {
    if (!armed) return;
    const t = setTimeout(() => setArmed(false), 4000);
    return () => clearTimeout(t);
  }, [armed]);
  return (
    <button
      type="button"
      disabled={disabled}
      aria-live="polite"
      className={armed && !disabled ? "min-h-11 rounded border-2 border-pen bg-white px-4 py-2 font-semibold text-pen" : className}
      onBlur={() => setArmed(false)}
      onClick={(e) => {
        if (e.detail > 1) return; // a double click is one press, not an answer to the question
        if (armed) onConfirm();
        setArmed(!armed);
      }}
    >
      {armed && !disabled ? ask : children}
    </button>
  );
}

function SignIn({ wrongCode, onSubmit }: { wrongCode: boolean; onSubmit: (code: string) => void }) {
  const [code, setCode] = useState("");
  const id = useId();
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (code.trim()) onSubmit(code.trim());
  };
  return (
    <main className="grid-paper min-h-screen px-5 pt-[18vh]">
      <form onSubmit={submit} className="mx-auto max-w-sm border-2 border-ink bg-white p-6">
        <h1 className="text-2xl font-bold">Bàn điều khiển buổi phát</h1>
        <label htmlFor={id} className="mt-5 block font-semibold">
          Mã studio
        </label>
        <input
          id={id}
          type="password"
          autoComplete="off"
          autoFocus
          value={code}
          onChange={(e) => setCode(e.target.value)}
          aria-describedby={`${id}-help`}
          className="mt-1 h-12 w-full rounded border-2 border-ink bg-white px-3 text-lg"
        />
        <p id={`${id}-help`} className="mt-2 text-sm text-soft">
          Người cài đặt máy chủ giữ mã này. Trang nhớ mã đến khi bạn đóng thẻ.
        </p>
        {wrongCode && <Refusal text="Máy chủ không nhận mã này. Kiểm tra lại rồi nhập lần nữa." />}
        <button type="submit" disabled={!code.trim()} className={`${primary} mt-4 w-full`}>
          Vào bàn điều khiển
        </button>
      </form>
    </main>
  );
}

function Elapsed({ state }: { state: StudioState }) {
  const [now, setNow] = useState(0);
  useEffect(() => {
    const tick = () => setNow(Date.now());
    tick();
    const t = setInterval(tick, 1000);
    return () => clearInterval(t);
  }, []);
  if (state.startedAtMs === null || !now) return null;
  return <span className="tabular-nums">, đã phát {formatElapsed(now - state.clockOffsetMs - state.startedAtMs)}</span>;
}

function Progress({ phase }: { phase: string }) {
  const at = STEPS.findIndex((s) => s.phases.includes(phase));
  return (
    <ol className="flex flex-wrap border-y border-[#c9cfdd] bg-white text-sm" aria-label="Các đoạn của một câu">
      {STEPS.map((s, i) => (
        <li
          key={s.label}
          aria-current={i === at ? "step" : undefined}
          className={`grow px-3 py-2 text-center ${i === at ? "bg-marker font-bold" : i < at ? "bg-[#eef1f7] text-soft" : "text-soft"}`}
        >
          {s.label}
        </li>
      ))}
    </ol>
  );
}

function Announcement({ send, disabled, error }: { send: Send; disabled: boolean; error?: string }) {
  const [text, setText] = useState("");
  const [sent, setSent] = useState("");
  const id = useId();
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (!text.trim()) return;
    send("INJECT_ANNOUNCEMENT", "announce", { text: text.trim() });
    setSent(text.trim());
    setText("");
  };
  return (
    <form onSubmit={submit}>
      <label htmlFor={id} className="font-bold">
        Nhờ thầy đọc một thông báo
      </label>
      <p className="text-sm text-soft">Thầy đọc đúng những gì bạn gõ, ngay sau câu đang nói.</p>
      <div className="mt-2 flex gap-2">
        <input
          id={id}
          value={text}
          maxLength={300}
          disabled={disabled}
          onChange={(e) => setText(e.target.value)}
          placeholder="Ví dụ: 5 phút nữa mình nghỉ giải lao"
          className="h-11 min-w-0 flex-1 rounded border-2 border-ink bg-white px-3 placeholder:text-[#666f86] disabled:border-[#a3a9b8] disabled:bg-[#f1f1ee]"
        />
        <button type="submit" disabled={disabled || !text.trim()} className={plain}>
          Gửi
        </button>
      </div>
      {error ? <Refusal text={error} /> : sent && <p className="mt-1 text-sm text-soft">Đã gửi: {sent}</p>}
    </form>
  );
}

const Empty = ({ children }: { children: ReactNode }) => <p className="px-4 py-8 text-soft">{children}</p>;

const STATUS: Record<string, string> = { APPROVED: "Đã duyệt, chờ đến lượt", FIRST: "Sẽ trả lời trước" };

function Questions({ state, send, disabled }: { state: StudioState; send: Send; disabled: boolean }) {
  const list = openQuestions(state);
  const choose = (enabled: boolean) => send("SET_MENTOR_APPROVAL", "approval", { enabled });
  return (
    <>
      <fieldset disabled={disabled} className="border-b border-[#c9cfdd] px-4 py-3">
        <legend className="sr-only">Cách trả lời câu hỏi</legend>
        <div className="flex flex-wrap gap-x-6 gap-y-1">
          <label className="flex min-h-11 items-center gap-2">
            <input type="radio" name="approval" className="size-5" checked={state.approval === false} onChange={() => choose(false)} />
            Thầy tự trả lời câu đã chắc đáp án
          </label>
          <label className="flex min-h-11 items-center gap-2">
            <input type="radio" name="approval" className="size-5" checked={state.approval === true} onChange={() => choose(true)} />
            Chờ tôi duyệt từng câu
          </label>
        </div>
        {state.approval === null && !disabled && <p className="text-sm text-soft">Máy chủ đang theo cài đặt sẵn. Chọn một cách nếu bạn muốn chắc chắn.</p>}
        <Refusal text={state.errors.approval} />
      </fieldset>
      {list.length === 0 && <Empty>Chưa có câu hỏi nào về bài đang chữa. Khi học sinh hỏi trong khung bình luận, câu hỏi sẽ hiện ở đây.</Empty>}
      <ul>
        {list.map((q) => {
          const status = questionStatus(state, q);
          return (
            <li key={q.id} className="border-b border-[#c9cfdd] px-4 py-3">
              <p className="text-lg break-words">
                <Prose text={q.text} />
              </p>
              <p className="text-sm text-soft">
                {q.count} bạn hỏi{STATUS[status] && <strong className="text-ok">. {STATUS[status]}</strong>}
              </p>
              <div className="mt-2 flex flex-wrap gap-2">
                <button type="button" className={plain} disabled={disabled || status !== "PENDING"} onClick={() => send("APPROVE_CLUSTER", q.id, { target: q.id })}>
                  Duyệt
                </button>
                <button type="button" className={plain} disabled={disabled || status === "FIRST"} onClick={() => send("PRIORITIZE_CLUSTER", q.id, { target: q.id })}>
                  Ưu tiên
                </button>
                <ConfirmButton disabled={disabled} ask="Bấm lần nữa để bỏ câu này" onConfirm={() => send("SKIP_CLUSTER", q.id, { target: q.id })}>
                  Bỏ qua
                </ConfirmButton>
              </div>
              <Refusal text={state.errors[q.id]} />
            </li>
          );
        })}
      </ul>
    </>
  );
}

function Telemetry({ data }: { data: Json }) {
  const sec = (v: unknown) => `${(num(v) / 1000).toLocaleString("vi-VN", { maximumFractionDigits: 2 })} giây`;
  const rows: [string, string][] = [
    ["Bình luận mỗi phút", num(data.comments_per_min).toLocaleString("vi-VN")],
    ["Số bạn đã bình luận", num(data.viewer_count).toLocaleString("vi-VN")],
    ["Tiền AI đã dùng (ước tính)", `${num(data.estimated_cost_usd).toLocaleString("vi-VN", { maximumFractionDigits: 4 })} đô la`],
    ["Đọc một bình luận mất", sec(data.triage_ms)],
    ["Kiểm tra lại phép tính mất", sec(data.sympy_ms)],
    ["AI soạn một câu trả lời mất", sec(data.llm_ms)],
    ["Tạo giọng đọc mất", sec(data.tts_ms)],
    ["Số câu nói đã chuẩn bị sẵn", String(num(data.prebuffer_ready_count))],
    ["Tổng thời gian im lặng", sec(data.dead_air_ms)],
  ];
  return (
    <dl className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-1 px-4 pb-4">
      {rows.map(([label, value]) => (
        <div key={label} className="contents">
          <dt>{label}</dt>
          <dd className="text-right tabular-nums">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

interface Problem {
  statement: string;
  subject: string;
  verified: boolean;
}

const MODES = [
  ["TRAP_HUNT", "Săn bẫy", "Các em bình chọn A, B, C, D trước, rồi thầy chỉ ra cái bẫy."],
  ["EXAM_WALKTHROUGH", "Chữa đề", "Thầy giải lần lượt từng câu, không bình chọn."],
] as const;

/** Before going on air: which problems, in what order, which kind of session. */
function Setup({ token, online, label, send, error }: { token: string; online: boolean; label: string; send: Send; error?: string }) {
  const [problems, setProblems] = useState<Map<string, Problem> | null>(null);
  const [order, setOrder] = useState<Choice[]>([]);
  const [mode, setMode] = useState("");
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (!online) return;
    let alive = true;
    // A header value cannot hold every character; the server reads these bytes as UTF-8.
    const code = String.fromCharCode(...new TextEncoder().encode(token));
    fetch("/api/problems", { headers: { Authorization: `Bearer ${code}` } })
      .then(async (r) => {
        if (!r.ok) throw new Error(String(r.status));
        const body = (await r.json()) as { problems?: unknown; stream_mode?: unknown };
        if (!alive) return;
        const map = new Map(
          objects(body.problems).map((p) => [str(p.problem_id), { statement: str(p.statement_latex), subject: str(p.subject), verified: p.verified === true }]),
        );
        setProblems(map);
        setOrder([...map].map(([id, p]) => ({ id, on: p.verified })));
        setMode(str(body.stream_mode));
        setFailed(false);
      })
      .catch(() => alive && setFailed(true));
    return () => void (alive = false);
  }, [token, online]);

  const ids = chosenIds(order);
  const loading = !problems && !failed;
  return (
    <div className="mt-3">
      {problems && (
        <>
          <fieldset>
            <legend className="font-bold">Kiểu buổi học</legend>
            {MODES.map(([value, name, about]) => (
              <label key={value} className="flex min-h-11 items-center gap-2">
                <input type="radio" name="mode" className="size-5 shrink-0" checked={mode === value} onChange={() => setMode(value)} />
                <span>
                  <strong>{name}</strong>. {about}
                </span>
              </label>
            ))}
          </fieldset>
          <h3 className="mt-3 font-bold">
            Câu sẽ chữa ({ids.length}/{order.length}), theo thứ tự từ trên xuống
          </h3>
          <ol className="mt-1 max-h-96 overflow-y-auto border border-[#c9cfdd] bg-white">
            {order.map((c, i) => {
              const p = problems.get(c.id)!;
              return (
                <li key={c.id} className="flex items-center gap-2 border-b border-[#c9cfdd] px-3 py-2">
                  <label className="flex min-h-11 min-w-0 flex-1 items-center gap-3">
                    <input
                      type="checkbox"
                      className="size-5 shrink-0"
                      checked={c.on}
                      disabled={!p.verified}
                      onChange={(e) => setOrder(order.map((x) => (x.id === c.id ? { ...x, on: e.target.checked } : x)))}
                    />
                    <span className="min-w-0">
                      <span className="block overflow-x-auto overflow-y-hidden py-1">
                        <Latex tex={p.statement} />
                      </span>
                      <span className="text-sm text-soft">
                        {p.subject}
                        {!p.verified && <strong className="text-pen">. Chưa kiểm chứng nên chưa phát được</strong>}
                      </span>
                    </span>
                  </label>
                  <button type="button" className={plain} disabled={i === 0} aria-label={`Đưa câu ${i + 1} lên trên`} onClick={() => setOrder(move(order, i, -1))}>
                    ↑
                  </button>
                  <button type="button" className={plain} disabled={i === order.length - 1} aria-label={`Đưa câu ${i + 1} xuống dưới`} onClick={() => setOrder(move(order, i, 1))}>
                    ↓
                  </button>
                </li>
              );
            })}
          </ol>
          {ids.length === 0 && <p className="mt-1 font-semibold text-pen">Chọn ít nhất một câu để bắt đầu.</p>}
        </>
      )}
      {failed && <p className="text-sm font-semibold">Không tải được danh sách câu. Nếu bắt đầu bây giờ, buổi sẽ phát cả ngân hàng đề.</p>}
      {loading && <p className="text-sm text-soft">Đang tải danh sách câu.</p>}
      <ConfirmButton
        className={`${primary} mt-3`}
        disabled={!online || loading || (problems !== null && ids.length === 0)}
        ask="Bấm lần nữa để lên sóng"
        onConfirm={() => send("START", "start", problems ? { problemIds: ids, streamMode: mode || undefined } : {})}
      >
        {label}
      </ConfirmButton>
      <Refusal text={error} />
    </div>
  );
}

function Preparing({ done, total, online, send, error }: { done: number; total: number; online: boolean; send: Send; error?: string }) {
  return (
    <section>
      <h2 className="text-xl font-bold">
        {total ? `Đang chuẩn bị giọng đọc ${done}/${total}` : "Đang nạp giọng đọc"}
      </h2>
      <progress className="mt-2 h-4 w-full" aria-label="Chuẩn bị giọng đọc" max={total || 1} value={total ? done : undefined} />
      <p className="mt-1">Chưa lên sóng. Buổi phát tự bắt đầu khi xong; lần sau dùng lại các câu này sẽ nhanh hơn.</p>
      <button type="button" className={`${plain} mt-3`} disabled={!online} onClick={() => send("END_SESSION", "start")}>
        Hủy
      </button>
      <Refusal text={error} />
    </section>
  );
}

const TABS = ["questions", "mentor", "blocked"] as const;

export function Studio() {
  const mutedAt = useRef(-Infinity);
  const { link, wrongCode, token, state, signIn, send, hideMentor, dismissNotice } = useStudio();
  const [tab, setTab] = useState<(typeof TABS)[number]>("questions");

  if (link === "signed-out") return <SignIn wrongCode={wrongCode} onSubmit={signIn} />;

  const online = link === "online";
  const live = running(state);
  const off = !online || !live;
  const muted = state.phase === "SAFE_FALLBACK";
  const urgent = state.mentor.filter((m) => m.urgent);
  const mentor = state.mentor.filter((m) => !m.urgent);
  const waiting = openQuestions(state).filter((q) => questionStatus(state, q) === "PENDING").length;
  const todo = [
    state.approval === true && waiting ? `${waiting} câu hỏi chờ duyệt` : "",
    mentor.length ? `${mentor.length} câu cần thầy cô xem` : "",
  ].filter(Boolean);
  const label = { questions: `Chờ trả lời (${openQuestions(state).length})`, mentor: `Cần thầy cô xem (${mentor.length})`, blocked: `Đã chặn (${state.blockedTotal})` };

  return (
    <div className="min-h-screen bg-paper pb-10">
      <header className="sticky top-0 z-10 border-b-2 border-ink bg-white">
        <div className="mx-auto flex max-w-[1500px] items-center gap-5 px-5 py-3">
          <div className="min-w-0 flex-1" aria-live="polite">
            <h1 className="text-2xl leading-snug font-bold">
              {!online ? "Chưa nối được máy chủ" : phaseLabel(state.phase)}
              {online && state.problemNumber && !muted && `, câu ${state.problemNumber}`}
              {online && state.paused && !muted && " (đã yêu cầu tạm dừng)"}
            </h1>
            <p className="text-soft">
              {todo.length ? <strong className="text-ink">{todo.join(", ")}</strong> : "Chưa có gì cần bạn xử lý"}
              {online && live && <Elapsed state={state} />}
            </p>
          </div>
          <div className="w-64 shrink-0">
            {muted ? (
              <button type="button" disabled={off} onClick={(e) => {
                // Same spot as the mute button: an impatient extra click must not put the sound back on air.
                if (e.detail > 1 || e.timeStamp - mutedAt.current < 1500) return;
                send("RECOVER_FROM_FALLBACK", "panic");
              }} className="min-h-16 w-full rounded border-4 border-ok bg-white px-3 text-lg font-bold text-ok disabled:opacity-50">
                Phát lại từ chỗ dừng
              </button>
            ) : (
              <button type="button" disabled={off} onClick={(e) => {
                if (e.detail > 1) return; // the tail of a double click on "Phát lại"
                mutedAt.current = e.timeStamp;
                send("EMERGENCY_MUTE_FALLBACK", "panic");
              }} className="min-h-16 w-full rounded bg-pen px-3 text-lg font-bold text-white hover:bg-[#991b1b] disabled:bg-[#d9d4c6] disabled:text-[#5c5a52]">
                Tắt tiếng khẩn cấp
              </button>
            )}
            <Refusal text={state.errors.panic} />
          </div>
        </div>
        {!online && (
          <p role="alert" className="bg-marker px-5 py-2 font-semibold">
            Đang tự nối lại. Các nút tạm khóa; nếu cần tắt tiếng ngay, hãy tắt nguồn trình duyệt trong OBS.
          </p>
        )}
      </header>

      <main className="mx-auto max-w-[1500px] px-5">
        {state.errors[""] && (
          <div role="alert" className="mt-4 flex items-center gap-4 border-2 border-pen bg-white px-4 py-2">
            <p className="flex-1 font-semibold">{state.errors[""]}</p>
            <button type="button" className={plain} onClick={dismissNotice}>
              Đã hiểu
            </button>
          </div>
        )}
        {urgent.length > 0 && (
          <section role="alert" className="mt-4 border-4 border-pen bg-white p-4">
            <h2 className="text-xl font-bold text-pen">Có bạn cần được quan tâm ngay</h2>
            <p>Nội dung này không được đọc trên sóng. Hãy nhắn riêng cho bạn ấy, hoặc báo người phụ trách. Tổng đài bảo vệ trẻ em 111 trực cả ngày đêm.</p>
            <ul className="mt-2">
              {urgent.map((m) => (
                <li key={m.id} className="flex items-center gap-4 border-t border-[#c9cfdd] py-2">
                  <p className="min-w-0 flex-1 break-words">
                    <strong>{m.author}</strong>: {m.text}
                  </p>
                  <ConfirmButton ask="Bấm lần nữa để cất đi" onConfirm={() => hideMentor(m.id)}>
                    Đã có người lo
                  </ConfirmButton>
                </li>
              ))}
            </ul>
          </section>
        )}

        {live && (
          <div className="mt-4">
            <Progress phase={state.phase} />
          </div>
        )}

        <div className="mt-5 grid gap-8 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
          <div className="space-y-7">
            {live ? (
              <section>
                <h2 className="font-bold">Thầy đang nói</h2>
                <p className="mt-1 max-h-64 min-h-24 overflow-y-auto border-l-4 border-ink pl-4 text-xl leading-relaxed break-words">
                  {state.speech ? <Prose text={state.speech} /> : <span className="text-soft">{state.phase === "COUNTDOWN_POLL" ? "Đang im lặng cho học sinh chọn đáp án." : "Chờ câu tiếp theo."}</span>}
                </p>
              </section>
            ) : state.preparing ? (
              <Preparing {...state.preparing} online={online} send={send} error={state.errors.start} />
            ) : (
              <section>
                {state.ended ? (
                  <>
                    <h2 className="text-xl font-bold">Buổi phát đã kết thúc</h2>
                    <p className="mt-1">{state.ended.status}</p>
                    {state.ended.report && (
                      <p className="mt-1">
                        Báo cáo nằm trong thư mục <strong className="break-all">{state.ended.report}</strong> trên máy chủ.
                      </p>
                    )}
                    <Refusal text={state.ended.problem} />
                  </>
                ) : (
                  <>
                    <h2 className="text-xl font-bold">Sẵn sàng bắt đầu</h2>
                    <p className="mt-1">Mở trang sân khấu trong OBS trước, rồi bấm nút dưới đây. Thầy sẽ chào và vào câu đầu tiên.</p>
                  </>
                )}
                <Setup token={token ?? ""} online={online} label={state.ended ? "Bắt đầu buổi mới" : "Bắt đầu buổi phát"} send={send} error={state.errors.start} />
              </section>
            )}

            <section aria-label="Điều khiển buổi phát" className="space-y-2">
              <div className="flex flex-wrap gap-2">
                <button type="button" className={plain} disabled={off || muted} onClick={() => send("PAUSE", "pause")}>
                  Tạm dừng
                </button>
                <button type="button" className={state.paused && !off ? primary : plain} disabled={off || muted} onClick={() => send("RESUME", "pause")}>
                  Nói tiếp
                </button>
                <ConfirmButton disabled={off || muted} ask="Bấm lần nữa để bỏ đoạn này" onConfirm={() => send("SKIP_STEP", "skip")}>
                  Bỏ qua đoạn này
                </ConfirmButton>
                <ConfirmButton disabled={off} ask="Bấm lần nữa để kết thúc" onConfirm={() => send("END_SESSION", "end")}>
                  Kết thúc buổi
                </ConfirmButton>
              </div>
              <p className="text-sm text-soft">Tạm dừng có hiệu lực khi thầy nói hết câu đang dở.</p>
              <Refusal text={state.errors.pause ?? state.errors.skip ?? state.errors.end} />
            </section>

            <Announcement send={send} disabled={off} error={state.errors.announce} />

            {state.telemetry && (
              <details className="border border-[#c9cfdd] bg-white">
                <summary className="min-h-11 px-4 py-2.5 font-semibold">Tình trạng máy và chi phí</summary>
                <Telemetry data={state.telemetry} />
              </details>
            )}
          </div>

          <section className="border border-[#c9cfdd] bg-white">
            <div role="tablist" aria-label="Bình luận" className="flex flex-wrap border-b-2 border-ink">
              {TABS.map((t, i) => (
                <button
                  key={t}
                  id={`tab-${t}`}
                  type="button"
                  role="tab"
                  aria-selected={tab === t}
                  aria-controls="panel"
                  tabIndex={tab === t ? 0 : -1}
                  onClick={() => setTab(t)}
                  onKeyDown={(e) => {
                    const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? 2 : 0;
                    const next = TABS[(i + step) % 3];
                    if (!step || !next) return;
                    setTab(next);
                    document.getElementById(`tab-${next}`)?.focus();
                  }}
                  className={`min-h-12 px-4 font-semibold ${tab === t ? "bg-ink text-white" : "hover:bg-[#eef2fa]"}`}
                >
                  {label[t]}
                </button>
              ))}
            </div>
            <div id="panel" role="tabpanel" aria-labelledby={`tab-${tab}`}>
              {tab === "questions" && <Questions state={state} send={send} disabled={off} />}
              {tab === "mentor" &&
                (mentor.length === 0 ? (
                  <Empty>Chưa có câu nào. Câu AI không chắc đáp án sẽ được để ở đây cho thầy cô, chứ không trả lời bừa.</Empty>
                ) : (
                  <ul>
                    {mentor.map((m) => (
                      <li key={m.id} className="flex items-start gap-4 border-b border-[#c9cfdd] px-4 py-3">
                        <div className="min-w-0 flex-1">
                          <p className="text-lg break-words">{m.text}</p>
                          <p className="text-sm break-words text-soft">
                            {m.author}. {mentorReason(m.reason)}
                          </p>
                        </div>
                        <button type="button" className={plain} onClick={() => hideMentor(m.id)}>
                          Đã xem
                        </button>
                      </li>
                    ))}
                  </ul>
                ))}
              {tab === "blocked" &&
                (state.blocked.length === 0 ? (
                  <Empty>Chưa chặn bình luận nào. Những câu này không bao giờ lên sóng, bạn không cần làm gì.</Empty>
                ) : (
                  <ul>
                    {state.blocked.map((b) => (
                      <li key={b.id} className="border-b border-[#c9cfdd] px-4 py-2">
                        <p className="break-words">{b.text || "(trống)"}</p>
                        <p className="text-sm break-words text-soft">
                          {b.author}. {b.reason}
                        </p>
                      </li>
                    ))}
                  </ul>
                ))}
            </div>
          </section>
        </div>
      </main>
    </div>
  );
}
