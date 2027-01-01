"use client";

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { Latex, OptionText, Prose } from "../../components/MathText.tsx";
import { Stork } from "../../components/Stork.tsx";
import type { StageView } from "../../lib/player.ts";
import { OPTION_KEYS } from "../../lib/protocol.ts";
import { stepModes } from "../../lib/stage.ts";
import { askedBy, prettyPlain } from "../../lib/text.ts";
import "./stage.css";
import { useStage } from "./useStage.ts";

/** Shrinks its text until it fits the box it was given. */
function Fit({ className, children }: { className: string; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const fit = () => {
      el.style.fontSize = "";
      const style = getComputedStyle(el);
      const base = parseFloat(style.fontSize);
      // KaTeX always sticks out a few pixels, so only the height limit itself counts.
      const limit = parseFloat(style.maxHeight) || el.clientHeight + 8;
      for (let k = 1; k > 0.35 && (el.scrollWidth > el.clientWidth + 4 || el.scrollHeight > limit); k -= 0.05) {
        el.style.fontSize = `${base * k}px`;
      }
    };
    fit();
    let alive = true;
    void document.fonts.ready.then(() => alive && fit());
    return () => void (alive = false);
  }, [children]);
  return (
    <div ref={ref} className={className}>
      {children}
    </div>
  );
}

const Ring = () => (
  <svg className="circled" viewBox="0 0 200 60" preserveAspectRatio="none" aria-hidden="true">
    <path d="M28 12 C70 -2 150 0 182 14 C206 28 194 50 146 56 C96 62 24 58 8 40 C-4 22 24 6 82 4" />
  </svg>
);
const Strike = () => (
  <svg className="strike" viewBox="0 0 200 60" preserveAspectRatio="none" aria-hidden="true">
    <path d="M4 36 C60 26 130 34 196 22" />
  </svg>
);

function Steps({ view }: { view: StageView }) {
  const box = useRef<HTMLOListElement>(null);
  const [level, setLevel] = useState(0);
  const { steps, highlight } = view;
  useLayoutEffect(() => {
    const el = box.current;
    if (el && el.scrollHeight > el.clientHeight + 2 && level < 2 * (steps.length - 1)) setLevel(level + 1);
  }, [steps, level]);
  const modes = stepModes(steps.length, level);
  return (
    <ol className="steps" ref={box}>
      {steps.map((s, i) =>
        modes[i] === "hidden" ? null : (
          <li key={s.id} className={`${modes[i]} ${highlight?.target === s.id ? `mark ${highlight.style}` : ""}`}>
            <span className="step-no">{i + 1}</span>
            <Fit className="step-math">
              <Latex tex={s.latex} />
            </Fit>
            {modes[i] === "full" && s.note && <p className="step-note">{prettyPlain(s.note)}</p>}
          </li>
        ),
      )}
    </ol>
  );
}

function Board({ view }: { view: StageView }) {
  const { problem, reveal, steps, highlight } = view;
  const onStatement = highlight?.target.startsWith("problem");
  if (!problem && steps.length === 0) return <Fit className="opening">{view.caption && <Prose text={view.caption} />}</Fit>;
  return (
    <>
      {problem && (
        <header>
          <p className="subject">{problem.subject}</p>
          <Fit className={`statement ${onStatement ? `mark ${highlight?.style}` : ""}`}>
            <Latex tex={problem.statement} />
          </Fit>
          {onStatement && highlight?.label && <p className="pen-note">{prettyPlain(highlight.label)}</p>}
        </header>
      )}
      {problem && steps.length === 0 && (
        <ul className="options">
          {OPTION_KEYS.map((k) => {
            const verdict = reveal?.correct === k ? "correct" : reveal?.trap === k ? "trap" : "";
            return (
              <li key={k} className={verdict}>
                <b>{k}</b>
                <Fit className="option-text">
                  <OptionText text={problem.options[k]} />
                </Fit>
                {verdict === "correct" && <Ring />}
                {verdict === "trap" && <Strike />}
                {verdict && <i>{verdict === "correct" ? "Đúng" : "Bẫy"}</i>}
              </li>
            );
          })}
        </ul>
      )}
      {problem && steps.length > 0 && reveal?.correct && (
        <p className="answer">
          Đáp án {reveal.correct}: <OptionText text={problem.options[reveal.correct]} />
        </p>
      )}
      {steps.length > 0 && <Steps key={problem?.id} view={view} />}
    </>
  );
}

function Poll({ view }: { view: StageView }) {
  const { poll, reveal, phase, pin } = view;
  const counting = phase === "COUNTDOWN_POLL";
  if (!poll || (pin && !counting)) return null; // the question needs the room
  const max = Math.max(1, ...OPTION_KEYS.map((k) => poll.counts[k]));
  return (
    <section className="poll">
      {counting ? (
        <p className="poll-head">
          <strong>{view.remainingSec}</strong> giây để chọn A, B, C, D
        </p>
      ) : (
        <p className="poll-head">{poll.total} bạn đã chọn</p>
      )}
      {!pin && (
        <ul>
          {OPTION_KEYS.map((k) => {
            const verdict = reveal?.correct === k ? "correct" : reveal?.trap === k ? "trap" : "";
            return (
              <li key={k} className={verdict}>
                <b>{k}</b>
                <span className="track">
                  <span className="bar" style={{ transform: `scaleX(${poll.counts[k] / max})` }} />
                </span>
                <span className="pct">{poll.total ? Math.round((poll.counts[k] * 100) / poll.total) : 0}%</span>
                <i>{verdict === "correct" ? "Đúng" : verdict === "trap" ? "Bẫy" : ""}</i>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}

export function Stage({ tall, demo }: { tall: boolean; demo: boolean }) {
  const { view, mouth } = useStage(demo);
  const [width, height] = tall ? [1080, 1920] : [1920, 1080];
  const [scale, setScale] = useState(0);
  const [brokenQr, setBrokenQr] = useState("");

  useEffect(() => {
    const fit = () => setScale(Math.min(innerWidth / width, innerHeight / height));
    fit();
    addEventListener("resize", fit);
    return () => removeEventListener("resize", fit);
  }, [width, height]);

  const { phase, cta, pin, fallback, caption } = view;
  const waiting = fallback ?? (phase === "IDLE" ? "Buổi học sắp bắt đầu" : phase === "ENDED" ? "Buổi học hôm nay đến đây là hết" : null);
  const invite = !waiting && cta && cta.problemId !== brokenQr ? cta : null;
  const opening = !view.problem && view.steps.length === 0;

  return (
    <main className="stage-window">
      <div className={`stage ${tall ? "tall" : "wide"}`} style={{ width, height, transform: `translate(-50%, -50%) scale(${scale})` }}>
        <section className="board">
          {waiting ? (
            <div className="waiting">
              <p>{waiting}</p>
              {!fallback && <p className="sub">{phase === "IDLE" ? "Lấy sẵn giấy nháp và bút nhé" : "Cảm ơn các em đã học cùng thầy"}</p>}
            </div>
          ) : invite ? (
            <div className={`invite ${invite.shortUrl ? "with-link" : ""}`}>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={`/api/qr/${encodeURIComponent(invite.problemId)}.png`} alt="" onError={() => setBrokenQr(invite.problemId)} />
              <p>{invite.headline}</p>
              <p className="sub">Mở máy ảnh điện thoại rồi đưa vào mã</p>
              {invite.shortUrl && (
                <p className="short-link">
                  Đang xem bằng điện thoại? Gõ vào trình duyệt
                  <strong>{invite.shortUrl}</strong>
                </p>
              )}
            </div>
          ) : (
            <Board view={view} />
          )}
        </section>
        <aside className="side">
          {!waiting && !invite && ["COUNTDOWN_POLL", "REVEAL_TRAP_AND_STATS", "STEP_BY_STEP_SOLUTION"].includes(phase) && <Poll view={view} />}
          {!waiting && !invite && pin && (
            <section className="pin">
              <p className="asker">{askedBy(pin.names, pin.count)}</p>
              <p className="question">{prettyPlain(pin.question)}</p>
            </section>
          )}
          {!waiting && !invite && !opening && caption && (
            <p className="caption">
              <Prose text={caption} />
            </p>
          )}
          <Stork ref={mouth} mood={fallback ? "thinking" : view.mood} flip={tall} />
        </aside>
      </div>
    </main>
  );
}
