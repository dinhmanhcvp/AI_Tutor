"""Deterministic offline Mock LLM adapter for zero-key testing and local simulation."""

from __future__ import annotations

import re
import time
from typing import Optional

from app.adapters.llm.base import BaseLLMAdapter, LLMCommentAnalysis, LLMGenerationMetrics
from app.schemas.problem import PreVerifiedProblem


class MockLLMAdapter(BaseLLMAdapter):
    """Offline deterministic LLM adapter mimicking structured triage and grounded tutor responses."""

    MODEL_NAME = "mock-tutor-v1"
    batch_size = 20

    async def classify_and_sanitize_comment(
        self,
        raw_text: str,
        active_problem: Optional[PreVerifiedProblem] = None,
    ) -> tuple[LLMCommentAnalysis, LLMGenerationMetrics]:
        start_ns = time.perf_counter_ns()
        cleaned = re.sub(r"\s+", " ", raw_text).strip()

        # Detect step references
        step_id: Optional[str] = None
        step_match = re.search(r"bước\s*([1-9])", cleaned, flags=re.IGNORECASE)
        if step_match:
            step_id = f"s{step_match.group(1)}"

        # Detect off-topic math indicators
        off_topic_keywords = (
            "tích phân",
            "đạo hàm",
            "ma trận",
            "logarit",
            "lượng giác",
            "bài ngoài",
            "bài tập về nhà",
            "giải giúp em phương trình",
            "tính giúp em",
        )
        lowered = cleaned.lower()
        is_off_topic = any(kw in lowered for kw in off_topic_keywords)

        extracted_expr: Optional[str] = None
        eq_match = re.search(
            r"([0-9xym\s\+\-\*\/\^\(\)]+=[0-9xym\s\+\-\*\/\^\(\)]+)",
            cleaned,
        )
        if eq_match:
            candidate_eq = eq_match.group(1).strip()
            if active_problem is None or candidate_eq.replace(" ", "") not in active_problem.statement_latex.replace(" ", ""):
                extracted_expr = candidate_eq
                is_why_step_question = any(
                    w in lowered for w in ("sao", "tại sao", "vì sao", "bị loại", "lại sai", "bước")
                )
                if not is_why_step_question and any(
                    w in lowered for w in ("giải giúp", "tính giúp", "bằng mấy", "nghiệm là gì")
                ):
                    is_off_topic = True

        # Neutralize conversational fillers into a clean academic question
        neutral = re.sub(
            r"^(?:dạ\s+|thầy\s+ơi\s*|cô\s+ơi\s*|cho\s+em\s+hỏi\s*|ơ\s+)+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip(" ,.!?")
        if neutral:
            neutral = neutral[0].upper() + neutral[1:] + "?"
        else:
            neutral = "Câu hỏi cần làm rõ thêm?"

        intent = "OFF_TOPIC_MATH" if is_off_topic else "STEP_QUESTION"
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        metrics = LLMGenerationMetrics(
            provider="mock",
            model=self.MODEL_NAME,
            prompt_tokens=max(1, len(cleaned) // 4),
            completion_tokens=max(1, len(neutral) // 4),
            latency_ms=round(elapsed_ms, 3),
            estimated_cost_usd=0.0,
        )
        return (
            LLMCommentAnalysis(
                intent=intent,
                is_safe=True,
                sanitized_question=neutral,
                extracted_math_expr=extracted_expr,
                referenced_step_id=step_id,
                confidence=0.92,
            ),
            metrics,
        )

    async def generate_tutor_explanation(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
    ) -> tuple[str, LLMGenerationMetrics]:
        start_ns = time.perf_counter_ns()
        # Extract verified answer or key fact supplied in user_prompt so zero mental math occurs
        verified_match = re.search(r"VERIFIED_FACT:\s*(.+)", user_prompt)
        if verified_match:
            response = verified_match.group(1).strip()
        else:
            response = (
                "Các em quan sát kỹ từng bước biến đổi đã kiểm chứng trên bảng để tránh mất điểm đáng tiếc nhé."
            )
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        metrics = LLMGenerationMetrics(
            provider="mock",
            model=self.MODEL_NAME,
            prompt_tokens=max(1, (len(system_prompt) + len(user_prompt)) // 4),
            completion_tokens=max(1, len(response) // 4),
            latency_ms=round(elapsed_ms, 3),
            estimated_cost_usd=0.0,
        )
        return response, metrics
