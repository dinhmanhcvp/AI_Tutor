"""Strict Neuro-Symbolic VerifierAgent (CONTEXT.md Rules #1 & #2, temperature = 0.0).

Invariants:
- `temperature` is strictly locked to `0.0`.
- Zero LLM Mental Math: every mathematical judgement (`VERIFIED_CORRECT`, `VERIFIED_INCORRECT`,
  `VERIFIED_STEP_EXPLANATION`) comes exclusively from `SymPySandboxTool` executed via
  `Clock.run_blocking(...)` so the asyncio event loop is never blocked.
- Any question or claim that cannot be verified deterministically by SymPy is escalated into
  SQLite `mentor_queue` (`ESCALATE_TO_MENTOR`) — never guessed.
"""

from __future__ import annotations

from fractions import Fraction
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.clock import Clock, RealClock
from app.core.comment_triage import (
    CommentTriageEngine,
    build_question_signature,
    AnswerClaim,
    detect_unsafe_content,
    parse_answer_claim,
    strip_vietnamese_diacritics,
)
from app.schemas.comment import CommentCluster, MentorQueueEntry, TriagedComment
from app.schemas.problem import CommonStudentQuestion, OptionKey, PreVerifiedProblem, VerifiedStep
from app.tools.sympy_sandbox import SymPySandboxTool

VERIFIER_TEMPERATURE: float = 0.0

VerdictStatus = Literal[
    "VERIFIED_CORRECT",
    "VERIFIED_INCORRECT",
    "VERIFIED_STEP_EXPLANATION",
    "ESCALATE_TO_MENTOR",
]

# Detects viewers asserting/forcing an A/B/C/D option ("đáp án A mới đúng", "phải là C chứ thầy", ...)
_OPTION_CLAIM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:dap\s*an|phuong\s*an|cau|chon)\s*(?:phai\s*la\s*|la\s*)?([ABCD])\b"
        r".{0,30}\b(?:moi\s*dung|moi\s*chuan|dung\s*ma|dung\s*chu|dung\s*100%|chac\s*chan|chuan|chu\s*thay|chu\s*co|chu\s*a)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:phai\s*la|phai\s*chon|chac\s*chan\s*la|chac\s*chan\s*chon|bam\s*may\s*(?:tinh\s*)?ra)\s*"
        r"(?:dap\s*an\s*|phuong\s*an\s*|cau\s*)?([ABCD])\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:thay\s*(?:giai\s*)?sai|co\s*(?:giai\s*)?sai|thay\s*nham|khong\s*phai\s*[ABCD])\b"
        r".{0,45}\b(?:dap\s*an\s*|phuong\s*an\s*|cau\s*|chon\s*|la\s*)?([ABCD])\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b([ABCD])\s+(?:moi\s*dung|moi\s*chuan|dung\s*100%|dung\s*ma\s*thay|dung\s*chu\s*thay)\b",
        re.IGNORECASE,
    ),
)

# Detects genuine "why was it rejected / why is it wrong" questions so they are not misread as claims
_WHY_REJECTED_RE = re.compile(
    r"\b(?:sao\s*(?:buoc\s*\d+\s*)?(?:lai\s*)?(?:loai|sai|bo)|"
    r"tai\s*sao\s*(?:lai\s*)?(?:loai|sai|khong)|"
    r"vi\s*sao\s*(?:.*?)?(?:loai|sai|bi\s*loai))\b",
    re.IGNORECASE,
)

# Detects viewers asserting a numeric root/parameter value ("x = 1 vẫn đúng mà", "x = 5.0001 cũng đúng mà")
_VALUE_ASSERTION_MARKER_RE = re.compile(
    r"\b(?:cung\s*dung|van\s*dung|moi\s*dung|dung\s*ma|dung\s*chu|dung\s*roi|"
    r"cung\s*thoa\s*man|van\s*thoa\s*man|thoa\s*man\s*ma|thoa\s*man\s*chu|"
    r"cung\s*la\s*nghiem|la\s*nghiem\s*ma|la\s*nghiem\s*chu|thay\s*sai|thay\s*nham|"
    r"nhan\s*ca|lay\s*ca|co\s*hai\s*nghiem|vua\s*bang)\b",
    re.IGNORECASE,
)
_VAR_ASSIGN_RAW_RE = re.compile(r"\b([a-z])\s*=\s*(.+)", re.IGNORECASE)
_VALUE_TAIL_PROSE_STOP_RE = re.compile(
    r"\s+(?:cung|van|moi|dung|thoa|la|ma|chu|thay|co|nha|nhe|roi|thi|nen|dau|nhung|"
    r"khi|neu|vi|tai|sao|vay|ha|a|o|trong|vao|voi|binh|phuong)\b",
    re.IGNORECASE,
)
_DECIMAL_OR_INT_RE = re.compile(r"^[+-]?\d+(?:[.,]\d+)?$")
_FRACTION_NUM_RE = re.compile(r"^([+-]?\d+(?:[.,]\d+)?)\s*/\s*([+-]?\d+(?:[.,]\d+)?)$")

# Domain markers used to reject off-topic math/science questions before step matching
_FOREIGN_TOPIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:tich\s*phan|nguyen\s*ham|dao\s*ham|vi\s*phan|gioi\s*han|lim)\b", re.IGNORECASE),
    re.compile(r"\b(?:logarit|loga|ln|lg|e\s*mu|ham\s*mu)\b", re.IGNORECASE),
    re.compile(r"\b(?:luong\s*giac|sin|cos|tan|cot|arcsin|arccos|arctan)\b", re.IGNORECASE),
    re.compile(r"\b(?:ma\s*tran|dinh\s*thuc|so\s*phuc|khong\s*gian\s*vecto)\b", re.IGNORECASE),
    re.compile(r"\b(?:xac\s*suat|to\s*hop|chinh\s*hop|hoan\s*vi|nhi\s*thuc\s*newton)\b", re.IGNORECASE),
    re.compile(r"\b(?:cap\s*so\s*cong|cap\s*so\s*nhan|day\s*so|quy\s*nap)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:hinh\s*hoc|tam\s*giac|tu\s*giac|duong\s*tron|tiep\s*tuyen|mat\s*phang|mat\s*cau|"
        r"hinh\s*chop|lang\s*tru|toa\s*do|oxyz|vecto|overrightarrow)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:bat\s*dang\s*thuc|co\s*si|cauchy|bunhiacopxki|am\s*gm)\b", re.IGNORECASE),
    re.compile(r"\b(?:he\s*phuong\s*trinh|trung\s*phuong|bac\s*bon|bac\s*ba)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:vat\s*ly|hoa\s*hoc|sinh\s*hoc|van\s*toc|gia\s*toc|dong\s*luong|dien\s*tro|"
        r"dong\s*dien|tu\s*truong|song\s*co|con\s*lac|hat\s*nhan|quang\s*hoc)\b",
        re.IGNORECASE,
    ),
)

_GENERIC_MATH_STOPWORDS: frozenset[str] = frozenset(
    {
        "phuong",
        "trinh",
        "binh",
        "tinh",
        "tim",
        "bang",
        "giai",
        "bai",
        "toan",
        "gia",
        "tri",
        "cua",
        "so",
        "hai",
        "ve",
        "mu",
        "cong",
        "tru",
        "nhan",
        "chia",
        "gi",
        "nao",
        "nhu",
        "the",
        "sao",
        "tai",
        "vi",
        "lay",
        "dau",
        "ra",
        "khi",
    }
)
_STRUCTURAL_CONCEPTS: frozenset[str] = frozenset(
    {
        "concept_domain",
        "concept_reject_root",
        "concept_delta",
        "concept_vieta",
        "concept_abs",
        "concept_m_zero",
        "concept_denom",
    }
)


def _parse_exact_rational(raw_value: str) -> Optional[tuple[str, str]]:
    """Parse an integer, decimal (dot or comma), or fraction into (sympy_rational_str, display_str).

    Returns None if the token cannot be parsed completely without remainder.
    """
    token = raw_value.strip()
    token = re.sub(r"[?!;\s]+$", "", token)
    if not token:
        return None

    if _DECIMAL_OR_INT_RE.fullmatch(token):
        frac = Fraction(token.replace(",", "."))
        sympy_str = str(frac.numerator) if frac.denominator == 1 else f"({frac.numerator})/({frac.denominator})"
        return sympy_str, token

    frac_match = _FRACTION_NUM_RE.fullmatch(token)
    if frac_match:
        num = Fraction(frac_match.group(1).replace(",", "."))
        den = Fraction(frac_match.group(2).replace(",", "."))
        if den == 0:
            return None
        frac = num / den
        sympy_str = str(frac.numerator) if frac.denominator == 1 else f"({frac.numerator})/({frac.denominator})"
        return sympy_str, token

    return None


def _infer_step_variable(sympy_check: str) -> str:
    if re.search(r",\s*m\s*,", sympy_check) or (
        re.search(r"\bm\b", sympy_check) and not re.search(r"\bx\b", sympy_check)
    ):
        return "m"
    return "x"


class VerifierVerdict(BaseModel):
    """Immutable JSON-serializable symbolic verdict consumed by TutorPersonaAgent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    temperature: float = Field(default=0.0)
    status: VerdictStatus
    can_answer_on_air: bool
    sympy_verified: bool
    human_approved: bool = False  # teacher-approved theory: may air, but SymPy never checked it
    sympy_expression: str = ""
    sympy_output: str = ""
    verified_fact: str = ""
    viewer_claim_detected: bool = False
    viewer_claim_is_correct: Optional[bool] = None
    claimed_option: Optional[OptionKey] = None
    referenced_step_id: Optional[str] = None
    escalation_reason: Optional[str] = None
    mentor_queue_id: Optional[str] = None
    sympy_latency_ms: float = Field(default=0.0, ge=0.0)

    @field_validator("temperature")
    @classmethod
    def enforce_zero_temperature(cls, value: float) -> float:
        if value != 0.0:
            raise ValueError("Rule #2 violation: VerifierAgent temperature must be strictly 0.0")
        return value


class VerifierAgent:
    """Deterministic symbolic grader backed solely by SymPySandboxTool (`temperature = 0.0`)."""

    TEMPERATURE: float = VERIFIER_TEMPERATURE

    def __init__(
        self,
        sandbox: SymPySandboxTool,
        clock: Optional[Clock] = None,
        triage_engine: Optional[CommentTriageEngine] = None,
        temperature: float = 0.0,
        misconception_lookup: Optional[Any] = None,
    ) -> None:
        if temperature != 0.0:
            raise ValueError("VerifierAgent must run with temperature=0.0")
        self.misconception_lookup = misconception_lookup
        self.temperature: float = 0.0
        self.sandbox = sandbox
        self.clock: Clock = clock or RealClock()
        self.triage_engine = triage_engine
        self._escalated_comment_ids: set[str] = set()
        self.last_sympy_latency_ms: float = 0.0

    # ------------------------------------------------------------------ step verification
    async def verify_problem_step(
        self,
        problem: PreVerifiedProblem,
        step: VerifiedStep,
    ) -> VerifierVerdict:
        """Verify a pre-authored solution step in the isolated SymPy worker without blocking asyncio."""
        var = _infer_step_variable(step.sympy_check)
        res = await self.clock.run_blocking(self.sandbox.verify_sympy_check, step.sympy_check, var)
        self.last_sympy_latency_ms = res.elapsed_ms
        if not res.verified or res.error:
            reason = res.error or f"step {step.step_id} sympy_check evaluated to False"
            return VerifierVerdict(
                status="ESCALATE_TO_MENTOR",
                can_answer_on_air=False,
                sympy_verified=False,
                sympy_expression=step.sympy_check,
                sympy_output=res.result_str,
                referenced_step_id=step.step_id,
                escalation_reason=reason,
                sympy_latency_ms=res.elapsed_ms,
            )
        return VerifierVerdict(
            status="VERIFIED_STEP_EXPLANATION",
            can_answer_on_air=True,
            sympy_verified=True,
            sympy_expression=step.sympy_check,
            sympy_output=res.result_str,
            verified_fact=step.key_point,
            referenced_step_id=step.step_id,
            sympy_latency_ms=res.elapsed_ms,
        )

    # ------------------------------------------------------------------ direct equivalence claim
    async def verify_equivalence_claim(
        self,
        expr_a: str,
        expr_b: str,
        variable: str = "x",
        *,
        author_ref: str = "viewer",
        raw_question: Optional[str] = None,
        sanitized_question: Optional[str] = None,
        comment_id: Optional[str] = None,
        problem_id: Optional[str] = None,
    ) -> VerifierVerdict:
        """Verify whether `expr_a == expr_b` holds symbolically via SymPySandboxTool."""
        res = await self.clock.run_blocking(
            self.sandbox.verify_math_equivalence,
            expr_a,
            expr_b,
            variable,
        )
        self.last_sympy_latency_ms = res.elapsed_ms
        check_repr = f"simplify(({expr_a}) - ({expr_b})) == 0"
        if res.error is not None:
            return await self._escalate(
                raw_question=raw_question or f"{expr_a} = {expr_b}",
                sanitized_question=sanitized_question,
                reason=f"sympy_equivalence_unverifiable:{res.error}",
                author_ref=author_ref,
                comment_id=comment_id,
                problem_id=problem_id,
                sympy_expr=check_repr,
                sympy_out=res.error,
                latency_ms=res.elapsed_ms,
            )
        if res.verified:
            return VerifierVerdict(
                status="VERIFIED_CORRECT",
                can_answer_on_air=True,
                sympy_verified=True,
                sympy_expression=check_repr,
                sympy_output="0",
                verified_fact=f"Kiểm chứng SymPy xác nhận hai biểu thức {expr_a} và {expr_b} tương đương hoàn toàn.",
                viewer_claim_detected=True,
                viewer_claim_is_correct=True,
                sympy_latency_ms=res.elapsed_ms,
            )
        return VerifierVerdict(
            status="VERIFIED_INCORRECT",
            can_answer_on_air=True,
            sympy_verified=True,
            sympy_expression=check_repr,
            sympy_output=res.simplified_diff,
            verified_fact=(
                f"Kiểm chứng SymPy khẳng định {expr_a} KHÔNG tương đương với {expr_b} "
                f"(hiệu hai vế rút gọn bằng {res.simplified_diff}, khác 0)."
            ),
            viewer_claim_detected=True,
            viewer_claim_is_correct=False,
            sympy_latency_ms=res.elapsed_ms,
        )

    # ------------------------------------------------------------------ viewer Q&A / cluster grading
    async def verify_cluster(
        self,
        cluster: CommentCluster,
        active_problem: Optional[PreVerifiedProblem],
        allow_off_topic_solve: bool = False,
    ) -> VerifierVerdict:
        author = next((u for u in cluster.safe_usernames if u), "viewer_cluster")
        first_cmt_id = cluster.comment_ids[0] if cluster.comment_ids else cluster.cluster_id
        return await self.verify_viewer_question(
            sanitized_question=cluster.canonical_question,
            active_problem=active_problem,
            referenced_step_id=cluster.referenced_step_id,
            author_ref=author,
            raw_question=cluster.canonical_question,
            comment_id=first_cmt_id,
            allow_off_topic_solve=allow_off_topic_solve,
        )

    async def verify_triaged_comment(
        self,
        triaged: TriagedComment,
        active_problem: Optional[PreVerifiedProblem] = None,
        allow_off_topic_solve: bool = False,
    ) -> VerifierVerdict:
        cls = triaged.classification
        if not cls.is_safe or not cls.sanitized_question:
            raise ValueError("VerifierAgent refuses unsafe or unsanitized TriagedComment")
        return await self.verify_viewer_question(
            sanitized_question=cls.sanitized_question,
            active_problem=active_problem,
            referenced_step_id=cls.referenced_step_id,
            extracted_math_expr=cls.extracted_math_expr,
            author_ref=cls.safe_username or triaged.raw.user_id,
            raw_question=triaged.raw.raw_text,
            comment_id=triaged.raw.comment_id,
            allow_off_topic_solve=allow_off_topic_solve and cls.intent == "OFF_TOPIC_MATH",
            off_topic=cls.intent == "OFF_TOPIC_MATH",
        )

    async def verify_viewer_question(
        self,
        sanitized_question: str,
        active_problem: Optional[PreVerifiedProblem] = None,
        *,
        referenced_step_id: Optional[str] = None,
        extracted_math_expr: Optional[str] = None,
        author_ref: str = "viewer",
        raw_question: Optional[str] = None,
        comment_id: Optional[str] = None,
        allow_off_topic_solve: bool = False,
        off_topic: bool = False,
    ) -> VerifierVerdict:
        """Grade a sanitized student question or wrong-answer challenge strictly via SymPy."""
        cleaned = sanitized_question.strip()
        if not cleaned or detect_unsafe_content(cleaned) is not None:
            raise ValueError("VerifierAgent only accepts sanitized, safe question text")

        problem_id = active_problem.problem_id if active_problem else None
        deacc = strip_vietnamese_diacritics(cleaned.lower())

        # An off-topic question is never graded against the problem on air.
        if active_problem is not None and not off_topic:
            claim = parse_answer_claim(cleaned)
            if claim is not None:
                if claim.option is not None:
                    return await self._grade_option_claim(
                        problem=active_problem,
                        claimed_opt=claim.option,  # type: ignore[arg-type]
                        raw_question=raw_question or cleaned,
                        sanitized_question=cleaned,
                        author_ref=author_ref,
                        comment_id=comment_id,
                    )
                verdict = None if claim.ungradable else await self._grade_set_claim(active_problem, claim)
                if verdict is not None:
                    return verdict
                return await self._escalate(
                    raw_question=raw_question or cleaned,
                    sanitized_question=cleaned,
                    reason="unverifiable_answer_set_claim",
                    author_ref=author_ref,
                    comment_id=comment_id,
                    problem_id=problem_id,
                )

            # 1. Check if the viewer is pushing/forcing a specific option A/B/C/D
            claimed_opt = self._extract_option_claim(deacc)
            if claimed_opt is not None:
                return await self._grade_option_claim(
                    problem=active_problem,
                    claimed_opt=claimed_opt,
                    raw_question=raw_question or cleaned,
                    sanitized_question=cleaned,
                    author_ref=author_ref,
                    comment_id=comment_id,
                )

            # 2. Check if the viewer is insisting a specific numeric value (e.g. x = 1, x = 5.0001, m = 3) is valid
            value_attempt = self._extract_value_claim(deacc)
            if value_attempt is not None:
                var_name, parsed_pair = value_attempt
                if parsed_pair is None:
                    return await self._escalate(
                        raw_question=raw_question or cleaned,
                        sanitized_question=cleaned,
                        reason="unparseable_numeric_value_claim",
                        author_ref=author_ref,
                        comment_id=comment_id,
                        problem_id=problem_id,
                    )
                sympy_val_str, display_val_str = parsed_pair
                verdict = await self._grade_value_claim(
                    problem=active_problem,
                    var_name=var_name,
                    sympy_val_str=sympy_val_str,
                    display_val_str=display_val_str,
                )
                if verdict is not None:
                    return verdict
                return await self._escalate(
                    raw_question=raw_question or cleaned,
                    sanitized_question=cleaned,
                    reason="unverifiable_numeric_value_claim",
                    author_ref=author_ref,
                    comment_id=comment_id,
                    problem_id=problem_id,
                )

            # 3. Match against the active problem's pre-verified steps & FAQ
            matched_step, matched_faq = self._match_problem_step_or_faq(
                cleaned,
                active_problem,
                referenced_step_id=referenced_step_id,
            )
            if matched_step is not None and not allow_off_topic_solve:
                step_verdict = await self.verify_problem_step(active_problem, matched_step)
                if step_verdict.sympy_verified:
                    fact = (
                        matched_faq.verified_answer
                        if matched_faq is not None
                        else f"{matched_step.key_point} Lưu ý bẫy thường gặp: {active_problem.trap_explanation}"
                    )
                    hint, approved_by_human = self._misconception_text(cleaned)
                    if hint and not approved_by_human:  # never pass human text off as SymPy-checked
                        fact = f"{fact} {hint}"
                    return VerifierVerdict(
                        status="VERIFIED_STEP_EXPLANATION",
                        can_answer_on_air=True,
                        sympy_verified=True,
                        sympy_expression=step_verdict.sympy_expression,
                        sympy_output=step_verdict.sympy_output,
                        verified_fact=fact,
                        referenced_step_id=matched_step.step_id,
                        sympy_latency_ms=step_verdict.sympy_latency_ms,
                    )

        # 4. Simple off-topic symbolic solve (only when explicitly enabled and SymPy solves cleanly)
        if allow_off_topic_solve and extracted_math_expr:
            var_guess = "m" if ("m" in extracted_math_expr and "x" not in extracted_math_expr) else "x"
            solve_res = await self.clock.run_blocking(
                self.sandbox.solve_symbolic_equation,
                extracted_math_expr,
                var_guess,
                None,
            )
            self.last_sympy_latency_ms = solve_res.elapsed_ms
            if solve_res.solved and solve_res.error is None and solve_res.solution_set_str:
                return VerifierVerdict(
                    status="VERIFIED_STEP_EXPLANATION",
                    can_answer_on_air=True,
                    sympy_verified=True,
                    sympy_expression=extracted_math_expr,
                    sympy_output=solve_res.solution_set_str,
                    verified_fact=(
                        f"Kiểm chứng bằng SymPy cho phương trình {extracted_math_expr}: "
                        f"tập nghiệm thực là {solve_res.solution_set_str}."
                    ),
                    sympy_latency_ms=solve_res.elapsed_ms,
                )

        # 5. Unverifiable or off-script -> a verified misconception explanation may replace the mentor
        # hand-off; otherwise escalate to SQLite mentor_queue, never guess
        hint, approved_by_human = ("", False) if off_topic else self._misconception_text(cleaned)
        if hint:
            return VerifierVerdict(
                status="VERIFIED_STEP_EXPLANATION",
                can_answer_on_air=True,
                sympy_verified=not approved_by_human,
                human_approved=approved_by_human,
                sympy_expression="reviewed_theory" if approved_by_human else "misconception_graph",
                sympy_output="approved by a human reviewer" if approved_by_human else "node verified offline by SymPy",
                verified_fact=hint,
            )
        return await self._escalate(
            raw_question=raw_question or cleaned,
            sanitized_question=cleaned,
            reason="unverified_or_off_topic_question",
            author_ref=author_ref,
            comment_id=comment_id,
            problem_id=problem_id,
        )

    # ------------------------------------------------------------------ internal helpers
    def _misconception_text(self, question: str) -> tuple[str, bool]:
        """(explanation or "", approved by a human only). Never affects right/wrong grading."""
        if self.misconception_lookup is None:
            return "", False
        try:
            hit = self.misconception_lookup.match(question)
        except Exception:  # noqa: BLE001 - optional knowledge must never break verification
            return "", False
        if hit is None:
            return "", False
        text = f"Lỗi hay gặp: {hit.trap_name}. {hit.root_cause} {hit.intuitive_remediation}".strip()
        if detect_unsafe_content(text) is not None:
            return "", False
        return text, not hit.sympy_verified

    def _extract_option_claim(self, deacc_lower: str) -> Optional[OptionKey]:
        if _WHY_REJECTED_RE.search(deacc_lower):
            return None
        for pattern in _OPTION_CLAIM_PATTERNS:
            match = pattern.search(deacc_lower)
            if match:
                letter = match.group(1).upper()
                if letter in ("A", "B", "C", "D"):
                    return letter  # type: ignore[return-value]
        return None

    def _extract_value_claim(
        self,
        deacc_lower: str,
    ) -> Optional[tuple[str, Optional[tuple[str, str]]]]:
        """Detect a viewer value assertion.

        Returns:
        - `None` when the viewer is not asserting a value claim.
        - `(var_name, (sympy_rational_str, display_str))` when parsed completely.
        - `(var_name, None)` when a value claim is present but cannot be read completely
          (caller must escalate to mentor queue rather than guessing or truncating).
        """
        if _WHY_REJECTED_RE.search(deacc_lower):
            return None
        if not _VALUE_ASSERTION_MARKER_RE.search(deacc_lower):
            return None
        match = _VAR_ASSIGN_RAW_RE.search(deacc_lower)
        if not match:
            return None
        var_name = match.group(1).lower()
        tail = match.group(2)
        # Cut at clause punctuation (note: decimal commas like `5,0001` have a digit immediately
        # after `,`; prose clause commas have whitespace after `,`)
        tail = re.split(r"[?!;]|,\s+", tail, maxsplit=1)[0]
        stop_m = _VALUE_TAIL_PROSE_STOP_RE.search(tail)
        if stop_m is not None:
            tail = tail[: stop_m.start()]
        parsed = _parse_exact_rational(tail)
        return var_name, parsed

    async def _grade_option_claim(
        self,
        problem: PreVerifiedProblem,
        claimed_opt: OptionKey,
        raw_question: str,
        sanitized_question: str,
        author_ref: str,
        comment_id: Optional[str],
    ) -> VerifierVerdict:
        final_step = problem.verified_steps[-1]
        var = _infer_step_variable(final_step.sympy_check)
        res = await self.clock.run_blocking(self.sandbox.verify_sympy_check, final_step.sympy_check, var)
        self.last_sympy_latency_ms = res.elapsed_ms
        if not res.verified or res.error:
            return await self._escalate(
                raw_question=raw_question,
                sanitized_question=sanitized_question,
                reason=f"problem_step_verification_failed:{res.error}",
                author_ref=author_ref,
                comment_id=comment_id,
                problem_id=problem.problem_id,
                sympy_expr=final_step.sympy_check,
                sympy_out=res.error or res.result_str,
                latency_ms=res.elapsed_ms,
            )

        correct_opt = problem.correct_option
        if claimed_opt == correct_opt:
            return VerifierVerdict(
                status="VERIFIED_CORRECT",
                can_answer_on_air=True,
                sympy_verified=True,
                sympy_expression=final_step.sympy_check,
                sympy_output=res.result_str,
                verified_fact=(
                    f"Đáp án {correct_opt} ({problem.options[correct_opt]}) hoàn toàn chính xác theo kiểm chứng SymPy. "
                    f"{final_step.key_point}"
                ),
                viewer_claim_detected=True,
                viewer_claim_is_correct=True,
                claimed_option=claimed_opt,
                referenced_step_id=final_step.step_id,
                sympy_latency_ms=res.elapsed_ms,
            )

        return VerifierVerdict(
            status="VERIFIED_INCORRECT",
            can_answer_on_air=True,
            sympy_verified=True,
            sympy_expression=final_step.sympy_check,
            sympy_output=res.result_str,
            verified_fact=(
                f"Phương án {claimed_opt} ({problem.options[claimed_opt]}) là chưa đúng. "
                f"Kiểm chứng SymPy khẳng định đáp án đúng là {correct_opt} ({problem.options[correct_opt]}). "
                f"{problem.trap_explanation}"
            ),
            viewer_claim_detected=True,
            viewer_claim_is_correct=False,
            claimed_option=claimed_opt,
            referenced_step_id=final_step.step_id,
            sympy_latency_ms=res.elapsed_ms,
        )

    async def _grade_set_claim(self, problem: PreVerifiedProblem, claim: AnswerClaim) -> Optional[VerifierVerdict]:
        """Compare a complete claimed set with the final step's solution set; None if not gradable."""
        final_step = problem.verified_steps[-1]
        lhs, sep, rhs = (part.strip() for part in final_step.sympy_check.partition("=="))
        var = _infer_step_variable(final_step.sympy_check)
        if not sep or not rhs.startswith(("FiniteSet(", "EmptySet", "S.EmptySet")):
            return None
        if claim.variable and claim.variable != var:
            return None
        parsed = [_parse_exact_rational(v.replace(" ", "")) for v in claim.values]
        if any(p is None for p in parsed):
            return None
        claimed = "EmptySet" if claim.no_solution else "FiniteSet(" + ", ".join(p[0] for p in parsed if p) + ")"

        async def _check(expr: str) -> Any:
            res = await self.clock.run_blocking(self.sandbox.verify_sympy_check, expr, var)
            self.last_sympy_latency_ms = res.elapsed_ms
            return res

        base = await _check(final_step.sympy_check)
        if not base.verified or base.error:
            return None
        expr = f"{lhs} == {claimed}"
        equal = await _check(expr)
        if equal.error:
            return None
        correct = f"{problem.correct_option} ({problem.options[problem.correct_option]})"
        said = "vô nghiệm" if claim.no_solution else ", ".join(f"{var} = {v}" for v in claim.values)
        if claim.no_solution:
            fact = (
                f"Bài này đúng là vô nghiệm theo kiểm chứng SymPy. Đáp án của bài là {correct}."
                if equal.verified
                else f"Bài này không vô nghiệm, theo kiểm chứng SymPy. Đáp án đúng là {correct}. {problem.trap_explanation}"
            )
        elif equal.verified:
            fact = f"Tập nghiệm {said} đúng và đủ theo kiểm chứng SymPy. Đáp án của bài là {correct}."
        else:
            subset = await _check(f"Intersection({claimed}, {lhs}) == {claimed}")
            if subset.error:
                return None
            why = "còn thiếu nghiệm" if subset.verified else "có giá trị không phải nghiệm"
            fact = (
                f"Đáp số {said} chưa đúng: {why}, theo kiểm chứng SymPy. "
                f"Đáp án đúng là {correct}. {problem.trap_explanation}"
            )
        return VerifierVerdict(
            status="VERIFIED_CORRECT" if equal.verified else "VERIFIED_INCORRECT",
            can_answer_on_air=True,
            sympy_verified=True,
            sympy_expression=expr,
            sympy_output=equal.result_str,
            verified_fact=fact,
            viewer_claim_detected=True,
            viewer_claim_is_correct=equal.verified,
            referenced_step_id=final_step.step_id,
            sympy_latency_ms=equal.elapsed_ms,
        )

    async def _grade_value_claim(
        self,
        problem: PreVerifiedProblem,
        var_name: str,
        sympy_val_str: str,
        display_val_str: str,
    ) -> Optional[VerifierVerdict]:
        final_step = problem.verified_steps[-1]
        if "==" not in final_step.sympy_check:
            return None
        step_var = _infer_step_variable(final_step.sympy_check)
        if step_var != var_name:
            return None

        # 1. Confirm the problem's own concluding SymPy assertion holds
        base_res = await self.clock.run_blocking(self.sandbox.verify_sympy_check, final_step.sympy_check, step_var)
        if not base_res.verified or base_res.error:
            return None

        lhs_solveset, rhs_solset = [part.strip() for part in final_step.sympy_check.split("==", 1)]
        # 2. Ask SymPy directly whether FiniteSet(exact_rational) is contained in the authoritative solution set
        membership_expr = f"Intersection(FiniteSet({sympy_val_str}), {lhs_solveset}) == FiniteSet({sympy_val_str})"
        mem_res = await self.clock.run_blocking(self.sandbox.verify_sympy_check, membership_expr, step_var)
        total_ms = round(base_res.elapsed_ms + mem_res.elapsed_ms, 3)
        self.last_sympy_latency_ms = total_ms
        if mem_res.error is not None:
            return None

        if mem_res.verified:
            return VerifierVerdict(
                status="VERIFIED_CORRECT",
                can_answer_on_air=True,
                sympy_verified=True,
                sympy_expression=membership_expr,
                sympy_output=mem_res.result_str,
                verified_fact=(
                    f"Giá trị {var_name} = {display_val_str} thuộc tập nghiệm hợp lệ {rhs_solset} theo kiểm chứng SymPy. "
                    f"Đáp án đúng của bài là {problem.correct_option} ({problem.options[problem.correct_option]})."
                ),
                viewer_claim_detected=True,
                viewer_claim_is_correct=True,
                referenced_step_id=final_step.step_id,
                sympy_latency_ms=total_ms,
            )

        return VerifierVerdict(
            status="VERIFIED_INCORRECT",
            can_answer_on_air=True,
            sympy_verified=True,
            sympy_expression=membership_expr,
            sympy_output=mem_res.result_str,
            verified_fact=(
                f"Giá trị {var_name} = {display_val_str} KHÔNG thuộc tập nghiệm hợp lệ của bài toán "
                f"(SymPy kiểm chứng tập nghiệm đúng là {rhs_solset}, đáp án đúng là {problem.correct_option}: "
                f"{problem.options[problem.correct_option]}). {problem.trap_explanation}"
            ),
            viewer_claim_detected=True,
            viewer_claim_is_correct=False,
            referenced_step_id=final_step.step_id,
            sympy_latency_ms=total_ms,
        )

    def _has_foreign_topic(self, question_deacc: str, problem: PreVerifiedProblem) -> bool:
        problem_corpus = strip_vietnamese_diacritics(
            (
                f"{problem.subject} {problem.topic_tag} {problem.statement_latex} {problem.trap_explanation} "
                + " ".join(f"{s.latex} {s.key_point}" for s in problem.verified_steps)
            ).lower()
        )
        for pat in _FOREIGN_TOPIC_PATTERNS:
            if pat.search(question_deacc) and not pat.search(problem_corpus):
                return True
        return False

    def _match_problem_step_or_faq(
        self,
        question: str,
        problem: PreVerifiedProblem,
        referenced_step_id: Optional[str] = None,
    ) -> tuple[Optional[VerifiedStep], Optional[CommonStudentQuestion]]:
        q_deacc = strip_vietnamese_diacritics(question.lower())
        if self._has_foreign_topic(q_deacc, problem):
            return None, None

        _, q_tokens = build_question_signature(question, referenced_step_id=referenced_step_id)
        q_specific_words = {
            tok
            for tok in q_tokens
            if not tok.startswith(("concept_", "step_")) and tok not in _GENERIC_MATH_STOPWORDS
        }

        # 1. Match pre-verified FAQ with a strict overlap threshold
        best_faq: Optional[CommonStudentQuestion] = None
        best_faq_score = 0.0
        for faq in problem.common_student_questions:
            _, faq_tokens = build_question_signature(faq.q_pattern)
            if q_tokens and faq_tokens:
                overlap = len(q_tokens & faq_tokens) / max(1, len(q_tokens | faq_tokens))
                if overlap > best_faq_score:
                    best_faq_score = overlap
                    best_faq = faq
        if best_faq_score < 0.38:
            best_faq = None

        # 2. Explicit step reference (s1, s2, s3) — valid only when paired with a math/step token
        effective_step_id = referenced_step_id
        if effective_step_id is None:
            step_m = re.search(r"\bbuoc\s*([1-9])\b", q_deacc)
            if step_m:
                effective_step_id = f"s{step_m.group(1)}"

        if effective_step_id:
            has_math_intent = any(tok.startswith("concept_") for tok in q_tokens) or bool(q_specific_words)
            if has_math_intent:
                for step in problem.verified_steps:
                    if step.step_id == effective_step_id:
                        return step, best_faq

        # 3. High-confidence match against verified steps (never match on a single generic word like 'bình phương')
        best_step: Optional[VerifiedStep] = None
        best_step_score = 0.0
        for idx, step in enumerate(problem.verified_steps):
            step_corpus = f"{step.latex} {step.key_point}"
            if idx == 0 or idx == len(problem.verified_steps) - 1:
                step_corpus = f"{step_corpus} {problem.trap_explanation}"
            _, s_tokens = build_question_signature(step_corpus, referenced_step_id=step.step_id)
            s_specific_words = {
                tok
                for tok in s_tokens
                if not tok.startswith(("concept_", "step_")) and tok not in _GENERIC_MATH_STOPWORDS
            }
            shared_structural = (q_tokens & s_tokens) & _STRUCTURAL_CONCEPTS
            shared_specific = q_specific_words & s_specific_words

            if not shared_structural and len(shared_specific) < 2:
                continue
            if shared_structural and not shared_specific and len(shared_structural) < 2:
                continue

            specific_union = len(q_specific_words | s_specific_words)
            lex_jaccard = (len(shared_specific) / specific_union) if specific_union else 0.0
            score = lex_jaccard + (0.35 * len(shared_structural)) + (0.12 * len(shared_specific))
            if score > best_step_score:
                best_step_score = score
                best_step = step

        if best_faq is not None:
            return (best_step or problem.verified_steps[0]), best_faq
        if best_step is not None and best_step_score >= 0.45:
            return best_step, None
        return None, None

    async def _escalate(
        self,
        raw_question: str,
        sanitized_question: Optional[str],
        reason: str,
        author_ref: str,
        comment_id: Optional[str],
        problem_id: Optional[str],
        sympy_expr: str = "",
        sympy_out: str = "",
        latency_ms: float = 0.0,
    ) -> VerifierVerdict:
        queue_id: Optional[str] = None
        if self.triage_engine is not None:
            should_enqueue = True
            if comment_id is not None and comment_id in self._escalated_comment_ids:
                should_enqueue = False
            if should_enqueue:
                if comment_id is not None:
                    self._escalated_comment_ids.add(comment_id)
                entry: MentorQueueEntry = await self.clock.run_blocking(
                    self.triage_engine.enqueue_for_mentor,
                    raw_question,
                    reason,
                    author_ref,
                    comment_id,
                    problem_id,
                    sanitized_question,
                )
                queue_id = entry.queue_id

        return VerifierVerdict(
            status="ESCALATE_TO_MENTOR",
            can_answer_on_air=False,
            sympy_verified=False,
            sympy_expression=sympy_expr,
            sympy_output=sympy_out,
            escalation_reason=reason,
            mentor_queue_id=queue_id,
            sympy_latency_ms=latency_ms,
        )
