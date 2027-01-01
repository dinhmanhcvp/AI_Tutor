"""Stage 5: SymPy verification gate and de-identification guard.

Everything here fails closed: an item that cannot be proven correct and clean is quarantined.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import re
import unicodedata
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, Optional, TypeVar

from pydantic import BaseModel, ValidationError

from distillation.backend_bridge import PreVerifiedProblem, SymPySandboxTool, get_default_sandbox
from distillation.deidentify import NEUTRAL_NAME, Deidentifier
from distillation.schemas.aligned import AlignedChunk
from distillation.schemas.distilled import MisconceptionNode
from distillation.schemas.extraction import (
    ExtractionStageOutput,
    IsomorphicProblemCandidate,
    MathStepClaim,
    MisconceptionCandidate,
    RejectedItem,
    RejectedItemType,
    VerifiedAssets,
)
from distillation.schemas.review import PendingTheoryQueue
from distillation.stages.base import (
    BasePipelineStage,
    PipelineContext,
    StageExecutionResult,
    hash_stage_inputs,
)
from distillation.state_db import atomic_write_json

LOOKAHEAD_SEC = 30.0
GATE_VERSION = 2  # Bump when a rule changes so cached artifacts are re-verified.

GateStatus = Literal["verified", "unverifiable", "rejected"]
ModelT = TypeVar("ModelT", bound=BaseModel)


# --- SymPy gate ---------------------------------------------------------------------------

_RELATION_CALLS = {"Eq": ast.Eq, "Ne": ast.NotEq, "Lt": ast.Lt, "Le": ast.LtE, "Gt": ast.Gt, "Ge": ast.GtE}
_WRAPPERS = frozenset(
    "simplify expand factor cancel together apart trigsimp radsimp powsimp Integer Float S".split()
)
_CONSTRUCTORS = frozenset("FiniteSet Interval Rational Union Intersection Complement".split())


def _call_name(node: ast.AST) -> str:
    return node.func.id if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) else ""


def _conjuncts(node: ast.expr) -> Iterator[tuple[ast.expr, ast.cmpop, ast.expr]]:
    """Split a check into single comparisons; anything else is not an assertion."""
    name = _call_name(node)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        for value in node.values:
            yield from _conjuncts(value)
    elif name == "And" and node.args:
        for value in node.args:
            yield from _conjuncts(value)
    elif name in _RELATION_CALLS and len(node.args) == 2 and not node.keywords:
        yield node.args[0], _RELATION_CALLS[name](), node.args[1]
    elif isinstance(node, ast.Compare):
        operands = [node.left, *node.comparators]
        yield from zip(operands, node.ops, operands[1:])
    else:
        raise ValueError("check is not a comparison")


def _canonical(node: ast.expr) -> str:
    """Spell an expression so that reordered or merely wrapped copies compare equal."""
    if _call_name(node) in _WRAPPERS and len(node.args) == 1:
        return _canonical(node.args[0])
    if isinstance(node, ast.BinOp):
        sides = [_canonical(node.left), _canonical(node.right)]
        if isinstance(node.op, (ast.Add, ast.Mult)):
            sides.sort()
        return f"{type(node.op).__name__}({','.join(sides)})"
    if isinstance(node, ast.Call):
        args = [_canonical(arg) for arg in node.args]
        if _call_name(node) == "FiniteSet":
            args.sort()
        return f"{ast.dump(node.func)}({','.join(args)};{[ast.dump(k) for k in node.keywords]})"
    return ast.dump(node)


def _is_trivial(left: ast.expr, right: ast.expr) -> bool:
    """True when a comparison holds by construction and therefore says nothing."""
    if _canonical(left) == _canonical(right):
        return True
    computes = False
    for side in (left, right):
        if isinstance(side, ast.Constant) and isinstance(side.value, bool):
            return True
        for node in ast.walk(side):
            if isinstance(node, ast.BinOp):
                computes = True
                if isinstance(node.op, (ast.Sub, ast.Div)) and _canonical(node.left) == _canonical(node.right):
                    return True  # x - x, x / x
            elif isinstance(node, ast.Call) and _call_name(node) not in _WRAPPERS | _CONSTRUCTORS:
                computes = True
        # shortcut: only a neutral element at the top of a side is caught, "x + 1 - 1 == x" is not;
        # upgrade when Stage 4 is seen producing padded identities.
        while _call_name(side) in _WRAPPERS and len(side.args) == 1:
            side = side.args[0]
        if isinstance(side, ast.BinOp):
            values = [n.value if isinstance(n, ast.Constant) else None for n in (side.left, side.right)]
            if isinstance(side.op, (ast.Mult, ast.Pow)) and (0 in values or 1 in values):
                return True
            if isinstance(side.op, (ast.Add, ast.Sub)) and 0 in values:
                return True
    return not computes


class _ExactNumbers(ast.NodeTransformer):
    """Turn numeric literals into SymPy rationals so 0.1 + 0.2 and 1/3 are exact."""

    def visit_Constant(self, node: ast.Constant) -> ast.expr:
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            return node
        value = Fraction(repr(node.value))
        source = f"Integer({value})" if value.denominator == 1 else f"Rational({value.numerator}, {value.denominator})"
        return ast.parse(source, mode="eval").body


def _is_relation(node: ast.expr) -> bool:
    return isinstance(node, (ast.Compare, ast.BoolOp)) or _call_name(node) in {*_RELATION_CALLS, "And", "Or", "Not"}


_MAX_EXPR_LENGTH = 1000
_MAX_AST_NODES = 250
_MAX_LITERAL_INT = 10**15
_SAFE_S_ATTRS = frozenset("Reals Integers Naturals Naturals0 Rationals Complexes EmptySet UniversalSet".split())
_SAFE_INTERVAL_ATTRS = frozenset("open Lopen Ropen".split())
_ALLOWED_CALL_KEYWORDS = frozenset("domain force deep".split())
_SAFE_FUNCTIONS = frozenset(
    "Eq Ne Lt Le Gt Ge And Or Not Interval FiniteSet Union Intersection Complement "
    "sqrt cbrt root Abs abs sign floor ceiling sin cos tan cot asin acos atan log ln exp "
    "simplify expand factor cancel apart together trigsimp radsimp powsimp Rational Integer Float "
    "solveset solve Min Max Mod gcd lcm binomial factorial".split()
)
_SANDBOX_KNOWN_NAMES = _SAFE_FUNCTIONS | frozenset(
    "x y z m n a b c d k t p q r u v x1 x2 "
    "pi E oo zoo nan I S EmptySet UniversalSet Reals Integers Naturals Naturals0 Rationals True False".split()
)
_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,31}$")
_ALLOWED_NON_COMP_NODES = (
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.UAdd,
    ast.USub,
    ast.Tuple,
    ast.List,
    ast.keyword,
)


class _SandboxProbeTransformer(ast.NodeTransformer):
    """Map non-sandbox symbol identifiers to ``x`` and ``None`` to ``Integer(0)`` for limit checks."""

    def visit_Constant(self, node: ast.Constant) -> ast.expr:
        if node.value is None:
            return ast.parse("Integer(0)", mode="eval").body
        return _ExactNumbers().visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        node.args = [self.visit(arg) for arg in node.args]
        node.keywords = [ast.keyword(arg=kw.arg, value=self.visit(kw.value)) for kw in node.keywords]
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id not in _SANDBOX_KNOWN_NAMES:
            return ast.copy_location(ast.Name(id="x", ctx=ast.Load()), node)
        return node


def _is_safe_non_comparison_ast(body: ast.expr) -> bool:
    """True when a non-comparison AST uses only safe algebraic constructs within sandbox bounds."""
    if isinstance(body, ast.Constant) and body.value is False:
        return False
    nodes = list(ast.walk(body))
    if len(nodes) > _MAX_AST_NODES:
        return False
    for node in nodes:
        if isinstance(node, ast.expr) and _is_relation(node):
            return False
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                return False
        elif isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod)):
                return False
        elif isinstance(node, ast.Constant):
            if node.value is None or isinstance(node.value, bool):
                continue
            if isinstance(node.value, int):
                if abs(node.value) > _MAX_LITERAL_INT:
                    return False
            elif isinstance(node.value, float):
                if not math.isfinite(node.value):
                    return False
            else:
                return False
        elif isinstance(node, ast.Name):
            if node.id.startswith("_") or not _IDENT_RE.fullmatch(node.id):
                return False
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or not isinstance(node.value, ast.Name):
                return False
            if not (
                (node.value.id == "S" and node.attr in _SAFE_S_ATTRS)
                or (node.value.id == "Interval" and node.attr in _SAFE_INTERVAL_ATTRS)
            ):
                return False
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in _SAFE_FUNCTIONS:
                    return False
            elif isinstance(node.func, ast.Attribute):
                if not (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "Interval"
                    and node.func.attr in _SAFE_INTERVAL_ATTRS
                ):
                    return False
            else:
                return False
            if any(isinstance(arg, ast.Starred) for arg in node.args):
                return False
            if any(kw.arg is None or kw.arg not in _ALLOWED_CALL_KEYWORDS for kw in node.keywords):
                return False
        elif not isinstance(node, _ALLOWED_NON_COMP_NODES):
            return False
    return True


class MathGate:
    """Runs assertions in the backend sandbox and classifies proven, unverifiable, and rejected checks."""

    def __init__(self, sandbox: SymPySandboxTool) -> None:
        self._sandbox = sandbox

    def equal(self, left: str, right: str) -> bool:
        """True only when the sandbox proves both expressions equal."""
        return self._equality(left, right)[0]

    def _equality(self, left: str, right: str) -> tuple[bool, str]:
        try:
            result = self._sandbox.verify_math_equivalence(left, right)
            if result.verified and not result.error:
                return True, ""
            if not result.error:
                return False, f"not equal, difference {result.simplified_diff}"
            if result.error.startswith("SANDBOX_"):
                return False, result.error
            # Lists and other values that cannot be subtracted are compared structurally.
            return self._holds(f"({left}) == ({right})")
        except Exception as exc:  # A broken sandbox must reject, not crash the job.
            return False, f"{type(exc).__name__}: {exc}"

    def _holds(self, expression: str) -> tuple[bool, str]:
        # The sandbox also reports verified=True for unevaluated expressions such as "x - 5".
        result = self._sandbox.verify_sympy_check(expression)
        if result.error:
            return False, result.error
        if result.verified and result.result_str == "True":
            return True, ""
        return False, f"evaluates to {result.result_str}"

    def _safe_non_comparison(self, body: ast.expr) -> bool:
        if not _is_safe_non_comparison_ast(body):
            return False
        try:
            probe_body = _SandboxProbeTransformer().visit(copy.deepcopy(body))
            ast.fix_missing_locations(probe_body)
            result = self._sandbox.verify_sympy_check(ast.unparse(probe_body))
        except Exception:
            return False
        if result.error or not result.verified:
            return False
        return result.result_str not in ("False", "zoo", "nan", "oo", "-oo")

    def check(self, expression: str) -> str:
        """Return an empty string when ``expression`` is proven, otherwise the reason it is not."""
        if not expression.strip():
            return "empty sympy_check"
        try:
            tree = ast.parse(expression.strip().replace("^", "**"), mode="eval")
            comparisons = list(_conjuncts(tree.body))
            for left, _op, right in comparisons:
                if _is_relation(left) or _is_relation(right):
                    return "compares relations instead of values"
            is_trivial = any(_is_trivial(left, right) for left, _op, right in comparisons)
            # Evaluate every conjunct in SymPy BEFORE returning triviality so false checks (2 == 3) never count as trivial.
            for left, op, right in comparisons:
                sides = [ast.unparse(_ExactNumbers().visit(copy.deepcopy(side))) for side in (left, right)]
                if isinstance(op, ast.Eq):
                    passed, reason = self._equality(*sides)
                elif isinstance(op, ast.NotEq):
                    # "!=" on symbols is structural in the sandbox, so demand a numeric gap.
                    passed, reason = self._holds(f"Abs(({sides[0]}) - ({sides[1]})) > Rational(1, 10**9)")
                else:
                    symbol = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}.get(type(op))
                    if symbol is None:
                        return f"unsupported comparison {type(op).__name__}"
                    passed, reason = self._holds(f"({sides[0]}) {symbol} ({sides[1]})")
                if not passed:
                    return f"sympy check failed: {reason}"
            if is_trivial:
                return "trivially true, carries no information"
        except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
            return f"unparseable sympy_check: {exc}"
        except Exception as exc:  # A broken sandbox must reject, not crash the job.
            return f"sandbox error: {type(exc).__name__}: {exc}"
        return ""

    def classify(self, expression: str) -> tuple[GateStatus, str]:
        """Return ``(status, reason)`` where ``status`` is verified, unverifiable, or rejected."""
        reason = self.check(expression)
        if not reason:
            return "verified", ""
        if reason in ("empty sympy_check", "trivially true, carries no information"):
            return "unverifiable", reason
        if reason == "unparseable sympy_check: check is not a comparison":
            stripped = expression.strip()
            if len(stripped) <= _MAX_EXPR_LENGTH:
                try:
                    tree = ast.parse(stripped.replace("^", "**"), mode="eval")
                except Exception:
                    return "rejected", reason
                if self._safe_non_comparison(tree.body):
                    return "unverifiable", reason
        return "rejected", reason


# --- Answer options -----------------------------------------------------------------------

_ALTERNATIVES = re.compile(r"\s*(?:;|,\s+|\bhoặc\b|\bvà\b|\\vee|\\lor)\s*")
_ASSIGNED = re.compile(r"^[A-Za-z](?:_\{?\w\}?)?\s*(?:=|\\in\b)\s*")
_UNIT = re.compile(r"(?:(?<=[\d}])|(?<=\\pi))\s+[A-Za-zΩ°%][A-Za-z/^0-9²³.Ω]*$")


def _scalar(latex: str) -> str:
    """Translate one LaTeX or plain value to SymPy syntax; the sandbox rejects bad leftovers."""
    text = _UNIT.sub("", _ASSIGNED.sub("", latex.strip()).strip())
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    previous = None
    while previous != text:
        previous = text
        text = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", text)
        text = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", text)
        text = re.sub(r"\^\{([^{}]*)\}", r"**(\1)", text)
    for source, target in ((r"\infty", "oo"), (r"\pi", "pi"), (r"\cdot", "*"), (r"\times", "*"), ("^", "**")):
        text = text.replace(source, target)
    text = re.sub(r"(?<![A-Za-z])(\d+|\))\s*(?=[A-Za-z(])", r"\1*", text)
    return ast.unparse(_ExactNumbers().visit(ast.parse(text.strip(), mode="eval")))


def option_value(option: str) -> str:
    """Return the SymPy form of an answer option, or raise ``ValueError``/``SyntaxError``."""
    text = unicodedata.normalize("NFC", option).replace("$", "").strip().rstrip(".")
    text = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r" \1 ", text)
    text = re.sub(r"\\left|\\right|\\[,;:! ]", " ", text).replace(r"\{", "{").replace(r"\}", "}").strip()
    if re.fullmatch(r"(?:phương trình )?vô nghiệm|(?:\w\s*=\s*)?(?:rỗng|∅|\\varnothing|\\emptyset)", text, re.I):
        return "EmptySet"

    counted = re.fullmatch(r"(?:có )?(\d+) nghiệm\s*\((.*)\)", text, re.I)
    if counted:
        text = counted[2]
    body = _ASSIGNED.sub("", text).strip()

    intervals = [part.strip() for part in re.split(r"\\cup|∪", body)]
    parsed = [re.fullmatch(r"([\[(])([^;\[\]]+);([^;\[\]]+)([\])])", part) for part in intervals]
    if all(parsed):
        pieces = [
            f"Interval({_scalar(m[2])}, {_scalar(m[3])}, {m[1] == '('}, {m[4] == ')'})" for m in parsed if m
        ]
        return pieces[0] if len(pieces) == 1 else f"Union({', '.join(pieces)})"

    bound = re.fullmatch(r"[A-Za-z]\s*(<=|>=|<|>|≤|≥|\\leq?\b|\\geq?\b)\s*(.+)", text)
    if bound:
        limit, upper = _scalar(bound[2]), bound[1] in ("<=", "<", "≤", r"\le", r"\leq")
        is_open = bound[1] in ("<", ">")
        return f"Interval(-oo, {limit}, True, {is_open})" if upper else f"Interval({limit}, oo, {is_open}, True)"

    is_set = body.startswith("{") and body.endswith("}")
    parts = [part for part in _ALTERNATIVES.split(body[1:-1] if is_set else text) if part]
    if is_set and len(parts) == 1 and re.search(r"\d,\d", parts[0]):
        raise ValueError("ambiguous comma in set")
    if len(parts) == 1 and r"\pm" in parts[0]:
        parts = [parts[0].replace(r"\pm", ""), parts[0].replace(r"\pm", "-")]
    if not parts or (counted and int(counted[1]) != len(parts)):
        raise ValueError("solution count does not match")
    values = [_scalar(part) for part in parts]
    return values[0] if len(values) == 1 and not (is_set or counted) else f"FiniteSet({', '.join(values)})"


def check_correct_option(problem: PreVerifiedProblem, gate: MathGate) -> str:
    """Return why ``correct_option`` is not the unique option matching the last verified step."""
    try:
        tree = ast.parse(problem.verified_steps[-1].sympy_check.strip().replace("^", "**"), mode="eval")
        _, op, right = list(_conjuncts(tree.body))[-1]
        if not isinstance(op, ast.Eq):
            return "last step does not state the answer as an equality"
        answer = ast.unparse(_ExactNumbers().visit(right))
        correct = option_value(problem.options[problem.correct_option])
    except (SyntaxError, ValueError, RecursionError) as exc:
        return f"correct_option cannot be checked: {exc}"

    def matches(value: str) -> bool:
        return gate.equal(value, answer) or ("Set(" not in value and gate.equal(f"FiniteSet({value})", answer))

    if not matches(correct):
        return "correct_option does not match the last verified step"
    for key, option in problem.options.items():
        if key == problem.correct_option:
            continue
        try:
            value = option_value(option)
        except (SyntaxError, ValueError, RecursionError):
            continue  # Not a value, so it cannot equal the answer.
        if matches(value):
            return f"option {key} is also correct"
    return ""


# --- Self-correction lookahead ------------------------------------------------------------

# Diacritics matter here ("có nhầm" is a question, "cô nhầm" an admission); missing one fails closed.
_INTERJECTION = re.compile(r"\b(à|ờ|ơ|ấy|ối|ấy chết|thôi chết|chết)\s*[,.!…]+\s*")
_CORRECTION = re.compile(
    r"\b(?:à|ờ|ơ|ấy|ối|chết)\s+(?:(?:chết|thầy|cô|mình|tôi|vừa|bị|viết|ghi|tính|đọc|nói|rồi)\s+){0,3}(?:nhầm|quên dấu)\b"
    r"|\b(?:thầy|cô|mình|tôi)\s+(?:(?:vừa|bị|lại|đã|viết|ghi|tính|đọc|nói)\s+){0,3}(?:nhầm|sai)\b"
    r"|\b(?:sửa lại|chữa lại|đính chính)\b"
)
_NOT_BEFORE = re.compile(
    r"\b(?:không|chẳng|chả|đừng|chưa|hay|dễ|thường|tránh|kẻo|nếu|nhỡ|lỡ|khi|lúc|về|nhớ|trước|em|bạn|học sinh|nhiều|ai|đứa)\b"
)
_NOT_AFTER = re.compile(r"\bđâu\b|\b(?:không|chưa|chăng|hả|à)\s*\??$|^\s+(?:là|thì|sẽ)\b")


def is_correction(speech: str) -> bool:
    """True when the teacher admits and fixes a slip, not when warning students about one."""
    text = "".join(c for c in unicodedata.normalize("NFC", speech).lower() if unicodedata.category(c) != "Cf")
    text = _INTERJECTION.sub(r"\1 ", text)
    for clause in re.split(r"(?<=\?)|[.!;,:…\n]", text):
        for match in _CORRECTION.finditer(clause):
            if not _NOT_BEFORE.search(clause[: match.start()]) and not _NOT_AFTER.search(clause[match.end():]):
                return True
    return False


def _correction_times(chunks: list[AlignedChunk]) -> list[tuple[float, float]]:
    """Return ``(earliest, latest)`` start times of each correction utterance."""
    times = []
    for chunk in chunks:
        for segment in chunk.transcript_segments:
            if is_correction(segment.text):
                times.append((segment.start_sec, segment.start_sec))
        if not chunk.transcript_segments and is_correction(chunk.raw_spoken_text):
            times.append((chunk.window_start_sec, chunk.window_end_sec))  # Exact time unknown.
    return times


# --- Stage --------------------------------------------------------------------------------

_BROKEN_MATH = re.compile(rf"[\^_+*/=<>\\-]\s*\{{?{NEUTRAL_NAME}|{NEUTRAL_NAME}\}}?\s*[\^_+*/=<>]")


_ASSET_KINDS: dict[str, RejectedItemType] = {
    "claims": "claim",
    "style_cards": "style_card",
    "misconceptions": "misconception",
    "pronunciations": "pronunciation",
    "problems": "problem",
}


class _Run:
    """State of one execution: rules in use and the items rejected so far."""

    def __init__(self, source: ExtractionStageOutput, deid: Deidentifier, gate: MathGate) -> None:
        self.source = source
        self.deid = deid
        self.gate = gate
        self.rejected: list[RejectedItem] = list(source.rejected)
        self.pending_misconceptions: list[MisconceptionNode] = []
        self.pending_problems: list[PreVerifiedProblem] = []

    def reject(
        self, kind: RejectedItemType, item_id: str, reason: str, item: BaseModel, at: Optional[float] = None
    ) -> None:
        payload = item.model_dump(mode="json")
        for holder in (payload, payload.get("problem"), payload.get("node")):
            for flag in ("verified", "sympy_verified"):
                if isinstance(holder, dict) and flag in holder:
                    holder[flag] = False
        self.rejected.append(
            RejectedItem(
                item_id=item_id, item_type=kind, stage=VerifySanitizeStage.stage_name,
                reason=reason, timestamp_sec=at, payload=payload,
            )
        )

    def clean(self, item: ModelT) -> tuple[Optional[ModelT], str]:
        """Replace names, then refuse the item if anything identifying or broken remains."""
        before = item.model_dump(mode="json")
        after = self.deid.scrub_names(before)
        kinds = self.deid.leaks(after)
        if kinds:
            return None, f"identifying or advertising content: {', '.join(sorted(kinds))}"
        if after == before:
            return item, ""
        if _BROKEN_MATH.search(json.dumps(after, ensure_ascii=False)):
            return None, "removing a name broke a formula"
        try:
            return type(item).model_validate(after), ""
        except ValidationError:
            return None, "removing a name broke the schema"

    def keep_clean(self, kind: RejectedItemType, items: list[ModelT], id_field: str) -> list[ModelT]:
        """Filter assets that carry no math claim of their own."""
        kept = []
        for item in items:
            cleaned, reason = self.clean(item)
            if cleaned is None:
                self.reject(kind, getattr(item, id_field), reason, item)
            else:
                kept.append(cleaned)
        return kept

    def claims(self) -> tuple[list[MathStepClaim], set[str], set[str]]:
        """Return proven claims, claim ids citable by verified items, and claim ids citable by pending theory items."""
        passed: list[MathStepClaim] = []
        unverifiable_clean: list[MathStepClaim] = []
        failed: list[tuple[MathStepClaim, MathStepClaim, GateStatus, str]] = []
        for original in self.source.claims:
            cleaned, deid_reason = self.clean(original)
            if cleaned is None:
                failed.append((original, original, "rejected", deid_reason))
                continue
            status, reason = self.gate.classify(cleaned.sympy_check)
            if status == "verified":
                passed.append(cleaned)
            else:
                if status == "unverifiable":
                    unverifiable_clean.append(cleaned)
                failed.append((original, cleaned, status, reason))

        corrections = _correction_times(self.source.chunks)
        verified_citable = {claim.claim_id for claim in passed}
        verified_broken: set[str] = set()
        theory_citable = {claim.claim_id for claim in passed}
        theory_broken: set[str] = set()
        replacement_pool = [*passed, *unverifiable_clean]

        for original, claim, status, reason in failed:
            start, limit = claim.timestamp_sec, claim.timestamp_sec + LOOKAHEAD_SEC + 1e-6
            has_correction = any(start < first and last <= limit for first, last in corrections)
            fixed_by_passed = has_correction and any(
                later.group_key == claim.group_key and start < later.timestamp_sec <= limit for later in passed
            )
            superseded_any = has_correction and any(
                later.group_key == claim.group_key and start < later.timestamp_sec <= limit
                for later in replacement_pool
            )
            if fixed_by_passed:
                reason = f"superseded by the teacher's correction; {reason}"
                verified_citable.add(claim.claim_id)
            else:
                verified_broken.add(claim.claim_id)
                if superseded_any:
                    reason = f"superseded by the teacher's correction; {reason}"

            if status == "unverifiable" and not superseded_any:
                theory_citable.add(claim.claim_id)
            else:
                theory_broken.add(claim.claim_id)

            self.reject("claim", original.claim_id, reason, original, original.timestamp_sec)
        # An id shared with an uncorrected or hard-rejected claim is ambiguous, so nothing may cite it.
        return passed, verified_citable - verified_broken, theory_citable - theory_broken

    def _sources(self, cited: list[str], citable: set[str]) -> str:
        return "" if set(cited) <= citable else "depends on a claim that is missing or was rejected"

    def misconception(
        self, item: MisconceptionCandidate, verified_citable: set[str], theory_citable: set[str]
    ) -> Optional[MisconceptionNode]:
        cleaned, reason = self.clean(item)
        if cleaned is None:
            self.reject("misconception", item.node.node_id, reason, item)
            return None

        src_reason = self._sources(cleaned.source_claim_ids, verified_citable)
        check_status, check_reason = self.gate.classify(cleaned.counterexample_check)
        if not src_reason and check_status == "verified":
            return cleaned.node.model_copy(update={"sympy_verified": True})

        if set(cleaned.source_claim_ids) <= theory_citable and check_status in ("verified", "unverifiable"):
            self.pending_misconceptions.append(cleaned.node.model_copy(update={"sympy_verified": False}))
            return None

        self.reject("misconception", item.node.node_id, src_reason or check_reason, item)
        return None

    def problem(
        self, item: IsomorphicProblemCandidate, verified_citable: set[str], theory_citable: set[str]
    ) -> Optional[PreVerifiedProblem]:
        # Mini-diagnostics carry an answer key but no solution steps, so they cannot be proven.
        for diagnostic in item.problem.diagnostic_questions:
            self.reject("problem", diagnostic.diag_id, "diagnostic question has no verifiable solution", diagnostic)
        item = item.model_copy(update={"problem": item.problem.model_copy(update={"diagnostic_questions": []})})

        cleaned, reason = self.clean(item)
        if cleaned is None:
            self.reject("problem", item.problem.problem_id, reason, item)
            return None

        problem = cleaned.problem
        src_reason = self._sources(cleaned.source_claim_ids, verified_citable)
        step_results = [(step.step_id, *self.gate.classify(step.sympy_check)) for step in problem.verified_steps]
        has_rejected_step = any(status == "rejected" for _, status, _ in step_results)
        first_step_failure = next(
            (f"step {step_id}: {failure}" for step_id, status, failure in step_results if status != "verified"),
            "",
        )
        first_hard_failure = next(
            (f"step {step_id}: {failure}" for step_id, status, failure in step_results if status == "rejected"),
            "",
        )
        last_step_verified = bool(step_results) and step_results[-1][1] == "verified"
        option_reason = check_correct_option(problem, self.gate) if last_step_verified else ""

        if not src_reason and not first_step_failure and not option_reason:
            return problem.model_copy(update={"verified": True})

        if (
            set(cleaned.source_claim_ids) <= theory_citable
            and not has_rejected_step
            and not option_reason
        ):
            self.pending_problems.append(problem.model_copy(update={"verified": False}))
            return None

        final_reason = first_hard_failure or option_reason or src_reason or first_step_failure
        self.reject("problem", item.problem.problem_id, final_reason, item)
        return None

    def quarantine_records(self) -> list[dict[str, Any]]:
        """Return de-identified, de-duplicated audit records."""
        records: dict[str, dict[str, Any]] = {}
        for item in self.rejected:
            record = item.model_dump(mode="json")
            for field in ("item_id", "stage", "reason", "payload"):
                record[field] = self.deid.redact(record[field])
            if self.deid.leaks(record):  # Redaction was not enough; keep only the fact of rejection.
                record.update(item_id="***", reason="withheld: identifying content", payload={})
            records[json.dumps(record, sort_keys=True, ensure_ascii=False)] = record
        return list(records.values())


class VerifySanitizeStage(BasePipelineStage):
    """Last gate before the distilled store: proves the math and removes identities."""

    stage_name = "s5_verify_sanitize"

    def __init__(self, sandbox: Optional[SymPySandboxTool] = None) -> None:
        self._sandbox = sandbox

    def compute_input_hash(self, context: PipelineContext) -> str:
        """Fingerprint the rules; upstream artifacts are tracked by the pipeline itself."""
        return hash_stage_inputs(
            {
                "stage": self.stage_name,
                "gate_version": GATE_VERSION,
                "video_sha256": context.job.video_sha256 if context.job else "",
                "forbidden_terms": sorted(context.settings.forbidden_terms),
                "min_distinct_teacher_sources": context.settings.min_distinct_teacher_sources,
            }
        )

    def load_cached(self, artifact_path: Path) -> VerifiedAssets:
        """Load cached ``VerifiedAssets`` from JSON."""
        return VerifiedAssets.model_validate_json(artifact_path.read_text(encoding="utf-8"))

    def execute(self, context: PipelineContext) -> StageExecutionResult:
        """Verify and sanitize Stage 4 candidates, then write the quarantine file."""
        source = context.artifacts.get("s4_extract_pedagogy")
        if not isinstance(source, ExtractionStageOutput):
            raise RuntimeError("Stage 5 requires the Stage 4 ExtractionStageOutput artifact.")
        job = context.require_job()
        if source.job_id != job.job_id:
            raise RuntimeError("Stage 4 artifact belongs to a different job.")

        deid = Deidentifier(context.settings.forbidden_terms)
        run = _Run(source, deid, MathGate(self._sandbox or get_default_sandbox()))
        claims, verified_citable, theory_citable = run.claims()
        misconceptions = [run.misconception(item, verified_citable, theory_citable) for item in source.misconceptions]
        problems = [run.problem(item, verified_citable, theory_citable) for item in source.problems]
        output = VerifiedAssets(
            job_id=source.job_id,
            source_teacher_id=source.source_teacher_id,
            subject=deid.scrub_names(source.subject),
            claims=claims,
            style_cards=run.keep_clean("style_card", source.style_cards, "card_id"),
            misconceptions=[node for node in misconceptions if node is not None],
            pronunciations=run.keep_clean("pronunciation", source.pronunciations, "latex_pattern"),
            problems=[problem for problem in problems if problem is not None],
        )
        # Last sweep over the exact JSON that will be written (both verified assets and pending review queue).
        for field, kind in _ASSET_KINDS.items():
            kept = []
            for item in getattr(output, field):
                if deid.leaks(item.model_dump(mode="json")):
                    run.reject(kind, "unknown", "identifying content found by the final sweep", item)
                else:
                    kept.append(item)
            setattr(output, field, kept)

        clean_pending_misc: list[MisconceptionNode] = []
        for node in run.pending_misconceptions:
            unverified_node = node.model_copy(update={"sympy_verified": False})
            if deid.leaks(unverified_node.model_dump(mode="json")):
                run.reject("misconception", unverified_node.node_id, "identifying content found by the final sweep", unverified_node)
            else:
                clean_pending_misc.append(unverified_node)

        clean_pending_problems: list[PreVerifiedProblem] = []
        for prob in run.pending_problems:
            unverified_prob = prob.model_copy(update={"verified": False})
            if deid.leaks(unverified_prob.model_dump(mode="json")):
                run.reject("problem", unverified_prob.problem_id, "identifying content found by the final sweep", unverified_prob)
            else:
                clean_pending_problems.append(unverified_prob)

        if deid.leaks(output.subject):
            raise RuntimeError("Subject contains identifying content.")

        pending_queue = PendingTheoryQueue(
            job_id=source.job_id,
            misconceptions=clean_pending_misc,
            problems=clean_pending_problems,
        )
        output.pending_count = pending_queue.total_count
        records = run.quarantine_records()
        output.rejected_count = len(records)
        teachers = {item.source_teacher_id for item in context.state_db.list_jobs()} | {source.source_teacher_id}
        required = context.settings.min_distinct_teacher_sources
        if len(teachers) < required:
            output.warnings.append(f"min_distinct_teacher_sources: {len(teachers)} distinct source(s), need {required}.")
        if not any(term.strip() for term in context.settings.forbidden_terms):
            output.warnings.append("forbidden_terms is empty: teacher and brand names were not removed.")

        quarantine_path = context.settings.quarantine_dir / f"{source.job_id}_rejected.json"
        atomic_write_json(quarantine_path, {"job_id": source.job_id, "rejected": records})
        pending_path = context.settings.review_dir / f"{source.job_id}_pending.json"
        atomic_write_json(pending_path, pending_queue)
        return StageExecutionResult(
            artifact=output,
            artifact_path=context.stage_artifact_path(self.stage_name),
            extra_artifacts=[quarantine_path, pending_path],
        )
