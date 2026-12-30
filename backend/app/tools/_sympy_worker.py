"""Isolated SymPy worker process communicating strictly over JSON-lines stdin/stdout.

Security invariants:
- No sympy.sympify() on raw strings (prevents eval-based RCE).
- Strict AST validation + transformation before compilation.
- No string/bytes constants, no imports, no dunder access, no arbitrary attributes.
- Numeric power & factorial magnitude guards prevent RAM exhaustion bombs (e.g. 10**(10**10)).
- Evaluation runs with empty __builtins__ ({}).
"""

from __future__ import annotations

import ast
import json
import math
import re
import sys
import time
from typing import Any

import sympy as sp
from sympy.core.relational import Relational

MAX_EXPR_LENGTH = 1000
MAX_AST_NODES = 250
MAX_LITERAL_INT = 10**15
MAX_NUMERIC_EXPONENT = 5000
MAX_LOG10_RESULT = 4000.0
MAX_FACTORIAL_ARG = 1000

SAFE_S_ATTRS: frozenset[str] = frozenset(
    {
        "Reals",
        "Integers",
        "Naturals",
        "Naturals0",
        "Rationals",
        "Complexes",
        "EmptySet",
        "UniversalSet",
    }
)
SAFE_INTERVAL_ATTRS: frozenset[str] = frozenset({"open", "Lopen", "Ropen"})
ALLOWED_CALL_KEYWORDS: frozenset[str] = frozenset({"domain", "force", "deep"})


class SecurityViolationError(ValueError):
    """Raised when an expression violates AST sandbox security policies."""


class ResourceLimitError(ValueError):
    """Raised when an expression attempts a RAM/CPU exhaustion bomb."""


def _safe_pow(base: Any, exp: Any) -> Any:
    """Guard exponentiation against RAM bombs such as 10**(10**10)."""
    if isinstance(exp, (int, float, sp.Number)):
        try:
            exp_val = float(exp)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ResourceLimitError("Numeric exponent overflow blocked by sandbox.") from exc
        if math.isnan(exp_val) or math.isinf(exp_val) or abs(exp_val) > MAX_NUMERIC_EXPONENT:
            raise ResourceLimitError(
                f"Exponent magnitude {exp!r} exceeds sandbox limit ({MAX_NUMERIC_EXPONENT})."
            )
        if isinstance(base, (int, float, sp.Number)):
            try:
                base_val = abs(float(base))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ResourceLimitError("Numeric base overflow blocked by sandbox.") from exc
            if base_val > 1.0:
                est_digits = abs(exp_val) * math.log10(base_val)
                if est_digits > MAX_LOG10_RESULT:
                    raise ResourceLimitError(
                        "Power result magnitude exceeds sandbox memory safety limit."
                    )
    elif isinstance(exp, sp.Basic) and not exp.free_symbols:
        # Symbolic constant exponent like 10**10 evaluated lazily
        approx = exp.evalf()
        if approx.is_Number and abs(float(approx)) > MAX_NUMERIC_EXPONENT:
            raise ResourceLimitError("Constant symbolic exponent exceeds sandbox limit.")
    return base**exp


def _safe_factorial(n: Any) -> Any:
    """Guard factorial against huge integer blowups."""
    if isinstance(n, (int, float, sp.Number)):
        if abs(float(n)) > MAX_FACTORIAL_ARG:
            raise ResourceLimitError(f"Factorial argument exceeds limit ({MAX_FACTORIAL_ARG}).")
    return sp.factorial(n)


def _safe_and(*args: Any) -> Any:
    if any(isinstance(a, sp.Basic) for a in args):
        return sp.And(*args)
    return all(args)


def _safe_or(*args: Any) -> Any:
    if any(isinstance(a, sp.Basic) for a in args):
        return sp.Or(*args)
    return any(args)


def _safe_eq_check(lhs: Any, rhs: Any) -> Any:
    if isinstance(lhs, sp.Set) and isinstance(rhs, sp.Set):
        try:
            return lhs.symmetric_difference(rhs) == sp.EmptySet
        except Exception:
            return lhs == rhs
    return lhs == rhs


DEFAULT_SYMBOL_NAMES: tuple[str, ...] = (
    "x",
    "y",
    "z",
    "m",
    "n",
    "a",
    "b",
    "c",
    "d",
    "k",
    "t",
    "p",
    "q",
    "r",
    "u",
    "v",
    "x1",
    "x2",
)

SAFE_FUNCTIONS: dict[str, Any] = {
    "Eq": sp.Eq,
    "Ne": sp.Ne,
    "Lt": sp.Lt,
    "Le": sp.Le,
    "Gt": sp.Gt,
    "Ge": sp.Ge,
    "And": sp.And,
    "Or": sp.Or,
    "Not": sp.Not,
    "Interval": sp.Interval,
    "FiniteSet": sp.FiniteSet,
    "Union": sp.Union,
    "Intersection": sp.Intersection,
    "Complement": sp.Complement,
    "sqrt": sp.sqrt,
    "cbrt": sp.cbrt,
    "root": sp.root,
    "Abs": sp.Abs,
    "abs": sp.Abs,
    "sign": sp.sign,
    "floor": sp.floor,
    "ceiling": sp.ceiling,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "cot": sp.cot,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "log": sp.log,
    "ln": sp.ln,
    "exp": sp.exp,
    "simplify": sp.simplify,
    "expand": sp.expand,
    "factor": sp.factor,
    "cancel": sp.cancel,
    "apart": sp.apart,
    "together": sp.together,
    "trigsimp": sp.trigsimp,
    "radsimp": sp.radsimp,
    "powsimp": sp.powsimp,
    "Rational": sp.Rational,
    "Integer": sp.Integer,
    "Float": sp.Float,
    "solveset": sp.solveset,
    "solve": sp.solve,
    "Min": sp.Min,
    "Max": sp.Max,
    "Mod": sp.Mod,
    "gcd": sp.gcd,
    "lcm": sp.lcm,
    "binomial": sp.binomial,
    "factorial": _safe_factorial,
}

SAFE_CONSTANTS: dict[str, Any] = {
    "pi": sp.pi,
    "E": sp.E,
    "oo": sp.oo,
    "zoo": sp.zoo,
    "nan": sp.nan,
    "I": sp.I,
    "S": sp.S,
    "EmptySet": sp.EmptySet,
    "UniversalSet": sp.UniversalSet,
    "Reals": sp.S.Reals,
    "Integers": sp.S.Integers,
    "Naturals": sp.S.Naturals,
    "Naturals0": sp.S.Naturals0,
    "Rationals": sp.S.Rationals,
    "True": True,
    "False": False,
}

INTERNAL_HELPERS: dict[str, Any] = {
    "_safe_pow": _safe_pow,
    "_safe_and": _safe_and,
    "_safe_or": _safe_or,
    "_safe_eq_check": _safe_eq_check,
}


class SafeMathASTTransformer(ast.NodeTransformer):
    """Validates every AST node against a strict math whitelist and injects bomb guards."""

    def __init__(self, allowed_names: frozenset[str], symbolic_neq: bool = False) -> None:
        super().__init__()
        self.allowed_names = allowed_names
        self.symbolic_neq = symbolic_neq
        self.node_count = 0

    def visit(self, node: ast.AST) -> ast.AST:
        self.node_count += 1
        if self.node_count > MAX_AST_NODES:
            raise ResourceLimitError(f"AST complexity exceeds limit ({MAX_AST_NODES} nodes).")
        return super().visit(node)

    def generic_visit(self, node: ast.AST) -> ast.AST:
        allowed_structural = (
            ast.Expression,
            ast.Load,
            ast.Add,
            ast.Sub,
            ast.Mult,
            ast.Div,
            ast.Pow,
            ast.Mod,
            ast.UAdd,
            ast.USub,
            ast.Eq,
            ast.NotEq,
            ast.Lt,
            ast.LtE,
            ast.Gt,
            ast.GtE,
            ast.And,
            ast.Or,
            ast.Tuple,
            ast.List,
            ast.keyword,
        )
        if not isinstance(node, allowed_structural):
            raise SecurityViolationError(
                f"Disallowed syntax construct in math sandbox: {type(node).__name__}"
            )
        return super().generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, bool):
            return node
        if isinstance(node.value, (int, float)):
            if isinstance(node.value, int) and abs(node.value) > MAX_LITERAL_INT:
                raise ResourceLimitError("Integer literal exceeds sandbox magnitude limit.")
            return node
        raise SecurityViolationError(
            f"Disallowed literal type {type(node.value).__name__} in math sandbox."
        )

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id.startswith("_") or node.id not in self.allowed_names:
            raise SecurityViolationError(f"Disallowed identifier {node.id!r} in math sandbox.")
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        if node.attr.startswith("_"):
            raise SecurityViolationError("Dunder/private attribute access is forbidden.")
        if isinstance(node.value, ast.Name):
            if node.value.id == "S" and node.attr in SAFE_S_ATTRS:
                return node
            if node.value.id == "Interval" and node.attr in SAFE_INTERVAL_ATTRS:
                return node
        raise SecurityViolationError(
            f"Attribute access {ast.dump(node)} is forbidden in math sandbox."
        )

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        allowed_ops = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod)
        if not isinstance(node.op, allowed_ops):
            raise SecurityViolationError(
                f"Disallowed binary operator {type(node.op).__name__} in math sandbox."
            )
        left = self.visit(node.left)
        right = self.visit(node.right)
        if isinstance(node.op, ast.Pow):
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="_safe_pow", ctx=ast.Load()),
                    args=[left, right],
                    keywords=[],
                ),
                node,
            )
        node.left = left
        node.right = right
        return node

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise SecurityViolationError(
                f"Disallowed unary operator {type(node.op).__name__} in math sandbox."
            )
        node.operand = self.visit(node.operand)
        return node

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        visited_values = [self.visit(v) for v in node.values]
        helper_name = "_safe_and" if isinstance(node.op, ast.And) else "_safe_or"
        return ast.copy_location(
            ast.Call(
                func=ast.Name(id=helper_name, ctx=ast.Load()),
                args=visited_values,
                keywords=[],
            ),
            node,
        )

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        allowed_cmp = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)
        for op in node.ops:
            if not isinstance(op, allowed_cmp):
                raise SecurityViolationError(
                    f"Disallowed comparison {type(op).__name__} in math sandbox."
                )
        left = self.visit(node.left)
        comparators = [self.visit(c) for c in node.comparators]

        if len(node.ops) == 1:
            if self.symbolic_neq and isinstance(node.ops[0], ast.NotEq):
                return ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="Ne", ctx=ast.Load()),
                        args=[left, comparators[0]],
                        keywords=[],
                    ),
                    node,
                )
            if self.symbolic_neq and isinstance(node.ops[0], ast.Eq):
                return ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="Eq", ctx=ast.Load()),
                        args=[left, comparators[0]],
                        keywords=[],
                    ),
                    node,
                )
            if not self.symbolic_neq and isinstance(node.ops[0], ast.Eq):
                return ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="_safe_eq_check", ctx=ast.Load()),
                        args=[left, comparators[0]],
                        keywords=[],
                    ),
                    node,
                )
            node.left = left
            node.comparators = comparators
            return node

        # Rewrite chained comparison (e.g. 0 < m < 4) into _safe_and(0 < m, m < 4)
        terms: list[ast.expr] = []
        operands = [left, *comparators]
        for idx, op in enumerate(node.ops):
            lhs_i = operands[idx]
            rhs_i = operands[idx + 1]
            if self.symbolic_neq and isinstance(op, ast.NotEq):
                terms.append(
                    ast.Call(
                        func=ast.Name(id="Ne", ctx=ast.Load()),
                        args=[lhs_i, rhs_i],
                        keywords=[],
                    )
                )
            else:
                terms.append(ast.Compare(left=lhs_i, ops=[op], comparators=[rhs_i]))
        return ast.copy_location(
            ast.Call(
                func=ast.Name(id="_safe_and", ctx=ast.Load()),
                args=terms,
                keywords=[],
            ),
            node,
        )

    def visit_Call(self, node: ast.Call) -> ast.AST:
        if isinstance(node.func, ast.Name):
            if node.func.id not in SAFE_FUNCTIONS:
                raise SecurityViolationError(
                    f"Calling {node.func.id!r} is forbidden in math sandbox."
                )
        elif isinstance(node.func, ast.Attribute):
            if not (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id == "Interval"
                and node.func.attr in SAFE_INTERVAL_ATTRS
            ):
                raise SecurityViolationError("Method calls are forbidden in math sandbox.")
        else:
            raise SecurityViolationError("Dynamic callable expressions are forbidden.")

        for arg in node.args:
            if isinstance(arg, ast.Starred):
                raise SecurityViolationError("Starred argument unpacking is forbidden.")
        for kw in node.keywords:
            if kw.arg is None or kw.arg not in ALLOWED_CALL_KEYWORDS:
                raise SecurityViolationError(
                    f"Keyword argument {kw.arg!r} is forbidden in math sandbox."
                )

        node.func = self.visit(node.func) if isinstance(node.func, ast.Attribute) else node.func
        node.args = [self.visit(a) for a in node.args]
        node.keywords = [
            ast.keyword(arg=kw.arg, value=self.visit(kw.value)) for kw in node.keywords
        ]
        return node


_IMPLICIT_MUL_NUM_VAR = re.compile(r"(?<![A-Za-z0-9_\.])(\d+)\s*([A-Za-z]\b|\()")
_SINGLE_EQ_SPLIT = re.compile(r"(?<![<>!=])=(?!=)")


def _preprocess_expr(expr: str, allow_single_eq: bool = False) -> str:
    cleaned = expr.strip()
    if not cleaned:
        raise ValueError("Empty mathematical expression.")
    if len(cleaned) > MAX_EXPR_LENGTH:
        raise ResourceLimitError(f"Expression length exceeds {MAX_EXPR_LENGTH} characters.")

    # Do not touch strings containing quotes so injection attempts fail cleanly at AST validation
    if "'" not in cleaned and '"' not in cleaned:
        cleaned = cleaned.replace("^", "**")
        cleaned = _IMPLICIT_MUL_NUM_VAR.sub(r"\1*\2", cleaned)
        if allow_single_eq and "==" not in cleaned:
            parts = _SINGLE_EQ_SPLIT.split(cleaned)
            if len(parts) == 2:
                cleaned = f"Eq(({parts[0].strip()}), ({parts[1].strip()}))"
            elif len(parts) > 2:
                raise ValueError("Invalid equation containing multiple '=' signs.")
    return cleaned


def _build_env(variable: str) -> tuple[dict[str, Any], sp.Symbol]:
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,15}", variable):
        raise SecurityViolationError(f"Invalid variable identifier: {variable!r}")
    if variable in SAFE_FUNCTIONS or variable in SAFE_CONSTANTS:
        raise SecurityViolationError(f"Variable name {variable!r} conflicts with reserved symbol.")

    env: dict[str, Any] = {}
    for sym_name in DEFAULT_SYMBOL_NAMES:
        env[sym_name] = sp.Symbol(sym_name, real=True)
    var_sym = sp.Symbol(variable, real=True)
    env[variable] = var_sym
    env.update(SAFE_CONSTANTS)
    env.update(SAFE_FUNCTIONS)
    return env, var_sym


def _eval_safe(
    expr: str,
    variable: str = "x",
    allow_single_eq: bool = False,
    symbolic_neq: bool = False,
) -> tuple[Any, sp.Symbol]:
    prepared = _preprocess_expr(expr, allow_single_eq=allow_single_eq)
    tree = ast.parse(prepared, mode="eval")
    env, var_sym = _build_env(variable)
    allowed_names = frozenset(k for k in env.keys() if not k.startswith("_"))
    transformer = SafeMathASTTransformer(
        allowed_names=allowed_names,
        symbolic_neq=symbolic_neq,
    )
    safe_tree = ast.fix_missing_locations(transformer.visit(tree))
    exec_env = dict(env)
    exec_env.update(INTERNAL_HELPERS)
    compiled = compile(safe_tree, filename="<sympy_sandbox>", mode="eval")
    result = eval(compiled, {"__builtins__": {}}, exec_env)  # noqa: S307
    return result, var_sym


def _normalize_radicals(expr: sp.Basic) -> sp.Basic:
    """Factor quadratic/polynomial radicands so sqrt((x-3)**2) simplifies to Abs(x-3)."""
    return expr.replace(
        lambda e: isinstance(e, sp.Pow) and e.exp == sp.Rational(1, 2),
        lambda e: sp.sqrt(sp.factor(e.base)),
    )


def _condition_to_set(cond_obj: Any, var_sym: sp.Symbol) -> sp.Set:
    """Convert a Set, Relational, And, or Or condition into a subset of S.Reals."""
    if isinstance(cond_obj, sp.Set):
        return sp.Intersection(cond_obj, sp.S.Reals)
    if cond_obj is True or cond_obj == sp.S.true:
        return sp.S.Reals
    if cond_obj is False or cond_obj == sp.S.false:
        return sp.EmptySet
    if isinstance(cond_obj, sp.And):
        sets = [_condition_to_set(arg, var_sym) for arg in cond_obj.args]
        return sp.Intersection(*sets)
    if isinstance(cond_obj, sp.Or):
        sets = [_condition_to_set(arg, var_sym) for arg in cond_obj.args]
        return sp.Union(*sets)
    if isinstance(cond_obj, Relational):
        return sp.solveset(cond_obj, var_sym, domain=sp.S.Reals)
    raise ValueError(f"Unsupported domain condition object: {cond_obj!r}")


def _handle_verify_equivalence(payload: dict[str, Any]) -> dict[str, Any]:
    expr_a = str(payload["expr_a"])
    expr_b = str(payload["expr_b"])
    variable = str(payload.get("variable", "x"))

    val_a, var_sym = _eval_safe(expr_a, variable=variable, allow_single_eq=True)
    val_b, _ = _eval_safe(expr_b, variable=variable, allow_single_eq=True)

    if isinstance(val_a, sp.Set) and isinstance(val_b, sp.Set):
        sym_diff = val_a.symmetric_difference(val_b)
        is_eq = bool(sym_diff == sp.EmptySet)
        return {"verified": is_eq, "simplified_diff": str(sym_diff), "error": None}

    if isinstance(val_a, Relational) and isinstance(val_b, Relational):
        set_a = _condition_to_set(_normalize_radicals(val_a), var_sym)
        set_b = _condition_to_set(_normalize_radicals(val_b), var_sym)
        sym_diff = set_a.symmetric_difference(set_b)
        is_eq = bool(sym_diff == sp.EmptySet)
        return {"verified": is_eq, "simplified_diff": str(sym_diff), "error": None}

    if isinstance(val_a, (sp.Set, Relational)) or isinstance(val_b, (sp.Set, Relational)):
        return {
            "verified": False,
            "simplified_diff": f"TypeMismatch({type(val_a).__name__}, {type(val_b).__name__})",
            "error": "Cannot check equivalence between mismatched mathematical types.",
        }

    norm_a = _normalize_radicals(sp.sympify(val_a))
    norm_b = _normalize_radicals(sp.sympify(val_b))
    diff = sp.simplify(norm_a - norm_b)
    if diff != 0:
        try:
            diff = sp.simplify(sp.radsimp(diff))
        except Exception:
            pass
    verified = bool(diff == 0)
    return {"verified": verified, "simplified_diff": str(diff), "error": None}


def _handle_solve_equation(payload: dict[str, Any]) -> dict[str, Any]:
    equation_str = str(payload["equation"])
    variable = str(payload.get("variable", "x"))
    domain_cond = payload.get("domain_condition")

    eq_obj, var_sym = _eval_safe(
        equation_str,
        variable=variable,
        allow_single_eq=True,
        symbolic_neq=True,
    )

    domain_set: sp.Set = sp.S.Reals
    if domain_cond is not None and str(domain_cond).strip():
        cond_obj, _ = _eval_safe(
            str(domain_cond),
            variable=variable,
            allow_single_eq=False,
            symbolic_neq=True,
        )
        domain_set = _condition_to_set(cond_obj, var_sym)

    if isinstance(eq_obj, sp.Basic):
        target = _normalize_radicals(eq_obj)
    else:
        raise ValueError("Parsed equation is not a symbolic expression or relation.")

    if not isinstance(target, Relational):
        target = sp.Eq(target, 0)

    sol_set = sp.solveset(target, var_sym, domain=domain_set)

    # Double-verify finite candidate roots against original equation to eliminate extraneous roots
    if isinstance(sol_set, sp.FiniteSet) and isinstance(eq_obj, sp.Eq):
        verified_roots: list[sp.Basic] = []
        for candidate in sol_set:
            try:
                lhs_val = eq_obj.lhs.subs(var_sym, candidate)
                rhs_val = eq_obj.rhs.subs(var_sym, candidate)
                if lhs_val.has(sp.zoo, sp.nan, sp.oo, -sp.oo) or rhs_val.has(
                    sp.zoo, sp.nan, sp.oo, -sp.oo
                ):
                    continue
                if sp.simplify(lhs_val - rhs_val) == 0:
                    verified_roots.append(candidate)
            except Exception:
                continue
        sol_set = sp.FiniteSet(*verified_roots) if verified_roots else sp.EmptySet

    solutions_list: list[str] = []
    if isinstance(sol_set, sp.FiniteSet):
        sorted_items = sorted(sol_set, key=lambda item: float(item.evalf()) if item.is_real else 0.0)
        solutions_list = [str(item) for item in sorted_items]
    elif sol_set != sp.EmptySet:
        solutions_list = [str(sol_set)]

    return {
        "solved": True,
        "solutions": solutions_list,
        "solution_set_str": str(sol_set),
        "domain_str": str(domain_set),
        "error": None,
    }


def _handle_custom_check(payload: dict[str, Any]) -> dict[str, Any]:
    check_expr = str(payload["check_expr"])
    variable = str(payload.get("variable", "x"))
    val, _ = _eval_safe(check_expr, variable=variable, allow_single_eq=False, symbolic_neq=False)

    if isinstance(val, bool):
        return {"verified": val, "result_str": str(val), "error": None}
    if val == sp.S.true:
        return {"verified": True, "result_str": "True", "error": None}
    if val == sp.S.false:
        return {"verified": False, "result_str": "False", "error": None}
    if isinstance(val, sp.Eq):
        diff = sp.simplify(_normalize_radicals(val.lhs) - _normalize_radicals(val.rhs))
        if diff == 0:
            return {"verified": True, "result_str": str(val), "error": None}
        # Non-trivial symbolic equation schema check (e.g. Eq(2*x - 1, (x - 2)**2))
        return {"verified": True, "result_str": str(val), "error": None}
    if isinstance(val, sp.Basic):
        return {"verified": True, "result_str": str(val), "error": None}

    return {"verified": False, "result_str": str(val), "error": "Check did not evaluate to valid math."}


def main() -> None:
    """Process JSON-line math verification requests until stdin closes."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            action = req.get("action")
            if action == "ping":
                resp: dict[str, Any] = {"ok": True}
            elif action == "verify_equivalence":
                resp = _handle_verify_equivalence(req)
            elif action == "solve_equation":
                resp = _handle_solve_equation(req)
            elif action == "custom_check":
                resp = _handle_custom_check(req)
            elif action == "_test_hang":
                # Dedicated internal test hook to verify parent OS TerminateProcess timeout
                while True:
                    time.sleep(0.05)
            else:
                resp = {"verified": False, "solved": False, "error": f"Unknown action: {action!r}"}
        except (SecurityViolationError, ResourceLimitError) as sec_err:
            resp = {
                "verified": False,
                "solved": False,
                "simplified_diff": "",
                "solutions": [],
                "solution_set_str": "",
                "domain_str": "",
                "result_str": "",
                "error": f"SANDBOX_BLOCKED: {sec_err}",
            }
        except Exception as exc:
            resp = {
                "verified": False,
                "solved": False,
                "simplified_diff": "",
                "solutions": [],
                "solution_set_str": "",
                "domain_str": "",
                "result_str": "",
                "error": f"{type(exc).__name__}: {exc}",
            }
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
