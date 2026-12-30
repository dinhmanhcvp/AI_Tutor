"""Unit and security tests for SymPySandboxTool (Section 6.1)."""

from __future__ import annotations

import time

import pytest

from app.tools.sympy_sandbox import SymPySandboxTool


@pytest.mark.parametrize(
    ("expr_a", "expr_b", "variable", "expected"),
    [
        ("(x - 2)**2", "x**2 - 4*x + 4", "x", True),
        ("2*x - 1 - (x - 2)**2", "-(x**2 - 6*x + 5)", "x", True),
        ("(x**2 - 4)/(x - 2)", "x + 2", "x", True),
        ("sqrt((x - 3)**2)", "Abs(x - 3)", "x", True),
        ("(2*m)**2 - 2*(m**2 + m - 2)", "2*m**2 - 2*m + 4", "m", True),
        ("x*(x + 2) - 2*(x - 2)", "x**2 + 4", "x", True),
        ("(x + 1)**3", "x**3 + 3*x**2 + 3*x + 1", "x", True),
        ("sin(x)**2 + cos(x)**2", "1", "x", True),
        ("1/(x - 1) + 1/(x + 1)", "2*x/(x**2 - 1)", "x", True),
        ("sqrt(2*x + 1)**2", "2*x + 1", "x", True),
        # Non-equivalent trap comparisons must return False
        ("(x - 2)**2", "x**2 - 4", "x", False),
        ("sqrt((x - 3)**2)", "x - 3", "x", False),
    ],
)
def test_algebraic_equivalence_cases(
    sympy_sandbox: SymPySandboxTool,
    expr_a: str,
    expr_b: str,
    variable: str,
    expected: bool,
) -> None:
    res = sympy_sandbox.verify_math_equivalence(expr_a, expr_b, variable=variable)
    assert res.error is None
    assert res.verified is expected


def test_solve_radical_equation_eliminates_extraneous_root(
    sympy_sandbox: SymPySandboxTool,
) -> None:
    # Trap problem 1: sqrt(2x - 1) = x - 2 -> only x = 5 (x = 1 is extraneous!)
    res = sympy_sandbox.solve_symbolic_equation(
        equation="sqrt(2*x - 1) = x - 2",
        variable="x",
        domain_condition="x >= 2",
    )
    assert res.solved is True
    assert res.error is None
    assert res.solutions == ["5"]


def test_solve_quadratic_with_domain_filter(sympy_sandbox: SymPySandboxTool) -> None:
    # Trap problem 2: 2m^2 - 2m + 4 = 16 under Delta' >= 0 (m <= 2) -> only m = -2 (rejects m = 3)
    res = sympy_sandbox.solve_symbolic_equation(
        equation="2*m**2 - 2*m + 4 = 16",
        variable="m",
        domain_condition="m <= 2",
    )
    assert res.solved is True
    assert res.solutions == ["-2"]


def test_solve_rational_equation_with_excluded_poles(sympy_sandbox: SymPySandboxTool) -> None:
    # Trap problem 3: x/(x - 2) - 2/(x + 2) = 8/(x^2 - 4) -> EmptySet due to x != +-2
    res = sympy_sandbox.solve_symbolic_equation(
        equation="x/(x - 2) - 2/(x + 2) = 8/(x**2 - 4)",
        variable="x",
        domain_condition="And(x != 2, x != -2)",
    )
    assert res.solved is True
    assert res.solutions == []
    assert res.solution_set_str == "EmptySet"


def test_solve_degenerate_radical_identity_interval(sympy_sandbox: SymPySandboxTool) -> None:
    # Trap problem 4: sqrt(x^2 - 6x + 9) = 3 - x -> (-oo, 3]
    res = sympy_sandbox.solve_symbolic_equation(
        equation="sqrt(x**2 - 6*x + 9) = 3 - x",
        variable="x",
    )
    assert res.solved is True
    assert res.solution_set_str == "Interval(-oo, 3)"


@pytest.mark.parametrize(
    "malicious_payload",
    [
        "__import__('os').system('echo pwned')",
        "open('/etc/passwd')",
        "open('C:/Windows/win.ini')",
        "().__class__.__base__.__subclasses__()",
        "x.__class__.__mro__",
        "eval('2 + 2')",
        "exec('import sys')",
        "globals()",
        "locals()",
        "getattr(x, '__dict__')",
        "1 << 1000000000",
    ],
)
def test_sandbox_blocks_rce_and_forbidden_constructs(
    sympy_sandbox: SymPySandboxTool,
    malicious_payload: str,
) -> None:
    res = sympy_sandbox.verify_math_equivalence(malicious_payload, "0")
    assert res.verified is False
    assert res.error is not None
    assert "SANDBOX_BLOCKED" in res.error or "SyntaxError" in res.error


@pytest.mark.parametrize(
    "ram_bomb_expr",
    [
        "10**(10**10)",
        "9**(9**9)",
        "2**1000000",
        "factorial(500000)",
    ],
)
def test_sandbox_blocks_ram_explosion_bombs_under_2s(
    sympy_sandbox: SymPySandboxTool,
    ram_bomb_expr: str,
) -> None:
    t0 = time.perf_counter()
    res = sympy_sandbox.verify_math_equivalence(ram_bomb_expr, "1")
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    assert res.verified is False
    assert res.error is not None
    assert "SANDBOX_BLOCKED" in res.error or "SANDBOX_TIMEOUT" in res.error


def test_sandbox_kills_infinite_loop_within_timeout_and_auto_recovers() -> None:
    # Dedicated instance with 1.2s timeout (< 2.0s SLA) to verify OS process kill + recovery
    dedicated = SymPySandboxTool(timeout_sec=1.2)
    try:
        # Warm up first so timing strictly reflects hang + OS TerminateProcess
        warm = dedicated.verify_math_equivalence("x + x", "2*x")
        assert warm.verified is True

        t0 = time.perf_counter()
        hang_res = dedicated._simulate_hang_for_testing()
        elapsed = time.perf_counter() - t0

        assert hang_res.verified is False
        assert hang_res.error is not None
        assert "SANDBOX_TIMEOUT" in hang_res.error
        assert elapsed < 2.0

        # Next request must automatically respawn a clean worker and succeed
        recovered = dedicated.verify_math_equivalence("(x + 3)**2", "x**2 + 6*x + 9")
        assert recovered.verified is True
        assert recovered.error is None
    finally:
        dedicated.close()
