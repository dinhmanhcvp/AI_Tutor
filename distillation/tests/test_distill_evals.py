"""The eval must pass on the real gates and fail when one of them is switched off."""

from __future__ import annotations

from distillation.deidentify import Deidentifier
from distillation.evals import run_distill_evals as evals
from distillation.stages.s5_verify_sanitize import MathGate


def _failed(metrics: dict[str, float]) -> set[str]:
    return {name for name, (_, _, passes) in evals.THRESHOLDS.items() if not passes(metrics[name])}


def test_real_gates_pass(capsys) -> None:
    assert evals.main() == 0, capsys.readouterr().out


def test_without_deidentification_the_leak_metric_fails(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(Deidentifier, "scrub_names", lambda self, value: value)
    monkeypatch.setattr(Deidentifier, "leaks", lambda self, value: set())
    metrics = evals.evaluate(tmp_path)
    assert _failed(metrics) == {"leak_rate"}, metrics
    assert metrics["leak_rate"] >= 0.75, metrics


def test_without_the_sympy_gate_the_accuracy_metric_fails(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(MathGate, "check", lambda self, expression: "")
    metrics = evals.evaluate(tmp_path)
    assert _failed(metrics) == {"math_accuracy"}, metrics
