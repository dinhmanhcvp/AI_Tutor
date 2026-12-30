"""Isolated subprocess SymPy mathematical verification and equation solving tool."""

from __future__ import annotations

import atexit
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

from app.schemas.tools import CustomCheckResult, SolveResult, VerificationResult

WORKER_SCRIPT = Path(__file__).resolve().parent / "_sympy_worker.py"
STARTUP_TIMEOUT_SEC = 8.0


class SymPySandboxTool:
    """Executes all symbolic math checks in an isolated child OS process with strict timeout.

    Rule #1 Enforcement (Zero LLM Mental Math):
    Every algebraic simplification, equivalence verification, and equation solve must pass
    through this tool. If a worker exceeds `timeout_sec` (default 2.0s), the child OS process
    is immediately killed (`proc.kill()`) and replaced automatically on the next invocation.
    """

    def __init__(self, timeout_sec: float = 2.0) -> None:
        if timeout_sec <= 0:
            raise ValueError("timeout_sec must be positive.")
        self.timeout_sec = timeout_sec
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._out_queue: queue.Queue[Optional[str]] = queue.Queue()
        self._reader_thread: Optional[threading.Thread] = None
        atexit.register(self.close)

    def _spawn_worker(self) -> None:
        """Spawn and warm up an isolated SymPy child process."""
        self._kill_worker_unlocked()
        self._out_queue = queue.Queue()

        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        clean_env = {
            "PATH": os.environ.get("PATH", ""),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "PYTHONIOENCODING": "utf-8",
        }
        # Preserve USERPROFILE/APPDATA on Windows in case user site-packages holds sympy
        for win_key in ("USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP"):
            if win_key in os.environ:
                clean_env[win_key] = os.environ[win_key]

        proc = subprocess.Popen(
            [sys.executable, "-E", "-u", str(WORKER_SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=clean_env,
            creationflags=creationflags,
        )
        self._proc = proc
        out_q = self._out_queue

        def _stdout_reader(pipe: Any, target_q: queue.Queue[Optional[str]]) -> None:
            try:
                for line in pipe:
                    target_q.put(line)
            except Exception:
                pass
            finally:
                target_q.put(None)

        reader = threading.Thread(
            target=_stdout_reader,
            args=(proc.stdout, out_q),
            daemon=True,
            name="sympy-sandbox-reader",
        )
        reader.start()
        self._reader_thread = reader

        # Warmup handshake so cold import time does not eat into per-query 2.0s timeout
        assert proc.stdin is not None
        proc.stdin.write(json.dumps({"action": "ping"}) + "\n")
        proc.stdin.flush()
        try:
            line = out_q.get(timeout=STARTUP_TIMEOUT_SEC)
        except queue.Empty as exc:
            self._kill_worker_unlocked()
            raise RuntimeError("SymPy sandbox worker failed to initialize within startup timeout.") from exc
        if not line:
            self._kill_worker_unlocked()
            raise RuntimeError("SymPy sandbox worker exited unexpectedly during warmup.")

    def _kill_worker_unlocked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except Exception:
                pass
            try:
                if proc.stdout:
                    proc.stdout.close()
            except Exception:
                pass

    def close(self) -> None:
        """Terminate the isolated worker process cleanly."""
        with self._lock:
            self._kill_worker_unlocked()

    def _execute(self, request: dict[str, Any]) -> tuple[dict[str, Any], float]:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._spawn_worker()

            assert self._proc is not None and self._proc.stdin is not None
            start_ns = time.perf_counter_ns()
            try:
                payload = json.dumps(request, ensure_ascii=False)
                self._proc.stdin.write(payload + "\n")
                self._proc.stdin.flush()
                raw_resp = self._out_queue.get(timeout=self.timeout_sec)
            except queue.Empty:
                elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                self._kill_worker_unlocked()
                return (
                    {
                        "verified": False,
                        "solved": False,
                        "error": f"SANDBOX_TIMEOUT: Execution killed after {self.timeout_sec:.2f}s",
                    },
                    elapsed_ms,
                )
            except Exception as exc:
                elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                self._kill_worker_unlocked()
                return (
                    {
                        "verified": False,
                        "solved": False,
                        "error": f"SANDBOX_IO_ERROR: {exc}",
                    },
                    elapsed_ms,
                )

            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            if raw_resp is None:
                self._kill_worker_unlocked()
                return (
                    {
                        "verified": False,
                        "solved": False,
                        "error": "SANDBOX_CRASHED: Worker process terminated unexpectedly.",
                    },
                    elapsed_ms,
                )

            return json.loads(raw_resp), elapsed_ms

    def verify_math_equivalence(
        self,
        expr_a: str,
        expr_b: str,
        variable: str = "x",
    ) -> VerificationResult:
        """Verify symbolic equivalence between expr_a and expr_b in an isolated subprocess."""
        resp, elapsed_ms = self._execute(
            {
                "action": "verify_equivalence",
                "expr_a": expr_a,
                "expr_b": expr_b,
                "variable": variable,
            }
        )
        return VerificationResult(
            verified=bool(resp.get("verified", False)),
            simplified_diff=str(resp.get("simplified_diff", "")),
            error=resp.get("error"),
            elapsed_ms=round(elapsed_ms, 3),
        )

    def solve_symbolic_equation(
        self,
        equation: str,
        variable: str = "x",
        domain_condition: Optional[str] = None,
    ) -> SolveResult:
        """Solve an algebraic equation or inequality filtered by domain_condition."""
        resp, elapsed_ms = self._execute(
            {
                "action": "solve_equation",
                "equation": equation,
                "variable": variable,
                "domain_condition": domain_condition,
            }
        )
        return SolveResult(
            solved=bool(resp.get("solved", False)),
            solutions=[str(s) for s in resp.get("solutions", [])],
            solution_set_str=str(resp.get("solution_set_str", "")),
            domain_str=str(resp.get("domain_str", "Reals")),
            error=resp.get("error"),
            elapsed_ms=round(elapsed_ms, 3),
        )

    def verify_sympy_check(
        self,
        check_expr: str,
        variable: str = "x",
    ) -> CustomCheckResult:
        """Evaluate a pre-verified problem step's `sympy_check` assertion safely."""
        resp, elapsed_ms = self._execute(
            {
                "action": "custom_check",
                "check_expr": check_expr,
                "variable": variable,
            }
        )
        return CustomCheckResult(
            verified=bool(resp.get("verified", False)),
            result_str=str(resp.get("result_str", "")),
            error=resp.get("error"),
            elapsed_ms=round(elapsed_ms, 3),
        )

    def _simulate_hang_for_testing(self) -> VerificationResult:
        """Internal test helper verifying OS process termination on infinite loops."""
        resp, elapsed_ms = self._execute({"action": "_test_hang"})
        return VerificationResult(
            verified=False,
            simplified_diff="",
            error=resp.get("error"),
            elapsed_ms=round(elapsed_ms, 3),
        )


_default_sandbox: Optional[SymPySandboxTool] = None


def get_default_sandbox(timeout_sec: float = 2.0) -> SymPySandboxTool:
    """Return a shared singleton SymPySandboxTool instance."""
    global _default_sandbox
    if _default_sandbox is None:
        _default_sandbox = SymPySandboxTool(timeout_sec=timeout_sec)
    return _default_sandbox


def verify_math_equivalence(
    expr_a: str,
    expr_b: str,
    variable: str = "x",
    timeout_sec: float = 2.0,
) -> VerificationResult:
    """Module-level functional wrapper for verify_math_equivalence."""
    return get_default_sandbox(timeout_sec=timeout_sec).verify_math_equivalence(
        expr_a=expr_a,
        expr_b=expr_b,
        variable=variable,
    )


def solve_symbolic_equation(
    equation: str,
    variable: str = "x",
    domain_condition: Optional[str] = None,
    timeout_sec: float = 2.0,
) -> SolveResult:
    """Module-level functional wrapper for solve_symbolic_equation."""
    return get_default_sandbox(timeout_sec=timeout_sec).solve_symbolic_equation(
        equation=equation,
        variable=variable,
        domain_condition=domain_condition,
    )
