"""Cổng chất lượng: chạy song song từng file test, quét placeholder và secret. Exit 0 = PASS."""
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP = {"node_modules", ".next", "__pycache__", "workspace", ".git", ".agy"}
BAD = re.compile(
    r"#\s*TODO|//\s*TODO|NotImplementedError\(\s*\)|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}"
)


def sources() -> list[Path]:
    return [
        p
        for top in ("backend", "distillation", "frontend")
        for p in (ROOT / top).rglob("*")
        if p.suffix in {".py", ".ts", ".tsx"} and not SKIP & set(p.relative_to(ROOT).parts)
    ]


def run(test: Path) -> tuple[Path, int, str]:
    cmd = [sys.executable, "-m", "pytest", str(test), "-q", "-p", "no:cacheprovider", "-o", "faulthandler_timeout=90"]
    try:
        r = subprocess.run(
            cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=180, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        return test, r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired as exc:  # vết ngăn xếp của faulthandler cho biết kẹt ở đâu
        trace = "".join(p.decode("utf-8", "replace") if isinstance(p, bytes) else p or "" for p in (exc.stdout, exc.stderr))
        return test, 1, f"{trace}\nTIMEOUT sau 180 giây"


def main() -> int:
    files = sources()
    failed = False
    for p in files:
        for n, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if BAD.search(line):
                failed = True
                print(f"CẤM {p.relative_to(ROOT)}:{n}: {line.strip()[:100]}")
    tests = [p for p in files if p.name.startswith("test_") and p.suffix == ".py"]
    if not tests:
        print("Không tìm thấy test nào")
        return 1
    # shortcut: tối đa 4 tiến trình vì test sandbox có timeout 2 giây, quá tải CPU sẽ fail giả.
    with ThreadPoolExecutor(4) as pool:
        for test, code, out in pool.map(run, tests):
            print(f"{'PASS' if code == 0 else 'FAIL'} {test.relative_to(ROOT)}: {out.strip().splitlines()[-1]}")
            if code:
                failed = True
                print(out[-2500:])
    print("GATE:", "FAIL" if failed else "PASS")
    return int(failed)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
