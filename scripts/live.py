"""Mở máy chủ và giao diện bằng một lệnh: python scripts/live.py. Ctrl+C để tắt cả hai."""

import os
import secrets
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.main import ServerSettings  # noqa: E402

NEXT = ROOT / "frontend" / "node_modules" / "next" / "dist" / "bin" / "next"
VOICE = ROOT / "distillation" / "workspace" / "tts" / "venv" / "Scripts" / "python.exe"


def busy(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    settings, env = ServerSettings(), {**os.environ, "PYTHONUTF8": "1"}
    node = shutil.which("node")
    if not node or not NEXT.is_file():
        print("Chưa cài giao diện. Chạy: npm install --prefix frontend")
        return 1
    if busy(8000):
        print("Cổng 8000 đang có chương trình khác dùng. Tắt nó rồi chạy lại.")
        return 1
    token = settings.studio_token
    if not token:
        token = env["STUDIO_TOKEN"] = secrets.token_urlsafe(9)
    voice = settings.tts_provider
    if "tts_provider" not in settings.model_fields_set and VOICE.is_file():
        voice = env["TTS_PROVIDER"] = "vieneu"
        env.setdefault("VIENEU_PYTHON", str(VOICE))

    started: list[subprocess.Popen] = []
    grace_sec = 0
    try:
        if busy(3000):
            print("Cổng 3000 đã mở sẵn: dùng giao diện đang chạy ở đó.")
        else:
            print("Đang dựng giao diện, khoảng nửa phút...")
            if subprocess.run([node, str(NEXT), "build"], cwd=ROOT / "frontend", stdout=subprocess.DEVNULL).returncode:
                print("Dựng giao diện hỏng, xem lỗi ở trên.")
                return 1
            started.append(subprocess.Popen([node, str(NEXT), "start", "-H", "127.0.0.1"], cwd=ROOT / "frontend"))
        server = [sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8000", "--log-level", "warning"]
        started.append(subprocess.Popen(server, cwd=ROOT / "backend", env=env))
        while not busy(8000) or not busy(3000):
            if any(p.poll() is not None for p in started):
                print("Không mở được, xem lỗi ở trên.")
                return 1
            time.sleep(0.3)
        print(
            f"\n  Bàn điều khiển  http://localhost:3000/studio\n  Mã studio       {token}\n"
            f"  Sân khấu (OBS)  http://localhost:3000/stage?layout=16x9\n"
            f"\n  Bình luận: {settings.chat_provider}   AI: {settings.llm_provider}   Giọng: {voice}   (mock là giả)\n"
            "  Ctrl+C để tắt.\n",
            flush=True,
        )
        while all(p.poll() is None for p in started):
            time.sleep(1)
        print("Một phần đã dừng, tắt nốt phần còn lại.")
        return 1
    except KeyboardInterrupt:  # the children got it too: give the server time to write its report
        grace_sec = 10
        return 0
    finally:
        for p in reversed(started):
            try:
                p.wait(timeout=grace_sec)
            except subprocess.TimeoutExpired:
                p.terminate()


if __name__ == "__main__":
    sys.exit(main())
