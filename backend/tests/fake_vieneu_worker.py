"""Speaks the protocol of scripts/vieneu_worker.py without a model. argv: folder for marks, mode.

The text decides what goes wrong; every sentence read is appended to <folder>/read.txt.
"""

import json
import os
import sys
import time
import wave
from pathlib import Path

folder, mode = Path(sys.argv[1]), sys.argv[2]


def say(message):
    sys.stdout.buffer.write(json.dumps(message).encode() + b"\n")
    sys.stdout.buffer.flush()


with open(folder / "starts.txt", "a") as f:
    f.write(f"{os.getpid()}\n")
if mode == "fatal":
    say({"fatal": "chưa tải đủ model"})
    sys.exit()
say({"ready": True, "version": "test"})
for line in sys.stdin.buffer:
    job = json.loads(line)
    text = job["text"]
    with open(folder / "read.txt", "a", encoding="utf-8") as f:
        f.write(text + "\n")
    once = folder / "once"
    if "luôn chết" in text or ("chết một lần" in text and not once.exists()):
        once.touch()
        os._exit(3)
    if "treo một lần" in text and not once.exists():
        once.touch()
        time.sleep(60)
    if "rác" in text:
        sys.stdout.buffer.write(b"\xff\xfe rac\n[1]\n{\"id\": -5, \"ok\": true}\n" + b"x" * 100_000 + b"\n")
    if "chậm" in text:
        while not (folder / "go").exists():
            time.sleep(0.005)
    if "lỗi" in text:
        say({"id": job["id"], "ok": False, "error": "ValueError"})
        continue
    with wave.open(job["path"], "wb") as wav:
        wav.setparams((1, 2, 48000, 0, "NONE", ""))
        wav.writeframes(b"\1\0" * 4800)  # 100 ms
    say({"id": job["id"], "ok": True})
