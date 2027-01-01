"""VieNeu-TTS in its own process, started by `app/adapters/tts/vieneu_adapter.py` with VIENEU_PYTHON.

One JSON object per line, UTF-8. First line out: {"ready": true, "version": ...} or {"fatal": reason}.
Then {"id", "text", "path"} in, {"id", "ok": true} or {"id", "ok": false, "error"} out.
"""

import json
import os
import queue
import sys
import threading
import wave

RATE = 48_000


def main() -> None:
    voice, precision = sys.argv[1], sys.argv[2]
    # Libraries print to stdout: keep the real one for the protocol and point fd 1 at the log.
    out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)

    def reply(**message) -> None:
        out.write(json.dumps(message, ensure_ascii=False).encode("utf-8") + b"\n")

    requests: queue.Queue = queue.Queue()

    def listen() -> None:
        for line in sys.stdin.buffer:
            requests.put(json.loads(line))
        os._exit(0)  # the server closed the pipe or died, even in the middle of a sentence

    threading.Thread(target=listen, daemon=True).start()

    try:
        from importlib.metadata import version

        import numpy as np
        from vieneu import Vieneu
    except ImportError as exc:
        return reply(fatal=f"môi trường VIENEU_PYTHON thiếu gói {exc.name}")
    try:
        engine = Vieneu(backend="onnx", precision=precision)
    except Exception as exc:
        print(repr(exc), file=sys.stderr, flush=True)
        return reply(fatal=f"không nạp được model VieNeu-TTS ({type(exc).__name__}), có thể chưa tải đủ model")
    try:
        engine.get_preset_voice(voice)
    except ValueError:
        return reply(fatal=f"không có giọng {voice!r}")
    engine.infer("Xin chào các em.", voice=voice)  # the first call is slow
    reply(ready=True, version=version("vieneu"))

    while True:
        job = requests.get()
        try:
            audio = np.asarray(engine.infer(job["text"], voice=voice))
            if not audio.size:
                raise ValueError("empty audio")
            with wave.open(job["path"], "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(RATE)
                wav.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
            reply(id=job["id"], ok=True)
        except Exception as exc:
            print(repr(exc), file=sys.stderr, flush=True)
            reply(id=job["id"], ok=False, error=type(exc).__name__)


if __name__ == "__main__":
    main()
