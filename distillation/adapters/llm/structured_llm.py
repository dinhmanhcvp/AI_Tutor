"""Gemini ``generateContent`` over REST (JSON output) and the Stage 3-4 LLM adapter built on it."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

import httpx

from distillation.adapters.llm.base import BaseDistillLLMAdapter, LLMOutputError, ModelT, parse_response
from distillation.state_db import atomic_write_json

RETRY_AFTER_CAP_SEC = 60.0
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


class ProviderError(RuntimeError):
    """External provider failure. Never carries the API key or a response body."""


@dataclass
class ExternalUsage:
    """Calls and tokens of one CLI run, shared by every real adapter."""

    max_calls: int = 500
    calls_per_minute: int = 10
    calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    # Sticky for one video: a stage that swallows the exception must still end up FAILED.
    failure: Optional[ProviderError] = None
    # Monotonic time of the last send per model: the RPM quota is per model, shared by all clients.
    last_send: dict[str, float] = field(default_factory=dict)


class GeminiClient:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str,
        allow_external_upload: bool = False,
        usage: Optional[ExternalUsage] = None,
        timeout_sec: float = 120.0,
        max_retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        if not allow_external_upload:
            raise ProviderError(
                "Dừng: ảnh bảng và lời giảng (có thể chứa tên người) sẽ được gửi ra ngoài tới API của bên thứ ba. "
                "Nếu đồng ý, đặt ALLOW_EXTERNAL_UPLOAD=true."
            )
        api_key, model = api_key.strip(), model.strip()
        if not model:
            raise ProviderError("Chưa khai tên model: đặt LLM_MODEL / VISION_OCR_MODEL.")
        # A key with odd characters would be echoed back by the HTTP library's own error message.
        if not api_key or not api_key.isascii() or not api_key.isprintable():
            raise ProviderError("Khóa API thiếu hoặc có ký tự lạ: đặt LLM_API_KEY / VISION_OCR_API_KEY.")
        url = urlsplit(base_url.strip())
        if url.scheme != "https" and not (url.scheme == "http" and url.hostname in _LOCAL_HOSTS):
            raise ProviderError("GEMINI_BASE_URL phải dùng https.")
        self.model = model
        self.base_url = base_url.strip().rstrip("/")
        self.usage = usage or ExternalUsage()
        self._api_key = api_key
        self._max_retries = max_retries
        self._sleep = sleep
        self._clock = clock
        self._http = httpx.Client(timeout=timeout_sec, transport=transport)

    def identity(
        self,
        prompt: str = "",
        response_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        """Input-hash fingerprint: model, endpoint, prompt, and optional schema. Never the key."""
        material = f"{self.model}|{self.base_url}|{prompt}"
        if response_schema is not None:
            schema_json = json.dumps(
                response_schema,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            material = f"{material}|{schema_json}"
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def fail(self, reason: str) -> ProviderError:
        self.usage.failure = ProviderError(f"Gọi model ngoài thất bại: {reason}")
        return self.usage.failure

    def generate_json(
        self,
        *,
        system: str,
        parts: list[dict[str, Any]],
        response_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        """Return the model's text; anything short of a complete answer raises ``ProviderError``."""
        if self.usage.failure is not None:
            raise self.usage.failure
        generation_config: dict[str, Any] = {
            "temperature": 0,
            "responseMimeType": "application/json",
        }
        if response_schema is not None:
            generation_config["responseSchema"] = response_schema
        response = self._post(
            {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": generation_config,
            }
        )
        try:
            body = response.json()
            meta = body.get("usageMetadata") or {}
            self.usage.prompt_tokens += int(meta.get("promptTokenCount") or 0)
            self.usage.output_tokens += int(meta.get("candidatesTokenCount") or 0) + int(
                meta.get("thoughtsTokenCount") or 0
            )
            candidates = body.get("candidates")
            if not candidates:
                raise self.fail("phản hồi bị chặn hoặc không có kết quả.")
            finish = candidates[0].get("finishReason")
            if finish != "STOP":
                raise self.fail(f"phản hồi không hoàn chỉnh (finishReason={str(finish)[:40]}).")
            text = "".join(
                p.get("text", "") for p in candidates[0]["content"]["parts"] if not p.get("thought")
            )
        except ProviderError:
            raise
        except Exception:
            raise self.fail("phản hồi sai định dạng.") from None
        if not text.strip():
            raise self.fail("phản hồi rỗng.")
        return text

    def _post(self, payload: dict[str, Any]) -> httpx.Response:
        for attempt in range(self._max_retries + 1):
            if self.usage.calls >= self.usage.max_calls:
                raise self.fail(f"đã chạm trần {self.usage.max_calls} lần gọi (MAX_EXTERNAL_CALLS_PER_RUN).")
            interval = 60.0 / max(1, self.usage.calls_per_minute)
            previous = self.usage.last_send.get(self.model)
            if previous is not None:
                wait = interval - (self._clock() - previous)
                if wait > 0:
                    self._sleep(wait)
            self.usage.last_send[self.model] = self._clock()
            self.usage.calls += 1
            delay = float(2**attempt)
            try:
                response = self._http.post(
                    f"{self.base_url}/models/{self.model}:generateContent",
                    headers={"x-goog-api-key": self._api_key},
                    json=payload,
                )
            except httpx.TransportError as exc:
                reason = f"lỗi mạng ({type(exc).__name__})."
            except Exception as exc:
                raise self.fail(f"không gửi được yêu cầu ({type(exc).__name__}).") from None
            else:
                if response.status_code == 200:
                    return response
                reason = f"HTTP {response.status_code}."
                if response.status_code != 429 and response.status_code < 500:
                    raise self.fail(reason)
                try:
                    retry_after = float(response.headers.get("retry-after", ""))
                    if not 0.0 <= retry_after < float("inf"):
                        raise ValueError
                    delay = retry_after
                except ValueError:  # absent, invalid or an HTTP date
                    if response.status_code == 429:
                        delay = RETRY_AFTER_CAP_SEC  # the quota window is one minute
            if attempt < self._max_retries:
                self._sleep(min(delay, RETRY_AFTER_CAP_SEC))
        raise self.fail(f"hết lượt thử lại, {reason}")


class GeminiLLMAdapter(BaseDistillLLMAdapter):
    """``instructions`` go to the system instruction; untrusted ``data`` only to user content.

    With ``cache_dir`` every validated answer is kept on disk, so a job that dies halfway is
    not paid for twice. A reply that fails the schema is asked again up to ``schema_retries`` times.
    """

    provider_name = "gemini"

    def __init__(self, client: GeminiClient, *, cache_dir: Optional[Path] = None, schema_retries: int = 2) -> None:
        self.client = client
        self.model = client.model
        self.cache_dir = cache_dir
        self.schema_retries = max(0, schema_retries)

    def generate_json(self, *, task: str, instructions: str, data: dict[str, Any]) -> str:
        return self.client.generate_json(
            system=instructions, parts=[{"text": json.dumps(data, ensure_ascii=False)}]
        )

    def _cache_key(self, task: str, instructions: str, data: dict[str, Any], response_model: type[ModelT]) -> str:
        material = json.dumps(
            {
                "client": self.client.identity(),
                "task": task,
                "instructions": instructions,
                "data": data,
                "schema": response_model.model_json_schema(),
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def _read_cache(self, path: Path, key: str, task: str, response_model: type[ModelT]) -> Optional[ModelT]:
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(stored, dict) or stored.get("key") != key or not isinstance(stored.get("raw"), str):
                return None
            return parse_response(task, stored["raw"], response_model)
        except (OSError, ValueError, LLMOutputError):  # missing, unreadable, corrupt or stale: ask again
            return None

    def generate(
        self, *, task: str, instructions: str, data: dict[str, Any], response_model: type[ModelT]
    ) -> ModelT:
        path: Optional[Path] = None
        key = ""
        if self.cache_dir is not None:
            key = self._cache_key(task, instructions, data, response_model)
            path = self.cache_dir / f"{key}.json"
            cached = self._read_cache(path, key, task, response_model)
            if cached is not None:
                return cached
        error: Optional[LLMOutputError] = None
        for _ in range(1 + self.schema_retries):
            raw = self.generate_json(task=task, instructions=instructions, data=data)
            try:
                result = parse_response(task, raw, response_model)
            except LLMOutputError as exc:
                error = exc
                continue
            if path is not None:
                try:
                    atomic_write_json(path, {"key": key, "raw": raw})
                except OSError:
                    pass  # a cache that cannot be written only costs a later call
            return result
        assert error is not None
        raise error
