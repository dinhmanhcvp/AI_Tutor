"""YouTube Live Chat (Data API v3) polling adapter.

A background task polls the chat and fills a bounded queue. Quota exhaustion or the end of the
broadcast stops the task quietly (see ``stopped_reason``); it never takes the stream down.
The API key travels only in the ``X-goog-api-key`` header.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from typing import Any, Optional

import httpx

from app.adapters.chat.base import BaseChatAdapter
from app.core.clock import Clock, RealClock
from app.schemas.comment import ChatPlatform, RawChatComment

_LOGGER = logging.getLogger(__name__)
_BASE_URL = "https://www.googleapis.com/youtube/v3"
_RETRYABLE_403 = ("rateLimitExceeded", "userRateLimitExceeded")
_MIN_INTERVAL_SEC = 1.0
_DEFAULT_INTERVAL_SEC = 5.0
_MAX_BACKOFF_SEC = 60.0
_SEEN_LIMIT = 10_000


class _Stop(Exception):
    pass


class _Retry(Exception):
    pass


class YouTubeChatAdapter(BaseChatAdapter):
    platform: ChatPlatform = "youtube"

    def __init__(
        self,
        api_key: str,
        broadcast_id: str,
        clock: Optional[Clock] = None,
        max_queue: int = 1000,
        timeout_sec: float = 10.0,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        super().__init__()
        api_key, broadcast_id = api_key.strip(), broadcast_id.strip()
        if not api_key or not api_key.isascii() or not api_key.isprintable():
            raise ValueError("YOUTUBE_API_KEY thiếu hoặc có ký tự lạ.")
        if not broadcast_id:
            raise ValueError("Chưa khai YOUTUBE_BROADCAST_ID.")
        self._api_key = api_key
        self._broadcast_id = broadcast_id
        self._clock = clock or RealClock()
        self._timeout_sec = timeout_sec
        self._transport = transport
        self._queue: deque[RawChatComment] = deque(maxlen=max_queue)
        self._seen: set[str] = set()
        self._seen_order: deque[str] = deque()
        self._task: Optional[asyncio.Task[None]] = None
        self.dropped_count = 0
        self.stopped_reason: Optional[str] = None

    async def start(self) -> None:
        if self._task is None or self._task.done():
            self.stopped_reason = None
            self._task = asyncio.create_task(self._run(), name="youtube-chat-poll")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def fetch_new_comments(self, max_items: int = 100) -> list[RawChatComment]:
        return [self._queue.popleft() for _ in range(min(max_items, len(self._queue)))]

    async def _get(self, client: httpx.AsyncClient, path: str, params: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await client.get(f"{_BASE_URL}/{path}", params=params)
        except httpx.HTTPError as exc:
            raise _Retry(type(exc).__name__) from None
        status = response.status_code
        try:
            body = response.json()
        except ValueError:
            body = None
        if status == 200 and isinstance(body, dict):
            return body
        try:
            reason = str(body["error"]["errors"][0]["reason"])[:60]  # type: ignore[index]
        except (KeyError, IndexError, TypeError):
            reason = ""
        label = f"HTTP {status} {reason}".strip()
        if status == 200 or status == 429 or status >= 500 or reason in _RETRYABLE_403:
            raise _Retry(label)
        raise _Stop(label)

    async def _run(self) -> None:
        try:
            async with httpx.AsyncClient(
                headers={"X-goog-api-key": self._api_key},
                timeout=self._timeout_sec,
                transport=self._transport,
            ) as client:
                await self._poll(client)
        except _Stop as exc:
            self.stopped_reason = str(exc)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - chat must never crash the broadcast
            self.stopped_reason = f"unexpected {type(exc).__name__}"
        _LOGGER.warning("YouTube chat polling stopped: %s", self.stopped_reason)

    async def _poll(self, client: httpx.AsyncClient) -> None:
        chat_id: Optional[str] = None
        page_token: Optional[str] = None
        first_page = True  # the first page is the history from before we joined
        backoff = _DEFAULT_INTERVAL_SEC
        while True:
            try:
                if chat_id is None:
                    body = await self._get(
                        client, "videos", {"part": "liveStreamingDetails", "id": self._broadcast_id}
                    )
                    try:
                        chat_id = body["items"][0]["liveStreamingDetails"]["activeLiveChatId"]
                    except (KeyError, IndexError, TypeError):
                        raise _Stop("no active live chat for this broadcast") from None
                params = {"liveChatId": chat_id, "part": "snippet,authorDetails", "maxResults": 2000}
                if page_token:
                    params["pageToken"] = page_token
                body = await self._get(client, "liveChat/messages", params)
            except _Retry as exc:
                _LOGGER.warning("YouTube chat request failed (%s), retrying in %.0fs", exc, backoff)
                await self._clock.sleep(backoff)
                backoff = min(backoff * 2, _MAX_BACKOFF_SEC)
                continue
            backoff = _DEFAULT_INTERVAL_SEC
            for item in body.get("items") or []:
                self._accept(item, keep=not first_page)
            first_page = False
            page_token = body.get("nextPageToken") or page_token
            if body.get("offlineAt"):
                raise _Stop("live chat ended")
            try:
                interval = float(body["pollingIntervalMillis"]) / 1000.0
            except (KeyError, TypeError, ValueError):
                interval = _DEFAULT_INTERVAL_SEC
            await self._clock.sleep(max(_MIN_INTERVAL_SEC, interval))

    def _accept(self, item: Any, keep: bool) -> None:
        try:
            message_id = str(item["id"])
            if message_id in self._seen:
                return
            self._seen.add(message_id)
            self._seen_order.append(message_id)
            if len(self._seen_order) > _SEEN_LIMIT:
                self._seen.discard(self._seen_order.popleft())
            snippet = item["snippet"]
            kind = snippet.get("type")
            if kind == "textMessageEvent":
                text = snippet["textMessageDetails"]["messageText"]
            elif kind == "superChatEvent":
                text = snippet["superChatDetails"].get("userComment")
            else:
                return
            if not keep or not text:
                return
            author = item["authorDetails"]
            comment = RawChatComment(
                comment_id=message_id,
                platform="youtube",
                user_id=author["channelId"],
                author_name=author.get("displayName") or "viewer",
                raw_text=text,
                timestamp_ms=self._clock.now_ms(),  # same time base as the rest of the harness
            )
        except Exception:  # noqa: BLE001 - one odd item must not lose the rest of the page
            _LOGGER.warning("skipped a malformed YouTube chat item")
            return
        if len(self._queue) == self._queue.maxlen:
            self.dropped_count += 1
        self._queue.append(comment)
