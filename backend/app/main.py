"""FastAPI server: /ws/stage, /ws/studio, /media/tts and the /check mini-diagnostic.

Run from backend/: `uvicorn app.main:app` (uvicorn listens on 127.0.0.1 unless told otherwise).
"""

from __future__ import annotations

import asyncio
import hmac
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Optional
from urllib.parse import quote, urlsplit

import cv2
import numpy as np
from fastapi import FastAPI, Header, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from app.adapters.factory import create_tts_adapter
from app.adapters.stage.websocket_stage import Role, WebSocketStage, WSClient
from app.adapters.tts.vieneu_adapter import close_engines
from app.config import AppSettings
from app.core.clock import RealClock
from app.core.diagnostic import DiagnosticUnavailable, get_questions, grade, public_view
from app.core.session_manager import SessionError, SessionManager, load_problems
from app.schemas.problem import DiagnosticQuestion, OptionKey
from app.schemas.ws_events import OperatorCommandPayload

logger = logging.getLogger(__name__)

MAX_MESSAGE_CHARS = 8192
CLOSE_TIMEOUT_SEC = 2.0
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class ServerSettings(AppSettings):
    allowed_origins: str = ""  # ALLOWED_ORIGINS: comma-separated, on top of localhost
    public_web_url: str = "http://localhost:3000"  # PUBLIC_WEB_URL: what viewers' phones open from the QR code


class ClientMessage(BaseModel):
    event: str
    session_id: Optional[str] = None
    payload: dict[str, Any] = Field(default_factory=dict)


class CheckAnswers(BaseModel):
    answers: dict[str, OptionKey]


def origin_allowed(origin: Optional[str], allowed: set[str]) -> bool:
    if not origin:
        return False
    if origin.rstrip("/") in allowed:
        return True
    try:
        parts = urlsplit(origin)
        return parts.scheme in ("http", "https") and parts.hostname in LOCAL_HOSTS
    except ValueError:
        return False


def qr_png(text: str) -> bytes:
    """Black on white with the 4-module quiet zone scanners need."""
    modules = cv2.QRCodeEncoder.create().encode(text)
    # OpenCV may draw its own border; crop to the code so ours is exact.
    rows, cols = np.where(modules == 0)
    modules = modules[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    image = np.kron(np.pad(modules, 4, constant_values=255), np.ones((12, 12), np.uint8))
    return cv2.imencode(".png", image)[1].tobytes()


async def _receive(ws: WebSocket) -> ClientMessage:
    """Raises ValueError (reason safe to send back) for anything that is not a valid message."""
    raw = await ws.receive()
    if raw["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(raw.get("code") or 1000)
    text = raw.get("text")
    if text is None:
        raise ValueError("Chỉ nhận tin nhắn văn bản.")
    if len(text) > MAX_MESSAGE_CHARS:
        raise ValueError("Tin nhắn quá lớn.")
    try:
        return ClientMessage.model_validate_json(text)
    except ValidationError:
        raise ValueError("Tin nhắn không hợp lệ.") from None


async def _authenticate(ws: WebSocket, token: str, timeout_sec: float) -> bool:
    try:
        message = await asyncio.wait_for(_receive(ws), timeout_sec)
    except (ValueError, asyncio.TimeoutError):
        return False
    given = message.payload.get("token")
    return (
        message.event == "AUTH"
        and isinstance(given, str)
        and hmac.compare_digest(given.encode("utf-8", "replace"), token.encode("utf-8"))
    )


def create_app(
    settings: Optional[ServerSettings] = None,
    *,
    stage: Optional[WebSocketStage] = None,
    manager: Optional[SessionManager] = None,
    auth_timeout_sec: float = 5.0,
) -> FastAPI:
    settings = settings or ServerSettings()
    clock = RealClock()
    hub = stage or WebSocketStage(clock)
    sessions = manager or SessionManager(settings, hub, clock)
    allowed = {o.strip().rstrip("/") for o in settings.allowed_origins.split(",") if o.strip()}
    studio_token = settings.studio_token.strip()
    media_dir = Path(settings.media_tts_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        media_dir.mkdir(parents=True, exist_ok=True)
        if settings.tts_provider == "vieneu":  # load the model now, so the first START waits less
            try:
                create_tts_adapter(settings)
            except RuntimeError as exc:
                logger.warning("%s", exc)
        try:
            yield
            await sessions.stop()
        finally:
            await asyncio.to_thread(close_engines)

    app = FastAPI(title="AI Livestream Tutor", lifespan=lifespan)
    app.mount("/media/tts", StaticFiles(directory=media_dir, check_dir=False), name="tts")

    async def handle(client: WSClient, message: ClientMessage) -> None:
        if client.role == "stage" and message.event == "BLOCK_PLAYBACK_FINISHED":
            hub.acknowledge(client, message.payload.get("block_id"), message.session_id)
        elif client.role == "studio" and message.event == "OPERATOR_COMMAND":
            request_id = message.payload.get("request_id")
            reason = None
            try:
                await sessions.command(OperatorCommandPayload.model_validate(message.payload))
            except ValidationError:
                reason = "Lệnh không hợp lệ."
            except SessionError as exc:
                reason = str(exc)
            except Exception:
                logger.exception("operator command failed")
                reason = "Lỗi nội bộ."
            if isinstance(request_id, str) and 0 < len(request_id) <= 64:
                result = {"request_id": request_id, "ok": reason is None}
                hub.send(client, "COMMAND_RESULT", result if reason is None else {**result, "reason": reason})
            elif reason is not None:
                hub.send_error(client, reason)
        else:
            raise ValueError("Sự kiện không được hỗ trợ ở đây.")

    async def receive_loop(ws: WebSocket, client: WSClient) -> None:
        while True:
            try:
                await handle(client, await _receive(ws))
            except WebSocketDisconnect:
                return
            except ValueError as exc:
                hub.send_error(client, str(exc))
            except Exception:
                logger.exception("ws %s message failed", client.role)
                hub.send_error(client, "Lỗi nội bộ.")

    async def serve(ws: WebSocket, role: Role) -> None:
        client = hub.connect(ws, role)
        if role == "studio":  # queued behind the state replay, before anything new can happen
            try:
                hub.send(client, "STUDIO_SNAPSHOT", sessions.snapshot())
            except Exception:
                logger.exception("studio snapshot failed")
        receiver = asyncio.create_task(receive_loop(ws, client))
        try:
            await asyncio.wait({receiver, client.sender}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            hub.disconnect(client)
            receiver.cancel()
            await asyncio.wait({receiver, client.sender})
            try:
                await asyncio.wait_for(ws.close(1013), CLOSE_TIMEOUT_SEC)
            except Exception:  # already closed by the other side, or stuck
                logger.debug("ws close failed", exc_info=True)

    @app.websocket("/ws/stage")
    async def ws_stage(ws: WebSocket) -> None:
        if not origin_allowed(ws.headers.get("origin"), allowed):
            await ws.close(1008)
            return
        await ws.accept()
        await serve(ws, "stage")

    @app.websocket("/ws/studio")
    async def ws_studio(ws: WebSocket) -> None:
        if not studio_token or not origin_allowed(ws.headers.get("origin"), allowed):
            await ws.close(1008)
            return
        await ws.accept()
        try:
            authenticated = await _authenticate(ws, studio_token, auth_timeout_sec)
        except WebSocketDisconnect:
            return
        if not authenticated:
            await ws.close(1008)
            return
        await serve(ws, "studio")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "session_running": sessions.running}

    def questions_or_404(problem_id: str) -> list[DiagnosticQuestion]:
        try:
            return get_questions(load_problems(settings), problem_id)
        except DiagnosticUnavailable as exc:
            raise HTTPException(404, str(exc)) from None

    @app.get("/api/problems")
    def get_problems(
        authorization: Optional[str] = Header(None), origin: Optional[str] = Header(None)
    ) -> dict[str, Any]:
        if origin is not None and not origin_allowed(origin, allowed):
            raise HTTPException(403, "Nguồn không được phép.")
        scheme, _, given = (authorization or "").partition(" ")
        # Header bytes arrive decoded as latin-1.
        if not studio_token or scheme != "Bearer" or not hmac.compare_digest(
            given.encode("latin-1", "replace"), studio_token.encode("utf-8")
        ):
            raise HTTPException(401, "Sai mã studio.")
        try:
            problems = load_problems(settings)
        except (OSError, ValueError):
            logger.exception("problem bank unreadable")
            raise HTTPException(503, "Không đọc được ngân hàng đề.") from None
        keys = {"problem_id", "statement_latex", "subject", "verified"}
        return {"problems": [p.model_dump(include=keys) for p in problems], "stream_mode": settings.stream_mode}

    @app.get("/api/c/{number}")
    def short_check_link(number: int) -> RedirectResponse:
        """The link viewers can type: `number` is the position in the bank, from 1."""
        problems = load_problems(settings)
        if not 0 < number <= len(problems):
            raise HTTPException(404, "Không có đề này.")
        return RedirectResponse(f"/check?problem_id={quote(problems[number - 1].problem_id, safe='')}")

    @app.get("/api/check/{problem_id}")
    def get_check(problem_id: str) -> dict[str, Any]:
        return {"problem_id": problem_id, "questions": [public_view(q) for q in questions_or_404(problem_id)]}

    @app.get("/api/qr/{problem_id}.png")
    def get_qr(problem_id: str) -> Response:
        questions_or_404(problem_id)  # never send viewers to a page that does not exist
        url = f"{settings.public_web_url.rstrip('/')}/check?problem_id={quote(problem_id, safe='')}"
        return Response(qr_png(url), media_type="image/png")

    @app.post("/api/check/{problem_id}")
    def post_check(problem_id: str, body: CheckAnswers) -> dict[str, Any]:
        questions = questions_or_404(problem_id)  # outside the try: a broken bank must not echo its content
        try:
            return {"problem_id": problem_id, **grade(questions, body.answers)}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    return app


app = create_app()
