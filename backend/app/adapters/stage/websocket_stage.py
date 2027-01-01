"""Fan-out of stage events to every /ws/stage and /ws/studio client, one bounded queue per client."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from typing import Any, Literal, Optional, Protocol

from app.adapters.stage.base import BaseStageSink
from app.core.clock import Clock
from app.schemas.timeline import TimelineBlock
from app.schemas.ws_events import WSEventType, WSMessage

logger = logging.getLogger(__name__)

Role = Literal["stage", "studio"]

# Allow-list: anything else may carry raw viewer comments and goes to the studio only.
STAGE_EVENTS = frozenset(
    {"TIMELINE_BLOCK", "POLL_UPDATED", "FSM_STATE_CHANGED", "EMERGENCY_FALLBACK", "SESSION_ENDED",
     "PLAYBACK_STOPPED"}
)
DROPPABLE_EVENTS = ("TELEMETRY_UPDATED", "POLL_UPDATED")  # in dropping order
NO_SESSION = "none"


class TextSocket(Protocol):
    async def send_text(self, data: str) -> None: ...


class WSClient:
    def __init__(self, ws: TextSocket, role: Role) -> None:
        self.ws = ws
        self.role = role
        self.queue: deque[tuple[str, str]] = deque()
        self.wake = asyncio.Event()
        self.sender: asyncio.Task[None]  # set by WebSocketStage.connect


class WebSocketStage(BaseStageSink):
    """Outlives sessions: `close()` only ends the current session, the clients stay connected."""

    def __init__(self, clock: Clock, max_queue: int = 256, send_timeout_sec: float = 10.0) -> None:
        super().__init__()
        self.clock = clock
        self.max_queue = max_queue
        self.send_timeout_sec = send_timeout_sec
        self.clients: list[WSClient] = []  # connection order: the first stage client is the primary
        self.begin_session(NO_SESSION)

    def begin_session(self, session_id: str) -> None:
        self.session_id = session_id
        self._fsm: dict[str, Any] = {"to_state": "IDLE"}
        self._poll: Optional[dict[str, Any]] = None
        self._block: Optional[TimelineBlock] = None
        self._block_pushed_ms = 0
        # What the current question has put on the board, for a stage that joins late.
        self._board: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------ clients
    def connect(self, ws: TextSocket, role: Role) -> WSClient:
        """Register a client, queue the state snapshot and start its sender task."""
        client = WSClient(ws, role)
        self.clients.append(client)
        self._offer(client, "FSM_STATE_CHANGED", self._encode("FSM_STATE_CHANGED", self._fsm))
        if role == "stage" and self._board:  # before the poll: a new problem on the board resets it
            self.send(client, "STAGE_SNAPSHOT", {"actions": list(self._board.values())})
        if self._poll is not None:
            self._offer(client, "POLL_UPDATED", self._encode("POLL_UPDATED", self._poll))
        if self._block is not None:
            elapsed = self.clock.now_ms() - self._block_pushed_ms
            self._offer(client, "TIMELINE_BLOCK", self._encode_block(self._block, elapsed))
        client.sender = asyncio.create_task(self._send_loop(client), name=f"ws-sender-{role}")
        return client

    def disconnect(self, client: WSClient) -> None:
        if client in self.clients:
            self.clients.remove(client)
        client.sender.cancel()

    def primary_stage(self) -> Optional[WSClient]:
        return next((c for c in self.clients if c.role == "stage"), None)

    def acknowledge(self, client: WSClient, block_id: Any, session_id: Optional[str] = None) -> bool:
        """BLOCK_PLAYBACK_FINISHED: counts once, for the playing block, from the primary stage only."""
        if client is not self.primary_stage() or self._block is None or block_id != self._block.block_id:
            return False
        if session_id is not None and session_id != self.session_id:
            return False
        self._block = None
        self._emit_finished(block_id)
        return True

    def send(self, client: WSClient, event: WSEventType, payload: dict[str, Any]) -> None:
        """One client only."""
        self._offer(client, event, self._encode(event, payload))

    def send_error(self, client: WSClient, reason: str) -> None:
        # "ERROR" is not in WSEventType, so this envelope is built by hand.
        self._offer(client, "ERROR", self._error(reason))

    def notify_studio_error(self, reason: str) -> None:
        for client in [c for c in self.clients if c.role == "studio"]:
            self._offer(client, "ERROR", self._error(reason))

    async def _send_loop(self, client: WSClient) -> None:
        try:
            while True:
                while client.queue:
                    _, text = client.queue.popleft()
                    await asyncio.wait_for(client.ws.send_text(text), self.send_timeout_sec)
                client.wake.clear()
                await client.wake.wait()
        except Exception as exc:  # client gone or stuck: the endpoint sees the task end and cleans up
            logger.info("ws %s client dropped: %s", client.role, type(exc).__name__)
            if client in self.clients:
                self.clients.remove(client)

    def _offer(self, client: WSClient, event: str, text: str) -> None:
        queue = client.queue
        if len(queue) >= self.max_queue:
            for kind in DROPPABLE_EVENTS:
                index = next((i for i, item in enumerate(queue) if item[0] == kind), None)
                if index is not None:
                    del queue[index]
                    break
            else:
                if event not in DROPPABLE_EVENTS:
                    logger.warning("ws %s client too slow, disconnecting", client.role)
                    self.disconnect(client)
                return
        queue.append((event, text))
        client.wake.set()

    # ------------------------------------------------------------------ encoding & broadcast
    def _encode(self, event: WSEventType, payload: dict[str, Any]) -> str:
        return WSMessage(
            event=event, timestamp_ms=self.clock.now_ms(), session_id=self.session_id, payload=payload
        ).model_dump_json()

    def _encode_block(self, block: TimelineBlock, elapsed_ms: int) -> str:
        return self._encode("TIMELINE_BLOCK", {**block.model_dump(mode="json"), "elapsed_ms": elapsed_ms})

    def _error(self, reason: str) -> str:
        return json.dumps(
            {"event": "ERROR", "timestamp_ms": self.clock.now_ms(), "session_id": self.session_id,
             "payload": {"reason": reason}},
            ensure_ascii=False,
        )

    def _broadcast(self, event: WSEventType, text: str, role: Optional[Role] = None) -> None:
        for client in list(self.clients):
            if role is not None and client.role != role:
                continue
            if client.role == "studio" or event in STAGE_EVENTS:
                self._offer(client, event, text)

    # ------------------------------------------------------------------ BaseStageSink
    async def push_block(self, block: TimelineBlock) -> None:
        self._block = block
        self._block_pushed_ms = self.clock.now_ms()
        for action in block.board_actions:
            if action.tool == "board_set_problem":
                self._board = {"problem": action.model_dump(mode="json")}
            elif action.tool == "board_render_step":
                self._board[f"step:{action.args.get('step_id')}"] = action.model_dump(mode="json")
            elif action.tool == "board_update_poll" and action.args.get("reveal_correct"):
                self._board["reveal"] = action.model_dump(mode="json")
        self._broadcast("TIMELINE_BLOCK", self._encode_block(block, 0))

    async def push_event(self, event: WSEventType, payload: dict[str, Any]) -> None:
        if event == "SESSION_ENDED":
            return  # end_session() announces it once, after the report is written
        if event == "FSM_STATE_CHANGED":
            self._fsm = payload
            if payload.get("to_state") in ("PRESENT_PROBLEM", "OUTRO_SUMMARY"):
                self._board = {}
            if payload.get("to_state") == "PRESENT_PROBLEM":
                self._poll = None
        elif event == "POLL_UPDATED":
            self._poll = payload
        elif event == "PLAYBACK_STOPPED" and self._block and payload.get("block_id") == self._block.block_id:
            self._block = None  # a skipped block is not replayed to a late joiner
        self._broadcast(event, self._encode(event, payload))

    async def mute(self) -> None:
        self._block = None
        self._broadcast("EMERGENCY_FALLBACK", self._encode("EMERGENCY_FALLBACK", {"mute": True}))

    async def close(self) -> None:
        self._block = None

    def end_session(self, status: str, **studio_detail: Any) -> None:
        """Announce the end; only the studio gets the detail (error type, report path)."""
        self._broadcast("SESSION_ENDED", self._encode("SESSION_ENDED", {"status": status}), "stage")
        self._broadcast(
            "SESSION_ENDED", self._encode("SESSION_ENDED", {"status": status, **studio_detail}), "studio"
        )
        self.begin_session(NO_SESSION)
