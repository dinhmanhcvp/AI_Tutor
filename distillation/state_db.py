"""SQLite job tracker, stage checkpointing, and atomic artifact persistence."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from distillation.schemas.raw import (
    ROIConfig,
    StageStatus,
    VideoJob,
    VideoMetadata,
    validate_clean_identifier,
    validate_sha256_hex,
    validate_source_teacher_id,
)

DEFAULT_PHASE1_STAGES: tuple[str, ...] = (
    "s0_ingest",
    "s1_asr_prosody",
    "s2_keyframe_ocr",
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def atomic_write_bytes(target_path: Path, payload: bytes) -> Path:
    """Atomically write raw bytes to ``target_path`` via temporary file + ``os.replace``."""
    resolved_target = Path(target_path)
    resolved_target.parent.mkdir(parents=True, exist_ok=True)
    tmp_file_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(resolved_target.parent),
            prefix=f".{resolved_target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_file_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_file_path, resolved_target)
        return resolved_target
    except Exception:
        if tmp_file_path is not None:
            tmp_file_path.unlink(missing_ok=True)
        raise


def atomic_write_text(target_path: Path, content: str, *, encoding: str = "utf-8") -> Path:
    """Atomically write UTF-8 text to ``target_path``."""
    return atomic_write_bytes(target_path, content.encode(encoding))


def atomic_write_json(
    target_path: Path,
    payload: BaseModel | dict[str, Any] | list[Any],
) -> Path:
    """Atomically serialize a Pydantic model or JSON-compatible structure to ``target_path``."""
    if isinstance(payload, BaseModel):
        serialized = payload.model_dump_json(indent=2)
    else:
        serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    return atomic_write_text(target_path, serialized)


class StageCheckpoint(BaseModel):
    """Persisted checkpoint state for a single pipeline stage of a job."""

    job_id: str = Field(min_length=1)
    stage_name: str = Field(min_length=1)
    status: StageStatus = "PENDING"
    artifact_path: Optional[str] = None
    extra_artifacts: list[str] = Field(default_factory=list)
    input_hash: Optional[str] = None
    error_message: Optional[str] = None
    updated_at: str


class StateDB:
    """SQLite checkpoint store supporting SHA-256 job deduplication and safe resume."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        clock: Optional[Callable[[], datetime]] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._clock: Callable[[], datetime] = clock or _utc_now
        self._init_schema()

    def _now_iso(self) -> str:
        return self._clock().isoformat()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    video_sha256 TEXT NOT NULL UNIQUE,
                    video_path TEXT NOT NULL,
                    source_teacher_id TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    audio_wav_path TEXT,
                    chat_replay_path TEXT,
                    roi_config_json TEXT NOT NULL,
                    metadata_json TEXT,
                    status TEXT NOT NULL CHECK (status IN ('PENDING', 'DONE', 'FAILED')),
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS stage_checkpoints (
                    job_id TEXT NOT NULL,
                    stage_name TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('PENDING', 'DONE', 'FAILED')),
                    artifact_path TEXT,
                    extra_artifacts_json TEXT NOT NULL DEFAULT '[]',
                    input_hash TEXT,
                    error_message TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (job_id, stage_name),
                    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
                );
                """
            )
            cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(stage_checkpoints);").fetchall()
            }
            if "input_hash" not in cols:
                conn.execute("ALTER TABLE stage_checkpoints ADD COLUMN input_hash TEXT;")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_sha256 ON jobs(video_sha256);"
            )

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> VideoJob:
        roi_cfg = ROIConfig.model_validate_json(row["roi_config_json"])
        metadata = (
            VideoMetadata.model_validate_json(row["metadata_json"])
            if row["metadata_json"]
            else None
        )
        return VideoJob(
            job_id=row["job_id"],
            video_path=row["video_path"],
            video_sha256=row["video_sha256"],
            source_teacher_id=row["source_teacher_id"],
            subject=row["subject"],
            audio_wav_path=row["audio_wav_path"],
            chat_replay_path=row["chat_replay_path"],
            roi_config=roi_cfg,
            metadata=metadata,
            status=row["status"],
            error_message=row["error_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_stage(row: sqlite3.Row) -> StageCheckpoint:
        extra_list = json.loads(row["extra_artifacts_json"]) if row["extra_artifacts_json"] else []
        row_keys = set(row.keys())
        return StageCheckpoint(
            job_id=row["job_id"],
            stage_name=row["stage_name"],
            status=row["status"],
            artifact_path=row["artifact_path"],
            extra_artifacts=[str(item) for item in extra_list],
            input_hash=row["input_hash"] if "input_hash" in row_keys else None,
            error_message=row["error_message"],
            updated_at=row["updated_at"],
        )

    def get_or_create_job(
        self,
        *,
        video_sha256: str,
        video_path: Path | str,
        source_teacher_id: str,
        subject: str,
        roi_config: Optional[ROIConfig] = None,
        chat_replay_path: Optional[Path | str] = None,
        stage_names: Sequence[str] = DEFAULT_PHASE1_STAGES,
    ) -> tuple[VideoJob, bool]:
        """Return ``(job, reused)``. Reuses existing job when ``video_sha256`` matches."""
        validated_teacher_id = validate_source_teacher_id(source_teacher_id)
        cleaned_subject = validate_clean_identifier(subject, "subject")
        normalized_sha = validate_sha256_hex(video_sha256)

        resolved_video_str = str(Path(video_path).resolve())
        resolved_chat_str = (
            str(Path(chat_replay_path).resolve()) if chat_replay_path is not None else None
        )
        effective_roi = roi_config or ROIConfig()
        now = self._now_iso()

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM jobs WHERE video_sha256 = ?",
                (normalized_sha,),
            ).fetchone()

            if existing is not None:
                job_id = str(existing["job_id"])
                stored_video_path = Path(str(existing["video_path"]))
                new_video_str = (
                    resolved_video_str
                    if (not stored_video_path.is_file() and Path(resolved_video_str).is_file())
                    else str(existing["video_path"])
                )
                conn.execute(
                    """
                    UPDATE jobs
                    SET video_path = ?,
                        source_teacher_id = ?,
                        subject = ?,
                        chat_replay_path = ?,
                        roi_config_json = ?,
                        updated_at = ?
                    WHERE job_id = ?
                    """,
                    (
                        new_video_str,
                        validated_teacher_id,
                        cleaned_subject,
                        resolved_chat_str,
                        effective_roi.model_dump_json(),
                        now,
                        job_id,
                    ),
                )
                for stage_name in stage_names:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO stage_checkpoints
                            (job_id, stage_name, status, artifact_path, extra_artifacts_json, input_hash, error_message, updated_at)
                        VALUES (?, ?, 'PENDING', NULL, '[]', NULL, NULL, ?)
                        """,
                        (job_id, stage_name, now),
                    )
                refreshed = conn.execute(
                    "SELECT * FROM jobs WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                return self._row_to_job(refreshed), True

            job_id = f"job_{normalized_sha[:16]}"
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, video_sha256, video_path, source_teacher_id, subject,
                    audio_wav_path, chat_replay_path, roi_config_json, metadata_json,
                    status, error_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, NULL, ?, ?, NULL, 'PENDING', NULL, ?, ?)
                """,
                (
                    job_id,
                    normalized_sha,
                    resolved_video_str,
                    validated_teacher_id,
                    cleaned_subject,
                    resolved_chat_str,
                    effective_roi.model_dump_json(),
                    now,
                    now,
                ),
            )
            for stage_name in stage_names:
                conn.execute(
                    """
                    INSERT INTO stage_checkpoints
                        (job_id, stage_name, status, artifact_path, extra_artifacts_json, error_message, updated_at)
                    VALUES (?, ?, 'PENDING', NULL, '[]', NULL, ?)
                    """,
                    (job_id, stage_name, now),
                )
            created_row = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            return self._row_to_job(created_row), False

    def ensure_stages(self, job_id: str, stage_names: Sequence[str]) -> None:
        """Register additional stages as PENDING without altering existing stage rows."""
        now = self._now_iso()
        with self._connect() as conn:
            for stage_name in stage_names:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO stage_checkpoints
                        (job_id, stage_name, status, artifact_path, extra_artifacts_json, error_message, updated_at)
                    VALUES (?, ?, 'PENDING', NULL, '[]', NULL, ?)
                    """,
                    (job_id, stage_name, now),
                )

    def get_job(self, job_id: str) -> Optional[VideoJob]:
        """Fetch a job record by ``job_id``."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_job(row) if row is not None else None

    def get_job_by_sha256(self, video_sha256: str) -> Optional[VideoJob]:
        """Fetch a job record by ``video_sha256``."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE video_sha256 = ?",
                (video_sha256.strip().lower(),),
            ).fetchone()
            return self._row_to_job(row) if row is not None else None

    def list_jobs(self) -> list[VideoJob]:
        """Return all tracked jobs ordered by creation time."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY created_at ASC").fetchall()
            return [self._row_to_job(row) for row in rows]

    def update_job_media(
        self,
        job_id: str,
        *,
        audio_wav_path: Optional[Path | str] = None,
        metadata: Optional[VideoMetadata] = None,
    ) -> VideoJob:
        """Persist extracted WAV path and media metadata onto the job record."""
        now = self._now_iso()
        audio_str = str(Path(audio_wav_path).resolve()) if audio_wav_path is not None else None
        meta_json = metadata.model_dump_json() if metadata is not None else None
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET audio_wav_path = COALESCE(?, audio_wav_path),
                    metadata_json = COALESCE(?, metadata_json),
                    updated_at = ?
                WHERE job_id = ?
                """,
                (audio_str, meta_json, now, job_id),
            )
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown job_id: {job_id}")
            return self._row_to_job(row)

    def get_stage(self, job_id: str, stage_name: str) -> Optional[StageCheckpoint]:
        """Fetch checkpoint information for ``(job_id, stage_name)``."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM stage_checkpoints WHERE job_id = ? AND stage_name = ?",
                (job_id, stage_name),
            ).fetchone()
            return self._row_to_stage(row) if row is not None else None

    def list_stages(self, job_id: str) -> list[StageCheckpoint]:
        """Return all stage checkpoints registered for ``job_id``."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM stage_checkpoints WHERE job_id = ? ORDER BY rowid ASC",
                (job_id,),
            ).fetchall()
            return [self._row_to_stage(row) for row in rows]

    def mark_stage_pending(self, job_id: str, stage_name: str) -> StageCheckpoint:
        """Reset or initialize a stage checkpoint to PENDING."""
        now = self._now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO stage_checkpoints
                    (job_id, stage_name, status, artifact_path, extra_artifacts_json, error_message, updated_at)
                VALUES (?, ?, 'PENDING', NULL, '[]', NULL, ?)
                ON CONFLICT(job_id, stage_name) DO UPDATE SET
                    status = 'PENDING',
                    error_message = NULL,
                    updated_at = excluded.updated_at
                """,
                (job_id, stage_name, now),
            )
            conn.execute(
                """
                UPDATE jobs
                SET status = 'PENDING',
                    error_message = NULL,
                    updated_at = ?
                WHERE job_id = ? AND status != 'PENDING'
                """,
                (now, job_id),
            )
            row = conn.execute(
                "SELECT * FROM stage_checkpoints WHERE job_id = ? AND stage_name = ?",
                (job_id, stage_name),
            ).fetchone()
            return self._row_to_stage(row)

    def save_stage_done(
        self,
        job_id: str,
        stage_name: str,
        artifact_path: Path | str,
        payload: Optional[BaseModel | dict[str, Any] | list[Any]] = None,
        *,
        extra_artifacts: Sequence[Path | str] = (),
        input_hash: Optional[str] = None,
    ) -> StageCheckpoint:
        """Atomically persist stage artifact (if payload given) and mark stage DONE."""
        resolved_artifact = Path(artifact_path).resolve()
        if payload is not None:
            atomic_write_json(resolved_artifact, payload)

        if not resolved_artifact.is_file() or resolved_artifact.stat().st_size == 0:
            raise FileNotFoundError(
                f"Cannot mark stage '{stage_name}' DONE; missing or empty artifact: {resolved_artifact}"
            )

        resolved_extras: list[str] = []
        for extra in extra_artifacts:
            extra_path = Path(extra).resolve()
            if not extra_path.is_file() or extra_path.stat().st_size == 0:
                raise FileNotFoundError(
                    f"Cannot mark stage '{stage_name}' DONE; missing auxiliary artifact: {extra_path}"
                )
            resolved_extras.append(str(extra_path))

        now = self._now_iso()
        extras_json = json.dumps(resolved_extras, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO stage_checkpoints
                    (job_id, stage_name, status, artifact_path, extra_artifacts_json, input_hash, error_message, updated_at)
                VALUES (?, ?, 'DONE', ?, ?, ?, NULL, ?)
                ON CONFLICT(job_id, stage_name) DO UPDATE SET
                    status = 'DONE',
                    artifact_path = excluded.artifact_path,
                    extra_artifacts_json = excluded.extra_artifacts_json,
                    input_hash = excluded.input_hash,
                    error_message = NULL,
                    updated_at = excluded.updated_at
                """,
                (job_id, stage_name, str(resolved_artifact), extras_json, input_hash, now),
            )
            row = conn.execute(
                "SELECT * FROM stage_checkpoints WHERE job_id = ? AND stage_name = ?",
                (job_id, stage_name),
            ).fetchone()
            return self._row_to_stage(row)

    def mark_stage_done(
        self,
        job_id: str,
        stage_name: str,
        artifact_path: Path | str,
        *,
        extra_artifacts: Sequence[Path | str] = (),
        input_hash: Optional[str] = None,
    ) -> StageCheckpoint:
        """Mark an already atomically written artifact as DONE for ``(job_id, stage_name)``."""
        return self.save_stage_done(
            job_id,
            stage_name,
            artifact_path,
            payload=None,
            extra_artifacts=extra_artifacts,
            input_hash=input_hash,
        )

    def mark_stage_failed(
        self,
        job_id: str,
        stage_name: str,
        error_message: str,
    ) -> StageCheckpoint:
        """Record stage failure and mark the parent job FAILED."""
        now = self._now_iso()
        cleaned_error = error_message.strip() or "Unspecified stage failure."
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO stage_checkpoints
                    (job_id, stage_name, status, artifact_path, extra_artifacts_json, error_message, updated_at)
                VALUES (?, ?, 'FAILED', NULL, '[]', ?, ?)
                ON CONFLICT(job_id, stage_name) DO UPDATE SET
                    status = 'FAILED',
                    error_message = excluded.error_message,
                    updated_at = excluded.updated_at
                """,
                (job_id, stage_name, cleaned_error, now),
            )
            conn.execute(
                """
                UPDATE jobs
                SET status = 'FAILED',
                    error_message = ?,
                    updated_at = ?
                WHERE job_id = ?
                """,
                (f"{stage_name}: {cleaned_error}", now, job_id),
            )
            row = conn.execute(
                "SELECT * FROM stage_checkpoints WHERE job_id = ? AND stage_name = ?",
                (job_id, stage_name),
            ).fetchone()
            return self._row_to_stage(row)

    def mark_job_done(self, job_id: str) -> VideoJob:
        """Mark the overall job status as DONE."""
        now = self._now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'DONE',
                    error_message = NULL,
                    updated_at = ?
                WHERE job_id = ?
                """,
                (now, job_id),
            )
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown job_id: {job_id}")
            return self._row_to_job(row)

    def can_skip_stage(
        self,
        job_id: str,
        stage_name: str,
        *,
        expected_input_hash: Optional[str] = None,
    ) -> bool:
        """Return True iff stage is DONE, input_hash matches (when given), and all artifacts exist."""
        checkpoint = self.get_stage(job_id, stage_name)
        if checkpoint is None or checkpoint.status != "DONE":
            return False

        if expected_input_hash is not None and checkpoint.input_hash != expected_input_hash:
            self.mark_stage_pending(job_id, stage_name)
            return False

        if not checkpoint.artifact_path:
            self.mark_stage_pending(job_id, stage_name)
            return False

        required_files = [Path(checkpoint.artifact_path)] + [
            Path(item) for item in checkpoint.extra_artifacts
        ]
        for file_path in required_files:
            if not file_path.is_file() or file_path.stat().st_size == 0:
                self.mark_stage_pending(job_id, stage_name)
                return False

        return True

    def should_skip_stage(
        self,
        job_id: str,
        stage_name: str,
        *,
        expected_input_hash: Optional[str] = None,
    ) -> bool:
        """Alias for ``can_skip_stage``."""
        return self.can_skip_stage(
            job_id,
            stage_name,
            expected_input_hash=expected_input_hash,
        )
